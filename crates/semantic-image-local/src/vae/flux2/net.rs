//! The encoder and decoder networks of `AutoencoderKLFlux2` (diffusers `vae.Encoder` and
//! `vae.Decoder`), and the two key layouts of the released files.
//!
//! Both networks are the SD-style KL autoencoder: GroupNorm (eps 1e-6) + SiLU resnets,
//! one single-head attention in the mid block, nearest 2x upsampling followed by a 3x3 conv,
//! and in the encoder a zero pad (right, bottom) followed by a stride-2 3x3 conv. The convs
//! are the Wan VAE's ([`Conv`]: the implicit-GEMM Metal kernel, the upsample+conv as four
//! phase convs, banded candle convs on the CPU).

use candle_core::{DType, Tensor};

use super::kernels;
use crate::vae::wan::{Conv, Ctx, Loader, Network};
use crate::weights::WeightSource;
use crate::{Error, Result};

/// The eps of every GroupNorm in the VAE.
const NORM_EPS: f32 = 1e-6;

/// Score elements per chunk of the mid-block attention (128 MB in f32).
const SCORE_BUDGET: usize = 32 << 20;

/// Tensor names of a VAE file, given as diffusers module paths (`decoder.up_blocks.0.resnets.1
/// .conv1`).
///
/// - diffusers (`flux2-vae_small.safetensors`, the official `vae/`): used as they are;
/// - ldm/ComfyUI (`flux2-vae.safetensors`): `encoder.down.N.block.M`, `decoder.up.N` indexed
///   from low to high resolution (the reverse of `up_blocks`), `mid.block_1/2`, `mid.attn_1`
///   with 1x1-conv `q/k/v/proj_out`, `norm_out`, `nin_shortcut`, and the quant convs inside
///   the encoder and decoder (`encoder.quant_conv`, `decoder.post_quant_conv`; top level as in
///   diffusers' `convert_ldm_vae_checkpoint` is accepted too).
///
/// A common prefix (such as `vae.` or `first_stage_model.`) is detected and kept.
pub(super) struct Keys {
    prefix: String,
    ldm: bool,
    /// Decoder levels (`up_blocks`), for the reversed ldm index.
    levels: usize,
    /// ldm with `encoder.quant_conv` / `decoder.post_quant_conv`.
    inner_quant: bool,
}

impl Keys {
    pub(super) fn detect(src: &dyn WeightSource) -> Result<Self> {
        let list = src.list();
        let prefix = list
            .iter()
            .find_map(|m| {
                m.name
                    .strip_suffix("decoder.conv_in.weight")
                    .or_else(|| m.name.strip_suffix("encoder.conv_in.weight"))
            })
            .ok_or_else(|| Error::config("not a FLUX.2 VAE: no encoder or decoder conv_in"))?
            .to_string();
        let has = |name: &str| src.contains(&format!("{prefix}{name}"));
        let ldm = list
            .iter()
            .any(|m| m.name.starts_with(&prefix) && m.name.contains(".mid.block_1."));
        if !ldm && !list.iter().any(|m| m.name.contains(".mid_block.resnets.")) {
            return Err(Error::config(
                "not a FLUX.2 VAE: neither diffusers nor ldm mid-block names",
            ));
        }
        let levels = (0..)
            .take_while(|i| match ldm {
                true => has(&format!("decoder.up.{i}.block.0.conv1.weight")),
                false => has(&format!("decoder.up_blocks.{i}.resnets.0.conv1.weight")),
            })
            .count();
        Ok(Self {
            ldm,
            levels,
            inner_quant: has("encoder.quant_conv.weight") || has("decoder.post_quant_conv.weight"),
            prefix,
        })
    }

    /// The file's name of a diffusers module path.
    pub(super) fn name(&self, path: &str) -> String {
        if !self.ldm {
            return format!("{}{path}", self.prefix);
        }
        let parts: Vec<&str> = path.split('.').collect();
        let rest = |r: &[&str]| r.join(".").replace("conv_shortcut", "nin_shortcut");
        // An index past the levels maps to a name that does not exist.
        let up = |i: &str| match i
            .parse::<usize>()
            .ok()
            .and_then(|i| self.levels.checked_sub(i + 1))
        {
            Some(u) => u.to_string(),
            None => format!("{i}-missing"),
        };
        let ldm = match parts.as_slice() {
            [side, "down_blocks", i, "resnets", j, r @ ..] => {
                format!("{side}.down.{i}.block.{j}.{}", rest(r))
            }
            [side, "down_blocks", i, "downsamplers", "0", r @ ..] => {
                format!("{side}.down.{i}.downsample.{}", rest(r))
            }
            [side, "up_blocks", i, "resnets", j, r @ ..] => {
                format!("{side}.up.{}.block.{j}.{}", up(i), rest(r))
            }
            [side, "up_blocks", i, "upsamplers", "0", r @ ..] => {
                format!("{side}.up.{}.upsample.{}", up(i), rest(r))
            }
            [side, "mid_block", "resnets", j, r @ ..] => {
                let j = j.parse::<usize>().unwrap_or(0) + 1;
                format!("{side}.mid.block_{j}.{}", rest(r))
            }
            [side, "mid_block", "attentions", "0", r @ ..] => {
                let part = match r.join(".").as_str() {
                    "group_norm" => "norm",
                    "to_q" => "q",
                    "to_k" => "k",
                    "to_v" => "v",
                    "to_out.0" => "proj_out",
                    other => return format!("{}{side}.mid.attn_1.{other}", self.prefix),
                };
                format!("{side}.mid.attn_1.{part}")
            }
            [side, "conv_norm_out"] => format!("{side}.norm_out"),
            ["quant_conv"] if self.inner_quant => "encoder.quant_conv".into(),
            ["post_quant_conv"] if self.inner_quant => "decoder.post_quant_conv".into(),
            _ => path.to_string(),
        };
        format!("{}{ldm}", self.prefix)
    }
}

/// Reads modules by diffusers path, see [`Keys`].
pub(super) struct Load<'a> {
    pub l: Loader<'a>,
    pub keys: &'a Keys,
    pub src: &'a dyn WeightSource,
    pub groups: usize,
}

impl Load<'_> {
    fn has(&self, path: &str) -> bool {
        self.src
            .contains(&format!("{}.weight", self.keys.name(path)))
    }

    fn shape(&self, path: &str) -> Result<Vec<usize>> {
        let name = format!("{}.weight", self.keys.name(path));
        self.src
            .meta(&name)
            .map(|m| m.shape)
            .ok_or(Error::MissingTensor(name))
    }

    fn conv(&self, path: &str) -> Result<Conv> {
        self.l.conv(&self.keys.name(path))
    }

    /// `nn.Upsample(nearest, 2)` + this 3x3 conv, as a phase conv.
    fn upsample_conv(&self, path: &str) -> Result<Conv> {
        self.l
            .conv_plain(&self.keys.name(path))?
            .into_phase()?
            .prepare(self.l.device, self.l.dtype)
    }

    /// GroupNorm parameters, kept in f32.
    fn norm(&self, path: &str) -> Result<GroupNorm> {
        let name = self.keys.name(path);
        let p = |s: &str| -> Result<Tensor> {
            Ok(self
                .l
                .raw(&format!("{name}.{s}"))?
                .flatten_all()?
                .to_device(self.l.device)?)
        };
        let gamma = p("weight")?;
        let c = gamma.dim(0)?;
        if self.groups == 0 || !c.is_multiple_of(self.groups) {
            return Err(Error::config(format!(
                "{name}: {c} channels in {} groups",
                self.groups
            )));
        }
        Ok(GroupNorm {
            gamma,
            beta: p("bias")?,
            groups: self.groups,
        })
    }

    /// A linear (diffusers) or 1x1 conv (ldm) as `(w [O, I], b [O])` in f32 on the CPU.
    fn linear(&self, path: &str) -> Result<(Tensor, Tensor)> {
        let name = self.keys.name(path);
        let w = self.l.raw(&format!("{name}.weight"))?;
        let o = w.dim(0)?;
        let w = w.reshape((o, w.elem_count() / o))?;
        Ok((w, self.l.raw(&format!("{name}.bias"))?.flatten_all()?))
    }

    fn pointwise(&self, w: Tensor, b: Tensor) -> Result<Conv> {
        let o = w.dim(0)?;
        Ok(Conv::Pointwise {
            w: self.l.finish(w)?,
            b: self.l.finish(b.reshape((o, 1))?)?,
        })
    }

    fn res(&self, path: &str) -> Result<ResBlock> {
        let shortcut = format!("{path}.conv_shortcut");
        Ok(ResBlock {
            norm1: self.norm(&format!("{path}.norm1"))?,
            conv1: self.conv(&format!("{path}.conv1"))?,
            norm2: self.norm(&format!("{path}.norm2"))?,
            conv2: self.conv(&format!("{path}.conv2"))?,
            shortcut: self
                .has(&shortcut)
                .then(|| self.conv(&shortcut))
                .transpose()?,
        })
    }

    /// The resnets `{path}.{0, 1, ..}` that exist.
    fn resnets(&self, path: &str) -> Result<Vec<ResBlock>> {
        (0..)
            .map(|j| format!("{path}.{j}"))
            .take_while(|p| self.has(&format!("{p}.conv1")))
            .map(|p| self.res(&p))
            .collect()
    }

    /// The mid block: resnet, attention (if the VAE has it), resnet.
    fn mid(&self, side: &str) -> Result<Mid> {
        let attn = format!("{side}.mid_block.attentions.0");
        let attn = match self.has(&format!("{attn}.to_q")) {
            false => None,
            true => {
                let (wq, bq) = self.linear(&format!("{attn}.to_q"))?;
                let (wk, bk) = self.linear(&format!("{attn}.to_k"))?;
                let (wv, bv) = self.linear(&format!("{attn}.to_v"))?;
                let (wo, bo) = self.linear(&format!("{attn}.to_out.0"))?;
                Some(Attn {
                    norm: self.norm(&format!("{attn}.group_norm"))?,
                    qkv: self.pointwise(
                        Tensor::cat(&[wq, wk, wv], 0)?,
                        Tensor::cat(&[bq, bk, bv], 0)?,
                    )?,
                    proj: self.pointwise(wo, bo)?,
                })
            }
        };
        Ok(Mid {
            res1: self.res(&format!("{side}.mid_block.resnets.0"))?,
            attn,
            res2: self.res(&format!("{side}.mid_block.resnets.1"))?,
        })
    }
}

/// `nn.GroupNorm(groups, C, eps=1e-6)`, optionally followed by SiLU. The fused Metal kernels
/// where they apply, else candle ops in f32.
#[derive(Clone)]
pub(super) struct GroupNorm {
    /// `[C]`, f32.
    gamma: Tensor,
    beta: Tensor,
    groups: usize,
}

impl GroupNorm {
    pub(super) fn forward(&self, x: &Tensor, silu: bool) -> Result<Tensor> {
        if let Some(y) =
            kernels::group_norm(x, &self.gamma, &self.beta, self.groups, NORM_EPS, silu)?
        {
            return Ok(y);
        }
        let (n, c, h, w) = x.dims4()?;
        let xg = x
            .to_dtype(DType::F32)?
            .reshape((n, self.groups, (c / self.groups) * h * w))?;
        let mean = xg.mean_keepdim(2)?;
        let xc = xg.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(2)?;
        let y = xc
            .broadcast_div(&(var + f64::from(NORM_EPS))?.sqrt()?)?
            .reshape((n, c, h, w))?
            .broadcast_mul(&self.gamma.reshape((1, c, 1, 1))?)?
            .broadcast_add(&self.beta.reshape((1, c, 1, 1))?)?;
        let y = if silu { y.silu()? } else { y };
        Ok(y.to_dtype(x.dtype())?)
    }
}

/// diffusers `ResnetBlock2D` without time embedding: `conv2(silu(norm2(conv1(silu(norm1(x))))))
/// + shortcut(x)`, the residual add fused into `conv2` on Metal.
#[derive(Clone)]
pub(super) struct ResBlock {
    norm1: GroupNorm,
    conv1: Conv,
    norm2: GroupNorm,
    conv2: Conv,
    /// The 1x1 `conv_shortcut` when the width changes.
    shortcut: Option<Conv>,
}

impl ResBlock {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            norm1: self.norm1.clone(),
            conv1: self.conv1.to_dtype(dtype)?,
            norm2: self.norm2.clone(),
            conv2: self.conv2.to_dtype(dtype)?,
            shortcut: self
                .shortcut
                .as_ref()
                .map(|s| s.to_dtype(dtype))
                .transpose()?,
        })
    }

    /// Intermediates are dropped as soon as they are used, which bounds the peak at the
    /// input, two half-width temporaries and the output.
    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let h = {
            let h = self.conv1.forward(&self.norm1.forward(x, true)?, cx)?;
            cx.mark("norm+silu, conv3x3", &h)?;
            self.norm2.forward(&h, true)?
        };
        let skip = match &self.shortcut {
            Some(s) => s.forward(x, cx)?,
            None => x.clone(),
        };
        let y = self.conv2.forward_skip(&h, &skip, cx)?;
        cx.mark("norm+silu, conv3x3 + residual", &y)?;
        Ok(y)
    }
}

/// diffusers `Attention` of the mid block: GroupNorm, single head over all pixels with scale
/// `1/sqrt(C)`, output projection, residual; see [`attend`].
#[derive(Clone)]
pub(super) struct Attn {
    norm: GroupNorm,
    /// q, k and v stacked: `[3 C, C]`.
    qkv: Conv,
    proj: Conv,
}

impl Attn {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            norm: self.norm.clone(),
            qkv: self.qkv.to_dtype(dtype)?,
            proj: self.proj.to_dtype(dtype)?,
        })
    }

    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let (n, c, h, w) = x.dims4()?;
        let qkv = self
            .qkv
            .forward(&self.norm.forward(x, false)?, cx)?
            .reshape((n, 3 * c, h * w))?;
        let sdpa = use_sdpa(&qkv);
        let outs = (0..n)
            .map(|i| Ok(attend(&qkv.get(i)?, sdpa)?.reshape((1, c, h, w))?))
            .collect::<Result<Vec<_>>>()?;
        let a = Tensor::cat(&outs, 0)?.to_dtype(x.dtype())?;
        cx.mark("attention", &a)?;
        let y = (self.proj.forward(&a, cx)? + x)?;
        cx.mark("attention proj", &y)?;
        Ok(y)
    }
}

/// Head dims of candle's Metal SDPA (see `crate::attention`).
const SDPA_HEAD_DIMS: [usize; 8] = [32, 64, 72, 80, 96, 128, 256, 512];

/// Whether [`attend`] uses the fused SDPA: only with `SEMANTIC_VAE_ATTN=sdpa` (f16 on Metal).
/// Measured on an M2 Pro at 16384 tokens x 384 channels, candle's head-dim-512 SDPA kernel
/// (8x8 tiles) takes 2.8 s, the f32 chunked matmuls 144 ms.
pub(super) fn use_sdpa(qkv: &Tensor) -> bool {
    static SDPA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let sdpa = *SDPA.get_or_init(|| std::env::var("SEMANTIC_VAE_ATTN").as_deref() == Ok("sdpa"));
    sdpa && qkv.device().is_metal() && qkv.dtype() == DType::F16
}

/// Single-head attention of one item, `qkv [3 C, L]` to `[C, L]`.
///
/// - `sdpa`: candle's fused SDPA in f16 (scores and softmax in f32 inside the kernel), with
///   the head dim zero-padded to a supported size (384 to 512; zero columns of q and k leave
///   the scores unchanged, those of v give output columns that are dropped).
/// - else (the default) in f32 with matmuls, in chunks of queries.
pub(super) fn attend(qkv: &Tensor, sdpa: bool) -> Result<Tensor> {
    let (c3, l) = qkv.dims2()?;
    let c = c3 / 3;
    let scale = 1.0 / (c as f64).sqrt();
    let part = |i: usize| qkv.narrow(0, i * c, c);
    if sdpa && let Some(&d) = SDPA_HEAD_DIMS.iter().find(|&&d| d >= c) {
        // [C, L] -> [1, 1, L, D]
        let head = |i: usize| -> Result<Tensor> {
            Ok(part(i)?
                .t()?
                .pad_with_zeros(1, 0, d - c)?
                .contiguous()?
                .reshape((1, 1, l, d))?)
        };
        let o = candle_nn::ops::sdpa(
            &head(0)?,
            &head(1)?,
            &head(2)?,
            None,
            false,
            scale as f32,
            1.0,
        )?;
        return Ok(o.reshape((l, d))?.narrow(1, 0, c)?.t()?.contiguous()?);
    }
    let qkv = qkv.to_dtype(DType::F32)?;
    let part = |i: usize| qkv.narrow(0, i * c, c);
    // q as [L, C] (scaled), k as [C, L] (already the transpose), v as [L, C].
    let q = (part(0)?.t()?.contiguous()? * scale)?;
    let k = part(1)?.contiguous()?;
    let v = part(2)?.t()?.contiguous()?;
    let chunk = (SCORE_BUDGET / l.max(1)).clamp(16, 4096);
    let mut rows = Vec::with_capacity(l.div_ceil(chunk));
    for start in (0..l).step_by(chunk) {
        let len = chunk.min(l - start);
        let scores = q.narrow(0, start, len)?.matmul(&k)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        rows.push(probs.matmul(&v)?);
    }
    Ok(Tensor::cat(&rows, 0)?.t()?.contiguous()?)
}

/// `UNetMidBlock2D`: resnet, attention, resnet.
#[derive(Clone)]
pub(super) struct Mid {
    res1: ResBlock,
    attn: Option<Attn>,
    res2: ResBlock,
}

impl Mid {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            res1: self.res1.to_dtype(dtype)?,
            attn: self.attn.as_ref().map(|a| a.to_dtype(dtype)).transpose()?,
            res2: self.res2.to_dtype(dtype)?,
        })
    }

    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let mut x = self.res1.forward(x, cx)?;
        if let Some(a) = &self.attn {
            x = a.forward(&x, cx)?;
        }
        self.res2.forward(&x, cx)
    }
}

/// One level: resnets, then the resampling conv (all levels but the last).
#[derive(Clone)]
struct Level {
    resnets: Vec<ResBlock>,
    resample: Option<Conv>,
}

impl Level {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            resnets: self
                .resnets
                .iter()
                .map(|r| r.to_dtype(dtype))
                .collect::<Result<_>>()?,
            resample: self
                .resample
                .as_ref()
                .map(|c| c.to_dtype(dtype))
                .transpose()?,
        })
    }
}

/// The decoder from the unpatchified, denormalized latent `[N, 32, h, w]` (`post_quant_conv`
/// included) to the raw image `[N, 3, 8h, 8w]` (before the clamp).
#[derive(Clone)]
pub(super) struct DecNet {
    post_quant: Conv,
    conv_in: Conv,
    mid: Mid,
    ups: Vec<Level>,
    norm_out: GroupNorm,
    conv_out: Conv,
    /// The latent channels (32).
    pub latent: usize,
    /// The widths of the levels from low to high resolution (`[384, 384, 192, 96]` for the
    /// small decoder).
    pub widths: Vec<usize>,
}

impl DecNet {
    pub(super) fn load(ld: &Load) -> Result<Self> {
        let levels = ld.keys.levels;
        if levels == 0 {
            return Err(Error::config("the VAE file has no decoder"));
        }
        let ups = (0..levels)
            .map(|i| {
                let path = format!("decoder.up_blocks.{i}");
                let up = format!("{path}.upsamplers.0.conv");
                Ok(Level {
                    resnets: ld.resnets(&format!("{path}.resnets"))?,
                    resample: ld.has(&up).then(|| ld.upsample_conv(&up)).transpose()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let widths = (0..levels)
            .map(|i| Ok(ld.shape(&format!("decoder.up_blocks.{i}.resnets.0.conv1"))?[0]))
            .collect::<Result<Vec<_>>>()?;
        if ups.iter().any(|l| l.resnets.is_empty())
            || ups[..levels - 1].iter().any(|l| l.resample.is_none())
            || ups[levels - 1].resample.is_some()
        {
            return Err(Error::config("unexpected FLUX.2 VAE decoder layout"));
        }
        Ok(Self {
            latent: ld.shape("post_quant_conv")?[0],
            post_quant: ld.conv("post_quant_conv")?,
            conv_in: ld.conv("decoder.conv_in")?,
            mid: ld.mid("decoder")?,
            ups,
            norm_out: ld.norm("decoder.conv_norm_out")?,
            conv_out: ld.conv("decoder.conv_out")?,
            widths,
        })
    }

    /// The output pixels per latent per side (8).
    pub(super) fn upscale(&self) -> usize {
        1 << (self.ups.len() - 1)
    }

    /// Rough peak activation bytes of one pass over an `h x w` (unpatchified) latent: the
    /// first full-resolution resnet holds the upsampled input (`c1` wide), its normalized copy
    /// or two `c0`-wide temporaries, and its output; plus the f32 attention.
    pub(super) fn estimate_bytes(&self, h: usize, w: usize, dtype: DType) -> usize {
        let up = self.upscale();
        let px = h * up * w * up;
        let c0 = self.widths[self.widths.len() - 1];
        let c1 = self.widths[self.widths.len().saturating_sub(2)];
        let full = px * dtype.size_in_bytes() * (2 * c1 + c0).max(c1 + 3 * c0);
        full + attention_bytes(h * w, self.widths[0])
    }
}

/// The f32 attention's memory: q, k, v, the output and two chunks of scores.
fn attention_bytes(tokens: usize, c: usize) -> usize {
    tokens * c * 4 * 6 + SCORE_BUDGET * 4 * 2
}

impl Network for DecNet {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            post_quant: self.post_quant.to_dtype(dtype)?,
            conv_in: self.conv_in.to_dtype(dtype)?,
            mid: self.mid.to_dtype(dtype)?,
            ups: self
                .ups
                .iter()
                .map(|l| l.to_dtype(dtype))
                .collect::<Result<_>>()?,
            norm_out: self.norm_out.clone(),
            conv_out: self.conv_out.to_dtype(dtype)?,
            latent: self.latent,
            widths: self.widths.clone(),
        })
    }

    fn forward(&self, z: &Tensor, cx: Ctx) -> Result<Tensor> {
        let z = z.to_dtype(self.conv_in.dtype())?;
        let x = self
            .conv_in
            .forward(&self.post_quant.forward(&z, cx)?, cx)?;
        cx.mark("conv_in", &x)?;
        let mut x = self.mid.forward(&x, cx)?;
        for level in &self.ups {
            for r in &level.resnets {
                x = r.forward(&x, cx)?;
            }
            if let Some(c) = &level.resample {
                x = c.forward_up2(&x, cx)?;
                cx.mark("upsample conv", &x)?;
            }
        }
        let y = self
            .conv_out
            .forward(&self.norm_out.forward(&x, true)?, cx)?;
        cx.mark("norm+silu, conv_out", &y)?;
        Ok(y)
    }
}

/// The encoder from images `[N, 3, H, W]` in [-1, 1] to the posterior mean `[N, 32, H/8,
/// W/8]` (`quant_conv` restricted to the mean's channels).
#[derive(Clone)]
pub(super) struct EncNet {
    conv_in: Conv,
    downs: Vec<Level>,
    mid: Mid,
    norm_out: GroupNorm,
    conv_out: Conv,
    quant: Conv,
    pub latent: usize,
    /// The widths of the levels from high to low resolution (`[128, 256, 512, 512]`).
    pub widths: Vec<usize>,
}

impl EncNet {
    pub(super) fn load(ld: &Load) -> Result<Self> {
        let downs: Vec<Level> = (0..)
            .map(|i| format!("encoder.down_blocks.{i}"))
            .take_while(|p| ld.has(&format!("{p}.resnets.0.conv1")))
            .map(|path| {
                let down = format!("{path}.downsamplers.0.conv");
                Ok(Level {
                    resnets: ld.resnets(&format!("{path}.resnets"))?,
                    resample: ld.has(&down).then(|| ld.conv(&down)).transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let levels = downs.len();
        if levels == 0
            || downs[..levels - 1].iter().any(|l| l.resample.is_none())
            || downs[levels - 1].resample.is_some()
        {
            return Err(Error::config("the VAE file has no FLUX.2 encoder"));
        }
        let widths = (0..levels)
            .map(|i| Ok(ld.shape(&format!("encoder.down_blocks.{i}.resnets.0.conv1"))?[0]))
            .collect::<Result<Vec<_>>>()?;
        // `quant_conv` maps the 2 x latent moments; the mean is the first half.
        let latent = ld.shape("quant_conv")?[0] / 2;
        Ok(Self {
            conv_in: ld.conv("encoder.conv_in")?,
            downs,
            mid: ld.mid("encoder")?,
            norm_out: ld.norm("encoder.conv_norm_out")?,
            conv_out: ld.conv("encoder.conv_out")?,
            quant: ld.conv("quant_conv")?.first_outputs(latent)?,
            latent,
            widths,
        })
    }

    /// Input pixels per latent per side (8).
    pub(super) fn downscale(&self) -> usize {
        1 << (self.downs.len() - 1)
    }

    /// Rough peak activation bytes of one pass over an image of `h x w` latents: about five
    /// full-resolution tensors of the first level's width, plus the f32 attention.
    pub(super) fn estimate_bytes(&self, h: usize, w: usize, dtype: DType) -> usize {
        let d = self.downscale();
        let full = h * d * w * d * dtype.size_in_bytes() * 5 * self.widths[0];
        full + attention_bytes(h * w, self.widths[self.widths.len() - 1])
    }
}

impl Network for EncNet {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            conv_in: self.conv_in.to_dtype(dtype)?,
            downs: self
                .downs
                .iter()
                .map(|l| l.to_dtype(dtype))
                .collect::<Result<_>>()?,
            mid: self.mid.to_dtype(dtype)?,
            norm_out: self.norm_out.clone(),
            conv_out: self.conv_out.to_dtype(dtype)?,
            quant: self.quant.to_dtype(dtype)?,
            latent: self.latent,
            widths: self.widths.clone(),
        })
    }

    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let x = x.to_dtype(self.conv_in.dtype())?;
        let mut x = self.conv_in.forward(&x, cx)?;
        cx.mark("conv_in", &x)?;
        for level in &self.downs {
            for r in &level.resnets {
                x = r.forward(&x, cx)?;
            }
            if let Some(c) = &level.resample {
                x = c.forward_down2(&x, cx)?;
                cx.mark("downsample conv", &x)?;
            }
        }
        let x = self.mid.forward(&x, cx)?;
        let x = self
            .conv_out
            .forward(&self.norm_out.forward(&x, true)?, cx)?;
        let y = self.quant.forward(&x, cx)?;
        cx.mark("conv_out, quant_conv", &y)?;
        Ok(y)
    }
}

#[cfg(all(test, feature = "metal"))]
mod metal_tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};

    fn qkv(c: usize, l: usize, dev: &candle_core::Device) -> Tensor {
        // Score magnitudes like a real mid block (|q k| / sqrt(C) up to ~10).
        (randn(&[3 * c, l], 1) * 1.5)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .to_device(dev)
            .unwrap()
    }

    /// The fused f16 SDPA (head dim padded) against the f32 matmul attention.
    #[test]
    fn metal_sdpa_attention_matches_f32() {
        let dev = candle_core::Device::new_metal(0).unwrap();
        for (c, l) in [(16, 70), (384, 300), (512, 257)] {
            let t = qkv(c, l, &dev);
            let a = attend(&t, true).unwrap();
            let b = attend(&t, false).unwrap();
            assert_eq!(a.dims(), [c, l]);
            let err = rel_l2(&a, &b);
            assert!(err < 2e-3, "{c} {l}: {err}");
        }
    }

    /// `cargo test --release --features metal -p semantic-image-local bench_vae_attention --
    /// --ignored --nocapture`: the mid attention at 1024^2 and 1152x1440.
    #[test]
    #[ignore = "Metal benchmark"]
    fn bench_vae_attention() {
        let dev = candle_core::Device::new_metal(0).unwrap();
        for (c, l) in [(384, 128 * 128), (512, 128 * 128), (384, 144 * 180)] {
            let t = qkv(c, l, &dev);
            let time = |sdpa: bool| {
                attend(&t, sdpa).unwrap();
                dev.synchronize().unwrap();
                let s = std::time::Instant::now();
                for _ in 0..3 {
                    attend(&t, sdpa).unwrap();
                }
                dev.synchronize().unwrap();
                s.elapsed().as_secs_f64() / 3.0 * 1e3
            };
            let err = rel_l2(&attend(&t, true).unwrap(), &attend(&t, false).unwrap());
            eprintln!(
                "attention C={c} L={l}: f32 {:.1} ms, f16 SDPA {:.1} ms (rel L2 {err:.1e})",
                time(false),
                time(true)
            );
        }
    }
}
