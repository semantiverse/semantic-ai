//! The Anima DiT: Cosmos-Predict2's `MiniTrainDIT` (`comfy/ldm/cosmos/predict2.py`) as
//! ComfyUI runs it for Anima (`comfy/ldm/anima/model.py`, `model_base.Anima`).
//!
//! Per block: self-attention (RMS qk-norm, 3-axis half-split rope), cross-attention to the
//! adapter's context (RMS qk-norm, no rope), and a GELU MLP, each behind a LayerNorm (no
//! affine) with AdaLN-LoRA modulation `norm(x) * (1 + scale) + shift` and a gated residual.
//! The residual stream stays f32; the branches run in the compute dtype (f16 on Metal, as
//! ComfyUI does for fp16).
//!
//! Everything that depends only on the prompt or the sigmas is computed in
//! [`Denoiser::prepare`]: the cross-attention keys and values of every block, and every step's
//! modulations (the timestep embedder and the per-block AdaLN-LoRA weights run once, on the
//! CPU in f32, and are not kept on the device).

use std::path::Path;
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Tensor};
use semantic_image_core::config::anima::AnimaConfig;
use semantic_image_core::gguf_meta::{self, ModelFamily};

use super::load::{dense, lin, lin_cat, open_prefixed, param};
use super::ops::{self, Lin, Rope};
use crate::model::{Cond, Denoiser};
use crate::weights::WeightSource;
use crate::{Error, Result};

/// Options of [`AnimaDit::load`].
#[derive(Debug, Clone)]
pub struct AnimaDitOptions {
    /// Weights and branch activations: F16 (default on Metal) or F32 (default elsewhere, and
    /// for exact parity tests).
    pub dtype: DType,
    /// Attention dtype (F16 is ~1.7x faster on Metal; F32 for parity tests).
    pub attn_dtype: DType,
}

impl AnimaDitOptions {
    pub fn for_device(device: &Device) -> Self {
        let dtype = match device {
            Device::Cpu => DType::F32,
            _ => DType::F16,
        };
        Self {
            dtype,
            attn_dtype: dtype,
        }
    }
}

struct Block {
    qkv: Lin,
    q_norm: Tensor,
    k_norm: Tensor,
    o: Lin,
    cq: Lin,
    cq_norm: Tensor,
    ck: Lin,
    ck_norm: Tensor,
    cv: Lin,
    co: Lin,
    mlp1: Lin,
    mlp2: Lin,
}

/// The step-independent state of [`Denoiser::prepare`].
struct Prepared {
    /// `[steps, blocks, 9, C]` f32: per block (shift, scale, gate) of self-attention,
    /// cross-attention and MLP.
    mods: Tensor,
    /// `[steps, 2, C]` f32: the final layer's (shift, scale).
    final_mods: Tensor,
    /// Cross-attention keys and values `[1, H, S, D]` per block, for the prompt and (guided)
    /// the negative prompt.
    kv: Vec<(Tensor, Tensor)>,
    kv_uncond: Option<Vec<(Tensor, Tensor)>>,
}

/// Anima's diffusion transformer on one device.
pub struct AnimaDit {
    cfg: AnimaConfig,
    src: Arc<dyn WeightSource>,
    device: Device,
    opts: AnimaDitOptions,
    /// `[C, in * 4]` f32, the padding-mask columns dropped.
    x_embed: Lin,
    blocks: Vec<Block>,
    final_linear: Lin,
    prepared: Option<Prepared>,
    rope: Mutex<Option<((usize, usize), Rope)>>,
}

/// Detects an Anima diffusion model and its tensor name prefix.
pub fn detect(src: &dyn WeightSource) -> Option<gguf_meta::Detection> {
    let list = src.list();
    gguf_meta::detect_diffusion_model(list.iter().map(|m| m.name.as_str()))
        .filter(|d| d.family == ModelFamily::Anima)
}

impl AnimaDit {
    /// Opens a safetensors or GGUF Anima checkpoint and loads the step-time weights.
    pub fn load(path: impl AsRef<Path>, device: &Device, opts: AnimaDitOptions) -> Result<Self> {
        let path = path.as_ref();
        let probe = crate::weights::open(path)?;
        let det = detect(probe.as_ref()).ok_or_else(|| {
            Error::config(format!(
                "{} is not an Anima diffusion model",
                path.display()
            ))
        })?;
        drop(probe);
        Self::from_source(Arc::from(open_prefixed(path, &det.prefix)?), device, opts)
    }

    /// Loads from a weight source whose names have the model prefix stripped.
    pub fn from_source(
        src: Arc<dyn WeightSource>,
        device: &Device,
        opts: AnimaDitOptions,
    ) -> Result<Self> {
        let cfg = AnimaConfig::from_tensors(&src.list())?;
        tracing::debug!(?cfg, "loading the Anima DiT");
        let dt = opts.dtype;
        let s = src.as_ref();
        let c = cfg.model_channels;
        let x_w = dense(s, "x_embedder.proj.1.weight", DType::F32, device)?;
        let x_embed = Lin {
            w: x_w
                .narrow(1, 0, cfg.in_channels * cfg.patch * cfg.patch)?
                .contiguous()?,
            b: None,
        };
        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for b in 0..cfg.num_blocks {
            let p = |n: &str| format!("blocks.{b}.{n}");
            blocks.push(Block {
                qkv: lin_cat(
                    s,
                    &[
                        p("self_attn.q_proj"),
                        p("self_attn.k_proj"),
                        p("self_attn.v_proj"),
                    ],
                    dt,
                    device,
                )?,
                q_norm: param(s, &p("self_attn.q_norm.weight"), device)?,
                k_norm: param(s, &p("self_attn.k_norm.weight"), device)?,
                o: lin(s, &p("self_attn.output_proj"), dt, device)?,
                cq: lin(s, &p("cross_attn.q_proj"), dt, device)?,
                cq_norm: param(s, &p("cross_attn.q_norm.weight"), device)?,
                ck: lin(s, &p("cross_attn.k_proj"), dt, device)?,
                ck_norm: param(s, &p("cross_attn.k_norm.weight"), device)?,
                cv: lin(s, &p("cross_attn.v_proj"), dt, device)?,
                co: lin(s, &p("cross_attn.output_proj"), dt, device)?,
                mlp1: lin(s, &p("mlp.layer1"), dt, device)?,
                mlp2: lin(s, &p("mlp.layer2"), dt, device)?,
            });
            debug_assert_eq!(blocks[b].qkv.out_features(), 3 * c);
            // Freed upload / merge buffers return to the system only at a synchronize; without
            // one per block they pile up to ~2x the weights (OOM with LoRAs merged in f32).
            device.synchronize()?;
        }
        let final_linear = lin(s, "final_layer.linear", dt, device)?;
        Ok(Self {
            cfg,
            src,
            device: device.clone(),
            opts,
            x_embed,
            blocks,
            final_linear,
            prepared: None,
            rope: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &AnimaConfig {
        &self.cfg
    }

    /// Every step's modulations, on the CPU in f32 then moved to the device:
    /// (`[steps, blocks, 9, C]`, `[steps, 2, C]`).
    fn modulations(&self, sigmas: &[f64]) -> Result<(Tensor, Tensor)> {
        let cpu = Device::Cpu;
        let s = self.src.as_ref();
        let c = self.cfg.model_channels;
        let n = sigmas.len();
        let w = |name: &str| dense(s, name, DType::F32, &cpu);
        // `Timesteps`: [cos, sin] of t * 10000^(-i / half), t = sigma (multiplier 1).
        let half = c / 2;
        let mut temb = Vec::with_capacity(n * c);
        for &sigma in sigmas {
            let t = sigma as f32;
            let freqs: Vec<f32> = (0..half)
                .map(|i| (-(10000f32.ln()) * i as f32 / half as f32).exp() * t)
                .collect();
            temb.extend(freqs.iter().map(|a| a.cos()));
            temb.extend(freqs.iter().map(|a| a.sin()));
        }
        let temb = Tensor::from_vec(temb, (n, c), &cpu)?;
        let mm = |x: &Tensor, name: &str| -> Result<Tensor> { Ok(x.matmul(&w(name)?.t()?)?) };
        let lora = mm(
            &mm(&temb, "t_embedder.1.linear_1.weight")?.silu()?,
            "t_embedder.1.linear_2.weight",
        )?;
        let emb = ops::rms_norm(&temb, &w("t_embedding_norm.weight")?, self.cfg.eps)?;
        let se = emb.silu()?;
        let adaln = |prefix: &str, chunks: usize| -> Result<Tensor> {
            let h = mm(&se, &format!("{prefix}.1.weight"))?;
            let m = mm(&h, &format!("{prefix}.2.weight"))?;
            Ok((m + lora.narrow(1, 0, chunks * c)?)?)
        };
        let mut per_block = Vec::with_capacity(self.cfg.num_blocks);
        for b in 0..self.cfg.num_blocks {
            let parts = ["self_attn", "cross_attn", "mlp"]
                .iter()
                .map(|k| adaln(&format!("blocks.{b}.adaln_modulation_{k}"), 3))
                .collect::<Result<Vec<_>>>()?;
            per_block.push(Tensor::cat(&parts, 1)?.reshape((n, 9, c))?);
        }
        let mods = Tensor::stack(&per_block, 1)?;
        let final_mods = adaln("final_layer.adaln_modulation", 2)?.reshape((n, 2, c))?;
        Ok((
            mods.to_device(&self.device)?,
            final_mods.to_device(&self.device)?,
        ))
    }

    /// Cross-attention keys and values of every block for a conditioning `[1, S, ctx]`.
    fn context_kv(&self, cond: &Cond) -> Result<Vec<(Tensor, Tensor)>> {
        let ctx = cond.context.to_device(&self.device)?;
        let (_, s, w) = ctx.dims3()?;
        if w != self.cfg.context_dim {
            return Err(Error::invalid_input(format!(
                "anima: conditioning width {w}, the model expects {}",
                self.cfg.context_dim
            )));
        }
        let ctx = ctx.reshape((s, w))?;
        let h = self.cfg.num_heads;
        let (eps, adt) = (self.cfg.eps, self.opts.attn_dtype);
        self.blocks
            .iter()
            .map(|b| {
                let k = ops::to_heads(&b.ck.forward(&ctx)?, h, Some(&b.ck_norm), None, eps, adt)?;
                let v = ops::to_heads(&b.cv.forward(&ctx)?, h, None, None, eps, adt)?;
                Ok((k, v))
            })
            .collect()
    }

    /// The rope of an `h x w` patch grid, `[L, D/2]` (cached per grid size).
    fn rope(&self, h: usize, w: usize) -> Result<Rope> {
        let mut cache = self.rope.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((size, rope)) = cache.as_ref()
            && *size == (h, w)
        {
            return Ok(rope.clone());
        }
        let [dt, dh, dw] = self.cfg.rope_axes();
        let [tt, th, tw] = self.cfg.rope_thetas();
        // `VideoRopePosition3DEmb` (f32 like torch): freqs 1 / theta^(2j / d).
        let freqs = |theta: f64, d: usize| -> Vec<f32> {
            (0..d / 2)
                .map(|j| 1.0 / (theta as f32).powf((2 * j) as f32 / d as f32))
                .collect()
        };
        let (ft, fh, fw) = (freqs(tt, dt), freqs(th, dh), freqs(tw, dw));
        let mut angles = Vec::with_capacity(h * w * self.cfg.head_dim / 2);
        for r in 0..h {
            for col in 0..w {
                angles.extend(ft.iter().map(|_| 0.0f32)); // t = 0
                angles.extend(fh.iter().map(|f| r as f32 * f));
                angles.extend(fw.iter().map(|f| col as f32 * f));
            }
        }
        let rope = Rope::from_angles(&angles, h * w, &self.device)?;
        *cache = Some(((h, w), rope.clone()));
        Ok(rope)
    }

    /// The model output (the flow velocity) for latent `x` `[1, C, H, W]` at step `step`.
    fn forward(&self, x: &Tensor, step: usize, kv: &[(Tensor, Tensor)]) -> Result<Tensor> {
        let prep = self
            .prepared
            .as_ref()
            .ok_or_else(|| Error::invalid_input("anima: velocity before prepare"))?;
        let cfg = &self.cfg;
        let (b, ch, hh, ww) = x.dims4()?;
        let p = cfg.patch;
        if b != 1 || ch != cfg.in_channels || hh % p != 0 || ww % p != 0 {
            return Err(Error::invalid_input(format!(
                "anima: latent {:?}, expected [1, {}, H, W] with H, W multiples of {p}",
                x.dims(),
                cfg.in_channels
            )));
        }
        let (h2, w2) = (hh / p, ww / p);
        let l = h2 * w2;
        let c = cfg.model_channels;
        let heads = cfg.num_heads;
        let (eps, dt, adt) = (cfg.eps, self.opts.dtype, self.opts.attn_dtype);
        let rope = self.rope(h2, w2)?;

        // Patchify: features (c, row, col) of each patch, as `x_embedder`'s Rearrange.
        let patches = x
            .to_dtype(DType::F32)?
            .reshape((ch, h2, p, w2, p))?
            .permute((1, 3, 0, 2, 4))?
            .reshape((l, ch * p * p))?;
        let mut xs = self.x_embed.forward(&patches)?.contiguous()?;

        let mods = prep.mods.get(step)?;
        for (bi, blk) in self.blocks.iter().enumerate() {
            let m = mods.get(bi)?;
            let g = |i: usize| m.get(i);
            // Self-attention.
            let hn = ops::ln_modulate(&xs, &g(1)?, &g(0)?, eps, dt)?;
            let qkv = blk.qkv.forward(&hn)?;
            drop(hn);
            let q = ops::to_heads(
                &qkv.narrow(1, 0, c)?,
                heads,
                Some(&blk.q_norm),
                Some(&rope),
                eps,
                adt,
            )?;
            let k = ops::to_heads(
                &qkv.narrow(1, c, c)?,
                heads,
                Some(&blk.k_norm),
                Some(&rope),
                eps,
                adt,
            )?;
            let v = ops::to_heads(&qkv.narrow(1, 2 * c, c)?, heads, None, None, eps, adt)?;
            drop(qkv);
            let a = ops::from_heads(&ops::attention(&q, &k, &v)?)?;
            drop((q, k, v));
            let o = blk.o.forward(&a)?;
            xs = ops::add_gated(xs, &g(2)?, &o)?;
            // Cross-attention.
            let hn = ops::ln_modulate(&xs, &g(4)?, &g(3)?, eps, dt)?;
            let q = ops::to_heads(
                &blk.cq.forward(&hn)?,
                heads,
                Some(&blk.cq_norm),
                None,
                eps,
                adt,
            )?;
            drop(hn);
            let (k, v) = &kv[bi];
            let a = ops::from_heads(&ops::attention(&q, k, v)?)?;
            let o = blk.co.forward(&a)?;
            xs = ops::add_gated(xs, &g(5)?, &o)?;
            // MLP.
            let hn = ops::ln_modulate(&xs, &g(7)?, &g(6)?, eps, dt)?;
            let u = ops::gelu(blk.mlp1.forward(&hn)?)?;
            drop(hn);
            let y = blk.mlp2.forward(&u)?;
            drop(u);
            xs = ops::add_gated(xs, &g(8)?, &y)?;
        }
        let fm = prep.final_mods.get(step)?;
        let hn = ops::ln_modulate(&xs, &fm.get(1)?, &fm.get(0)?, eps, dt)?;
        let out = self.final_linear.forward(&hn)?.to_dtype(DType::F32)?;
        // Unpatchify: features (row, col, channel).
        let out = out
            .reshape((h2, w2, p, p, ch))?
            .permute((4, 0, 2, 1, 3))?
            .reshape((1, ch, hh, ww))?;
        Ok(out)
    }
}

impl Denoiser for AnimaDit {
    fn prepare(&mut self, cond: &Cond, sigmas: &[f64]) -> Result<()> {
        self.prepared = None;
        let (mods, final_mods) = self.modulations(sigmas)?;
        let kv = self.context_kv(cond)?;
        self.prepared = Some(Prepared {
            mods,
            final_mods,
            kv,
            kv_uncond: None,
        });
        Ok(())
    }

    fn velocity(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let prep = self
            .prepared
            .as_ref()
            .ok_or_else(|| Error::invalid_input("anima: velocity before prepare"))?;
        self.forward(x, step, &prep.kv)
    }

    fn prepare_guided(&mut self, cond: &Cond, uncond: &Cond, sigmas: &[f64]) -> Result<()> {
        self.prepare(cond, sigmas)?;
        let kv = self.context_kv(uncond)?;
        if let Some(p) = self.prepared.as_mut() {
            p.kv_uncond = Some(kv);
        }
        Ok(())
    }

    fn velocity_uncond(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let kv = self
            .prepared
            .as_ref()
            .and_then(|p| p.kv_uncond.as_ref())
            .ok_or_else(|| Error::invalid_input("anima: velocity_uncond before prepare_guided"))?;
        self.forward(x, step, kv)
    }
}
