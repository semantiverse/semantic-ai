//! The MOSS-Image DiT (`MOSSImageTransformer`, see `MOSS.md`): a single-stream transformer
//! over the image tokens followed by the refined text tokens, with one shared AdaLN modulation
//! for all blocks, per-head QK-norm, 4-axis half-split rope and SiTU MLPs.
//!
//! What depends only on the prompt (the text embedder: `proj` and its refiner blocks) or only
//! on the sigmas (the timestep MLP, the shared block modulation and the head modulation) is
//! computed once in [`Denoiser::prepare`]. Those weights are read from the file for it and not
//! kept: the timestep MLP runs on the CPU with its weights streamed in row blocks, the text
//! embedder loads onto the device and is dropped afterwards.
//!
//! Precision (Metal, [`MossDitOptions::for_device`]): the residual stream and the norms are
//! f32; GEMM operands and branch outputs are f16 (Q4_0/Q8_0 weights unpacked to f16 slabs,
//! see [`crate::dit::load::DitLinear`]). SiTU's constant factor 100 is moved onto the residual
//! gate, as in ComfyUI, so the f16 MLP output stays 100x below the overflow. Attention is f16
//! except in blocks whose `max |q_norm * k_norm|` exceeds
//! [`MossDitOptions::attn_f16_max_qk`] (decided from the weights at load, and logged).
//!
//! LoRAs on the blocks are merged into the weights at load or applied unmerged, as side paths
//! beside the base linears ([`LoraMode`]; see [`super::merge`] and [`super::lora`]). The text
//! embedder (run once per prompt) always uses side paths.

use std::path::Path;
use std::sync::{Arc, Mutex};

use candle_core::{D, DType, Device, Tensor};
use semantic_image_core::TensorMeta;
use semantic_image_core::config::moss::{MOSS_TIME_FACTOR, MossConfig};
use semantic_image_core::gguf_meta::{self, ModelFamily};

use super::lora::{MossLoras, SideLinear, add_side};
use super::merge::MergeTo;
use super::ops::{self as mops, SITU_SCALE};
use super::rope;
use crate::attention::attention;
use crate::dit::load::{
    DitLinear, linear_rows, param, release_staging, slab_rows, slabbable, streamed_linear_cpu,
};
use crate::dit::ops as dops;
use crate::dit::rope::RopeTable;
use crate::lora::LoraSpec;
use crate::model::{Cond, Denoiser};
use crate::weights::{Linear, WeightSource};
use crate::{Error, Result};

/// How the DiT computes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MossDitOptions {
    /// The dtype of GEMM operands and branch outputs (F16 on Metal, F32 on the CPU); the
    /// residual stream and the norms stay f32.
    pub dtype: DType,
    /// The attention dtype (F16 on Metal; blocks with large qk-norm products use f32 anyway).
    pub attn_dtype: DType,
    /// f16 attention only in blocks where `max_d |q_norm_d * k_norm_d|` is at most this: the
    /// rounding error of a logit grows with this product (see
    /// [`crate::dit::ops::Tuning::attn_f16_max_qk`]).
    pub attn_f16_max_qk: f32,
    /// Q4_0/Q8_0 weights as unpack-to-f16 + dense f16 GEMM on Metal.
    pub gemm_f16: bool,
    /// The MLP runs over at most this many tokens at a time (0: all), bounding its
    /// `[tokens, ffn]` intermediates.
    pub mlp_chunk: usize,
    /// Tile the MLP by weight slabs (each slab unpacked once per token pass) where the
    /// weights allow it (f16-unpacked or dense).
    pub mlp_slabs: bool,
    /// Rows of `hidden` (and of `gate`) per MLP slab; 0: 32 MiB of f16 weights per half.
    pub mlp_slab_rows: usize,
    /// Load only the first `n` blocks (benchmarks).
    pub max_layers: Option<usize>,
    /// How LoRAs apply to the blocks.
    pub lora: LoraMode,
}

/// [`LoraMode::Auto`] keeps LoRAs up to this rank unmerged.
pub const AUTO_SIDE_MAX_RANK: usize = 16;

/// How LoRAs apply to the transformer blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoraMode {
    /// [`Self::Merge`] on Q8_0 and dense weights, [`Self::Side`] on Q4_0 (validated on
    /// real weights, see `MOSS.md`) and for LoRAs of rank <= [`AUTO_SIDE_MAX_RANK`] (their
    /// side path is nearly free, and they stay exact).
    #[default]
    Auto,
    /// Merged into the weights at load, requantized to the stored block type with dithered
    /// rounding (see [`super::merge`]): steps run at the base model's speed, no extra memory,
    /// the factors are freed; costs one extra rounding of quantization noise on each targeted
    /// weight.
    Merge,
    /// Merged into dense weights in the compute dtype (f16 on Metal): base-model step speed
    /// (no unpacking) with no requantization noise, but the targeted weights take twice the
    /// memory of Q8_0 (~9.5 GB for all of MOSS-Image's block linears).
    MergeDense,
    /// Unmerged side paths `y += B (A x)` at every step (exact on top of the stored weights;
    /// ~8% slower per step at rank 128, and the f16 factors stay resident).
    Side,
}

impl MossDitOptions {
    pub fn for_device(device: &Device) -> Self {
        match device.is_metal() {
            true => Self {
                dtype: DType::F16,
                attn_dtype: DType::F16,
                attn_f16_max_qk: 16.0,
                gemm_f16: true,
                // One MLP pass at 1024^2 (4096 image + up to 512 text tokens): each slab is
                // unpacked once per step; the intermediates are ~2 x 75 MB of f16.
                mlp_chunk: 4608,
                mlp_slabs: true,
                mlp_slab_rows: 0,
                max_layers: None,
                lora: LoraMode::Auto,
            },
            false => Self::exact(),
        }
    }

    /// f32 throughout (parity tests).
    pub fn exact() -> Self {
        Self {
            dtype: DType::F32,
            attn_dtype: DType::F32,
            attn_f16_max_qk: 0.0,
            gemm_f16: false,
            mlp_chunk: 2304,
            mlp_slabs: false,
            mlp_slab_rows: 0,
            max_layers: None,
            lora: LoraMode::Auto,
        }
    }
}

/// A weight source seen through a name prefix.
struct Prefixed {
    inner: Arc<dyn WeightSource>,
    prefix: String,
}

impl Prefixed {
    fn name(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }
}

impl WeightSource for Prefixed {
    fn list(&self) -> Vec<TensorMeta> {
        gguf_meta::strip_prefix(&self.inner.list(), &self.prefix)
    }
    fn meta(&self, name: &str) -> Option<TensorMeta> {
        let mut m = self.inner.meta(&self.name(name))?;
        m.name = name.to_string();
        Some(m)
    }
    fn is_quantized(&self, name: &str) -> bool {
        self.inner.is_quantized(&self.name(name))
    }
    fn qtensor(&self, name: &str, device: &Device) -> Result<candle_core::quantized::QTensor> {
        self.inner.qtensor(&self.name(name), device)
    }
    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        self.inner.tensor(&self.name(name), device)
    }
    fn read_raw(
        &self,
        name: &str,
        buf: &mut Vec<u8>,
    ) -> Result<(candle_core::quantized::GgmlDType, Vec<usize>)> {
        self.inner.read_raw(&self.name(name), buf)
    }
    fn rows(&self, name: &str, ids: &[u32], device: &Device) -> Result<Tensor> {
        self.inner.rows(&self.name(name), ids, device)
    }
}

/// Dense weights in the compute dtype (f16 on Metal); quantized layers are unchanged.
fn compute_dtype(l: DitLinear, dtype: DType) -> Result<DitLinear> {
    Ok(match l {
        DitLinear::Candle(lin @ Linear::Dense(..)) if dtype != DType::F32 => {
            DitLinear::Candle(lin.to_dtype(dtype)?)
        }
        l => l,
    })
}

/// The dtype of [`DitLinear::weight_slab`]s.
fn slab_dtype(l: &DitLinear) -> DType {
    match l {
        DitLinear::Candle(Linear::Dense(w, _)) => w.dtype(),
        _ => DType::F16,
    }
}

/// `x [.., k]` times the weight slab `w [n, k]`: `[.., n]`.
fn matmul_t(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let mut dims = x.dims().to_vec();
    let k = dims.pop().unwrap_or(0);
    dims.push(w.dim(0)?);
    let x2 = x.to_dtype(w.dtype())?.reshape(((), k))?;
    Ok(x2.matmul(&w.t()?)?.reshape(dims)?)
}

/// The row order of `ffn_up_gate` tiled in slabs of `s`: `[hidden 0..s, gate 0..s, hidden
/// s..2s, gate s..2s, ..]` (new row `i` is old row `perm[i]`).
fn slab_perm(ffn: usize, s: usize) -> Vec<usize> {
    (0..ffn)
        .step_by(s)
        .flat_map(|j| {
            let rows = s.min(ffn - j);
            (j..j + rows).chain(ffn + j..ffn + j + rows)
        })
        .collect()
}

/// One transformer block's step-time weights (the norms live in [`MossDit::norms`]).
struct Block {
    /// q, k, v rows fused.
    qkv: DitLinear,
    o: DitLinear,
    /// `hidden` then `gate` rows; with `slab`, interleaved per [`slab_perm`].
    up_gate: DitLinear,
    down: DitLinear,
    /// f32 `[head_dim]` RMSNorm weights.
    q_norm: Tensor,
    k_norm: Tensor,
    slab: Option<usize>,
    /// Whether this block's attention runs in f16.
    attn_f16: bool,
    /// LoRA side paths of qkv, o, ffn_up_gate (original row order) and ffn_down.
    lora: [Option<SideLinear>; 4],
}

impl Block {
    fn load(
        src: &dyn WeightSource,
        i: usize,
        cfg: &MossConfig,
        opts: &MossDitOptions,
        loras: &MossLoras,
        merge: Option<MergeTo>,
        device: &Device,
    ) -> Result<(Self, f32)> {
        let p = format!("layers.{i}");
        let g = opts.gemm_f16;
        let lin = |names: &[&str], perm: Option<&[usize]>| -> Result<DitLinear> {
            compute_dtype(linear_rows(src, names, perm, g, device)?, opts.dtype)
        };
        let names: Vec<String> = match cfg.fused_qkv {
            true => vec![format!("{p}.proj.qkv")],
            false => ["q", "k", "v"].map(|n| format!("{p}.proj.{n}")).to_vec(),
        };
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let ug = format!("{p}.proj.ffn_up_gate");
        let down = format!("{p}.proj.ffn_down");
        let slab = (opts.mlp_slabs
            && slabbable(src, &[&ug], g, device)
            && slabbable(src, &[&down], g, device))
        .then(|| match opts.mlp_slab_rows {
            0 => (slab_rows(cfg.dim) / 2).clamp(1, cfg.ffn_dim),
            r => r.clamp(1, cfg.ffn_dim),
        });
        let perm = slab.map(|s| slab_perm(cfg.ffn_dim, s));
        let q_norm = param(src, &format!("{p}.q_norm.weight"), device)?;
        let k_norm = param(src, &format!("{p}.k_norm.weight"), device)?;
        let qk_max = (&q_norm * &k_norm)?.abs()?.max(0)?.to_scalar::<f32>()?;
        let d = cfg.dim;
        let ldt = opts.dtype;
        let lp = |n: &str| format!("{p}.proj.{n}");
        let mut lora = [
            loras.side(
                &[
                    (&lp("q"), 0),
                    (&lp("k"), d),
                    (&lp("v"), 2 * d),
                    (&lp("qkv"), 0),
                ],
                ldt,
                device,
            )?,
            loras.side(&[(&lp("o"), 0)], ldt, device)?,
            loras.side(&[(&ug, 0)], ldt, device)?,
            loras.side(&[(&down, 0)], ldt, device)?,
        ];
        // With `merge`, each side path is folded into its weight (in the stored row order) and
        // dropped.
        let mut load = |slot: usize, names: &[&str], perm: Option<&[usize]>| -> Result<DitLinear> {
            let l = lin(names, perm)?;
            match (merge, lora[slot].take()) {
                (Some(to), Some(side)) => super::merge::merge(l, &side, perm, to),
                (_, side) => {
                    lora[slot] = side;
                    Ok(l)
                }
            }
        };
        let qkv = load(0, &names, None)?;
        let o = load(1, &[&lp("o")], None)?;
        let up_gate = load(2, &[&ug], perm.as_deref())?;
        let down = load(3, &[&down], None)?;
        let block = Self {
            qkv,
            o,
            up_gate,
            down,
            q_norm,
            k_norm,
            slab,
            attn_f16: opts.attn_dtype == DType::F16 && qk_max <= opts.attn_f16_max_qk,
            lora,
        };
        if block.slab.is_some() && !(block.up_gate.has_slabs() && block.down.has_slabs()) {
            return Err(Error::unsupported("moss mlp: weight slabs expected"));
        }
        Ok((block, qk_max))
    }

    /// `x` `[1, L, D]` f32 (updated in place on Metal); `alpha` `[2, D]` this block's folded
    /// norm scales; `m` `[6, D]` the step's shared modulation (see [`Prepared::mods`]).
    fn forward(
        &self,
        x: Tensor,
        alpha: &Tensor,
        m: &Tensor,
        rope: &RopeTable,
        cfg: &MossConfig,
        opts: &MossDitOptions,
    ) -> Result<Tensor> {
        let eps = cfg.eps;
        let y = mops::modulate(&x, &alpha.get(0)?, &m.get(0)?, eps, opts.dtype)?;
        let a = self.attention(&y, rope, cfg)?;
        drop(y);
        let x = mops::add_gated(x, &m.get(2)?, &a)?;
        drop(a);
        let y = mops::modulate(&x, &alpha.get(1)?, &m.get(3)?, eps, opts.dtype)?;
        let f = self.mlp(&y, opts.mlp_chunk)?;
        drop(y);
        mops::add_gated(x, &m.get(5)?, &f)
    }

    fn attention(&self, y: &Tensor, rope: &RopeTable, cfg: &MossConfig) -> Result<Tensor> {
        let (b, l, d) = y.dims3()?;
        let (h, hd) = (cfg.num_heads, cfg.head_dim);
        let att = match self.attn_f16 {
            true => DType::F16,
            false => DType::F32,
        };
        let side = &self.lora[0];
        let u = side.as_ref().map(|s| s.down(y)).transpose()?;
        // q, k and v as separate GEMMs on row slabs where possible: each comes out contiguous.
        let full = match self.qkv.has_slabs() {
            true => None,
            false => Some(dops::linear_native(&self.qkv, y)?),
        };
        let proj = |i: usize| -> Result<Tensor> {
            let t = match &full {
                Some(f) => f.narrow(D::Minus1, i * d, d)?.contiguous()?,
                None => matmul_t(y, &self.qkv.weight_slab(i * d, d)?)?,
            };
            match (side, &u) {
                (Some(s), Some(u)) => s.add_rows(t, u, i * d, d),
                _ => Ok(t),
            }
        };
        let eps = cfg.eps;
        let q = proj(0)?.reshape((b, l, h, hd))?;
        let q = dops::qk_norm_rope(&q, &self.q_norm, Some(rope), eps, att)?;
        let k = proj(1)?.reshape((b, l, h, hd))?;
        let k = dops::qk_norm_rope(&k, &self.k_norm, Some(rope), eps, att)?;
        let v = proj(2)?.to_dtype(att)?.reshape((b, l, h, hd))?;
        drop((full, u));
        let o = attention(
            &q.transpose(1, 2)?,
            &k.transpose(1, 2)?,
            &v.transpose(1, 2)?,
            1.0 / (hd as f64).sqrt(),
            false,
        )?;
        drop((q, k, v));
        let o = o.transpose(1, 2)?.contiguous()?.reshape((b, l, d))?;
        add_side(&self.lora[1], &o, dops::linear_native(&self.o, &o)?)
    }

    /// `ffn_down(situ_unit(ffn_up_gate(y)))` (without the factor 100), in the GEMM output
    /// dtype; row-local, so it runs over at most `chunk` tokens at a time.
    fn mlp(&self, y: &Tensor, chunk: usize) -> Result<Tensor> {
        if let Some(s) = self.slab {
            return self.mlp_slabs(y, s, chunk);
        }
        let run = |yc: &Tensor| -> Result<Tensor> {
            let gu = add_side(&self.lora[2], yc, dops::linear_native(&self.up_gate, yc)?)?;
            let act = mops::situ_unit(&gu)?;
            drop(gu);
            add_side(&self.lora[3], &act, dops::linear_native(&self.down, &act)?)
        };
        let l = y.dim(1)?;
        if chunk == 0 || l <= chunk {
            return run(y);
        }
        let size = l.div_ceil(l.div_ceil(chunk));
        let mut out = Vec::with_capacity(l.div_ceil(size));
        for start in (0..l).step_by(size) {
            out.push(run(&y.narrow(1, start, size.min(l - start))?)?);
        }
        Ok(Tensor::cat(&out, 1)?)
    }

    /// The MLP with each weight slab unpacked once per pass of up to `chunk` tokens: every
    /// interleaved hidden/gate slab meets all of the pass's tokens and its SiTU is written into
    /// a `[tokens, ffn]` intermediate, which then meets each down slab once.
    fn mlp_slabs(&self, y: &Tensor, s: usize, chunk: usize) -> Result<Tensor> {
        let (b, l, dm) = y.dims3()?;
        let dev = y.device();
        let f = self.up_gate.dims()?.0 / 2;
        let fo = self.down.dims()?.0;
        let sd = slab_rows(f).min(fo);
        let t = b * l;
        let size = t.div_ceil(t.div_ceil(chunk.max(1)).max(1));
        let cd = slab_dtype(&self.up_gate);
        let y2 = y.reshape((t, dm))?.to_dtype(cd)?;
        let (side_ug, side_d) = (&self.lora[2], &self.lora[3]);
        let mut outs = Vec::with_capacity(t.div_ceil(size));
        for t0 in (0..t).step_by(size) {
            let tl = size.min(t - t0);
            let yc = y2.narrow(0, t0, tl)?;
            let u = side_ug.as_ref().map(|s| s.down(&yc)).transpose()?;
            // The SiTU outputs per slab, concatenated once (no zero fill, no strided writes).
            let mut acts = Vec::with_capacity(f.div_ceil(s));
            for j in (0..f).step_by(s) {
                let sj = s.min(f - j);
                let mut gu = matmul_t(&yc, &self.up_gate.weight_slab(2 * j, 2 * sj)?)?;
                if let (Some(side), Some(u)) = (side_ug, &u) {
                    let (dh, dg) = (side.up_rows(u, j, sj)?, side.up_rows(u, f + j, sj)?);
                    if dh.is_some() || dg.is_some() {
                        let part = |d: Option<Tensor>| -> Result<Tensor> {
                            match d {
                                Some(d) => Ok(d.to_dtype(cd)?),
                                None => Ok(Tensor::zeros((tl, sj), cd, dev)?),
                            }
                        };
                        gu = (gu + Tensor::cat(&[part(dh)?, part(dg)?], 1)?)?;
                    }
                }
                acts.push(mops::situ_unit(&gu)?);
            }
            let act = match acts.len() {
                1 => acts.pop().expect("one slab"),
                _ => Tensor::cat(&acts, 1)?,
            };
            drop(acts);
            let ud = side_d.as_ref().map(|s| s.down(&act)).transpose()?;
            let down = |j: usize, rows: usize| -> Result<Tensor> {
                let part = matmul_t(&act, &self.down.weight_slab(j, rows)?)?;
                match (side_d, &ud) {
                    (Some(s), Some(u)) => s.add_rows(part, u, j, rows),
                    _ => Ok(part),
                }
            };
            let yc = match sd >= fo {
                true => down(0, fo)?,
                false => {
                    let out = Tensor::zeros((tl, fo), cd, dev)?;
                    for j in (0..fo).step_by(sd) {
                        out.slice_set(&down(j, sd.min(fo - j))?, 1, j)?;
                    }
                    out
                }
            };
            outs.push(yc);
        }
        let out = match outs.len() {
            1 => outs.pop().expect("one pass"),
            _ => Tensor::cat(&outs, 0)?,
        };
        Ok(out.reshape((b, l, fo))?)
    }
}

/// A refiner block of the text embedder (run once per prompt, f32).
struct TextBlock {
    norm1: Tensor,
    norm2: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    qkv: DitLinear,
    proj: DitLinear,
    /// `ffn_up` then `ffn_gate` rows, fused.
    up_gate: DitLinear,
    down: DitLinear,
    /// LoRA side paths of qkv, proj, up/gate (fused rows) and down.
    lora: [Option<SideLinear>; 4],
}

impl TextBlock {
    fn load(
        src: &dyn WeightSource,
        i: usize,
        cfg: &MossConfig,
        loras: &MossLoras,
        device: &Device,
    ) -> Result<Self> {
        let p = format!("text_embedder.blocks.{i}");
        let n = |s: &str| format!("{p}.{s}");
        let lin = |names: &[&str]| linear_rows(src, names, None, false, device);
        let f32 = DType::F32;
        let f = cfg.ffn_dim;
        Ok(Self {
            norm1: param(src, &n("norm1.weight"), device)?,
            norm2: param(src, &n("norm2.weight"), device)?,
            q_norm: param(src, &n("q_norm.weight"), device)?,
            k_norm: param(src, &n("k_norm.weight"), device)?,
            qkv: lin(&[&n("qkv")])?,
            proj: lin(&[&n("proj")])?,
            up_gate: lin(&[&n("ffn_up"), &n("ffn_gate")])?,
            down: lin(&[&n("ffn_down")])?,
            lora: [
                loras.side(&[(&n("qkv"), 0)], f32, device)?,
                loras.side(&[(&n("proj"), 0)], f32, device)?,
                loras.side(&[(&n("ffn_up"), 0), (&n("ffn_gate"), f)], f32, device)?,
                loras.side(&[(&n("ffn_down"), 0)], f32, device)?,
            ],
        })
    }

    fn forward(&self, x: &Tensor, rope: &RopeTable, cfg: &MossConfig) -> Result<Tensor> {
        let (b, l, d) = x.dims3()?;
        let (h, hd, eps) = (cfg.num_heads, cfg.head_dim, cfg.eps);
        let f32 = DType::F32;
        let y = dops::rms_norm(x, &self.norm1, eps)?;
        let qkv = add_side(&self.lora[0], &y, dops::linear(&self.qkv, &y)?)?;
        let part = |i: usize| -> Result<Tensor> {
            Ok(qkv
                .narrow(D::Minus1, i * d, d)?
                .contiguous()?
                .reshape((b, l, h, hd))?)
        };
        let q = dops::qk_norm_rope(&part(0)?, &self.q_norm, Some(rope), eps, f32)?;
        let k = dops::qk_norm_rope(&part(1)?, &self.k_norm, Some(rope), eps, f32)?;
        let v = part(2)?;
        let o = attention(
            &q.transpose(1, 2)?,
            &k.transpose(1, 2)?,
            &v.transpose(1, 2)?,
            1.0 / (hd as f64).sqrt(),
            false,
        )?;
        let o = o.transpose(1, 2)?.contiguous()?.reshape((b, l, d))?;
        let x = (x + add_side(&self.lora[1], &o, dops::linear(&self.proj, &o)?)?)?;
        let y = dops::rms_norm(&x, &self.norm2, eps)?;
        let gu = add_side(&self.lora[2], &y, dops::linear(&self.up_gate, &y)?)?;
        let act = (mops::situ_unit(&gu)? * SITU_SCALE)?;
        let out = add_side(&self.lora[3], &act, dops::linear(&self.down, &act)?)?;
        Ok((x + out)?)
    }
}

/// What `prepare` computes.
struct Prepared {
    /// `[1, T, D]` f32 refined text tokens.
    context: Tensor,
    /// The negative prompt's, for `prepare_guided`.
    uncond: Option<Tensor>,
    /// `[S, 6, D]` f32 shared block modulation per step, folded: rows `shift_a, 1 + scale_a,
    /// gate_a, shift_f, 1 + scale_f, 100 * gate_f` (the SiTU factor, see [`mops::situ_unit`]).
    mods: Tensor,
    /// `[S, 2, D]` f32 final norm per step: `final_norm * (1 + scale)`, `shift`.
    head: Tensor,
    sigmas: Vec<f64>,
}

type RopeKey = (usize, usize, usize);

/// Rope tables kept (cond and uncond differ in text length).
const ROPE_CACHE: usize = 4;

/// The MOSS-Image denoiser.
pub struct MossDit {
    cfg: MossConfig,
    opts: MossDitOptions,
    device: Device,
    src: Arc<dyn WeightSource>,
    /// The text embedder's LoRA updates (the blocks' side paths are built at load).
    text_loras: MossLoras,
    video_embedder: DitLinear,
    final_linear: DitLinear,
    /// `[D]` f32.
    final_norm: Tensor,
    /// `[layers, 2, D]` f32 `norm1`, `norm2` weights.
    norms: Tensor,
    blocks: Vec<Block>,
    prepared: Option<Prepared>,
    rope: Mutex<Vec<(RopeKey, RopeTable)>>,
    uncond_skip: Option<(Vec<usize>, (f64, f64))>,
}

impl MossDit {
    /// Loads the DiT from a GGUF (converted) or safetensors file, with LoRAs applied unmerged.
    pub fn load(
        path: &Path,
        loras: &[LoraSpec],
        device: &Device,
        opts: MossDitOptions,
    ) -> Result<Self> {
        Self::from_source(Arc::from(crate::weights::open(path)?), loras, device, opts)
    }

    /// Loads from a weight source; the name prefix (if any) is detected.
    pub fn from_source(
        src: Arc<dyn WeightSource>,
        loras: &[LoraSpec],
        device: &Device,
        opts: MossDitOptions,
    ) -> Result<Self> {
        let list = src.list();
        let det = gguf_meta::detect_diffusion_model(list.iter().map(|m| m.name.as_str()))
            .filter(|d| d.family == ModelFamily::Moss)
            .ok_or_else(|| Error::config("not a MOSS-Image diffusion model"))?;
        drop(list);
        let src: Arc<dyn WeightSource> = match det.prefix.is_empty() {
            true => src,
            false => Arc::new(Prefixed {
                inner: src,
                prefix: det.prefix,
            }),
        };
        let mut cfg = MossConfig::from_tensors(&src.list())?;
        if let Some(n) = opts.max_layers {
            cfg.num_layers = cfg.num_layers.min(n);
        }
        if !matches!(opts.dtype, DType::F32 | DType::F16)
            || !matches!(opts.attn_dtype, DType::F32 | DType::F16)
        {
            return Err(Error::unsupported(format!(
                "MOSS DiT dtypes {:?}/{:?}",
                opts.dtype, opts.attn_dtype
            )));
        }
        let s = src.as_ref();
        let dev = device;
        let mut text_loras = MossLoras::load(loras, &cfg)?;
        let merge = match opts.lora {
            LoraMode::Merge => Some(MergeTo::Stored),
            LoraMode::MergeDense => Some(MergeTo::Dense),
            LoraMode::Side => None,
            // Validated on the M2 Pro with the 4-step turbo LoRA (rank 128) on the Q8_0 DiT:
            // the dithered merge matches the side path's parity (velocity 0.118 / 0.067 /
            // 0.026 vs 0.112 / 0.066 / 0.023 at sigma 0.95 / 0.5 / 0.1 against an exact
            // unmerged reference) at the base step time (10.79 vs 11.64 s at 1024²). Q4_0
            // would round a second time to 4 bits: side path there.
            // Low-rank LoRAs (e.g. rank-2 distillations) stay unmerged: their side path costs
            // almost nothing, while requantizing would round their small updates on the Q8_0
            // grid.
            LoraMode::Auto => {
                let q4 = s
                    .meta("layers.0.proj.ffn_down.weight")
                    .is_some_and(|m| m.dtype.starts_with("Q4"));
                let low_rank = text_loras.max_block_rank() <= AUTO_SIDE_MAX_RANK;
                (!q4 && !low_rank).then_some(MergeTo::Stored)
            }
        };
        let t0 = std::time::Instant::now();
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let mut norms = Vec::with_capacity(cfg.num_layers);
        let mut f32_attn = Vec::new();
        for i in 0..cfg.num_layers {
            let (block, qk) = Block::load(s, i, &cfg, &opts, &text_loras, merge, dev)?;
            tracing::debug!(
                "moss block {i}: max |q_norm k_norm| {qk:.2}, f16 attention {}",
                block.attn_f16
            );
            if !block.attn_f16 && opts.attn_dtype == DType::F16 {
                f32_attn.push((i, qk));
            }
            blocks.push(block);
            let n1 = param(s, &format!("layers.{i}.norm1.weight"), dev)?;
            let n2 = param(s, &format!("layers.{i}.norm2.weight"), dev)?;
            norms.push(Tensor::stack(&[&n1, &n2], 0)?);
        }
        release_staging();
        if !text_loras.is_empty() {
            // Finishes the merges and returns their transient buffers (factors, updates) from
            // the Metal buffer pool.
            device.synchronize()?;
            tracing::info!(
                "moss: loaded {} blocks with LoRAs {} in {:.2} s",
                cfg.num_layers,
                match merge {
                    Some(MergeTo::Stored) => "merged (requantized)",
                    Some(MergeTo::Dense) => "merged (dense)",
                    None => "as side paths",
                },
                t0.elapsed().as_secs_f64()
            );
        }
        if opts.attn_dtype == DType::F16 {
            tracing::info!(
                "moss: f16 attention except in {} of {} blocks (max |q_norm k_norm| > {}): {:?}",
                f32_attn.len(),
                cfg.num_layers,
                opts.attn_f16_max_qk,
                f32_attn
            );
        }
        text_loras.retain(|t| t.starts_with("text_embedder."));
        let dt = opts.dtype;
        Ok(Self {
            video_embedder: linear_rows(s, &["video_embedder"], None, false, dev)?,
            final_linear: compute_dtype(
                linear_rows(s, &["final_linear_video"], None, opts.gemm_f16, dev)?,
                dt,
            )?,
            final_norm: param(s, "final_norm_video.weight", dev)?,
            norms: Tensor::stack(&norms, 0)?,
            blocks,
            text_loras,
            prepared: None,
            rope: Mutex::new(Vec::new()),
            uncond_skip: None,
            device: device.clone(),
            src,
            cfg,
            opts,
        })
    }

    pub fn config(&self) -> &MossConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The text embedder (`proj` and the refiner blocks) on `context` `[1, T, text_dim]`:
    /// `[1, T, D]` f32. Its weights are loaded for the call.
    pub fn encode_context(&self, context: &Tensor) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (b, t, td) = context.dims3()?;
        if b != 1 || td != cfg.text_dim || t == 0 {
            return Err(Error::invalid_input(format!(
                "moss conditioning {:?}, expected [1, T > 0, {}]",
                context.dims(),
                cfg.text_dim
            )));
        }
        let dev = &self.device;
        let s = self.src.as_ref();
        let ctx = context.to_device(dev)?.to_dtype(DType::F32)?;
        let proj = linear_rows(s, &["text_embedder.proj"], None, false, dev)?;
        let side = self
            .text_loras
            .side(&[("text_embedder.proj", 0)], DType::F32, dev)?;
        let mut x = add_side(&side, &ctx, dops::linear(&proj, &ctx)?)?;
        drop(proj);
        let rope = rope::table(
            &rope::text_ids(t),
            cfg.head_dim,
            cfg.rope_base,
            DType::F32,
            dev,
        )?;
        for i in 0..cfg.text_blocks {
            let block = TextBlock::load(s, i, cfg, &self.text_loras, dev)?;
            x = block.forward(&x, &rope, cfg)?;
        }
        Ok(x)
    }

    /// The folded shared block modulation `[S, 6, D]` and the final norm `[S, 2, D]` (see
    /// [`Prepared`]), on the device. The timestep MLP runs on the CPU with its weights
    /// streamed in row blocks (`shared_block_modulation` alone is 226 MB as f32).
    fn modulation(&self, sigmas: &[f64]) -> Result<(Tensor, Tensor)> {
        let cpu = Device::Cpu;
        let (n, dim) = (sigmas.len(), self.cfg.dim);
        let emb = Tensor::from_vec(
            timestep_embedding(sigmas, self.cfg.freq_dim),
            (n, self.cfg.freq_dim),
            &cpu,
        )?;
        let s = self.src.as_ref();
        let h = streamed_linear_cpu(s, "time_embedding.0", &emb)?.silu()?;
        let time = streamed_linear_cpu(s, "time_embedding.2", &h)?;
        let m = streamed_linear_cpu(s, "shared_block_modulation", &time)?.reshape((n, 6, dim))?;
        let add = Tensor::new(&[0f32, 1., 0., 0., 1., 0.], &cpu)?.reshape((1, 6, 1))?;
        let mul =
            Tensor::new(&[1f32, 1., 1., 1., 1., SITU_SCALE as f32], &cpu)?.reshape((1, 6, 1))?;
        let m = m.broadcast_add(&add)?.broadcast_mul(&mul)?;
        let head = streamed_linear_cpu(s, "video_head_modulation", &time)?.reshape((n, 2, dim))?;
        let (shift, scale) = (head.narrow(1, 0, 1)?, head.narrow(1, 1, 1)?);
        let norm = self.final_norm.to_device(&cpu)?.reshape((1, 1, dim))?;
        let alpha = (scale + 1.0)?.broadcast_mul(&norm)?;
        let head = Tensor::cat(&[alpha, shift], 1)?;
        Ok((
            m.contiguous()?.to_device(&self.device)?,
            head.contiguous()?.to_device(&self.device)?,
        ))
    }

    fn prepare_inner(
        &mut self,
        cond: &Cond,
        uncond: Option<&Cond>,
        sigmas: &[f64],
    ) -> Result<Prepared> {
        if sigmas.is_empty() {
            return Err(Error::invalid_input("prepare: no sigmas"));
        }
        let (mods, head) = self.modulation(sigmas)?;
        let context = self.encode_context(&cond.context)?;
        let uncond = uncond
            .map(|u| self.encode_context(&u.context))
            .transpose()?;
        Ok(Prepared {
            context,
            uncond,
            mods,
            head,
            sigmas: sigmas.to_vec(),
        })
    }

    fn finish_prepare(&mut self, prepared: Result<Prepared>) -> Result<()> {
        self.prepared = Some(prepared?);
        // Release the dropped text embedder weights from the Metal buffer pool.
        self.device.synchronize()?;
        release_staging();
        Ok(())
    }

    fn prepared(&self) -> Result<&Prepared> {
        self.prepared
            .as_ref()
            .ok_or_else(|| Error::invalid_input("velocity before prepare"))
    }

    fn rope_table(&self, t: usize, h: usize, w: usize) -> Result<RopeTable> {
        let key = (t, h, w);
        let mut cache = self.rope.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, table)) = cache.iter().find(|(k, _)| *k == key) {
            return Ok(table.clone());
        }
        let table = rope::table(
            &rope::joint_ids(t, h, w),
            self.cfg.head_dim,
            self.cfg.rope_base,
            self.opts.dtype,
            &self.device,
        )?;
        if cache.len() >= ROPE_CACHE {
            cache.remove(0);
        }
        cache.push((key, table.clone()));
        Ok(table)
    }

    /// The velocity for `x` `[B, C, h, w]` with the refined text `ctx` at `step`, skipping the
    /// blocks in `skip`.
    fn forward(
        &self,
        p: &Prepared,
        ctx: &Tensor,
        x: &Tensor,
        step: usize,
        skip: &[usize],
    ) -> Result<Tensor> {
        if step >= p.sigmas.len() {
            return Err(Error::invalid_input(format!(
                "step {step} out of range, prepared {} sigmas",
                p.sigmas.len()
            )));
        }
        let cfg = &self.cfg;
        let (b, c, h, w) = x.dims4()?;
        if c != cfg.latent_channels {
            return Err(Error::invalid_input(format!(
                "latent has {c} channels, MOSS-Image expects {}",
                cfg.latent_channels
            )));
        }
        if b > 1 {
            let outs = (0..b)
                .map(|i| self.forward(p, ctx, &x.narrow(0, i, 1)?, step, skip))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Tensor::cat(&outs, 0)?);
        }
        let dev = &self.device;
        let hw = h * w;
        let img = x
            .to_device(dev)?
            .to_dtype(DType::F32)?
            .flatten_from(2)?
            .transpose(1, 2)?
            .contiguous()?;
        let img = dops::linear(&self.video_embedder, &img)?;
        let mut xs = Tensor::cat(&[&img, ctx], 1)?;
        drop(img);
        let rope = self.rope_table(ctx.dim(1)?, h, w)?;
        let m = p.mods.get(step)?;
        let scales = m.index_select(&Tensor::new(&[1u32, 4], dev)?, 0)?;
        let alphas = self.norms.broadcast_mul(&scales.unsqueeze(0)?)?;
        for (i, block) in self.blocks.iter().enumerate() {
            if skip.contains(&i) {
                continue;
            }
            xs = block.forward(xs, &alphas.get(i)?, &m, &rope, cfg, &self.opts)?;
        }
        let hm = p.head.get(step)?;
        let y = mops::modulate(
            &xs.narrow(1, 0, hw)?,
            &hm.get(0)?,
            &hm.get(1)?,
            cfg.eps,
            self.opts.dtype,
        )?;
        drop(xs);
        let y = dops::linear_native(&self.final_linear, &y)?.to_dtype(DType::F32)?;
        Ok(y.transpose(1, 2)?
            .contiguous()?
            .reshape((1, c, h, w))?
            .to_dtype(x.dtype())?)
    }
}

impl Denoiser for MossDit {
    fn prepare(&mut self, cond: &Cond, sigmas: &[f64]) -> Result<()> {
        self.prepared = None;
        let p = self.prepare_inner(cond, None, sigmas);
        self.finish_prepare(p)
    }

    fn velocity(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let p = self.prepared()?;
        self.forward(p, &p.context, x, step, &[])
    }

    fn prepare_guided(&mut self, cond: &Cond, uncond: &Cond, sigmas: &[f64]) -> Result<()> {
        self.prepared = None;
        let p = self.prepare_inner(cond, Some(uncond), sigmas);
        self.finish_prepare(p)
    }

    fn velocity_uncond(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let p = self.prepared()?;
        let u = p
            .uncond
            .as_ref()
            .ok_or_else(|| Error::invalid_input("velocity_uncond without prepare_guided"))?;
        let sigma = p.sigmas.get(step).copied().unwrap_or(f64::NAN);
        let skip: &[usize] = match &self.uncond_skip {
            Some((layers, (lo, hi))) if *lo <= sigma && sigma <= *hi => layers,
            _ => &[],
        };
        self.forward(p, u, x, step, skip)
    }

    fn set_uncond_skip(&mut self, skip: Option<(&[usize], (f64, f64))>) -> Result<()> {
        if let Some((layers, _)) = skip
            && let Some(&bad) = layers.iter().find(|&&l| l >= self.cfg.num_layers)
        {
            return Err(Error::invalid_input(format!(
                "skip layer {bad}: the model has {} blocks",
                self.cfg.num_layers
            )));
        }
        self.uncond_skip = skip.map(|(l, r)| (l.to_vec(), r));
        Ok(())
    }
}

/// The timestep sinusoid `[cos, sin]` of `t * 10000^(-i / (dim/2))` with `t = 1000 * sigma`
/// rounded to f32, computed in f64 and rounded to f32 like the reference.
pub fn timestep_embedding(sigmas: &[f64], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let freqs: Vec<f64> = (0..half)
        .map(|i| 10000f64.powf(-(i as f64) / half as f64))
        .collect();
    let mut out = Vec::with_capacity(sigmas.len() * dim);
    for &s in sigmas {
        let t = (MOSS_TIME_FACTOR * s) as f32 as f64;
        out.extend(freqs.iter().map(|f| (t * f).cos() as f32));
        out.extend(freqs.iter().map(|f| (t * f).sin() as f32));
    }
    out
}

/// Access to the blocks, for benchmarks. Not a stable API.
#[doc(hidden)]
pub mod bench {
    use super::*;

    /// Runs `velocity` with the blocks only (no prepare checks beyond the step).
    pub fn block_count(dit: &MossDit) -> usize {
        dit.blocks.len()
    }

    /// The number of blocks running f32 attention.
    pub fn f32_attention_blocks(dit: &MossDit) -> usize {
        dit.blocks.iter().filter(|b| !b.attn_f16).count()
    }
}
