//! The Krea 2 SingleStreamDiT (plan §5.2, source `comfy/ldm/krea2/model.py`).
//!
//! Text tokens (from the 12-tap `txtfusion` adapter and `txtmlp`) and patchified image tokens
//! run as one sequence through `layers` blocks with AdaLN-single modulation, GQA with per-head
//! QK-norm and a sigmoid output gate, SwiGLU, and 3-axis rope.
//!
//! What depends only on the prompt (the text context) or only on the sigmas (all modulation
//! vectors) is computed once in [`Denoiser::prepare`]; the weights needed only for that
//! (`txtfusion`, `txtmlp`, `tmlp`, `tproj`) are loaded for it and dropped afterwards, unless
//! [`Krea2Options::retain_prep_weights`] is set. Each block's modulation is folded into its
//! norms: `alpha = (1 + norm.scale) * (1 + mod_scale)`, so a modulated norm is one fused
//! RMSNorm plus a shift.
//!
//! Query/key projection rows are permuted at load so candle's half-split rope kernel applies
//! Flux's interleaved rope on the `[B, L, H, D]` layout (see [`super::rope`]); attention reads
//! that layout through strided views.

use std::sync::Mutex;

use candle_core::{DType, Device, Tensor};
use semantic_image_core::TensorMeta;
use semantic_image_core::config::krea2::Krea2DitConfig;
use semantic_image_core::gguf_meta::{self, ModelFamily};

use super::load::DitLinear as Linear;
use super::load::{
    linear, linear_rows, norm_alpha, param, slab_rows, slabbable, streamed_linear_cpu,
};
use super::lora::{Krea2Lora, LoraDelta, add_opt};
use super::ops::{self, Tuning, contiguous, gate_heads, gelu_tanh, modulate, residual};
use super::rope::{RopeTable, interleaved_to_half_heads, krea2_ids};
use crate::attention::attention;
use crate::model::{Cond, Denoiser, RefMethod, StepCache};
use crate::weights::WeightSource;
use crate::{Error, Result};

/// Loading options.
#[derive(Debug, Clone)]
pub struct Krea2Options {
    /// The dtype of the residual stream and the step-time activations. F32 (default) or F16.
    /// Quantized matmuls compute in f32 either way (candle's kernels are f32 in and out).
    pub dtype: DType,
    /// Load only the first `n` blocks (for sliced parity fixtures).
    pub max_layers: Option<usize>,
    /// Keep the prompt/timestep-only weights resident after `prepare` instead of reloading
    /// them from the file on the next `prepare`.
    pub retain_prep_weights: bool,
    /// Speed/memory choices of the step-time blocks.
    pub tuning: Tuning,
    /// A LoRA applied as unmerged side paths (see [`Krea2Dit::set_lora`]), with its
    /// strength; `alpha = rank` unless the file has `.alpha` tensors.
    pub lora: Option<crate::lora::LoraSpec>,
}

impl Default for Krea2Options {
    fn default() -> Self {
        Self {
            dtype: DType::F32,
            max_layers: None,
            retain_prep_weights: false,
            tuning: Tuning::default(),
            lora: None,
        }
    }
}

/// A weight source seen through a name prefix.
struct Prefixed {
    inner: Box<dyn WeightSource>,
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
}

/// Gated attention with per-head QK-norm; `wq`/`wk` rows (and the norm scales) are in the
/// half-split rope layout when the attention uses rope.
#[derive(Clone)]
struct Attention {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    gate: Linear,
    wo: Linear,
    q_alpha: Tensor,
    k_alpha: Tensor,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    attn_f16: bool,
    /// Whether wq/wk rows are in the half-split rope layout.
    rope: bool,
    /// LoRA side paths of wq, wk, wv, gate, wo.
    lora: [Option<LoraDelta>; 5],
}

/// Reference keys and values for one attention layer, and where computed ones go.
#[derive(Default)]
struct KvIo<'a> {
    /// Extra keys/values `[B, R, KV, D]` (rope applied) attended to by all queries.
    extra: Option<(&'a Tensor, &'a Tensor)>,
    /// Receives this layer's keys (after norm and rope) and values `[B, L, KV, D]`.
    capture: Option<&'a mut Option<(Tensor, Tensor)>>,
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        src: &dyn WeightSource,
        p: &str,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rope: bool,
        tuning: Tuning,
        device: &Device,
    ) -> Result<Self> {
        let g = tuning.gemm_f16;
        let qperm = rope.then(|| interleaved_to_half_heads(heads, head_dim));
        let kperm = rope.then(|| interleaved_to_half_heads(kv_heads, head_dim));
        let dperm = rope.then(|| interleaved_to_half_heads(1, head_dim));
        let alpha = |n: &str| {
            norm_alpha(
                src,
                &format!("{p}.qknorm.{n}.scale"),
                dperm.as_deref(),
                DType::F32,
                device,
            )
        };
        let (q_alpha, k_alpha) = (alpha("qnorm")?, alpha("knorm")?);
        // The largest per-dimension logit scale, which decides whether f16 q/k are precise
        // enough (see `Tuning::attn_f16_max_qk`).
        let qk_max = (&q_alpha * &k_alpha)?.abs()?.max(0)?.to_scalar::<f32>()?;
        Ok(Self {
            wq: linear_rows(src, &[&format!("{p}.wq")], qperm.as_deref(), g, device)?,
            wk: linear_rows(src, &[&format!("{p}.wk")], kperm.as_deref(), g, device)?,
            wv: linear_rows(src, &[&format!("{p}.wv")], None, g, device)?,
            gate: linear_rows(src, &[&format!("{p}.gate")], None, g, device)?,
            wo: linear_rows(src, &[&format!("{p}.wo")], None, g, device)?,
            attn_f16: tuning.attn_f16 && qk_max <= tuning.attn_f16_max_qk,
            q_alpha,
            k_alpha,
            heads,
            kv_heads,
            head_dim,
            rope,
            lora: Default::default(),
        })
    }

    /// Attaches the LoRA updates of `prefix.attn.*` (or removes them), computed in `dt`.
    fn set_lora(&mut self, lora: Option<(&Krea2Lora, f32)>, prefix: &str, dt: DType) -> Result<()> {
        let (h, kv, d) = (self.heads, self.kv_heads, self.head_dim);
        let qperm = self.rope.then(|| interleaved_to_half_heads(h, d));
        let kperm = self.rope.then(|| interleaved_to_half_heads(kv, d));
        let dev = self.q_alpha.device().clone();
        let specs: [(&str, Option<&[usize]>); 5] = [
            ("wq", qperm.as_deref()),
            ("wk", kperm.as_deref()),
            ("wv", None),
            ("gate", None),
            ("wo", None),
        ];
        for (slot, (name, perm)) in self.lora.iter_mut().zip(specs) {
            *slot = match lora {
                Some((l, s)) => {
                    LoraDelta::build(l.pair(&format!("{prefix}.attn.{name}")), perm, s, dt, &dev)?
                }
                None => None,
            };
        }
        Ok(())
    }

    /// `x` `[B, L, F]` to `[B, L, F]`.
    fn forward(&self, x: &Tensor, rope: Option<&RopeTable>, eps: f64) -> Result<Tensor> {
        self.forward_kv(x, rope, eps, KvIo::default())
    }

    /// [`Self::forward`] with extra (reference) keys/values and/or capturing this layer's.
    fn forward_kv(
        &self,
        x: &Tensor,
        rope: Option<&RopeTable>,
        eps: f64,
        io: KvIo<'_>,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let (h, kv, d) = (self.heads, self.kv_heads, self.head_dim);
        // f16 attention on Metal: ~1.7x faster SDPA; q and k are RMS-normalised, so their
        // range is bounded. Projections stay in their natural dtype (f16 with the f16 GEMM)
        // until a consumer needs another.
        let dt = x.dtype();
        // Attention runs in f32 unless `attn_f16`, also with f16 activations (f16 q/k cost
        // too much precision with Krea2's large qk-norm scales).
        let att = match x.device().is_metal() && self.attn_f16 {
            true => DType::F16,
            false => DType::F32,
        };
        if att == DType::F32 && x.device().is_metal() {
            return self.forward_f32_grouped(x, rope, eps, io);
        }
        let [lq, lk, lv, lg, lo] = &self.lora;
        let q = add_opt(lq, x, ops::linear_native(&self.wq, x)?)?.reshape((b, l, h, d))?;
        let q = ops::qk_norm_rope(&q, &self.q_alpha, rope, eps, att)?;
        ops::memtrace(&q, "attn.q");
        let k = add_opt(lk, x, ops::linear_native(&self.wk, x)?)?.reshape((b, l, kv, d))?;
        let k = ops::qk_norm_rope(&k, &self.k_alpha, rope, eps, att)?;
        let v = add_opt(lv, x, ops::linear_native(&self.wv, x)?)?
            .to_dtype(att)?
            .reshape((b, l, kv, d))?;
        if let Some(c) = io.capture {
            *c = Some((k.clone(), v.clone()));
        }
        let (k, v) = match io.extra {
            Some((ek, ev)) => (
                cat_tokens(&k, &batch_to(ek, b)?.to_dtype(att)?)?,
                cat_tokens(&v, &batch_to(ev, b)?.to_dtype(att)?)?,
            ),
            None => (k, v),
        };
        // The gate before the attention, so the caller's input can be freed earlier.
        let g = add_opt(lg, x, ops::linear_native(&self.gate, x)?)?.to_dtype(att)?;
        ops::memtrace(&g, "attn.qkvg");
        let o = attention(
            &q.transpose(1, 2)?,
            &k.transpose(1, 2)?,
            &v.transpose(1, 2)?,
            1.0 / (d as f64).sqrt(),
            false,
        )?;
        ops::memtrace(&o, "attn.sdpa");
        let gated = gate_heads(&o, &g)?;
        drop((o, g));
        let out = add_opt(lo, &gated, ops::linear_native(&self.wo, &gated)?)?.to_dtype(dt)?;
        Ok(out)
    }
}

/// `[B, L, ..]` and `[B, R, ..]` to `[B, L + R, ..]`.
fn cat_tokens(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(Tensor::cat(&[a, b], 1)?)
}

/// `t` `[1 or B, ..]` with batch `b`.
fn batch_to(t: &Tensor, b: usize) -> Result<Tensor> {
    match t.dim(0)? {
        tb if tb == b => Ok(t.clone()),
        1 => {
            let mut reps = vec![1; t.rank()];
            reps[0] = b;
            Ok(t.repeat(reps)?)
        }
        tb => Err(Error::invalid_input(format!(
            "reference batch {tb} for latent batch {b}"
        ))),
    }
}

/// The dtype of the DiT blocks' LoRA side paths: f16 on Metal, f32 elsewhere (text fusion
/// runs its side paths in f32 like the rest of it).
fn lora_dtype(device: &Device) -> DType {
    match device.is_metal() {
        true => DType::F16,
        false => DType::F32,
    }
}

impl Attention {
    /// f32 attention on Metal (blocks whose qk-norm scales rule out f16), one KV-head group
    /// at a time: the f32 q/k/v/output then take a quarter of the memory each (this block
    /// otherwise sets the step's memory high-water mark by ~0.6 GB). The projections and the
    /// gate stay in their natural dtype.
    fn forward_f32_grouped(
        &self,
        x: &Tensor,
        rope: Option<&RopeTable>,
        eps: f64,
        io: KvIo<'_>,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let (h, kv, d) = (self.heads, self.kv_heads, self.head_dim);
        let rep = h / kv;
        let [lq, lk, lv, lg, lo] = &self.lora;
        let q_all = add_opt(lq, x, ops::linear_native(&self.wq, x)?)?.reshape((b, l, h, d))?;
        let k_all = add_opt(lk, x, ops::linear_native(&self.wk, x)?)?.reshape((b, l, kv, d))?;
        let v_all = add_opt(lv, x, ops::linear_native(&self.wv, x)?)?.reshape((b, l, kv, d))?;
        let g = add_opt(lg, x, ops::linear_native(&self.gate, x)?)?;
        let f32 = DType::F32;
        if let Some(c) = io.capture {
            // The whole layer's keys/values (references are short).
            let k = ops::qk_norm_rope(&k_all, &self.k_alpha, rope, eps, f32)?;
            *c = Some((k, v_all.to_dtype(f32)?));
        }
        let extra = match io.extra {
            Some((ek, ev)) => Some((
                batch_to(ek, b)?.to_dtype(f32)?,
                batch_to(ev, b)?.to_dtype(f32)?,
            )),
            None => None,
        };
        let mut outs = Vec::with_capacity(kv);
        for j in 0..kv {
            let q = q_all.narrow(2, j * rep, rep)?.contiguous()?;
            let q = ops::qk_norm_rope(&q, &self.q_alpha, rope, eps, f32)?;
            let k = k_all.narrow(2, j, 1)?.contiguous()?;
            let k = ops::qk_norm_rope(&k, &self.k_alpha, rope, eps, f32)?;
            let v = v_all.narrow(2, j, 1)?.to_dtype(f32)?.contiguous()?;
            let (k, v) = match &extra {
                Some((ek, ev)) => (
                    cat_tokens(&k, &ek.narrow(2, j, 1)?)?,
                    cat_tokens(&v, &ev.narrow(2, j, 1)?)?,
                ),
                None => (k, v),
            };
            let o = attention(
                &q.transpose(1, 2)?,
                &k.transpose(1, 2)?,
                &v.transpose(1, 2)?,
                1.0 / (d as f64).sqrt(),
                false,
            )?;
            outs.push(o.to_dtype(g.dtype())?);
        }
        drop((q_all, k_all, v_all));
        let o = Tensor::cat(&outs, 1)?;
        drop(outs);
        let gated = gate_heads(&o, &g)?;
        drop((o, g));
        add_opt(lo, &gated, ops::linear_native(&self.wo, &gated)?)?
            .to_dtype(x.dtype())
            .map_err(Into::into)
    }
}

/// SwiGLU with the gate and up projections fused into one matmul.
#[derive(Clone)]
struct Mlp {
    /// Gate and up rows, fused. With `slab`, interleaved in slabs:
    /// `[gate 0..s, up 0..s, gate s..2s, up s..2s, ..]`.
    gate_up: Linear,
    down: Linear,
    chunk: usize,
    /// Rows per gate (and up) slab when the weights are tiled by [`Mlp::forward_slabs`].
    slab: Option<usize>,
    /// LoRA side paths of the gate and up parts (each in its own row order, laid out like
    /// the fused rows by the forward passes) and down.
    lora_g: Option<LoraDelta>,
    lora_u: Option<LoraDelta>,
    lora_down: Option<LoraDelta>,
    device: Device,
}

impl Mlp {
    fn load(src: &dyn WeightSource, p: &str, tuning: Tuning, device: &Device) -> Result<Self> {
        let g = tuning.gemm_f16;
        let names = [format!("{p}.gate"), format!("{p}.up")];
        let names = [names[0].as_str(), names[1].as_str()];
        let down = format!("{p}.down");
        let slab = match tuning.mlp_slabs
            && slabbable(src, &names, g, device)
            && slabbable(src, &[&down], g, device)
        {
            true => {
                let meta = src
                    .meta(&format!("{p}.gate.weight"))
                    .ok_or_else(|| Error::MissingTensor(format!("{p}.gate.weight")))?;
                let rows = match tuning.mlp_slab_rows {
                    0 => slab_rows(meta.shape[1]),
                    r => r,
                };
                Some(rows.min(meta.shape[0]))
            }
            false => None,
        };
        let perm = slab.map(|s| {
            let hidden = src
                .meta(&format!("{p}.gate.weight"))
                .map_or(0, |m| m.shape[0]);
            (0..hidden)
                .step_by(s)
                .flat_map(|j| {
                    let rows = s.min(hidden - j);
                    (j..j + rows).chain(hidden + j..hidden + j + rows)
                })
                .collect::<Vec<_>>()
        });
        let mlp = Self {
            gate_up: linear_rows(src, &names, perm.as_deref(), g, device)?,
            down: linear_rows(src, &[&down], None, g, device)?,
            chunk: tuning.mlp_chunk,
            slab,
            lora_g: None,
            lora_u: None,
            lora_down: None,
            device: device.clone(),
        };
        if mlp.slab.is_some() && !(mlp.gate_up.has_slabs() && mlp.down.has_slabs()) {
            return Err(Error::unsupported("mlp: weight slabs expected"));
        }
        Ok(mlp)
    }

    /// Attaches the LoRA updates of `prefix.mlp.*` (or removes them), computed in `dt`.
    fn set_lora(&mut self, lora: Option<(&Krea2Lora, f32)>, prefix: &str, dt: DType) -> Result<()> {
        let dev = self.device.clone();
        let build = |name: &str| match lora {
            Some((l, s)) => {
                LoraDelta::build(l.pair(&format!("{prefix}.mlp.{name}")), None, s, dt, &dev)
            }
            None => Ok(None),
        };
        self.lora_g = build("gate")?;
        self.lora_u = build("up")?;
        self.lora_down = build("down")?;
        Ok(())
    }

    /// `(x A_gate^T, x A_up^T)` of the gate/up side paths.
    fn gu_down(&self, x: &Tensor) -> Result<[Option<Tensor>; 2]> {
        Ok([
            self.lora_g.as_ref().map(|d| d.down(x)).transpose()?,
            self.lora_u.as_ref().map(|d| d.down(x)).transpose()?,
        ])
    }

    /// `gu` (gate rows `start..start + rows`, then the same up rows, on the last dim) plus
    /// their updates; `u` from [`Self::gu_down`].
    fn add_gu(
        &self,
        gu: Tensor,
        u: &[Option<Tensor>; 2],
        start: usize,
        rows: usize,
    ) -> Result<Tensor> {
        let parts = [(&self.lora_g, &u[0]), (&self.lora_u, &u[1])];
        if parts.iter().all(|(d, _)| d.is_none()) {
            return Ok(gu);
        }
        // Both halves' updates written into one contiguous delta, then one contiguous add
        // (adding into strided halves of `gu` and concatenating them is ~4x slower on Metal).
        let last = gu.rank() - 1;
        let delta = Tensor::zeros(gu.shape(), gu.dtype(), gu.device())?;
        for (i, (d, u)) in parts.into_iter().enumerate() {
            if let (Some(d), Some(u)) = (d, u) {
                let part = d.up_rows(u, start, rows)?.to_dtype(gu.dtype())?;
                delta.slice_set(&part, last, i * rows)?;
            }
        }
        Ok((gu + delta)?)
    }

    /// The MLP with each weight slab unpacked once per pass over (up to
    /// [`Tuning::mlp_chunk`]) tokens, instead of once per token chunk: per pass, every paired
    /// gate/up slab is multiplied with all of the pass's tokens and its SwiGLU written into
    /// an `[tokens, hidden]` f16 intermediate, which then meets each down slab once. Every
    /// output element is still one dot product over the full input dim.
    fn forward_slabs(&self, x: &Tensor, s: usize) -> Result<Tensor> {
        let (b, l, f) = x.dims3()?;
        let dt = x.dtype();
        let dev = x.device();
        let (two_h, _) = self.gate_up.dims()?;
        let (fo, hidden) = self.down.dims()?;
        let h = two_h / 2;
        if hidden != h {
            return Err(Error::config(format!(
                "mlp: hidden {h} vs down input {hidden}"
            )));
        }
        let sd = slab_rows(hidden).min(fo);
        let t = b * l;
        let passes = t.div_ceil(self.chunk.max(1)).max(1);
        let size = t.div_ceil(passes);
        let cd = self.gate_up.weight_slab(0, 1)?.dtype();
        let x2 = x.reshape((t, f))?.to_dtype(cd)?;
        let out = Tensor::zeros((t, fo), dt, dev)?;
        for t0 in (0..t).step_by(size) {
            let tl = size.min(t - t0);
            let xc = x2.narrow(0, t0, tl)?;
            let act = Tensor::zeros((tl, h), cd, dev)?;
            let u_gu = self.gu_down(&xc)?;
            for j in (0..h).step_by(s) {
                let sj = s.min(h - j);
                let w = self.gate_up.weight_slab(2 * j, 2 * sj)?;
                let gu = xc.matmul(&w.t()?)?;
                drop(w);
                let gu = self.add_gu(gu, &u_gu, j, sj)?;
                act.slice_set(&ops::swiglu(&gu)?, 1, j)?;
            }
            let y = Tensor::zeros((tl, fo), cd, dev)?;
            let u_d = self.lora_down.as_ref().map(|d| d.down(&act)).transpose()?;
            for j in (0..fo).step_by(sd) {
                let rows = sd.min(fo - j);
                let w = self.down.weight_slab(j, rows)?;
                let mut part = act.matmul(&w.t()?)?;
                if let (Some(d), Some(u)) = (&self.lora_down, &u_d) {
                    part = (part + d.up_rows(u, j, rows)?.to_dtype(cd)?)?;
                }
                y.slice_set(&part, 1, j)?;
            }
            drop(act);
            out.slice_set(&y.to_dtype(dt)?, 0, t0)?;
        }
        Ok(out.reshape((b, l, fo))?)
    }

    /// Row-local, so long sequences run in chunks of [`Tuning::mlp_chunk`] tokens, bounding
    /// the `[L, 2 * hidden]` intermediate.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(s) = self.slab {
            return self.forward_slabs(x, s);
        }
        let chunk = self.chunk;
        let l = x.dim(1)?;
        let mlp = |xc: &Tensor| -> Result<Tensor> {
            let h = self.gate_up.dims()?.0 / 2;
            let gu = self.add_gu(
                ops::linear_native(&self.gate_up, xc)?,
                &self.gu_down(xc)?,
                0,
                h,
            )?;
            let act = ops::swiglu(&gu)?;
            let y = add_opt(&self.lora_down, &act, ops::linear_native(&self.down, &act)?)?;
            Ok(y.to_dtype(x.dtype())?)
        };
        if chunk == 0 || l <= chunk {
            return mlp(x);
        }
        let mut out = Vec::with_capacity(l.div_ceil(chunk));
        for start in (0..l).step_by(chunk) {
            out.push(mlp(&x.narrow(1, start, chunk.min(l - start))?)?);
        }
        Ok(Tensor::cat(&out, 1)?)
    }
}

/// A single-stream block; its modulation comes precomputed from `prepare`.
struct Block {
    attn: Attention,
    mlp: Mlp,
}

impl Block {
    fn load(
        src: &dyn WeightSource,
        p: &str,
        cfg: &Krea2DitConfig,
        tuning: Tuning,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            attn: Attention::load(
                src,
                &format!("{p}.attn"),
                cfg.heads,
                cfg.kv_heads,
                cfg.head_dim,
                true,
                tuning,
                device,
            )?,
            mlp: Mlp::load(src, &format!("{p}.mlp"), tuning, device)?,
        })
    }

    /// `m`: `[6, F]` rows `pre_alpha, pre_shift, pre_gate, post_alpha, post_shift, post_gate`.
    /// With `zero = (m0, split)`, tokens from `split` on use the modulation `m0` instead
    /// (Comfy's `timestep_zero_index` for reference tokens).
    /// `x` is updated in place on Metal (it must not be shared with tensors still in use).
    fn forward(
        &self,
        x: Tensor,
        m: &Tensor,
        zero: Option<(&Tensor, usize)>,
        rope: &RopeTable,
        eps: f64,
        io: KvIo<'_>,
    ) -> Result<Tensor> {
        let modn = |x: &Tensor, a: usize| -> Result<Tensor> {
            match zero {
                None => modulate(x, &m.get(a)?, &m.get(a + 1)?, eps),
                Some((m0, split)) => ops::modulate_split(
                    x,
                    (&m.get(a)?, &m.get(a + 1)?),
                    (&m0.get(a)?, &m0.get(a + 1)?),
                    split,
                    eps,
                ),
            }
        };
        // The residual updates run in place in `x` on Metal.
        let gres = |x: Tensor, g: usize, y: &Tensor| -> Result<Tensor> {
            match zero {
                None => ops::add_gated(x, &m.get(g)?, y),
                Some((m0, split)) => {
                    ops::gated_residual_split(&x, &m.get(g)?, &m0.get(g)?, y, split)
                }
            }
        };
        ops::memtrace(&x, "block.in");
        let a = self.attn.forward_kv(&modn(&x, 0)?, Some(rope), eps, io)?;
        ops::memtrace(&a, "block.attn");
        let x = gres(x, 2, &a)?;
        drop(a);
        let y = self.mlp.forward(&modn(&x, 3)?)?;
        ops::memtrace(&y, "block.mlp");
        gres(x, 5, &y)
    }
}

/// An unmodulated text fusion block.
#[derive(Clone)]
struct TxtBlock {
    prenorm: Tensor,
    postnorm: Tensor,
    attn: Attention,
    mlp: Mlp,
}

impl TxtBlock {
    fn load(
        src: &dyn WeightSource,
        p: &str,
        cfg: &Krea2DitConfig,
        lora: Option<(&Krea2Lora, f32)>,
        device: &Device,
    ) -> Result<Self> {
        let f32 = DType::F32;
        let mut block = Self {
            prenorm: norm_alpha(src, &format!("{p}.prenorm.scale"), None, f32, device)?,
            postnorm: norm_alpha(src, &format!("{p}.postnorm.scale"), None, f32, device)?,
            attn: Attention::load(
                src,
                &format!("{p}.attn"),
                cfg.txt_heads,
                cfg.txt_kv_heads,
                cfg.head_dim,
                false,
                Tuning::exact(),
                device,
            )?,
            mlp: Mlp::load(src, &format!("{p}.mlp"), Tuning::exact(), device)?,
        };
        // Text fusion runs in f32 (`Tuning::exact`), its side paths too.
        block.attn.set_lora(lora, p, DType::F32)?;
        block.mlp.set_lora(lora, p, DType::F32)?;
        Ok(block)
    }

    fn forward(&self, x: &Tensor, eps: f64) -> Result<Tensor> {
        let a = self
            .attn
            .forward(&ops::rms_norm(x, &self.prenorm, eps)?, None, eps)?;
        let x = residual(x, &a)?;
        let y = self.mlp.forward(&ops::rms_norm(&x, &self.postnorm, eps)?)?;
        residual(&x, &y)
    }
}

/// The prompt- and timestep-only weights, loaded on demand (all f32 compute).
#[derive(Clone, Default)]
struct PrepCache {
    layerwise: Vec<Option<TxtBlock>>,
    refiner: Vec<Option<TxtBlock>>,
    projector: Option<Tensor>,
    txtmlp: Option<(Tensor, Linear, Linear)>,
}

/// Returns the cached value or loads it, caching it if `retain`.
fn cached<T: Clone>(
    slot: &mut Option<T>,
    retain: bool,
    load: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(v) = slot {
        return Ok(v.clone());
    }
    let v = load()?;
    if retain {
        *slot = Some(v.clone());
    }
    Ok(v)
}

/// Reference latent tokens, constant over the steps.
struct RefTokens {
    /// `[1, R, F]` after `first`, activation dtype.
    tokens: Tensor,
    /// Patch grid `(h, w)` of each reference, in order (rope index `1..`).
    grids: Vec<(usize, usize)>,
    /// `[layers, 6, F]` the t = 0 modulation for [`RefMethod::IndexTimestepZero`].
    mods0: Option<Tensor>,
}

/// The isolated-reference cache: every layer's reference keys (after norm and rope) and
/// values `[1, R, KV, D]` (stored layout; `[1, KV, R, D]` as attention sees them), in the
/// layer's attention dtype (f16, f32 in the high-range blocks on Metal). See
/// [`Krea2Dit::prefill_reference_kv`].
#[derive(Debug)]
pub struct Krea2RefKv {
    layers: Vec<(Tensor, Tensor)>,
    grids: Vec<(usize, usize)>,
    fingerprint: String,
}

impl Krea2RefKv {
    /// Reference tokens (keys per layer).
    pub fn tokens(&self) -> usize {
        self.grids.iter().map(|(h, w)| h * w).sum()
    }

    /// The patch grid `(h, w)` of each view, in order.
    pub fn grids(&self) -> &[(usize, usize)] {
        &self.grids
    }

    /// Bytes of all keys and values.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| (k.elem_count() + v.elem_count()) * k.dtype().size_in_bytes())
            .sum()
    }

    /// Device bytes the keys and values keep alive ([`crate::memory::held_bytes`]): equal to
    /// [`Self::bytes`] once compacted, up to the whole pooled scratch buffers they landed in
    /// before (1.34 GB for 106 MB measured on Metal).
    pub fn held_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| crate::memory::held_bytes(k) + crate::memory::held_bytes(v))
            .sum()
    }

    /// The same cache with every key and value copied into storage of exactly its size
    /// ([`crate::memory::compact`]), so it no longer pins pooled scratch buffers.
    pub fn compact(&self) -> Result<Self> {
        self.map_tensors(|t| Ok(crate::memory::compact(t)?))
    }

    /// The same cache with `f` applied to every key and value (tests).
    #[doc(hidden)]
    pub fn map_tensors(&self, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(Self {
            layers: self
                .layers
                .iter()
                .map(|(k, v)| Ok((f(k)?, f(v)?)))
                .collect::<Result<_>>()?,
            grids: self.grids.clone(),
            fingerprint: self.fingerprint.clone(),
        })
    }

    /// Layer `i`'s keys and values `[1, R, KV, D]`.
    pub fn layer(&self, i: usize) -> Option<(&Tensor, &Tensor)> {
        self.layers.get(i).map(|(k, v)| (k, v))
    }
}

/// Position ids of reference views: view `i` at `(1 + i, y, x)`.
fn ref_ids(grids: &[(usize, usize)]) -> Vec<[f64; 3]> {
    let mut ids = Vec::new();
    for (i, &(h, w)) in grids.iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                ids.push([(i + 1) as f64, y as f64, x as f64]);
            }
        }
    }
    ids
}

/// What `prepare` computed.
struct Prepared {
    /// `[Bc, Lt, F]` text tokens after `txtmlp`, activation dtype.
    context: Tensor,
    /// The negative prompt's text tokens, for `prepare_guided`.
    uncond: Option<Tensor>,
    refs: Option<RefTokens>,
    /// `[S, layers, 6, F]` folded block modulation per step, activation dtype.
    mods: Tensor,
    /// `[S, 2, F]` final layer `alpha, shift` per step, activation dtype.
    last_mods: Tensor,
    steps: usize,
}

/// The Krea 2 SingleStreamDiT.
pub struct Krea2Dit {
    cfg: Krea2DitConfig,
    opts: Krea2Options,
    device: Device,
    src: Box<dyn WeightSource>,
    first: Linear,
    blocks: Vec<Block>,
    /// `[layers, 6, F]` the blocks' `mod.lin`, f32.
    mod_lin: Tensor,
    /// `[layers, 6, F]` rows `1 + prenorm.scale, 1, 1, 1 + postnorm.scale, 1, 1`, f32.
    mod_norm: Tensor,
    /// `[2, F]` `last.modulation.lin`, f32.
    last_lin: Tensor,
    /// `[2, F]` rows `1 + last.norm.scale, 1`, f32.
    last_norm: Tensor,
    last: Linear,
    prep: PrepCache,
    prepared: Option<Prepared>,
    /// Reference latents for the next `prepare` (on the device).
    refs: Vec<Tensor>,
    ref_method: RefMethod,
    /// Rope tables of the last sequence layouts seen (text length, image grid, ref grids).
    rope: Mutex<Vec<(RopeKey, RopeTable)>>,
    taps: Mutex<Option<Vec<(String, Tensor)>>>,
    /// The attached LoRA and its strength.
    lora: Option<(std::sync::Arc<Krea2Lora>, f32)>,
    /// The isolated-reference cache in use.
    ref_kv: Option<std::sync::Arc<Krea2RefKv>>,
    /// Step caching settings, and the per-branch (conditional, unconditional) state.
    step_cache: Option<StepCache>,
    cache: Mutex<[StepCacheState; 2]>,
}

/// The first-block cache of one guidance branch.
#[derive(Default)]
struct StepCacheState {
    shape: Vec<usize>,
    last_step: Option<usize>,
    consecutive: usize,
    /// The first block's residual at the last fully computed step.
    first_residual: Option<Tensor>,
    /// The residual of blocks 1.. at that step.
    tail: Option<Tensor>,
    /// Reused steps since `prepare` (conditional branch only).
    skipped: Vec<usize>,
    /// `(step, first-block change)` since `prepare` (conditional branch only).
    changes: Vec<(usize, f32)>,
}

impl StepCacheState {
    fn reset(&mut self, shape: &[usize]) {
        let skipped = std::mem::take(&mut self.skipped);
        let changes = std::mem::take(&mut self.changes);
        *self = Self {
            shape: shape.to_vec(),
            skipped,
            changes,
            ..Default::default()
        };
    }
}

type RopeKey = Vec<usize>;

/// Rope tables kept (cond and uncond can differ in text length).
const ROPE_CACHE: usize = 4;

/// Detects a diffusion model in a weight source: its family and name prefix.
pub fn detect(src: &dyn WeightSource) -> Option<gguf_meta::Detection> {
    let list = src.list();
    gguf_meta::detect_diffusion_model(list.iter().map(|m| m.name.as_str()))
}

impl Krea2Dit {
    /// Opens a GGUF or safetensors file and loads the step-time weights onto `device`.
    pub fn load(
        path: impl AsRef<std::path::Path>,
        device: &Device,
        opts: Krea2Options,
    ) -> Result<Self> {
        Self::from_source(crate::weights::open(path)?, device, opts)
    }

    /// Loads from a weight source; the name prefix is detected.
    pub fn from_source(
        src: Box<dyn WeightSource>,
        device: &Device,
        opts: Krea2Options,
    ) -> Result<Self> {
        let det = detect(src.as_ref())
            .filter(|d| d.family == ModelFamily::Krea2)
            .ok_or_else(|| {
                Error::config("not a Krea 2 diffusion model (no txtfusion.projector.weight)")
            })?;
        let src: Box<dyn WeightSource> = match det.prefix.is_empty() {
            true => src,
            false => Box::new(Prefixed {
                inner: src,
                prefix: det.prefix,
            }),
        };
        let mut cfg = Krea2DitConfig::from_tensors(&src.list())?;
        if let Some(n) = opts.max_layers {
            cfg.layers = cfg.layers.min(n);
        }
        if !matches!(opts.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::unsupported(format!(
                "activation dtype {:?}",
                opts.dtype
            )));
        }
        let s = src.as_ref();
        let dev = device;
        let f = cfg.features;

        let mut blocks = Vec::with_capacity(cfg.layers);
        let mut mod_lin = Vec::with_capacity(cfg.layers);
        let mut mod_norm = Vec::with_capacity(cfg.layers);
        let ones = Tensor::ones(f, DType::F32, dev)?;
        for i in 0..cfg.layers {
            let p = format!("blocks.{i}");
            blocks.push(Block::load(s, &p, &cfg, opts.tuning, dev)?);
            mod_lin.push(param(s, &format!("{p}.mod.lin"), dev)?.reshape((6, f))?);
            let pre = norm_alpha(s, &format!("{p}.prenorm.scale"), None, DType::F32, dev)?;
            let post = norm_alpha(s, &format!("{p}.postnorm.scale"), None, DType::F32, dev)?;
            mod_norm.push(Tensor::stack(
                &[&pre, &ones, &ones, &post, &ones, &ones],
                0,
            )?);
        }
        super::load::release_staging();
        let last_norm = norm_alpha(s, "last.norm.scale", None, DType::F32, dev)?;
        let me = Self {
            first: linear(s, "first", dev)?,
            last: linear(s, "last.linear", dev)?,
            mod_lin: Tensor::stack(&mod_lin, 0)?,
            mod_norm: Tensor::stack(&mod_norm, 0)?,
            last_lin: param(s, "last.modulation.lin", dev)?.reshape((2, f))?,
            last_norm: Tensor::stack(&[&last_norm, &ones], 0)?,
            blocks,
            prep: PrepCache {
                layerwise: vec![None; cfg.txt_layerwise_blocks],
                refiner: vec![None; cfg.txt_refiner_blocks],
                ..Default::default()
            },
            prepared: None,
            refs: Vec::new(),
            ref_method: RefMethod::default(),
            rope: Mutex::new(Vec::new()),
            taps: Mutex::new(None),
            lora: None,
            ref_kv: None,
            step_cache: None,
            cache: Mutex::new(Default::default()),
            device: device.clone(),
            src,
            cfg,
            opts,
        };
        let mut me = me;
        if let Some(spec) = me.opts.lora.clone() {
            let lora = me.load_lora(&spec.path, None)?;
            me.set_lora(Some((std::sync::Arc::new(lora), spec.strength)))?;
        }
        Ok(me)
    }

    pub fn config(&self) -> &Krea2DitConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Releases the step-time scratch (activations and the f16 weight unpack buffers) that
    /// candle's Metal buffer pool keeps after the step loop; call it before the next stage
    /// (the VAE) when the DiT stays loaded. Dropping the DiT and calling
    /// `device.synchronize()` releases everything. One host sync.
    pub fn release_scratch(&self) -> Result<()> {
        Ok(self.device.synchronize()?)
    }

    /// Whether any prompt/timestep-only weights are resident (only with
    /// [`Krea2Options::retain_prep_weights`]).
    pub fn prep_weights_resident(&self) -> bool {
        let p = &self.prep;
        p.projector.is_some()
            || p.txtmlp.is_some()
            || p.layerwise.iter().chain(&p.refiner).any(Option::is_some)
    }

    /// The text context `[B, Lt, F]` (f32) from the text encoder taps `[B, Lt, 12, 2560]`
    /// (or `[B, Lt, 12 * 2560]`): `txtmlp(txtfusion(cond))`.
    pub fn encode_context(&mut self, cond: &Tensor) -> Result<Tensor> {
        let cfg = self.cfg.clone();
        let (n, td) = (cfg.txt_layers, cfg.txt_dim);
        let (b, l) = (cond.dim(0)?, cond.dim(1)?);
        if cond.elem_count() != b * l * n * td {
            return Err(Error::invalid_input(format!(
                "krea2 conditioning {:?}, expected [B, L, {n}, {td}]",
                cond.dims()
            )));
        }
        let retain = self.opts.retain_prep_weights;
        let dev = self.device.clone();
        let eps = cfg.eps;
        let lora = self.lora.clone();
        let lora = lora.as_ref().map(|(l, s)| (&**l, *s));
        let mut x = cond
            .to_device(&dev)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .reshape((b * l, n, td))?;
        for i in 0..cfg.txt_layerwise_blocks {
            let src = self.src.as_ref();
            let blk = cached(&mut self.prep.layerwise[i], retain, || {
                TxtBlock::load(
                    src,
                    &format!("txtfusion.layerwise_blocks.{i}"),
                    &cfg,
                    lora,
                    &dev,
                )
            })?;
            x = blk.forward(&x, eps)?;
            self.tap(&format!("txtfusion.layerwise{i}"), &x);
        }
        let src = self.src.as_ref();
        let w = cached(&mut self.prep.projector, retain, || {
            param(src, "txtfusion.projector.weight", &dev)
        })?;
        // Linear(n -> 1) over the taps.
        let mut x = x
            .reshape((b, l, n, td))?
            .broadcast_mul(&w.reshape((1, 1, n, 1))?)?
            .sum(2)?;
        self.tap("txtfusion.projector", &x);
        for i in 0..cfg.txt_refiner_blocks {
            let src = self.src.as_ref();
            let blk = cached(&mut self.prep.refiner[i], retain, || {
                TxtBlock::load(
                    src,
                    &format!("txtfusion.refiner_blocks.{i}"),
                    &cfg,
                    lora,
                    &dev,
                )
            })?;
            x = blk.forward(&x, eps)?;
        }
        let src = self.src.as_ref();
        let (norm, l1, l3) = cached(&mut self.prep.txtmlp, retain, || {
            Ok((
                norm_alpha(src, "txtmlp.0.scale", None, DType::F32, &dev)?,
                linear(src, "txtmlp.1", &dev)?,
                linear(src, "txtmlp.3", &dev)?,
            ))
        })?;
        self.tap("txtfusion.out", &x);
        let x = ops::rms_norm(&x, &norm, eps)?;
        let x = gelu_tanh(&ops::linear(&l1, &x)?)?;
        let x = ops::linear(&l3, &x)?;
        self.tap("context", &x);
        Ok(x)
    }

    /// Records named intermediate tensors of the following calls (parity tests). Not a stable
    /// API: names follow the reference fixtures (`img_in`, `t`, `tvec`, `txtfusion.*`,
    /// `context`, `block{i}`, `last` (image tokens only), `out`).
    #[doc(hidden)]
    pub fn record_taps(&self, on: bool) {
        *self.taps.lock().unwrap_or_else(|e| e.into_inner()) = on.then(Vec::new);
    }

    /// The tensors recorded since [`Self::record_taps`].
    #[doc(hidden)]
    pub fn take_taps(&self) -> Vec<(String, Tensor)> {
        let mut taps = self.taps.lock().unwrap_or_else(|e| e.into_inner());
        taps.as_mut().map(std::mem::take).unwrap_or_default()
    }

    fn tap(&self, name: &str, t: &Tensor) {
        if let Some(taps) = self.taps.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // A copy: the residual stream is updated in place.
            // (`Tensor::copy` shares the Metal buffer; this allocates.)
            let copy = t.force_contiguous().unwrap_or_else(|_| t.clone());
            taps.push((name.to_string(), copy));
        }
    }

    /// `(t, tvec)` for each sigma: `[S, F]` and `[S, 6F]`, f32.
    fn timestep_vectors(&mut self, sigmas: &[f64]) -> Result<(Tensor, Tensor)> {
        // On the CPU with the weights streamed in row blocks: this is a few small matmuls
        // (S rows), and `tproj` alone is 906 MB as f32, which would otherwise be a 1 GiB
        // device buffer at the peak of `prepare`.
        let cpu = Device::Cpu;
        let emb = Tensor::from_vec(
            timestep_embedding(sigmas, self.cfg.tdim),
            (sigmas.len(), self.cfg.tdim),
            &cpu,
        )?;
        let src = self.src.as_ref();
        let h = gelu_tanh(&streamed_linear_cpu(src, "tmlp.0", &emb)?)?;
        let t = streamed_linear_cpu(src, "tmlp.2", &h)?;
        let tvec = streamed_linear_cpu(src, "tproj.1", &gelu_tanh(&t)?)?;
        let (t, tvec) = (t.to_device(&self.device)?, tvec.to_device(&self.device)?);
        self.tap("t", &t);
        self.tap("tvec", &tvec);
        Ok((t, tvec))
    }

    /// The model output for one latent `x` `[B, C, h, w]` at `sigma`, computing everything
    /// directly (no state from `prepare` is used or kept).
    ///
    /// Reference latents set with [`Denoiser::set_reference_latents`] apply.
    pub fn forward(&mut self, x: &Tensor, sigma: f64, cond: &Cond) -> Result<Tensor> {
        let prepared = self.prepare_inner(cond, None, &[sigma])?;
        self.forward_prepared(&prepared, &prepared.context, x, 0, None)
    }

    /// Patchifies `x` `[B, C, h, w]` (padded) and applies `first`: `[B, hp * wp, F]`.
    fn embed_image(&self, x: &Tensor) -> Result<(Tensor, usize, usize)> {
        let cfg = &self.cfg;
        let (b, c, _, _) = x.dims4()?;
        if c != cfg.channels {
            return Err(Error::invalid_input(format!(
                "latent has {c} channels, krea2 expects {}",
                cfg.channels
            )));
        }
        let ph = cfg.patch;
        let x = x.to_device(&self.device)?.to_dtype(self.opts.dtype)?;
        let x = pad_circular(&x, ph)?;
        let (hp, wp) = (x.dim(2)? / ph, x.dim(3)? / ph);
        let img = x
            .reshape((b, c, hp, ph, wp, ph))?
            .permute((0, 2, 4, 1, 3, 5))?
            .contiguous()?
            .reshape((b, hp * wp, c * ph * ph))?;
        Ok((ops::linear(&self.first, &img)?, hp, wp))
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
        let dt = self.opts.dtype;
        let (s, l, f) = (sigmas.len(), self.cfg.layers, self.cfg.features);
        let zero = !self.refs.is_empty() && self.ref_method == RefMethod::IndexTimestepZero;
        let mut all = sigmas.to_vec();
        if zero {
            all.push(0.0);
        }
        let (t, tvec) = self.timestep_vectors(&all)?;
        let (t, tvec) = (t.narrow(0, 0, s)?, tvec);
        let s_all = all.len();
        let one_rows = |rows: &[f32]| -> Result<Tensor> {
            Ok(Tensor::new(rows, &self.device)?.reshape((1, rows.len(), 1))?)
        };
        let mods = self.block_mods(&tvec)?;
        debug_assert_eq!(mods.dims(), [s_all, l, 6, f]);
        let (mods, mods0) = match zero {
            true => (mods.narrow(0, 0, s)?, Some(mods.get(s)?.contiguous()?)),
            false => (mods, None),
        };
        let last_mods = t
            .reshape((s, 1, f))?
            .broadcast_add(&self.last_lin)?
            .broadcast_add(&one_rows(&[1., 0.])?)?
            .broadcast_mul(&self.last_norm)?
            .to_dtype(dt)?
            .contiguous()?;
        let refs = match self.refs.is_empty() {
            true => None,
            false => {
                let mut tokens = Vec::new();
                let mut grids = Vec::new();
                for r in &self.refs {
                    let (tok, hp, wp) = self.embed_image(&r.narrow(0, 0, 1)?)?;
                    tokens.push(tok);
                    grids.push((hp, wp));
                }
                Some(RefTokens {
                    tokens: Tensor::cat(&tokens, 1)?,
                    grids,
                    mods0,
                })
            }
        };
        // With a negative prompt, keep the text weights for the second pass.
        let retain = self.opts.retain_prep_weights;
        self.opts.retain_prep_weights = retain || uncond.is_some();
        let encoded = (|| -> Result<_> {
            let context = self.encode_context(&cond.context)?.to_dtype(dt)?;
            let uncond = match uncond {
                Some(u) => Some(self.encode_context(&u.context)?.to_dtype(dt)?),
                None => None,
            };
            Ok((context, uncond))
        })();
        self.opts.retain_prep_weights = retain;
        if !retain {
            self.prep = PrepCache {
                layerwise: vec![None; self.cfg.txt_layerwise_blocks],
                refiner: vec![None; self.cfg.txt_refiner_blocks],
                ..Default::default()
            };
        }
        let (context, uncond) = encoded?;
        Ok(Prepared {
            context,
            uncond,
            refs,
            mods,
            last_mods,
            steps: s,
        })
    }

    /// The blocks' folded modulation `[S, layers, 6, F]` (activation dtype) for `tvec`
    /// `[S, 6F]`: `(tvec + lin + [1,0,0,1,0,0]) * [1+pre, 1, 1, 1+post, 1, 1]`.
    fn block_mods(&self, tvec: &Tensor) -> Result<Tensor> {
        let s = tvec.dim(0)?;
        let f = self.cfg.features;
        let add = Tensor::new(&[1f32, 0., 0., 1., 0., 0.], &self.device)?.reshape((1, 1, 6, 1))?;
        Ok(tvec
            .reshape((s, 1, 6, f))?
            .broadcast_add(&self.mod_lin.unsqueeze(0)?)?
            .broadcast_add(&add)?
            .broadcast_mul(&self.mod_norm.unsqueeze(0)?)?
            .to_dtype(self.opts.dtype)?
            .contiguous()?)
    }

    /// Runs the clean reference latents (each `[1, C, h, w]`, in order) alone through all
    /// blocks at flow time 0 and returns every layer's keys (after norm and rope) and values:
    /// the isolated-reference cache for [`Self::use_reference_kv`] (ReID). View `i` gets
    /// position ids `(1 + i, y, x)`; the references attend only to each other. The result
    /// does not depend on the prompt, the target or the sampling, only on the ordered
    /// references, the model and its LoRA.
    ///
    /// The keys and values are compacted before they are returned: they were created among
    /// the prefill's scratch tensors, and candle's Metal pool would otherwise leave each in a
    /// freed scratch buffer many times its size for as long as the cache lives. The pool is
    /// trimmed first (fewer buffers live while the copies are allocated), then each one is
    /// copied into an exact-size buffer while the originals are still held, then the
    /// originals are dropped and the pool trimmed again.
    pub fn prefill_reference_kv(&mut self, refs: &[Tensor]) -> Result<Krea2RefKv> {
        let kv = self.prefill_reference_kv_uncompacted(refs)?;
        self.device.synchronize()?;
        let compact = kv.compact()?;
        drop(kv);
        self.device.synchronize()?;
        if !self.opts.retain_prep_weights {
            super::load::release_staging();
        }
        Ok(compact)
    }

    /// [`Self::prefill_reference_kv`] without the compaction (memory measurements, tests).
    #[doc(hidden)]
    pub fn prefill_reference_kv_uncompacted(&mut self, refs: &[Tensor]) -> Result<Krea2RefKv> {
        if refs.is_empty() {
            return Err(Error::invalid_input("no reference latents"));
        }
        let mut tokens = Vec::with_capacity(refs.len());
        let mut grids = Vec::with_capacity(refs.len());
        for r in refs {
            if r.dims4()?.0 != 1 {
                return Err(Error::invalid_input("reference latents must have batch 1"));
            }
            let (tok, hp, wp) = self.embed_image(r)?;
            tokens.push(tok);
            grids.push((hp, wp));
        }
        let xs = Tensor::cat(&tokens, 1)?;
        drop(tokens);
        let ids = ref_ids(&grids);
        let rope = RopeTable::new(
            &ids,
            self.cfg.axes_dim(),
            self.cfg.theta,
            self.opts.dtype,
            &self.device,
        )?;
        let (_, tvec) = self.timestep_vectors(&[0.0])?;
        let mods = self.block_mods(&tvec)?.get(0)?;
        let mut layers = Vec::with_capacity(self.blocks.len());
        let mut xs = xs;
        for (i, block) in self.blocks.iter().enumerate() {
            let mut captured = None;
            let io = KvIo {
                extra: None,
                capture: Some(&mut captured),
            };
            // The last block's output is not needed, but its keys and values are.
            xs = block.forward(xs, &mods.get(i)?, None, &rope, self.cfg.eps, io)?;
            let (k, v) = captured.ok_or_else(|| Error::config("no keys captured"))?;
            layers.push((k.contiguous()?, v.contiguous()?));
        }
        drop(xs);
        Ok(Krea2RefKv {
            layers,
            grids,
            fingerprint: self.fingerprint(),
        })
    }

    /// Uses `kv` (from [`Self::prefill_reference_kv`] on this model with the same LoRA) as
    /// extra keys/values in every block from the next call on, or stops using a cache.
    pub fn use_reference_kv(&mut self, kv: Option<std::sync::Arc<Krea2RefKv>>) -> Result<()> {
        if let Some(kv) = &kv {
            if kv.fingerprint != self.fingerprint() {
                return Err(Error::invalid_input(
                    "the reference cache was computed with another model or LoRA",
                ));
            }
            if !self.refs.is_empty() {
                return Err(Error::invalid_input(
                    "joint reference latents and an isolated reference cache are exclusive",
                ));
            }
        }
        self.ref_kv = kv;
        Ok(())
    }

    /// What a reference cache depends on besides the references, as far as this model can
    /// tell: config, tuning, dtype, device and the LoRA (name, updates, strength). Callers
    /// that keep caches across model loads must also key them by the weight files' content.
    fn fingerprint(&self) -> String {
        let lora = match &self.lora {
            Some((l, s)) => format!("{}:{}@{s}", l.name, l.updates),
            None => "none".into(),
        };
        format!(
            "{:?}|{:?}|{:?}|{:?}|{lora}",
            self.cfg,
            self.opts.tuning,
            self.opts.dtype,
            self.device.location()
        )
    }

    /// The model's `[out, in]` of a LoRA target (`blocks.3.attn.wq`), from the weight file.
    fn lora_target_shape(&self, target: &str) -> Option<(usize, usize)> {
        let valid = super::lora::targets(
            self.cfg.layers,
            self.cfg.txt_layerwise_blocks,
            self.cfg.txt_refiner_blocks,
        );
        if !valid.iter().any(|t| t == target) {
            return None;
        }
        match self.src.meta(&format!("{target}.weight"))?.shape.as_slice() {
            &[o, i] => Some((o, i)),
            _ => None,
        }
    }

    /// Reads a LoRA file for this model (`alpha` as in [`Krea2Lora::load`]), validating every
    /// update against the model's projections.
    pub fn load_lora(
        &self,
        path: impl AsRef<std::path::Path>,
        alpha: Option<f32>,
    ) -> Result<Krea2Lora> {
        Krea2Lora::load(path, alpha, &|t| self.lora_target_shape(t))
    }

    /// Attaches a LoRA (unmerged side paths on every mapped projection, including the text
    /// fusion blocks loaded during `prepare`) at `strength`, or removes it. Invalidates
    /// reference caches computed before.
    pub fn set_lora(&mut self, lora: Option<(std::sync::Arc<Krea2Lora>, f32)>) -> Result<()> {
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let l = lora.as_ref().map(|(l, s)| (&**l, *s));
            let dt = lora_dtype(&self.device);
            b.attn.set_lora(l, &format!("blocks.{i}"), dt)?;
            b.mlp.set_lora(l, &format!("blocks.{i}"), dt)?;
        }
        // Text fusion blocks are loaded (and get their updates) on demand.
        self.prep = PrepCache {
            layerwise: vec![None; self.cfg.txt_layerwise_blocks],
            refiner: vec![None; self.cfg.txt_refiner_blocks],
            ..Default::default()
        };
        // Only the text-fusion updates are needed later (the f32 CPU copies of the block
        // updates are ~0.43 GB for ReID).
        self.lora = lora.map(|(l, s)| (std::sync::Arc::new(l.only_txtfusion()), s));
        self.ref_kv = None;
        Ok(())
    }

    fn rope_table(
        &self,
        txt_len: usize,
        grid: (usize, usize),
        refs: &[(usize, usize)],
    ) -> Result<RopeTable> {
        let key: RopeKey = [txt_len, grid.0, grid.1]
            .into_iter()
            .chain(refs.iter().flat_map(|&(h, w)| [h, w]))
            .collect();
        let mut cache = self.rope.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, table)) = cache.iter().find(|(k, _)| *k == key) {
            return Ok(table.clone());
        }
        let mut ids = krea2_ids(txt_len, grid.0, grid.1);
        for (i, &(h, w)) in refs.iter().enumerate() {
            for r in 0..h {
                for c in 0..w {
                    ids.push([(i + 1) as f64, r as f64, c as f64]);
                }
            }
        }
        let table = RopeTable::new(
            &ids,
            self.cfg.axes_dim(),
            self.cfg.theta,
            self.opts.dtype,
            &self.device,
        )?;
        if cache.len() >= ROPE_CACHE {
            cache.remove(0);
        }
        cache.push((key, table.clone()));
        Ok(table)
    }

    /// `branch`: which step cache to use (0 conditional, 1 unconditional), `None` for none.
    fn forward_prepared(
        &self,
        p: &Prepared,
        context: &Tensor,
        x: &Tensor,
        step: usize,
        branch: Option<usize>,
    ) -> Result<Tensor> {
        if step >= p.steps {
            return Err(Error::invalid_input(format!(
                "step {step} out of range, prepared {} sigmas",
                p.steps
            )));
        }
        let cfg = &self.cfg;
        let (b, c, h, w) = x.dims4()?;
        let out_dtype = x.dtype();
        let ph = cfg.patch;
        let (img, hp, wp) = self.embed_image(x)?;
        self.tap("img_in", &img);
        let n = hp * wp;

        let batch = |t: &Tensor, what: &str| -> Result<Tensor> {
            match t.dim(0)? {
                tb if tb == b => Ok(t.clone()),
                1 => Ok(t.repeat((b, 1, 1))?),
                tb => Err(Error::invalid_input(format!(
                    "latent batch {b} with {what} batch {tb}"
                ))),
            }
        };
        let lt = context.dim(1)?;
        let ctx = batch(context, "conditioning")?;
        let mut parts = vec![ctx, img];
        let mut grids: &[(usize, usize)] = &[];
        if let Some(r) = &p.refs {
            parts.push(batch(&r.tokens, "reference")?);
            grids = &r.grids;
        }
        let xs = Tensor::cat(&parts, 1)?;
        drop(parts);
        let rope = self.rope_table(lt, (hp, wp), grids)?;
        let mods = p.mods.get(step)?;
        let mods0 = p.refs.as_ref().and_then(|r| r.mods0.as_ref());
        let ref_kv = self.ref_kv.as_deref();
        let run_blocks = |mut xs: Tensor, range: std::ops::Range<usize>| -> Result<Tensor> {
            for i in range {
                let m0 = mods0.map(|m| m.get(i)).transpose()?;
                let zero = m0.as_ref().map(|m| (m, lt + n));
                let io = KvIo {
                    extra: ref_kv.map(|kv| {
                        let (k, v) = &kv.layers[i];
                        (k, v)
                    }),
                    capture: None,
                };
                xs = self.blocks[i].forward(xs, &mods.get(i)?, zero, &rope, cfg.eps, io)?;
                self.tap(&format!("block{i}"), &xs);
            }
            Ok(xs)
        };
        let layers = self.blocks.len();
        let xs = match (self.step_cache, branch) {
            (Some(sc), Some(branch)) if layers > 1 => {
                self.cached_blocks(sc, branch, step, xs, &run_blocks, layers)?
            }
            _ => run_blocks(xs, 0..layers)?,
        };

        let lm = p.last_mods.get(step)?;
        let y = modulate(&xs.narrow(1, lt, n)?, &lm.get(0)?, &lm.get(1)?, cfg.eps)?;
        drop(xs);
        let y = ops::linear(&self.last, &y)?;
        self.tap("last", &y);
        let y = y
            .reshape((b, hp, wp, c, ph, ph))?
            .permute((0, 3, 1, 4, 2, 5))?
            .contiguous()?
            .reshape((b, c, hp * ph, wp * ph))?;
        let y = match (hp * ph == h, wp * ph == w) {
            (true, true) => y,
            _ => y.narrow(2, 0, h)?.narrow(3, 0, w)?.contiguous()?,
        };
        self.tap("out", &y);
        Ok(y.to_dtype(out_dtype)?)
    }

    /// The blocks with first-block caching: block 0 always runs; if its residual changed by
    /// less than the threshold since the last fully computed step (and the guards allow it),
    /// the residual of blocks 1.. from that step is added instead of running them.
    fn cached_blocks(
        &self,
        sc: StepCache,
        branch: usize,
        step: usize,
        xs: Tensor,
        run_blocks: &dyn Fn(Tensor, std::ops::Range<usize>) -> Result<Tensor>,
        layers: usize,
    ) -> Result<Tensor> {
        let mut caches = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let c = &mut caches[branch];
        // A new trajectory (next image of a batch) or a different sequence: start over.
        if c.last_step.is_some_and(|l| step <= l) || c.shape.as_slice() != xs.dims() {
            c.reset(xs.dims());
        }
        c.last_step = Some(step);
        // The block updates the residual stream in place, so keep the input.
        let input = xs.force_contiguous()?;
        let first = run_blocks(xs, 0..1)?;
        let residual = (&first - &input)?;
        drop(input);
        let change = match &c.first_residual {
            Some(prev) => {
                // In f32 (the stored residual may be f16).
                let prev = prev.to_dtype(DType::F32)?;
                let cur = residual.to_dtype(DType::F32)?;
                let d = (&cur - &prev)?.abs()?.mean_all()?;
                let n = prev.abs()?.mean_all()?;
                Some(d.to_scalar::<f32>()? / n.to_scalar::<f32>()?.max(f32::MIN_POSITIVE))
            }
            None => None,
        };
        if let (Some(ch), 0) = (change, branch) {
            c.changes.push((step, ch));
        }
        let reuse = change.is_some_and(|ch| ch < sc.threshold)
            && step >= sc.warmup_steps
            && c.consecutive < sc.max_consecutive
            && c.tail.is_some();
        tracing::debug!(
            "step cache: branch {branch} step {step}: first-block change {change:?}, {}",
            if reuse { "reusing" } else { "computing" }
        );
        if reuse {
            c.consecutive += 1;
            if branch == 0 {
                c.skipped.push(step);
            }
            let tail = c.tail.as_ref().expect("checked above");
            let tail = tail.to_dtype(first.dtype())?;
            return Ok((first + tail)?);
        }
        c.consecutive = 0;
        let start = first.force_contiguous()?;
        let out = run_blocks(first, 1..layers)?;
        // Stored in f16 on Metal (residual stream values stay within ~1.5e4 for Krea2).
        let store = match out.device().is_metal() {
            true => DType::F16,
            false => out.dtype(),
        };
        c.tail = Some((&out - &start)?.to_dtype(store)?);
        c.first_residual = Some(residual.to_dtype(store)?);
        Ok(out)
    }

    fn prepared(&self) -> Result<&Prepared> {
        self.prepared
            .as_ref()
            .ok_or_else(|| Error::invalid_input("velocity before prepare"))
    }

    fn finish_prepare(&mut self, prepared: Result<Prepared>) -> Result<()> {
        *self.cache.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        self.prepared = Some(prepared?);
        if !self.opts.retain_prep_weights {
            // Release the dropped prep weights from the Metal buffer pool, and their host
            // read buffers from the allocator's cache.
            self.device.synchronize()?;
            super::load::release_staging();
        }
        Ok(())
    }
}

impl Denoiser for Krea2Dit {
    fn prepare(&mut self, cond: &Cond, sigmas: &[f64]) -> Result<()> {
        self.prepared = None;
        let p = self.prepare_inner(cond, None, sigmas);
        self.finish_prepare(p)
    }

    fn velocity(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let p = self.prepared()?;
        self.forward_prepared(p, &p.context, x, step, Some(0))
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
        self.forward_prepared(p, u, x, step, Some(1))
    }

    fn prefill_references(&mut self, latents: &[Tensor]) -> Result<crate::RefKv> {
        let kv = std::sync::Arc::new(self.prefill_reference_kv(latents)?);
        let bytes = kv.held_bytes();
        Ok(crate::RefKv::new(kv, bytes))
    }

    fn set_reference_kv(&mut self, kv: Option<crate::RefKv>) -> Result<()> {
        let kv = match kv {
            Some(kv) => Some(
                kv.downcast_ref::<std::sync::Arc<Krea2RefKv>>()
                    .ok_or_else(|| {
                        Error::invalid_input("the reference K/V is not from a Krea 2 model")
                    })?
                    .clone(),
            ),
            None => None,
        };
        self.use_reference_kv(kv)
    }

    fn set_step_cache(&mut self, cache: Option<StepCache>) -> Result<()> {
        if let Some(c) = cache
            && (c.threshold.is_nan() || c.threshold < 0.0)
        {
            return Err(Error::invalid_input("step cache threshold must be >= 0"));
        }
        self.step_cache = cache;
        Ok(())
    }

    fn skipped_steps(&self) -> Vec<usize> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())[0]
            .skipped
            .clone()
    }

    fn step_cache_changes(&self) -> Vec<(usize, f32)> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())[0]
            .changes
            .clone()
    }

    fn set_reference_latents(&mut self, refs: &[Tensor], method: RefMethod) -> Result<()> {
        if !refs.is_empty() && self.ref_kv.is_some() {
            return Err(Error::invalid_input(
                "joint reference latents and an isolated reference cache are exclusive",
            ));
        }
        for r in refs {
            let (_, c, _, _) = r.dims4()?;
            if c != self.cfg.channels {
                return Err(Error::invalid_input(format!(
                    "reference latent has {c} channels, krea2 expects {}",
                    self.cfg.channels
                )));
            }
        }
        self.refs = refs
            .iter()
            .map(|r| r.to_device(&self.device))
            .collect::<candle_core::Result<_>>()?;
        self.ref_method = method;
        self.prepared = None;
        Ok(())
    }
}

/// Pads `[B, C, H, W]` at the bottom/right to a multiple of `patch`, wrapping around like
/// `F.pad(mode="circular")` (Comfy's `pad_to_patch_size`).
fn pad_circular(x: &Tensor, patch: usize) -> Result<Tensor> {
    let mut x = x.clone();
    for dim in [2, 3] {
        let len = x.dim(dim)?;
        let pad = (patch - len % patch) % patch;
        if pad > 0 {
            x = Tensor::cat(&[&x, &x.narrow(dim, 0, pad)?], dim)?;
        }
    }
    contiguous(&x)
}

/// Flux `timestep_embedding(sigma, dim, time_factor=1000)`, `[cos, sin]`, in f32 like Comfy.
pub fn timestep_embedding(sigmas: &[f64], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let log_period = -(10000f64.ln()) as f32;
    let freqs: Vec<f32> = (0..half)
        .map(|k| (log_period * k as f32 / half as f32).exp())
        .collect();
    let mut out = Vec::with_capacity(sigmas.len() * dim);
    for &s in sigmas {
        let t = 1000f32 * s as f32;
        out.extend(freqs.iter().map(|f| (t * f).cos()));
        out.extend(freqs.iter().map(|f| (t * f).sin()));
        out.extend(std::iter::repeat_n(0.0, dim % 2));
    }
    out
}

/// Access to single blocks, for benchmarks. Not a stable API.
#[doc(hidden)]
pub mod bench {
    use super::*;

    /// One single-stream block.
    pub struct BenchBlock(Block);

    impl BenchBlock {
        /// Loads `blocks.{index}` from `src` (names without prefix).
        pub fn load(
            src: &dyn WeightSource,
            index: usize,
            cfg: &Krea2DitConfig,
            tuning: Tuning,
            device: &Device,
        ) -> Result<Self> {
            Ok(Self(Block::load(
                src,
                &format!("blocks.{index}"),
                cfg,
                tuning,
                device,
            )?))
        }

        /// Attaches the updates of `blocks.{index}` of `lora` (or removes them).
        pub fn set_lora(
            &mut self,
            lora: Option<(&Krea2Lora, f32)>,
            index: usize,
            device: &Device,
        ) -> Result<()> {
            let p = format!("blocks.{index}");
            self.0.attn.set_lora(lora, &p, lora_dtype(device))?;
            self.0.mlp.set_lora(lora, &p, lora_dtype(device))
        }

        /// `x` `[B, L, F]`, `mods` `[6, F]` (alpha/shift/gate rows, see `prepare`).
        pub fn forward(
            &self,
            x: &Tensor,
            mods: &Tensor,
            rope: &RopeTable,
            eps: f64,
        ) -> Result<Tensor> {
            self.0
                .forward(x.clone(), mods, None, rope, eps, KvIo::default())
        }
    }
}
