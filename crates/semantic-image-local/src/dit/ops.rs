//! The hot elementwise and normalisation ops of the DiT, each behind one function so a fused
//! Metal kernel (plan §3 (a), §12) can replace it without touching the model code.
//!
//! All take and return tensors in the activation dtype. Inputs that come straight from a
//! linear layer are contiguous; the functions do not add copies of their own except where the
//! candle kernel requires contiguous input.

use candle_core::{D, DType, Tensor};

use super::load::DitLinear;
use crate::Result;

/// Whether the fused Metal kernel applies to `x`.
#[cfg(feature = "metal")]
fn fused(x: &Tensor) -> bool {
    super::metal::applies(x)
}

macro_rules! metal_or {
    ($x:expr, $metal:expr, $fallback:expr) => {{
        #[cfg(feature = "metal")]
        if fused($x) {
            return Ok($metal?);
        }
        $fallback
    }};
}

/// `x` if contiguous, else a contiguous copy.
pub fn contiguous(x: &Tensor) -> Result<Tensor> {
    Ok(if x.is_contiguous() {
        x.clone()
    } else {
        x.contiguous()?
    })
}

/// `rms_norm(x) * alpha` over the last dim. `alpha` already includes the `1 +` of the
/// zero-centered scale (and, for modulated norms, the `1 + scale` of the modulation).
pub fn rms_norm(x: &Tensor, alpha: &Tensor, eps: f64) -> Result<Tensor> {
    metal_or!(x, super::metal::modulate(x, alpha, None, eps), ());
    Ok(candle_nn::ops::rms_norm(
        &contiguous(x)?,
        alpha,
        eps as f32,
    )?)
}

/// AdaLN modulation folded into one norm: `(1 + mscale) * rms_norm(x) * (1 + nscale) + shift`,
/// with `alpha = (1 + mscale) * (1 + nscale)` precomputed per step.
pub fn modulate(x: &Tensor, alpha: &Tensor, shift: &Tensor, eps: f64) -> Result<Tensor> {
    metal_or!(x, super::metal::modulate(x, alpha, Some(shift), eps), ());
    Ok(rms_norm(x, alpha, eps)?.broadcast_add(shift)?)
}

/// `x + gate * y`, `gate` broadcast over the leading dims.
pub fn gated_residual(x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    metal_or!(x, super::metal::gated_residual(x, gate, y), ());
    Ok((x + y.broadcast_mul(gate)?)?)
}

/// Per-head QK-norm then rope on `x` `[B, L, H, D]`, output in `out` (f16 for f16
/// attention). `alpha` is f32. One fused kernel on Metal.
pub fn qk_norm_rope(
    x: &Tensor,
    alpha: &Tensor,
    rope: Option<&super::rope::RopeTable>,
    eps: f64,
    out: DType,
) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(x) && matches!(out, DType::F32 | DType::F16) {
        return Ok(super::metal::qk_norm_rope(
            x,
            alpha,
            rope.map(|r| &r.cos_sin),
            eps,
            out,
        )?);
    }
    let y = rms_norm(x, &alpha.to_dtype(x.dtype())?, eps)?;
    let y = match rope {
        Some(r) => r.apply(&y)?,
        None => y,
    };
    Ok(y.to_dtype(out)?)
}

/// `x + gate * y`, in place in `x`'s storage on Metal (saving an activation-sized buffer).
/// `x` must not be shared with tensors that still need the old values.
pub fn add_gated(x: Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(&x) && x.is_contiguous() && x.dtype() == y.dtype() && x.dtype() == gate.dtype() {
        super::metal::gated_residual_inplace(&x, gate, y)?;
        return Ok(x);
    }
    gated_residual(&x, gate, y)
}

/// `x + y`.
pub fn residual(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    Ok((x + y)?)
}

/// The attention output gate: `o * sigmoid(g)`, with `o` the attention result `[B, H, L, D]`
/// and `g` the gate projection `[B, L, H * D]`. Returns `[B, L, H * D]`, contiguous; the
/// transpose of `o` is folded into the multiply.
pub fn gate_heads(o: &Tensor, g: &Tensor) -> Result<Tensor> {
    metal_or!(o, super::metal::gate_heads(o, g), ());
    let (b, h, l, d) = o.dims4()?;
    let g = candle_nn::ops::sigmoid(g)?.reshape((b, l, h, d))?;
    Ok((o.transpose(1, 2)? * g)?.reshape((b, l, h * d))?)
}

/// SwiGLU on the fused gate/up projection `[.., 2 * hidden]`: `silu(gate) * up`.
pub fn swiglu(gate_up: &Tensor) -> Result<Tensor> {
    metal_or!(gate_up, super::metal::swiglu(gate_up), ());
    let hidden = gate_up.dim(D::Minus1)? / 2;
    let gate = gate_up.narrow(D::Minus1, 0, hidden)?;
    let up = gate_up.narrow(D::Minus1, hidden, hidden)?;
    Ok((gate.silu()? * up)?)
}

/// `gelu` with the tanh approximation.
pub fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu()?)
}

/// A linear layer in the activation dtype of `x`.
pub fn linear(layer: &DitLinear, x: &Tensor) -> Result<Tensor> {
    layer.forward(x)
}

/// A linear layer whose output stays in the layer's natural dtype (f16 for the f16 GEMM path),
/// for consumers that take either dtype: saves the f16 -> f32 -> f16 round trip.
pub fn linear_native(layer: &DitLinear, x: &Tensor) -> Result<Tensor> {
    layer.forward_native(x)
}

/// A linear layer with output in `dtype`.
pub fn linear_to(layer: &DitLinear, x: &Tensor, dtype: DType) -> Result<Tensor> {
    Ok(layer.forward_native(x)?.to_dtype(dtype)?)
}

/// [`modulate`] with tokens from `split` on taking the modulation `alpha0`/`shift0` (reference
/// tokens with the t = 0 modulation).
pub fn modulate_split(
    x: &Tensor,
    (alpha, shift): (&Tensor, &Tensor),
    (alpha0, shift0): (&Tensor, &Tensor),
    split: usize,
    eps: f64,
) -> Result<Tensor> {
    let l = x.dim(1)?;
    let a = modulate(&x.narrow(1, 0, split)?, alpha, shift, eps)?;
    let b = modulate(&x.narrow(1, split, l - split)?, alpha0, shift0, eps)?;
    Ok(Tensor::cat(&[a, b], 1)?)
}

/// [`gated_residual`] with tokens from `split` on gated by `gate0`.
pub fn gated_residual_split(
    x: &Tensor,
    gate: &Tensor,
    gate0: &Tensor,
    y: &Tensor,
    split: usize,
) -> Result<Tensor> {
    let l = y.dim(1)?;
    let a = y.narrow(1, 0, split)?.broadcast_mul(gate)?;
    let b = y.narrow(1, split, l - split)?.broadcast_mul(gate0)?;
    Ok((x + Tensor::cat(&[a, b], 1)?)?)
}

/// Speed/memory choices of the DiT on Metal (on the CPU only the MLP tiling applies).
///
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tuning {
    /// Run the MLP over at most this many tokens at a time (0: whole sequence). Row-local,
    /// so exact; it bounds the `[tokens, hidden]` intermediate (2304: two balanced passes at
    /// 1024², 128 MiB f16).
    pub mlp_chunk: usize,
    /// Tile the MLP by weight slabs (each Q4_0 slab unpacked once per pass of up to
    /// `mlp_chunk` tokens) instead of by token chunks (each weight unpacked once per chunk).
    /// Applies to f16-unpacked Q4_0 and dense weights.
    pub mlp_slabs: bool,
    /// Rows per MLP weight slab (0: the largest power of two within 64 MiB of f16). For tests.
    pub mlp_slab_rows: usize,
    /// Attention in f16 on Metal (~1.7x faster SDPA) for the blocks whose qk-norm scales
    /// allow it, see [`Self::attn_f16_max_qk`].
    pub attn_f16: bool,
    /// f16 attention only where `max_d |(1 + qscale_d)(1 + kscale_d)|` is at most this. The
    /// rounding error of a logit grows with this product: Krea2's block 0 has 2788 (one
    /// dimension with scale ~53 in q and k), block 26 has 29, all others are <= 4.6. All-f16
    /// attention costs 5e-2 rel L2 at the output vs ComfyUI, mostly from block 0.
    pub attn_f16_max_qk: f32,
    /// Q4_0 linears as unpack-to-f16 + dense f16 GEMM on Metal (~10% faster than candle's
    /// Q4_0 x f32 kernel; f16 GEMM output; 1.5e-4 rel L2 vs ComfyUI after two blocks).
    pub gemm_f16: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            mlp_chunk: 2304,
            mlp_slabs: true,
            mlp_slab_rows: 0,
            attn_f16: true,
            attn_f16_max_qk: 16.0,
            gemm_f16: true,
        }
    }
}

impl Tuning {
    /// For the prompt/timestep-only path (run once): exact f32 everywhere.
    pub fn exact() -> Self {
        Self {
            mlp_chunk: 1024,
            mlp_slabs: false,
            mlp_slab_rows: 0,
            attn_f16: false,
            attn_f16_max_qk: 0.0,
            gemm_f16: false,
        }
    }
}

/// Memory tracing for debugging: when set, [`memtrace`] prints the Metal allocated size.
pub static MEMTRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Prints the Metal allocated size at `label` if [`MEMTRACE`] is set.
pub fn memtrace(t: &Tensor, label: &str) {
    if !MEMTRACE.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    #[cfg(feature = "metal")]
    if let candle_core::Device::Metal(m) = t.device() {
        let size = m.device().current_allocated_size();
        eprintln!("memtrace {label:<16} {:8.1} MB", size as f64 / 1e6);
    }
    let _ = (t, label);
}
