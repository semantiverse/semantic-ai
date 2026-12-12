//! The MOSS-Image DiT's elementwise and normalisation ops: one fused Metal kernel each
//! ([`super::metal`]), candle ops elsewhere.

use candle_core::{D, DType, Tensor};

use crate::Result;

/// Whether the fused Metal kernels apply to `x`.
#[cfg(feature = "metal")]
fn fused(x: &Tensor) -> bool {
    super::metal::applies(x)
}

/// `rms_norm(x) * alpha + shift` over the last dim, from the f32 stream `x` to `out` (the GEMM
/// operand dtype). `alpha` folds the norm weight and the modulation's `1 + scale`; `alpha` and
/// `shift` are f32 `[D]`.
pub fn modulate(
    x: &Tensor,
    alpha: &Tensor,
    shift: &Tensor,
    eps: f64,
    out: DType,
) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(x) && x.dtype() == DType::F32 && matches!(out, DType::F32 | DType::F16) {
        return Ok(super::metal::modulate(x, alpha, shift, eps, out)?);
    }
    let y = crate::dit::ops::modulate(x, alpha, shift, eps)?;
    Ok(y.to_dtype(out)?)
}

/// `x + gate * y` for the f32 stream `x` (updated in place on Metal, so it must not be shared
/// with tensors that still need the old values), `gate` f32 `[D]` and a branch output `y` in
/// any float dtype.
pub fn add_gated(x: Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(&x) && x.dtype() == DType::F32 && x.is_contiguous() && fused(y) {
        super::metal::add_gated(&x, gate, y)?;
        return Ok(x);
    }
    Ok((x + y.to_dtype(DType::F32)?.broadcast_mul(gate)?)?)
}

/// SiTU (soft-capped gated unit) on the fused `ffn_up_gate` output `gu` `[.., 2H]` (first half
/// `hidden`, second half `gate`), **without its constant factor 100**:
/// `tanh(gate / 4) * sigmoid(gate) * tanh(hidden / 25)`. The model's
/// `situ = (4 tanh(g/4) sigmoid(g)) (25 tanh(h/25))` is 100 times this; the factor goes onto
/// the residual gate (as ComfyUI does), which keeps the f16 branch output 100x away from
/// overflow. Computed in f32; output in the dtype of `gu`.
pub fn situ_unit(gu: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(gu) {
        return Ok(super::metal::situ(gu)?);
    }
    let dt = gu.dtype();
    let gu = gu.to_dtype(DType::F32)?;
    let h = gu.dim(D::Minus1)? / 2;
    let hidden = gu.narrow(D::Minus1, 0, h)?;
    let gate = gu.narrow(D::Minus1, h, h)?;
    let g = ((&gate / 4.0)?.tanh()? * candle_nn::ops::sigmoid(&gate)?)?;
    Ok((g * (hidden / 25.0)?.tanh()?)?.to_dtype(dt)?)
}

/// The factor [`situ_unit`] leaves out.
pub const SITU_SCALE: f64 = 100.0;
