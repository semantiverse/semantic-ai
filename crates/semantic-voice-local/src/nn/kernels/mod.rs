//! CPU kernels for the shapes of streaming inference, where candle's generic paths are
//! dominated by overheads: single-row products on every core, attention over a cache without
//! materializing masks, the data movement of streaming convolutions, and vectorized
//! activations.
//!
//! Every kernel computes in f32 what the candle operations it replaces compute, up to the
//! order of the floating-point operations. The arithmetic is in
//! [`semantic_voice_core::kernels`], shared with the burn implementation; this module adapts
//! it to candle's custom operations. Each entry point falls back to candle (or returns
//! `None` for the caller to) off the CPU or for other dtypes.

mod activation;
mod attention;
mod conv;
mod matvec;

pub use activation::Activation;
pub use attention::attention;
pub use conv::{im2col, overlap_add};
pub use matvec::matvec;

use candle_core::{CpuStorage, Layout, Result, Tensor};

fn is_cpu_f32(tensor: &Tensor) -> bool {
    tensor.device().is_cpu() && tensor.dtype() == candle_core::DType::F32
}

fn contiguous<'a>(storage: &'a CpuStorage, layout: &Layout, what: &str) -> Result<&'a [f32]> {
    match (storage, layout.contiguous_offsets()) {
        (CpuStorage::F32(data), Some((start, end))) => Ok(&data[start..end]),
        _ => candle_core::bail!("{what} must be contiguous f32"),
    }
}

#[cfg(test)]
fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar()
        .unwrap()
}
