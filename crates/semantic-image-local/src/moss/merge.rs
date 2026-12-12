//! Merging a LoRA side path into a DiT linear at load: `W' = W + dW` with `dW = B A`, so the
//! steps run at the base model's speed and the side path's factors are freed.
//!
//! **Why the requantization is dithered.** The stored weights are already quantized, so each
//! value sits on its block's grid. A distilled ("turbo") LoRA's update is small, typically
//! below half a Q8_0 step, so rounding `W + dW` to the nearest grid point snaps almost every
//! value back to `W`: most of the update vanishes (on MOSS-Image this left 0.6-0.7 of the
//! LoRA's effect missing). Rounding with a deterministic dither (`floor(v / d + u)`, `u`
//! uniform in `[0, 1)` from a hash of the element index) is unbiased, so the update survives
//! in expectation; the price is one extra rounding of noise of the size of the format's own
//! quantization error. [`MergeTo::Dense`] avoids that noise at the cost of memory.
//!
//! Layouts:
//! - f16-unpacked Q8_0/Q4_0 weights on Metal ([`DitLinear::Q8F16`]/[`DitLinear::Q4F16`]):
//!   per slab of rows, `dW` is one f16 GEMM and a kernel requantizes the blocks in place.
//! - Q8_0/Q4_0 weights in candle's format (the CPU): the same per-slab loop on the raw blocks,
//!   with the same arithmetic and dither on the host.
//! - Dense weights: added.

use std::borrow::Cow;
use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Tensor};

use super::lora::SideLinear;
use crate::dit::load::DitLinear;
use crate::weights::Linear;
use crate::{Error, Result};

/// Where a merged weight goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeTo {
    /// Requantized (dithered) to the stored block format: no extra memory.
    Stored,
    /// A dense weight in the update's dtype (f16 on Metal, f32 on the CPU): exact up to that
    /// dtype, but twice the memory of Q8_0 on Metal.
    Dense,
}

/// The update elements per merge slab (16 MiB of f16).
const SLAB_ELEMS: usize = 8 << 20;

/// The update `dW` of the stored rows `start..start + rows` of a linear whose stored row `i`
/// is the original row `perm[i]` (identity without `perm`): `[rows, in]`, or `None` if no
/// update reaches them. Runs of consecutive original rows are computed together.
fn stored_delta(
    side: &SideLinear,
    perm: Option<&[usize]>,
    start: usize,
    rows: usize,
) -> Result<Option<Tensor>> {
    let orig = |i: usize| perm.map_or(i, |p| p[i]);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for i in start..start + rows {
        match runs.last_mut() {
            Some((o, n)) if *o + *n == orig(i) => *n += 1,
            _ => runs.push((orig(i), 1)),
        }
    }
    let mut parts = Vec::with_capacity(runs.len());
    let mut any = false;
    for &(o, n) in &runs {
        let d = side.weight_delta(o, n)?;
        any |= d.is_some();
        parts.push((d, n));
    }
    if !any {
        return Ok(None);
    }
    let parts = parts
        .into_iter()
        .map(|(d, n)| match d {
            Some(d) => Ok(d),
            None => side.zero_rows(n),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(match parts.len() {
        1 => parts.into_iter().next().expect("one part"),
        _ => Tensor::cat(&parts, 0)?,
    }))
}

/// Calls `f(start, rows, dW)` for each slab of stored rows that an update reaches.
fn for_slabs(
    side: &SideLinear,
    perm: Option<&[usize]>,
    (n, k): (usize, usize),
    mut f: impl FnMut(usize, usize, Tensor) -> Result<()>,
) -> Result<()> {
    let slab = (SLAB_ELEMS / k).max(1);
    for start in (0..n).step_by(slab) {
        let rows = slab.min(n - start);
        if let Some(d) = stored_delta(side, perm, start, rows)? {
            f(start, rows, d)?;
        }
    }
    Ok(())
}

/// Merges `side` into `lin`, whose stored row `i` is the original row `perm[i]`.
pub fn merge(
    lin: DitLinear,
    side: &SideLinear,
    perm: Option<&[usize]>,
    to: MergeTo,
) -> Result<DitLinear> {
    let (n, k) = lin.dims()?;
    if side.in_dim()? != k {
        return Err(Error::config(format!(
            "LoRA merge: update input dim {} for a [{n}, {k}] weight",
            side.in_dim()?
        )));
    }
    if to == MergeTo::Dense {
        return merge_dense(lin, side, perm);
    }
    match lin {
        #[cfg(feature = "metal")]
        DitLinear::Q8F16 { .. } | DitLinear::Q4F16 { .. } => {
            let (raw, q8) = match &lin {
                DitLinear::Q8F16 { raw, .. } => (raw, true),
                DitLinear::Q4F16 { raw, .. } => (raw, false),
                DitLinear::Candle(_) => unreachable!("matched above"),
            };
            let row_bytes = k / 32 * if q8 { 34 } else { 18 };
            for_slabs(side, perm, (n, k), |start, rows, d| {
                let view = raw.narrow(0, start * row_bytes, rows * row_bytes)?;
                let first_block = (start * k / 32) as u32;
                Ok(super::metal::merge_quant(&view, &d, q8, first_block)?)
            })?;
            Ok(lin)
        }
        DitLinear::Candle(Linear::Quant(QMatMul::QTensor(q), bias)) => {
            let q8 = match q.dtype() {
                GgmlDType::Q8_0 => true,
                GgmlDType::Q4_0 => false,
                dt => {
                    return Err(Error::unsupported(format!(
                        "merging a LoRA into {dt:?} weights (Q8_0 and Q4_0 only)"
                    )));
                }
            };
            let dev = q.device();
            let mut bytes = q.data()?.into_owned();
            let row_bytes = k / 32 * if q8 { 34 } else { 18 };
            for_slabs(side, perm, (n, k), |start, rows, d| {
                let d: Vec<f32> = d.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                let blocks = &mut bytes[start * row_bytes..(start + rows) * row_bytes];
                merge_blocks(blocks, &d, q8, (start * k / 32) as u32);
                Ok(())
            })?;
            let dtype = q.dtype();
            let storage = QStorage::from_data(Cow::Owned(bytes), &dev, dtype)?;
            let merged = QTensor::new(storage, (n, k))?;
            Ok(DitLinear::Candle(Linear::Quant(
                QMatMul::QTensor(Arc::new(merged)),
                bias,
            )))
        }
        lin @ DitLinear::Candle(Linear::Dense(..)) => merge_dense(lin, side, perm),
        lin => Err(Error::unsupported(format!(
            "merging a LoRA into this linear layer ({:?})",
            lin.dims()
        ))),
    }
}

/// [`MergeTo::Dense`]: the weight dequantized (per slab on Metal), plus the update, as a dense
/// weight in the update's dtype.
fn merge_dense(lin: DitLinear, side: &SideLinear, perm: Option<&[usize]>) -> Result<DitLinear> {
    let (n, k) = lin.dims()?;
    let dt = side.zero_rows(0)?.dtype();
    let (w, bias) = match lin {
        DitLinear::Candle(Linear::Dense(w, b)) => (w, b),
        DitLinear::Candle(Linear::Quant(q, b)) => {
            let w = match q {
                QMatMul::QTensor(t) => t.dequantize(&t.device())?,
                QMatMul::Tensor(t) | QMatMul::TensorF16(t) => t,
            };
            (w, b)
        }
        lin => {
            // f16-unpacked blocks: unpack per slab (they have no bias).
            let slab = (SLAB_ELEMS / k).max(1);
            let parts = (0..n)
                .step_by(slab)
                .map(|s| lin.weight_slab(s, slab.min(n - s)))
                .collect::<Result<Vec<_>>>()?;
            (Tensor::cat(&parts, 0)?, None)
        }
    };
    let w = w.to_dtype(dt)?;
    for_slabs(side, perm, (n, k), |start, rows, d| {
        let part = (w.narrow(0, start, rows)? + d.to_device(w.device())?.to_dtype(dt)?)?;
        Ok(w.slice_set(&part, 0, start)?)
    })?;
    Ok(DitLinear::Candle(Linear::Dense(w, bias)))
}

/// A uniform value in `[0, 1)` from an element index (a 32-bit integer hash; the Metal kernel
/// computes the same).
pub fn dither(index: u32) -> f32 {
    let mut h = index.wrapping_mul(0x9E37_79B9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// `blocks += delta` with dithered requantization (see the module docs), on raw Q8_0 (`q8`)
/// or Q4_0 blocks; `delta` holds 32 values per block; `first` is the index of the first block
/// within its weight (the dither's element index is `(first + i) * 32 + j`).
pub fn merge_blocks(blocks: &mut [u8], delta: &[f32], q8: bool, first: u32) {
    let size = if q8 { 34 } else { 18 };
    for (i, b) in blocks.chunks_exact_mut(size).enumerate() {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dl = &delta[i * 32..i * 32 + 32];
        let mut v = [0f32; 32];
        for j in 0..32 {
            let q = match q8 {
                true => b[2 + j] as i8 as f32,
                false => {
                    let byte = b[2 + j % 16];
                    let nib = if j < 16 { byte & 0xF } else { byte >> 4 };
                    nib as f32 - 8.0
                }
            };
            v[j] = q * d + dl[j];
        }
        let base = (first + i as u32).wrapping_mul(32);
        let r = |j: usize| dither(base.wrapping_add(j as u32));
        if q8 {
            let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            let nd = amax / 127.0;
            let id = if nd != 0.0 { 1.0 / nd } else { 0.0 };
            b[..2].copy_from_slice(&half::f16::from_f32(nd).to_le_bytes());
            for j in 0..32 {
                let q = (v[j] * id + r(j)).floor().clamp(-127.0, 127.0);
                b[2 + j] = q as i8 as u8;
            }
        } else {
            let (mut amax, mut mx) = (0f32, 0f32);
            for &x in &v {
                if x.abs() > amax {
                    amax = x.abs();
                    mx = x;
                }
            }
            let nd = mx / -8.0;
            let id = if nd != 0.0 { 1.0 / nd } else { 0.0 };
            b[..2].copy_from_slice(&half::f16::from_f32(nd).to_le_bytes());
            let q = |j: usize| (v[j] * id + 8.0 + r(j)).floor().clamp(0.0, 15.0) as u8;
            for j in 0..16 {
                b[2 + j] = q(j) | (q(j + 16) << 4);
            }
        }
    }
}

/// [`merge_blocks`] for tests of the Metal kernel: merges `delta` (f32 `[rows, k]`) into a
/// copy of raw blocks.
pub fn merged_blocks(blocks: &[u8], delta: &Tensor, q8: bool, first: u32) -> Result<Vec<u8>> {
    let d: Vec<f32> = delta
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1()?;
    let mut out = blocks.to_vec();
    merge_blocks(&mut out, &d, q8, first);
    Ok(out)
}
