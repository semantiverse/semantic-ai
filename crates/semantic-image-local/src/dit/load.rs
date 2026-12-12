//! Loading linear layers with their output rows concatenated (fused projections) or permuted
//! (rope layout), exactly, on quantized as well as dense weights.
//!
//! Block-quantized rows are independent (blocks run along the input dim), so concatenating or
//! permuting rows moves whole byte ranges and changes no value.

use std::borrow::Cow;

use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::{DType, Device, Tensor};

use crate::weights::{Linear, WeightSource};
use crate::{Error, Result};

/// A dense weight `{name}.weight` as f32, scaled by `{name}.weight_scale` if present (Comfy's
/// "fp8_scaled" safetensors).
fn dense_weight(src: &dyn WeightSource, name: &str, device: &Device) -> Result<Tensor> {
    let w = param_rows(src, &format!("{name}.weight"), device)?;
    let scale = format!("{name}.weight_scale");
    Ok(match src.contains(&scale) {
        true => w.broadcast_mul(&param(src, &scale, device)?)?,
        false => w,
    })
}

fn bias(src: &dyn WeightSource, name: &str, device: &Device) -> Result<Option<Tensor>> {
    let b = format!("{name}.bias");
    src.contains(&b).then(|| param(src, &b, device)).transpose()
}

/// A linear layer of the DiT: candle's [`Linear`], or (Metal, opt-in) Q4_0 or Q8_0 weights kept
/// as raw bytes, unpacked to f16 per call into a pooled scratch buffer and multiplied with
/// candle's dense f16 GEMM.
#[derive(Debug, Clone)]
pub enum DitLinear {
    Candle(Linear),
    Q4F16 {
        /// The Q4_0 blocks, U8 `[n * k / 32 * 18]`.
        raw: Tensor,
        n: usize,
        k: usize,
        bias: Option<Tensor>,
    },
    Q8F16 {
        /// The Q8_0 blocks, U8 `[n * k / 32 * 34]`.
        raw: Tensor,
        n: usize,
        k: usize,
        bias: Option<Tensor>,
    },
}

/// The block formats [`DitLinear`] unpacks to f16 on Metal.
fn unpacks_to_f16(dtype: &str) -> bool {
    matches!(dtype, "Q4_0" | "Q8_0")
}

/// Rows per weight slab of a layer with input dim `k`: the largest power of two whose f16
/// slab fits [`UNPACK_ELEMS`] (64 MiB).
pub fn slab_rows(k: usize) -> usize {
    let rows = ((32usize << 20) / k.max(1)).max(1);
    1 << rows.ilog2()
}

/// Whether [`linear_rows`] with these arguments yields a layer that supports
/// [`DitLinear::weight_slab`]: Q4_0 or Q8_0 on Metal with `gemm_f16`, or dense weights.
pub fn slabbable(src: &dyn WeightSource, names: &[&str], gemm_f16: bool, device: &Device) -> bool {
    let metas: Vec<_> = names
        .iter()
        .filter_map(|n| src.meta(&format!("{n}.weight")))
        .collect();
    if metas.len() != names.len() {
        return false;
    }
    let quantized = names
        .iter()
        .any(|n| src.is_quantized(&format!("{n}.weight")));
    let q4f16 = gemm_f16
        && cfg!(feature = "metal")
        && device.is_metal()
        && metas.iter().all(|m| unpacks_to_f16(&m.dtype))
        && metas.iter().all(|m| m.dtype == metas[0].dtype);
    !quantized || q4f16
}

impl DitLinear {
    /// `(out, in)` features.
    pub fn dims(&self) -> Result<(usize, usize)> {
        match self {
            Self::Candle(Linear::Dense(w, _)) => Ok(w.dims2()?),
            Self::Candle(Linear::Quant(q, _)) => match q {
                candle_core::quantized::QMatMul::QTensor(t) => Ok(t.shape().dims2()?),
                candle_core::quantized::QMatMul::Tensor(t)
                | candle_core::quantized::QMatMul::TensorF16(t) => Ok(t.dims2()?),
            },
            Self::Q4F16 { n, k, .. } | Self::Q8F16 { n, k, .. } => Ok((*n, *k)),
        }
    }

    /// Whether [`Self::weight_slab`] works (no bias; dense or f16-unpacked Q4_0/Q8_0).
    pub fn has_slabs(&self) -> bool {
        matches!(
            self,
            Self::Candle(Linear::Dense(_, None))
                | Self::Q4F16 { bias: None, .. }
                | Self::Q8F16 { bias: None, .. }
        )
    }

    /// The raw blocks, `(n, k)`, the bias and whether the format is Q8_0 (else Q4_0), of an
    /// f16-unpacked layer.
    #[cfg(feature = "metal")]
    fn packed(&self) -> Option<(&Tensor, usize, usize, &Option<Tensor>, bool)> {
        match self {
            Self::Q4F16 { raw, n, k, bias } => Some((raw, *n, *k, bias, false)),
            Self::Q8F16 { raw, n, k, bias } => Some((raw, *n, *k, bias, true)),
            Self::Candle(_) => None,
        }
    }

    /// Weight rows `start..start + rows` as a dense `[rows, in]` matrix in the layer's compute
    /// dtype (f16 for [`Self::Q4F16`]/[`Self::Q8F16`]), for callers that tile the output
    /// features themselves.
    pub fn weight_slab(&self, start: usize, rows: usize) -> Result<Tensor> {
        match self {
            Self::Candle(Linear::Dense(w, None)) => Ok(w.narrow(0, start, rows)?),
            #[cfg(feature = "metal")]
            Self::Q4F16 { bias: None, .. } | Self::Q8F16 { bias: None, .. } => {
                let (raw, _, k, _, q8) = self.packed().expect("packed variant");
                unpack_rows(raw, k, q8, start, rows)
            }
            _ => Err(Error::unsupported("weight slabs of this linear layer")),
        }
    }

    /// Output in the dtype of `x`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.forward_native(x)?.to_dtype(x.dtype())?)
    }

    /// Output in the layer's natural dtype: f16 for [`Self::Q4F16`]/[`Self::Q8F16`], else that
    /// of `x`.
    pub fn forward_native(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Candle(l) => l.forward(x),
            #[cfg(feature = "metal")]
            Self::Q4F16 { .. } | Self::Q8F16 { .. } => {
                let (raw, n, k, bias, q8) = self.packed().expect("packed variant");
                let mut dims = x.dims().to_vec();
                dims.pop();
                dims.push(n);
                let x2 = x.to_dtype(DType::F16)?.reshape(((), k))?;
                // The f16 weight scratch is bounded to 64 MiB by unpacking and multiplying
                // blocks of output rows (pooled buffers are rounded up to powers of two, so
                // unpacking the 32768 x 6144 gate/up weight whole would pin 512 MiB).
                let chunk = (UNPACK_ELEMS / k).max(1);
                let chunk = 1 << chunk.ilog2();
                let y = if n <= chunk {
                    let w = unpack_rows(raw, k, q8, 0, n)?;
                    x2.matmul(&w.t()?)?
                } else {
                    let mut parts = Vec::with_capacity(n.div_ceil(chunk));
                    for start in (0..n).step_by(chunk) {
                        let rows = chunk.min(n - start);
                        let w = unpack_rows(raw, k, q8, start, rows)?;
                        parts.push(x2.matmul(&w.t()?)?);
                    }
                    Tensor::cat(&parts, 1)?
                };
                let y = y.reshape(dims)?;
                Ok(match bias {
                    Some(b) => y.broadcast_add(&b.to_dtype(DType::F16)?)?,
                    None => y,
                })
            }
            #[cfg(not(feature = "metal"))]
            Self::Q4F16 { .. } | Self::Q8F16 { .. } => {
                Err(Error::unsupported("f16-unpacked linear without metal"))
            }
        }
    }
}

/// Rows `start..start + rows` of raw Q4_0 (`q8` false) or Q8_0 blocks of a weight with input
/// dim `k`, unpacked to f16 `[rows, k]`.
#[cfg(feature = "metal")]
fn unpack_rows(raw: &Tensor, k: usize, q8: bool, start: usize, rows: usize) -> Result<Tensor> {
    let row_bytes = k / 32 * if q8 { 34 } else { 18 };
    let r = raw.narrow(0, start * row_bytes, rows * row_bytes)?;
    Ok(match q8 {
        true => super::metal::unpack_q8_0(&r, rows, k)?,
        false => super::metal::unpack_q4_0(&r, rows, k)?,
    })
}

/// The largest f16 weight block [`DitLinear::Q4F16`] unpacks at once (32 Mi elements, 64 MiB).
#[cfg(feature = "metal")]
const UNPACK_ELEMS: usize = 32 << 20;

/// `y = x W^T + b` on the CPU with `{name}.weight` read in row blocks of ~32 MB, for weights
/// used once per generation (the timestep MLP): no device memory and bounded host memory.
/// `x` is f32 `[S, K]` on the CPU; returns `[S, N]` on the CPU.
pub fn streamed_linear_cpu(src: &dyn WeightSource, name: &str, x: &Tensor) -> Result<Tensor> {
    let w = format!("{name}.weight");
    let meta = src
        .meta(&w)
        .ok_or_else(|| Error::MissingTensor(w.clone()))?;
    let &[n, k] = meta.shape.as_slice() else {
        return Err(Error::invalid_input(format!("{w}: not 2D")));
    };
    let chunk = ((8 << 20) / k).max(1);
    let mut parts = Vec::with_capacity(n.div_ceil(chunk));
    for start in (0..n).step_by(chunk) {
        let ids: Vec<u32> = (start..(start + chunk).min(n)).map(|i| i as u32).collect();
        let wc = src.rows(&w, &ids, &Device::Cpu)?.to_dtype(DType::F32)?;
        let scale = format!("{name}.weight_scale");
        let wc = match src.contains(&scale) {
            true => wc.broadcast_mul(&param(src, &scale, &Device::Cpu)?)?,
            false => wc,
        };
        parts.push(x.matmul(&wc.t()?)?);
    }
    let y = Tensor::cat(&parts, 1)?;
    Ok(match bias(src, name, &Device::Cpu)? {
        Some(b) => y.broadcast_add(&b)?,
        None => y,
    })
}

/// `{name}.weight` and the optional bias as a [`Linear`]: quantized weights stay quantized,
/// dense ones become f32.
pub fn linear(src: &dyn WeightSource, name: &str, device: &Device) -> Result<DitLinear> {
    linear_rows(src, &[name], None, false, device)
}

/// The linear layers `names` with their output rows concatenated in order, then permuted by
/// `perm` (new row `i` is old row `perm[i]`). With `gemm_f16`, Q4_0 weights on Metal become
/// [`DitLinear::Q4F16`]. Quantized if all weights are block-quantized in
/// the same format, else dense f32.
pub fn linear_rows(
    src: &dyn WeightSource,
    names: &[&str],
    perm: Option<&[usize]>,
    gemm_f16: bool,
    device: &Device,
) -> Result<DitLinear> {
    let weights: Vec<String> = names.iter().map(|n| format!("{n}.weight")).collect();
    let metas = weights
        .iter()
        .map(|w| src.meta(w).ok_or_else(|| Error::MissingTensor(w.clone())))
        .collect::<Result<Vec<_>>>()?;
    let biases = names
        .iter()
        .map(|n| bias(src, n, device))
        .collect::<Result<Vec<_>>>()?;
    let bias = match biases.iter().all(Option::is_some) {
        true if biases.len() == 1 => biases.into_iter().next().flatten(),
        true => Some(Tensor::cat(
            &biases.into_iter().flatten().collect::<Vec<_>>(),
            0,
        )?),
        false if biases.iter().any(Option::is_some) => {
            return Err(Error::unsupported(format!(
                "fusing {names:?}: some have a bias, some not"
            )));
        }
        false => None,
    };
    let bias = match (bias, perm) {
        (Some(b), Some(p)) => Some(b.index_select(&index(p, device)?, 0)?),
        (b, _) => b,
    };

    let quantized = weights.iter().all(|w| src.is_quantized(w))
        && metas.iter().all(|m| m.dtype == metas[0].dtype);
    if !quantized {
        let ws = names
            .iter()
            .map(|n| dense_weight(src, n, device))
            .collect::<Result<Vec<_>>>()?;
        let w = match ws.len() {
            1 => ws.into_iter().next().unwrap(),
            _ => Tensor::cat(&ws, 0)?,
        };
        let w = match perm {
            Some(p) => w.index_select(&index(p, device)?, 0)?,
            None => w,
        };
        return Ok(DitLinear::Candle(Linear::dense(w, bias)?));
    }

    // [`DitLinear::Q4F16`]/[`DitLinear::Q8F16`] for Q4_0/Q8_0 weights on Metal.
    let f16 =
        gemm_f16 && cfg!(feature = "metal") && device.is_metal() && unpacks_to_f16(&metas[0].dtype);
    if names.len() == 1 && perm.is_none() && !f16 {
        let q = src.qtensor(&weights[0], device)?;
        return Ok(DitLinear::Candle(Linear::from_qtensor(q, bias)?));
    }

    // Rearrange the raw rows on the host in a reused staging buffer, then upload once.
    STAGING.with(|staging| -> Result<DitLinear> {
        let mut staging = staging.borrow_mut();
        let (raw, permuted) = &mut *staging;
        raw.clear();
        let mut rows = 0;
        let mut cols = None;
        let mut dtype = None::<GgmlDType>;
        for w in &weights {
            let (dt, shape) = src.read_raw(w, raw)?;
            let &[r, c] = shape.as_slice() else {
                return Err(Error::invalid_input(format!("{w}: not 2D")));
            };
            if cols.is_some_and(|cols| cols != c) {
                return Err(Error::invalid_input(format!(
                    "fusing {names:?}: input dims differ"
                )));
            }
            cols = Some(c);
            dtype = Some(dt);
            rows += r;
        }
        let (cols, dtype) = (cols.unwrap_or(0), dtype.unwrap_or(GgmlDType::F32));
        let row_bytes = raw.len() / rows.max(1);
        let data: &[u8] = match perm {
            Some(p) => {
                if p.len() != rows {
                    return Err(Error::invalid_input(format!(
                        "row permutation of {} for {rows} rows",
                        p.len()
                    )));
                }
                permuted.clear();
                for &i in p {
                    permuted.extend_from_slice(&raw[i * row_bytes..(i + 1) * row_bytes]);
                }
                permuted
            }
            None => raw,
        };
        if f16 {
            let raw = Tensor::from_slice(data, data.len(), device)?;
            let (n, k) = (rows, cols);
            return Ok(match dtype {
                GgmlDType::Q8_0 => DitLinear::Q8F16 { raw, n, k, bias },
                _ => DitLinear::Q4F16 { raw, n, k, bias },
            });
        }
        let storage = QStorage::from_data(Cow::Borrowed(data), device, dtype)?;
        Ok(DitLinear::Candle(Linear::from_qtensor(
            QTensor::new(storage, (rows, cols))?,
            bias,
        )?))
    })
}

thread_local! {
    /// Host staging for [`linear_rows`]: (raw rows, permuted rows), reused across tensors so
    /// loading keeps no per-tensor host copies. Freed by [`release_staging`].
    static STAGING: std::cell::RefCell<(Vec<u8>, Vec<u8>)> = Default::default();
}

/// Frees the host staging buffers of [`linear_rows`] (call after loading a model), and on
/// macOS asks the allocator to return freed pages, which it otherwise keeps cached (several GB
/// after loading a model tensor by tensor).
pub fn release_staging() {
    STAGING.with(|s| *s.borrow_mut() = Default::default());
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: libmalloc API; a null zone means all zones, goal 0 means as much as possible.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    }
}

fn index(p: &[usize], device: &Device) -> Result<Tensor> {
    let p: Vec<u32> = p.iter().map(|&i| i as u32).collect();
    Ok(Tensor::new(p, device)?)
}

/// A 1-D or 2-D parameter as f32.
///
/// Read on the CPU and uploaded once: candle 0.11.1 dequantizes F32/F16 GGUF tensors that
/// were loaded onto Metal by copying them back to the host (with a sync).
pub fn param(src: &dyn WeightSource, name: &str, device: &Device) -> Result<Tensor> {
    Ok(src
        .tensor_as(name, DType::F32, &Device::Cpu)?
        .to_device(device)?)
}

/// A 2-D dense parameter as f32, read and uploaded in row chunks of ~32 MB: macOS's allocator
/// keeps freed large host buffers resident, so reading e.g. `tproj` (906 MB as f32) whole
/// would leave ~2 GB of host memory in the process for good.
pub fn param_rows(src: &dyn WeightSource, name: &str, device: &Device) -> Result<Tensor> {
    const CHUNK_ELEMS: usize = 8 << 20;
    let meta = src
        .meta(name)
        .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
    let (rows, cols) = match meta.shape.as_slice() {
        &[r, c] if r * c > CHUNK_ELEMS && c <= CHUNK_ELEMS => (r, c),
        _ => return param(src, name, device),
    };
    let chunk = CHUNK_ELEMS / cols;
    let out = Tensor::zeros((rows, cols), DType::F32, device)?;
    for start in (0..rows).step_by(chunk) {
        let ids: Vec<u32> = (start..(start + chunk).min(rows))
            .map(|i| i as u32)
            .collect();
        let part = src.rows(name, &ids, device)?.to_dtype(DType::F32)?;
        out.slice_set(&part, 0, start)?;
    }
    Ok(out)
}

/// A zero-centered RMSNorm scale as the multiplier `1 + scale`, optionally permuted, in
/// `dtype`.
pub fn norm_alpha(
    src: &dyn WeightSource,
    name: &str,
    perm: Option<&[usize]>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let s = (param(src, name, device)? + 1.0)?;
    let s = match perm {
        Some(p) => s.index_select(&index(p, device)?, 0)?,
        None => s,
    };
    Ok(s.to_dtype(dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{GgufWriter, randn, rel_l2, tempdir};
    use crate::weights::GgufWeights;

    #[test]
    fn fused_permuted_quantized_rows_are_exact() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("w.gguf");
        let a = randn(&[8, 64], 1);
        let b = randn(&[4, 64], 2);
        let mut w = GgufWriter::new();
        w.tensor("a.weight", &a, GgmlDType::Q4_0).unwrap();
        w.tensor("b.weight", &b, GgmlDType::Q4_0).unwrap();
        w.tensor("d.weight", &b, GgmlDType::F32).unwrap();
        w.write(&path).unwrap();
        let src = GgufWeights::open(&path).unwrap();
        let dev = Device::Cpu;
        let perm: Vec<usize> = (0..12).rev().collect();
        let fused = linear_rows(&src, &["a", "b"], Some(&perm), false, &dev).unwrap();
        assert!(matches!(fused, DitLinear::Candle(Linear::Quant(..))));
        let DitLinear::Candle(Linear::Quant(q, _)) = &fused else {
            unreachable!()
        };
        let candle_core::quantized::QMatMul::QTensor(q) = q else {
            panic!("not quantized")
        };
        let expected = Tensor::cat(
            &[
                src.tensor("a.weight", &dev).unwrap(),
                src.tensor("b.weight", &dev).unwrap(),
            ],
            0,
        )
        .unwrap()
        .index_select(&index(&perm, &dev).unwrap(), 0)
        .unwrap();
        assert_eq!(rel_l2(&q.dequantize(&dev).unwrap(), &expected), 0.0);

        // Mixed formats fall back to dense f32.
        let mixed = linear_rows(&src, &["a", "d"], None, false, &dev).unwrap();
        assert!(matches!(mixed, DitLinear::Candle(Linear::Dense(..))));
    }

    #[test]
    fn chunked_param_matches_whole() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("w.gguf");
        let w = randn(&[4100, 2048], 3);
        let mut g = GgufWriter::new();
        g.tensor("big.weight", &w, GgmlDType::F32).unwrap();
        g.write(&path).unwrap();
        let src = GgufWeights::open(&path).unwrap();
        let a = param_rows(&src, "big.weight", &Device::Cpu).unwrap();
        assert_eq!(rel_l2(&a, &w), 0.0);
    }
}
