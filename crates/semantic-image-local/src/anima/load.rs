//! Loading Anima weights as dense tensors in the compute dtype, from bf16/f16/f32 or Comfy
//! fp8 (`weight_scale`) safetensors, or from GGUF (dequantized).

use std::path::Path;

use candle_core::{DType, Device, Tensor};

use super::ops::Lin;
use crate::weights::{GgufWeights, SafetensorsWeights, WeightSource};
use crate::{Error, Result};

/// Opens a GGUF or safetensors file with tensor names relative to `prefix`.
pub fn open_prefixed(path: &Path, prefix: &str) -> Result<Box<dyn WeightSource>> {
    let mut magic = [0u8; 4];
    std::io::Read::read_exact(&mut std::fs::File::open(path)?, &mut magic)?;
    Ok(match &magic {
        b"GGUF" => Box::new(GgufWeights::open(path)?.with_prefix(prefix)),
        _ => Box::new(SafetensorsWeights::open(path)?.with_prefix(prefix)),
    })
}

/// `name` as a dense `dtype` tensor on `device`. bf16/f16/f32 data is uploaded as stored and
/// converted on the device; fp8 (scaled by `<base>.weight_scale` / `scale_weight` if present)
/// and block-quantized GGUF data are dequantized on the CPU.
pub fn dense(src: &dyn WeightSource, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
    let meta = src
        .meta(name)
        .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
    let direct = !src.is_quantized(name) && matches!(meta.dtype.as_str(), "BF16" | "F16" | "F32");
    if direct {
        let t = src.tensor(name, device)?;
        if t.dtype() == dtype {
            return Ok(t);
        }
        return match t.to_dtype(dtype) {
            Ok(t) => Ok(t),
            // A device without this cast: convert on the CPU.
            Err(_) => Ok(src
                .tensor(name, &Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_dtype(dtype)?
                .to_device(device)?),
        };
    }
    let mut t = src.tensor(name, &Device::Cpu)?.to_dtype(DType::F32)?;
    if let Some(base) = name.strip_suffix(".weight") {
        let scale = [
            format!("{base}.weight_scale"),
            format!("{base}.scale_weight"),
        ]
        .into_iter()
        .find(|s| src.contains(s));
        if let Some(scale) = scale {
            let s = src.tensor(&scale, &Device::Cpu)?.to_dtype(DType::F32)?;
            t = match s.elem_count() {
                1 => t.broadcast_mul(&s.flatten_all()?.reshape(())?)?,
                n if n == t.dim(0)? => t.broadcast_mul(&s.reshape((n, 1))?)?,
                _ => {
                    return Err(Error::unsupported(format!(
                        "{scale}: weight scale of shape {:?}",
                        s.dims()
                    )));
                }
            };
        }
    }
    Ok(t.to_dtype(dtype)?.to_device(device)?)
}

/// The linear layer `{name}.weight` (+ `{name}.bias`) in `dtype`.
pub fn lin(src: &dyn WeightSource, name: &str, dtype: DType, device: &Device) -> Result<Lin> {
    let w = dense(src, &format!("{name}.weight"), dtype, device)?;
    let b = format!("{name}.bias");
    let b = match src.contains(&b) {
        true => Some(dense(src, &b, dtype, device)?),
        false => None,
    };
    Ok(Lin { w, b })
}

/// The bias-free linear layers `names` with their output rows concatenated (a fused
/// projection), in `dtype`.
pub fn lin_cat(
    src: &dyn WeightSource,
    names: &[String],
    dtype: DType,
    device: &Device,
) -> Result<Lin> {
    let parts = names
        .iter()
        .map(|n| dense(src, &format!("{n}.weight"), dtype, device))
        .collect::<Result<Vec<_>>>()?;
    Ok(Lin {
        w: Tensor::cat(&parts, 0)?,
        b: None,
    })
}

/// A norm weight (or any small tensor) as f32.
pub fn param(src: &dyn WeightSource, name: &str, device: &Device) -> Result<Tensor> {
    dense(src, name, DType::F32, device)
}
