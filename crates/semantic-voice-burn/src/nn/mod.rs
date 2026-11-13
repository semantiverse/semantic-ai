//! Model building blocks shared by text-to-speech and speech-to-text.

pub mod conv;
pub mod mimi;
pub mod seanet;
pub mod transformer;

use burn::tensor::Tensor;
use burn::tensor::quantization::{QuantScheme, QuantStore, QuantValue};

use crate::Result;
use crate::kernels::{self, LinearWeight};
use crate::weights::Weights;

/// A linear layer, optionally with 8-bit weights (burn's per-block symmetric Q8, blocks of 32
/// with f16-rounded scales, like ggml's Q8_0).
#[derive(Debug, Clone)]
pub struct Linear {
    weight: LinearWeight,
    bias: Option<Tensor<1>>,
}

/// burn's equivalent of `Q8_0`.
pub fn q8_scheme() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_store(QuantStore::Native)
        .per_block([32], burn::tensor::quantization::ScaleDtype::F16)
}

impl Linear {
    pub fn new(weight: Tensor<2>, bias: Option<Tensor<1>>) -> Self {
        let weight = if kernels::is_flex(&weight) {
            LinearWeight::Dense(weight)
        } else {
            LinearWeight::Transposed(transposed(weight))
        };
        Self { weight, bias }
    }

    /// Quantizes when `quantize` and the input width is a multiple of the block size.
    pub fn from_weight(weight: Tensor<2>, bias: Option<Tensor<1>>, quantize: bool) -> Self {
        let [_, k] = weight.dims();
        if !quantize || !k.is_multiple_of(32) {
            return Self::new(weight, bias);
        }
        if !kernels::is_flex(&weight) {
            // Blocks of 32 along the output dimension of the transposed matrix.
            let weight = transposed(weight).quantize_dynamic(&q8_scheme());
            return Self {
                weight: LinearWeight::Transposed(weight),
                bias,
            };
        }
        Self {
            weight: LinearWeight::quantized(quantize_q8(weight)),
            bias,
        }
    }

    /// Loads `weight` (`[out, inp]`) under `w`, without bias.
    pub fn load(w: &Weights, out: usize, inp: usize, quantize: bool) -> Result<Self> {
        Ok(Self::from_weight(
            w.get("weight", [out, inp])?,
            None,
            quantize,
        ))
    }

    /// Loads `weight` and `bias`.
    pub fn load_bias(w: &Weights, out: usize, inp: usize) -> Result<Self> {
        Ok(Self::new(
            w.get("weight", [out, inp])?,
            Some(w.get("bias", [out])?),
        ))
    }

    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Tensor<D> {
        kernels::linear(xs, &self.weight, self.bias.as_ref())
    }
}

/// `wᵀ`, materialized.
fn transposed(weight: Tensor<2>) -> Tensor<2> {
    let device = weight.device();
    Tensor::from_data(weight.transpose().into_data(), &device)
}

/// burn's `quantize_dynamic` with [`q8_scheme`], computing the same values and scales in
/// parallel on flex (burn's own pass is single-threaded and dominated the loading time).
pub fn quantize_q8(weight: Tensor<2>) -> Tensor<2> {
    #[cfg(feature = "flex")]
    if let Some(q) = quantize_q8_flex(&weight) {
        return q;
    }
    weight.quantize_dynamic(&q8_scheme())
}

#[cfg(feature = "flex")]
fn quantize_q8_flex(weight: &Tensor<2>) -> Option<Tensor<2>> {
    use burn::backend::{BackendTensor, DispatchKindConversion, Flex};
    use burn::tensor::{DispatchTensor, TensorData};
    use burn_flex::{FlexQTensor, FlexTensor};
    use rayon::prelude::*;

    let p = weight.clone().try_into_primitive::<Flex>().ok()?;
    let [n, k] = weight.dims();
    if !k.is_multiple_of(32) || p.dtype() != burn::tensor::DType::F32 {
        return None;
    }
    let p = p.to_contiguous();
    let x: &[f32] = p.storage::<f32>();
    use burn::tensor::quantization::ScaleDtype;
    // burn rounds scales up to f16 (candle's Q8_0 to the nearest).
    let min_scale = ScaleDtype::F16.round_up(f32::MIN_POSITIVE);
    let (values, scales): (Vec<[i8; 32]>, Vec<f32>) = x
        .as_chunks::<32>()
        .0
        .par_iter()
        .map(|block| {
            let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            // As burn: the range `2 amax` over the 254 steps of `[-127, 127]`, in f16.
            let scale = ScaleDtype::F16.round_up(amax * 2.0 / 254.0);
            let scale = if scale > 0.0 && scale.is_finite() {
                scale
            } else {
                min_scale
            };
            let inv = 1.0 / scale;
            let mut q = [0i8; 32];
            for (q, v) in q.iter_mut().zip(block) {
                *q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
            (q, scale)
        })
        .unzip();
    let values: Vec<i8> = values.into_iter().flatten().collect();
    let tensor = FlexTensor::from_data(TensorData::new(values, [n, k]));
    let q = FlexQTensor::new(tensor, q8_scheme(), scales, None);
    let dispatch =
        <DispatchTensor as DispatchKindConversion<Flex>>::from_backend(BackendTensor::Quantized(q));
    Some(Tensor::from_dispatch(dispatch))
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;
    use burn::tensor::{Device, Distribution};

    /// The parallel quantizer stores exactly what burn's `quantize_dynamic` does.
    #[test]
    fn quantize_q8_matches_burn() {
        let device = Device::flex();
        let w = Tensor::<2>::random([64, 96], Distribution::Normal(0.0, 1.0), &device);
        let w = w.slice_assign([0..1, 0..32], Tensor::zeros([1, 32], &device));
        let ours = quantize_q8(w.clone()).dequantize().into_data();
        let theirs = w.quantize_dynamic(&q8_scheme()).dequantize().into_data();
        let (a, b) = (
            ours.try_to_vec::<f32>().unwrap(),
            theirs.try_to_vec::<f32>().unwrap(),
        );
        let diffs: Vec<(usize, f32, f32)> = a
            .iter()
            .zip(&b)
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .map(|(i, (x, y))| (i, *x, *y))
            .take(5)
            .collect();
        let n = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        assert!(n == 0, "{n} differ: {diffs:?}");
    }
}
