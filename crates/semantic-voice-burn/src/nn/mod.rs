//! Model building blocks shared by text-to-speech and speech-to-text.

pub mod conv;
pub mod mimi;
pub mod seanet;
pub mod transformer;

use std::sync::Arc;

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
        Self {
            weight: LinearWeight::Dense(weight),
            bias,
        }
    }

    /// Quantizes when `quantize` and the input width is a multiple of the block size.
    pub fn from_weight(weight: Tensor<2>, bias: Option<Tensor<1>>, quantize: bool) -> Self {
        let [_, k] = weight.dims();
        if !quantize || !k.is_multiple_of(32) {
            return Self::new(weight, bias);
        }
        let weight = weight.quantize_dynamic(&q8_scheme());
        let host = quantized_host(&weight).map(Arc::new);
        Self {
            weight: LinearWeight::Quantized { weight, host },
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

/// The int8 values and per-block scales of a flex quantized tensor, as stored by burn.
#[cfg(feature = "flex")]
fn quantized_host(weight: &Tensor<2>) -> Option<(Vec<i8>, Vec<f32>)> {
    use burn::backend::{BackendTensor, DispatchKindConversion, Flex};
    let dispatch = weight.clone().into_dispatch();
    let BackendTensor::Quantized(q) =
        <burn::tensor::DispatchTensor as DispatchKindConversion<Flex>>::try_into_backend(dispatch)
            .ok()?
    else {
        return None;
    };
    let values = q.tensor().to_contiguous().storage::<i8>().to_vec();
    Some((values, q.scales().to_vec()))
}

#[cfg(not(feature = "flex"))]
fn quantized_host(_: &Tensor<2>) -> Option<(Vec<i8>, Vec<f32>)> {
    None
}
