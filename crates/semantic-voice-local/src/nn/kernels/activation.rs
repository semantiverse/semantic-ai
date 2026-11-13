use candle_core::{CpuStorage, CustomOp1, Layout, Result, Shape, Tensor};

use semantic_voice_core::kernels::{self as core, apply_activation};

use super::{contiguous, is_cpu_f32};

/// Element-wise activations, vectorized: candle evaluates them with a scalar `exp`, `exp_m1`
/// or `tanh` call per value, which dominated the cost of the codec and of the feed-forward
/// layers. Within a few ulp of the exact functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// ELU with `alpha = 1`.
    Elu,
    /// GELU, tanh approximation.
    GeluTanh,
    Silu,
}

impl Activation {
    pub fn apply(self, xs: &Tensor) -> Result<Tensor> {
        if is_cpu_f32(xs) {
            return xs.contiguous()?.apply_op1_no_bwd(&self);
        }
        match self {
            Self::Elu => xs.elu(1.0),
            Self::GeluTanh => xs.gelu(),
            Self::Silu => xs.silu(),
        }
    }

    fn apply_in_place(self, xs: &mut [f32]) {
        let activation = match self {
            Self::Elu => core::Activation::Elu,
            Self::GeluTanh => core::Activation::GeluTanh,
            Self::Silu => core::Activation::Silu,
        };
        apply_activation(activation, xs)
    }
}

impl CustomOp1 for Activation {
    fn name(&self) -> &'static str {
        match self {
            Self::Elu => "elu-f32",
            Self::GeluTanh => "gelu-f32",
            Self::Silu => "silu-f32",
        }
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let mut out = contiguous(storage, layout, "input")?.to_vec();
        self.apply_in_place(&mut out);
        Ok((CpuStorage::F32(out), layout.shape().clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falls_back_to_candle_semantics() {
        let xs = Tensor::new(&[-2f32, -0.5, 0.0, 0.7, 3.0], &candle_core::Device::Cpu).unwrap();
        for (activation, expected) in [
            (Activation::Elu, xs.elu(1.0).unwrap()),
            (Activation::GeluTanh, xs.gelu().unwrap()),
            (Activation::Silu, xs.silu().unwrap()),
        ] {
            let got = activation.apply(&xs).unwrap();
            assert!(crate::nn::kernels::max_diff(&got, &expected) < 1e-6);
        }
    }
}
