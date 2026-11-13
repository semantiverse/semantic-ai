//! Causal convolutions that can process a signal in consecutive chunks (see the candle
//! crate's module of the same name).

use burn::tensor::Tensor;
use burn::tensor::module::conv1d;
use burn::tensor::ops::ConvOptions;

pub use semantic_voice_core::codec::PadMode;

use crate::kernels;
use crate::weights::Weights;
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct StreamingConv1d {
    /// `[out, in / groups, kernel]`
    weight: Tensor<3>,
    /// For ungrouped convolutions, `[out, in * kernel]`.
    matmul_weight: Option<Tensor<2>>,
    bias: Option<Tensor<1>>,
    kernel: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    pad_mode: PadMode,
}

#[derive(Debug, Clone, Default)]
pub struct Conv1dState {
    previous: Option<Tensor<3>>,
}

#[derive(Debug, Clone, Copy)]
pub struct Conv1dConfig {
    pub kernel_size: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
    pub pad_mode: PadMode,
}

impl Conv1dConfig {
    pub fn new(kernel_size: usize) -> Self {
        Self {
            kernel_size,
            stride: 1,
            dilation: 1,
            groups: 1,
            bias: true,
            pad_mode: PadMode::Constant,
        }
    }
    pub fn stride(self, stride: usize) -> Self {
        Self { stride, ..self }
    }
    pub fn dilation(self, dilation: usize) -> Self {
        Self { dilation, ..self }
    }
    pub fn no_bias(self) -> Self {
        Self {
            bias: false,
            ..self
        }
    }
    pub fn pad_mode(self, pad_mode: PadMode) -> Self {
        Self { pad_mode, ..self }
    }
}

impl StreamingConv1d {
    /// Loads `conv.weight` (and `conv.bias`) under `w`.
    pub fn new(inp: usize, out: usize, cfg: Conv1dConfig, w: &Weights) -> Result<Self> {
        let w = w.pp("conv");
        let weight = w.get("weight", [out, inp / cfg.groups, cfg.kernel_size])?;
        let bias = if cfg.bias {
            Some(w.get("bias", [out])?)
        } else {
            None
        };
        let matmul_weight =
            (cfg.groups == 1).then(|| weight.clone().reshape([out, inp * cfg.kernel_size]));
        Ok(Self {
            weight,
            matmul_weight,
            bias,
            kernel: cfg.kernel_size,
            stride: cfg.stride,
            dilation: cfg.dilation,
            groups: cfg.groups,
            pad_mode: cfg.pad_mode,
        })
    }

    fn context(&self) -> usize {
        ((self.kernel - 1) * self.dilation + 1).saturating_sub(self.stride)
    }

    /// `xs` is `[batch, channels, time]` with `time` a multiple of the stride.
    pub fn forward(&self, xs: Tensor<3>, state: &mut Conv1dState) -> Result<Tensor<3>> {
        let [b, c, t] = xs.dims();
        if t == 0 || !t.is_multiple_of(self.stride) {
            return Err(Error::Tensor(format!(
                "conv input length {t} is not a positive multiple of {}",
                self.stride
            )));
        }
        let context = self.context();
        let previous = match (context, state.previous.take()) {
            (0, _) => None,
            (_, Some(p)) => Some(p),
            (_, None) => Some(match self.pad_mode {
                PadMode::Constant => Tensor::zeros([b, c, context], &xs.device()),
                PadMode::Replicate => xs.clone().narrow(2, 0, 1).expand([b, c, context]),
            }),
        };
        let fast = self.matmul_weight.as_ref().and_then(|w| {
            let cols = kernels::im2col(
                previous.as_ref(),
                &xs,
                self.kernel,
                self.stride,
                self.dilation,
            )?;
            Some(w.clone().unsqueeze::<3>().matmul(cols))
        });
        let ys = match fast {
            Some(ys) => ys,
            None => {
                let full = match &previous {
                    Some(p) => Tensor::cat(vec![p.clone(), xs.clone()], 2),
                    None => xs.clone(),
                };
                conv1d(
                    full,
                    self.weight.clone(),
                    None,
                    ConvOptions::new([self.stride], [0], [self.dilation], self.groups),
                )
            }
        };
        if let Some(previous) = previous {
            state.previous = Some(if t >= context {
                xs.narrow(2, t - context, context)
            } else {
                Tensor::cat(vec![previous, xs], 2).narrow(2, t, context)
            });
        }
        Ok(match &self.bias {
            Some(bias) => ys + bias.clone().reshape([1, bias.dims()[0], 1]),
            None => ys,
        })
    }
}

#[derive(Debug, Clone)]
pub struct StreamingConvTranspose1d {
    /// `[out * kernel, in / groups]`: the products of the inputs with each tap.
    tap_weight: Tensor<2>,
    bias: Option<Tensor<1>>,
    bias_host: Vec<f32>,
    out_channels: usize,
    kernel: usize,
    stride: usize,
    depthwise: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ConvTranspose1dState {
    partial: Option<Tensor<3>>,
}

impl StreamingConvTranspose1d {
    /// Loads `convtr.weight` (and `convtr.bias`) under `w`. Ungrouped or depthwise, with
    /// `kernel >= stride`, as in every Mimi layer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        inp: usize,
        out: usize,
        kernel: usize,
        stride: usize,
        groups: usize,
        bias: bool,
        w: &Weights,
    ) -> Result<Self> {
        let w = w.pp("convtr");
        let weight = w.get("weight", [inp, out / groups, kernel])?;
        let depthwise = groups == inp && out == inp && groups > 1;
        if !(groups == 1 || depthwise) || kernel < stride {
            return Err(Error::config("unsupported transposed convolution"));
        }
        let tap_weight = if depthwise {
            weight.reshape([out * kernel, 1])
        } else {
            weight.permute([1, 2, 0]).reshape([out * kernel, inp])
        };
        // Materialize the permuted layout once.
        let tap_weight = Tensor::from_data(tap_weight.into_data(), w.device());
        let bias = if bias {
            Some(w.get("bias", [out])?)
        } else {
            None
        };
        let bias_host = match &bias {
            Some(b) => kernels::host(b.clone()),
            None => vec![0.0; out],
        };
        Ok(Self {
            tap_weight,
            bias,
            bias_host,
            out_channels: out,
            kernel,
            stride,
            depthwise,
        })
    }

    pub fn forward(&self, xs: Tensor<3>, state: &mut ConvTranspose1dState) -> Tensor<3> {
        let [b, c, t] = xs.dims();
        let (kernel, out) = (self.kernel, self.out_channels);
        let products: Tensor<3> = if self.depthwise {
            (xs.unsqueeze_dim::<4>(2) * self.tap_weight.clone().reshape([1, c, kernel, 1]))
                .reshape([b, c * kernel, t])
        } else {
            self.tap_weight.clone().unsqueeze::<3>().matmul(xs)
        };
        let overlap = kernel - self.stride;
        let device = products.device();
        let partial = state
            .partial
            .take()
            .unwrap_or_else(|| Tensor::zeros([b, out, overlap], &device));
        let full =
            match kernels::overlap_add(&products, out, self.stride, &self.bias_host, &partial) {
                Some(full) => full,
                None => self.overlap_add_generic(products, partial),
            };
        let len = t * self.stride;
        if overlap > 0 {
            state.partial = Some(full.clone().narrow(2, len, overlap));
        }
        full.narrow(2, 0, len)
    }

    fn overlap_add_generic(&self, products: Tensor<3>, partial: Tensor<3>) -> Tensor<3> {
        let [b, _, t] = products.dims();
        let (kernel, out, s) = (self.kernel, self.out_channels, self.stride);
        let overlap = kernel - s;
        let products: Tensor<4> = products.reshape([b, out, kernel, t]);
        let len = t * s + overlap;
        let mut acc = Tensor::<3>::zeros([b, out, len], &products.device());
        // Tap `j` of step `i` lands on output `i * s + j`.
        for j in 0..kernel {
            let tap: Tensor<3> = products.clone().narrow(2, j, 1).reshape([b, out, t]);
            // Spread with stride `s`: [b, out, t, s] with the tap in column 0.
            let spread = Tensor::cat(
                vec![
                    tap.unsqueeze_dim::<4>(3),
                    Tensor::zeros([b, out, t, s - 1], &acc.device()),
                ],
                3,
            )
            .reshape([b, out, t * s]);
            let padded = spread.pad(
                (j, len - t * s - j, 0, 0),
                burn::tensor::ops::PadMode::Constant(0.0),
            );
            acc = acc + padded;
        }
        let head = acc.clone().narrow(2, 0, overlap) + partial;
        let acc = acc.slice_assign([0..b, 0..out, 0..overlap], head);
        match &self.bias {
            Some(bias) => {
                let mask_len = t * s;
                let bias = bias.clone().reshape([1, out, 1]).expand([b, out, mask_len]);
                let tail_zero = Tensor::<3>::zeros([b, out, overlap], &acc.device());
                acc + Tensor::cat(vec![bias, tail_zero], 2)
            }
            None => acc,
        }
    }
}
