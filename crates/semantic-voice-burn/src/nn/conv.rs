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
        let biased = fast.is_none();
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
                    self.bias.clone(),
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
            Some(bias) if !biased => ys + bias.clone().reshape([1, bias.dims()[0], 1]),
            _ => ys,
        })
    }
}

#[derive(Debug, Clone)]
pub struct StreamingConvTranspose1d {
    /// `[out * kernel, in / groups]`: the products of the inputs with each tap.
    tap_weight: Tensor<2>,
    /// `[in, out / groups, kernel]`, for burn's transposed convolution off flex.
    weight: Tensor<3>,
    groups: usize,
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
        if !(groups == 1 || depthwise) || kernel < stride || !kernel.is_multiple_of(stride) {
            return Err(Error::config("unsupported transposed convolution"));
        }
        let tap_weight = if depthwise {
            weight.clone().reshape([out * kernel, 1])
        } else {
            weight
                .clone()
                .permute([1, 2, 0])
                .reshape([out * kernel, inp])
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
            weight,
            groups,
            bias,
            bias_host,
            out_channels: out,
            kernel,
            stride,
            depthwise,
        })
    }

    pub fn forward(&self, xs: Tensor<3>, state: &mut ConvTranspose1dState) -> Tensor<3> {
        if !kernels::is_flex(&xs) {
            return self.forward_generic(xs, state);
        }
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

    /// burn's transposed convolution, then the tail of the previous chunk added to the first
    /// outputs and the new tail kept: a few kernels on a GPU.
    fn forward_generic(&self, xs: Tensor<3>, state: &mut ConvTranspose1dState) -> Tensor<3> {
        use burn::tensor::module::conv_transpose1d;
        use burn::tensor::ops::ConvTransposeOptions;
        let [b, _, t] = xs.dims();
        let (out, s) = (self.out_channels, self.stride);
        let overlap = self.kernel - s;
        let device = xs.device();
        // `[b, out, t * s + overlap]`
        let full = conv_transpose1d(
            xs,
            self.weight.clone(),
            None,
            ConvTransposeOptions::new([s], [0], [0], [1], self.groups),
        );
        let full = match state.partial.take() {
            Some(partial) => {
                full + Tensor::cat(vec![partial, Tensor::zeros([b, out, t * s], &device)], 2)
            }
            None => full,
        };
        if overlap > 0 {
            state.partial = Some(full.clone().narrow(2, t * s, overlap));
        }
        let out_t = full.narrow(2, 0, t * s);
        match &self.bias {
            Some(bias) => out_t + bias.clone().reshape([1, out, 1]),
            None => out_t,
        }
    }

    /// The overlap-add with tensor operations: the kernel spans `kernel / stride` blocks of
    /// `stride` taps, block `j` of step `i` landing on outputs `(i + j) * stride..`.
    fn overlap_add_generic(&self, products: Tensor<3>, partial: Tensor<3>) -> Tensor<3> {
        let [b, _, t] = products.dims();
        let (kernel, out, s) = (self.kernel, self.out_channels, self.stride);
        let blocks = kernel / s;
        let overlap = kernel - s;
        let device = products.device();
        let products: Tensor<5> = products.reshape([b, out, blocks, s, t]);
        let mut acc: Option<Tensor<3>> = None;
        for j in 0..blocks {
            let block: Tensor<3> = products
                .clone()
                .narrow(2, j, 1)
                .reshape([b, out, s, t])
                .swap_dims(2, 3)
                .reshape([b, out, t * s]);
            let mut parts = Vec::new();
            if j > 0 {
                parts.push(Tensor::zeros([b, out, j * s], &device));
            }
            parts.push(block);
            if j + 1 < blocks {
                parts.push(Tensor::zeros([b, out, (blocks - 1 - j) * s], &device));
            }
            let block = Tensor::cat(parts, 2);
            acc = Some(match acc {
                Some(acc) => acc + block,
                None => block,
            });
        }
        let acc = acc.expect("at least one block");
        // The previous tail on the first outputs, the bias on the complete ones.
        let mut head = vec![partial];
        if t * s > overlap {
            head.push(Tensor::zeros([b, out, t * s - overlap], &device));
        }
        head.push(Tensor::zeros([b, out, overlap], &device));
        let acc = acc + Tensor::cat(head, 2);
        match &self.bias {
            Some(bias) => {
                let bias = bias.clone().reshape([1, out, 1]).expand([b, out, t * s]);
                acc + Tensor::cat(vec![bias, Tensor::zeros([b, out, overlap], &device)], 2)
            }
            None => acc,
        }
    }
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;
    use crate::kernels::FORCE_GENERIC;
    use burn::tensor::{Device, Distribution};

    fn rand<const D: usize>(shape: [usize; D]) -> Tensor<D> {
        Tensor::random(shape, Distribution::Normal(0.0, 1.0), &Device::flex())
    }

    fn diff(a: Tensor<3>, b: Tensor<3>) -> f32 {
        assert_eq!(a.dims(), b.dims());
        kernels::host(a)
            .iter()
            .zip(kernels::host(b))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    fn run_both<S: Default>(
        chunks: &[Tensor<3>],
        f: impl Fn(Tensor<3>, &mut S) -> Tensor<3>,
    ) -> f32 {
        let go = || {
            let mut state = S::default();
            Tensor::cat(chunks.iter().map(|c| f(c.clone(), &mut state)).collect(), 2)
        };
        let fast = go();
        FORCE_GENERIC.with(|g| g.set(true));
        let generic = go();
        FORCE_GENERIC.with(|g| g.set(false));
        diff(fast, generic)
    }

    #[test]
    fn conv_generic_matches_kernel() {
        for (k, stride, dil, pad) in [
            (7, 1, 1, PadMode::Constant),
            (3, 1, 2, PadMode::Constant),
            (8, 4, 1, PadMode::Replicate),
            (1, 1, 1, PadMode::Constant),
        ] {
            let weight = rand([5, 3, k]);
            let conv = StreamingConv1d {
                matmul_weight: Some(weight.clone().reshape([5, 3 * k])),
                weight,
                bias: Some(rand([5])),
                kernel: k,
                stride,
                dilation: dil,
                groups: 1,
                pad_mode: pad,
            };
            let chunks: Vec<_> = (0..3).map(|_| rand([1, 3, 8])).collect();
            let d = run_both(&chunks, |x, s: &mut Conv1dState| {
                conv.forward(x, s).unwrap()
            });
            assert!(d < 1e-4, "conv k{k} s{stride} d{dil}: {d}");
        }
    }

    #[test]
    fn conv_transpose_generic_matches_kernel() {
        for (inp, out, k, s, depthwise) in
            [(3, 4, 6, 3, false), (3, 3, 8, 4, true), (2, 5, 4, 4, false)]
        {
            let weight = rand([inp, if depthwise { 1 } else { out }, k]);
            let tap_weight = if depthwise {
                weight.clone().reshape([out * k, 1])
            } else {
                let w = weight.clone().permute([1, 2, 0]).reshape([out * k, inp]);
                Tensor::from_data(w.into_data(), &Device::flex())
            };
            let bias = rand([out]);
            let conv = StreamingConvTranspose1d {
                tap_weight,
                weight,
                groups: if depthwise { inp } else { 1 },
                bias_host: kernels::host(bias.clone()),
                bias: Some(bias),
                out_channels: out,
                kernel: k,
                stride: s,
                depthwise,
            };
            let chunks: Vec<_> = (0..3).map(|_| rand([1, inp, 2])).collect();
            let d = run_both(&chunks, |x, st: &mut ConvTranspose1dState| {
                conv.forward(x, st)
            });
            assert!(d < 1e-4, "convtr {inp} {out} {k} {s}: {d}");
        }
    }
}
