//! Fast paths of the streaming steps on burn's flex CPU backend, through primitive access, with
//! generic burn fallbacks for every other device (wgpu, CUDA...). The arithmetic is shared with
//! the candle implementation, in [`semantic_voice_core::kernels`].

use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation, module};
pub use semantic_voice_core::kernels::Activation;

#[cfg(feature = "flex")]
thread_local! {
    /// Tests compare the generic paths against the kernels on the same thread.
    pub(crate) static FORCE_GENERIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "flex")]
mod flex {
    use super::FORCE_GENERIC;
    use burn::backend::Flex;
    use burn::tensor::{Tensor, TensorData};
    pub use burn_flex::FlexTensor;

    /// `SEMANTIC_VOICE_BURN_GENERIC=1` disables the kernels, to test the generic paths on CPU.
    pub fn disabled() -> bool {
        static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        FORCE_GENERIC.with(|f| f.get())
            || *DISABLED.get_or_init(|| {
                std::env::var("SEMANTIC_VOICE_BURN_GENERIC").is_ok_and(|v| v == "1")
            })
    }

    /// The flex primitive of `t`, `None` on other backends.
    pub fn get<const D: usize>(t: &Tensor<D>) -> Option<FlexTensor> {
        if disabled() {
            return None;
        }
        let p = t.clone().try_into_primitive::<Flex>().ok()?;
        (p.dtype() == burn::tensor::DType::F32).then_some(p)
    }

    /// The flex primitive of a block-quantized (blocks of 32 along rows) contiguous tensor.
    pub fn quantized(t: &Tensor<2>) -> Option<burn_flex::FlexQTensor> {
        if disabled() {
            return None;
        }
        use burn::backend::{BackendTensor, DispatchKindConversion};
        let dispatch = t.clone().into_dispatch();
        let BackendTensor::Quantized(q) =
            <burn::tensor::DispatchTensor as DispatchKindConversion<Flex>>::try_into_backend(
                dispatch,
            )
            .ok()?
        else {
            return None;
        };
        let block = q.scheme_block_size_ok();
        (block && q.tensor().layout().contiguous_offsets() == Some((0, t.dims()[0] * t.dims()[1])))
            .then_some(q)
    }

    trait BlockCheck {
        fn scheme_block_size_ok(&self) -> bool;
    }

    impl BlockCheck for burn_flex::FlexQTensor {
        fn scheme_block_size_ok(&self) -> bool {
            use burn::backend::TensorMetadata;
            match self.dtype() {
                burn::tensor::DType::QFloat(scheme) => scheme.block_size().is_some_and(|b| {
                    b.as_slice().iter().rev().copied().next() == Some(32) && b.num_elements() == 32
                }),
                _ => false,
            }
        }
    }

    pub fn wrap<const D: usize>(values: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        Tensor::from_primitive::<Flex>(FlexTensor::from_data(TensorData::new(values, shape)))
    }

    /// Contiguous f32 values (copied only when the layout is not contiguous).
    pub fn values(t: &FlexTensor) -> std::borrow::Cow<'_, [f32]> {
        match t.layout().contiguous_offsets() {
            Some((start, end)) => std::borrow::Cow::Borrowed(&t.storage::<f32>()[start..end]),
            None => std::borrow::Cow::Owned(t.to_contiguous().storage::<f32>().to_vec()),
        }
    }

    /// A rank-4 view with contiguous rows, for the attention kernel.
    pub fn rows(t: &FlexTensor) -> Option<semantic_voice_core::kernels::Rows<'_>> {
        let layout = t.layout();
        if layout.num_dims() != 4 {
            return None;
        }
        let dims: [usize; 4] = layout.shape().dims::<4>();
        let strides = layout.strides();
        if strides[3] != 1 || strides.iter().any(|&s| s < 0) {
            return None;
        }
        Some(semantic_voice_core::kernels::Rows {
            data: t.storage::<f32>(),
            offset: layout.start_offset(),
            strides: [
                strides[0] as usize,
                strides[1] as usize,
                strides[2] as usize,
            ],
            dims: [dims[0], dims[1], dims[2], dims[3]],
        })
    }
}

/// Whether `t` lives on the flex CPU backend (with the kernels enabled).
pub fn is_flex<const D: usize>(t: &Tensor<D>) -> bool {
    #[cfg(feature = "flex")]
    {
        flex::get(t).is_some()
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = t;
        false
    }
}

/// Values of a tensor, as f32 on the host.
pub fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .expect("f32")
}

pub fn from_vec<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    #[cfg(feature = "flex")]
    if device == &Device::flex() {
        return flex::wrap(values, shape);
    }
    Tensor::from_data(TensorData::new(values, shape), device)
}

/// Element-wise activation.
pub fn activate<const D: usize>(act: Activation, xs: Tensor<D>) -> Tensor<D> {
    #[cfg(feature = "flex")]
    if let Some(p) = flex::get(&xs) {
        let mut values = flex::values(&p).into_owned();
        semantic_voice_core::kernels::apply_activation(act, &mut values);
        return flex::wrap(values, xs.dims());
    }
    match act {
        Activation::Elu => activation::elu(xs, 1.0),
        Activation::GeluTanh => activation::gelu_approximate(xs),
        Activation::Silu => activation::silu(xs),
    }
}

/// The weights of a linear layer: `[out, in]` row-major f32, or 8-bit blocks of 32 along `in`.
#[derive(Debug, Clone)]
pub enum LinearWeight {
    Dense(Tensor<2>),
    /// `[in, out]`, materialized once: GPU matmuls of a row by a transposed view are several
    /// times slower than by a contiguous matrix. Dense, or quantized in blocks of 32 along
    /// `out` (on wgpu, a quantized matrix used through a transposed view is far slower still).
    Transposed(Tensor<2>),
    /// burn's block-quantized tensor (Q8S, blocks of 32 along `in`).
    Quantized(Tensor<2>),
    /// The same on flex, as its primitive, which the int8 kernel reads in place. Held directly:
    /// cloning a quantized `Tensor` (as every operation on it does) copies its scales.
    #[cfg(feature = "flex")]
    FlexQuantized(std::sync::Arc<burn_flex::FlexQTensor>),
}

impl LinearWeight {
    /// Wraps a quantized tensor, as its flex primitive when it can take the int8 kernel.
    pub fn quantized(weight: Tensor<2>) -> Self {
        #[cfg(feature = "flex")]
        if let Some(q) = flex::quantized(&weight) {
            return Self::FlexQuantized(std::sync::Arc::new(q));
        }
        Self::Quantized(weight)
    }
}

/// `xs · wᵀ + bias` over the last dimension.
pub fn linear<const D: usize>(
    xs: Tensor<D>,
    weight: &LinearWeight,
    bias: Option<&Tensor<1>>,
) -> Tensor<D> {
    let dims = xs.dims();
    let k = dims[D - 1];
    #[cfg(feature = "flex")]
    if let Some(p) = flex::get(&xs) {
        let x = flex::values(&p);
        let rows = x.len() / k;
        let bias_p = bias.and_then(flex::get);
        let bias_v = bias_p.as_ref().map(flex::values);
        let bias_s = bias_v.as_deref();
        match weight {
            LinearWeight::Dense(w) if rows == 1 => {
                if let Some(wp) = flex::get(w) {
                    let wv = flex::values(&wp);
                    let n = wv.len() / k;
                    let mut out = vec![0f32; n];
                    semantic_voice_core::kernels::matvec(&x, &wv, bias_s, &mut out);
                    let mut shape = dims;
                    shape[D - 1] = n;
                    return flex::wrap(out, shape);
                }
            }
            LinearWeight::FlexQuantized(q) => {
                let n = q.tensor().layout().shape().dims::<2>()[0];
                let m = semantic_voice_core::kernels::Q8Matrix {
                    values: q.tensor().storage::<i8>(),
                    scales: q.scales(),
                    n,
                    k,
                };
                let mut out = vec![0f32; rows * n];
                semantic_voice_core::kernels::q8_matmul(&x, m, bias_s, &mut out);
                let mut shape = dims;
                shape[D - 1] = n;
                return flex::wrap(out, shape);
            }
            _ => {}
        }
    }
    if let LinearWeight::Transposed(wt) = weight {
        let n = wt.dims()[1];
        let x2: Tensor<2> = xs.reshape([dims[..D - 1].iter().product::<usize>(), k]);
        let mut y = x2.matmul(wt.clone());
        if let Some(b) = bias {
            y = y + b.clone().unsqueeze::<2>();
        }
        let mut shape = dims;
        shape[D - 1] = n;
        return y.reshape(shape);
    }
    let w = match weight {
        LinearWeight::Dense(w) => w.clone(),
        LinearWeight::Transposed(_) => unreachable!("handled above"),
        LinearWeight::Quantized(weight) => weight.clone(),
        #[cfg(feature = "flex")]
        LinearWeight::FlexQuantized(q) => {
            use burn::backend::{BackendTensor, DispatchKindConversion, Flex};
            Tensor::from_dispatch(<burn::tensor::DispatchTensor as DispatchKindConversion<
                Flex,
            >>::from_backend(BackendTensor::Quantized(
                q.as_ref().clone(),
            )))
        }
    };
    let n = w.dims()[0];
    let x2: Tensor<2> = xs.reshape([dims[..D - 1].iter().product::<usize>(), k]);
    let mut y = x2.matmul(w.transpose());
    if let Some(b) = bias {
        y = y + b.clone().unsqueeze::<2>();
    }
    let mut shape = dims;
    shape[D - 1] = n;
    y.reshape(shape)
}

/// Causal attention, see [`semantic_voice_core::kernels::attention`]: `q` `[b, h, t, d]`, `k`,
/// `v` `[b, kvh, n, d]`. Returns `[b, t, h, d]`.
pub fn attention(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    position: usize,
    first_key: usize,
    context: Option<usize>,
) -> Tensor<4> {
    let [b, h, t, d] = q.dims();
    let [_, kvh, n, _] = k.dims();
    #[cfg(feature = "flex")]
    if let (Some(qp), Some(kp), Some(vp)) = (flex::get(&q), flex::get(&k), flex::get(&v)) {
        let qc = qp.to_contiguous();
        if let (Some(qr), Some(kr), Some(vr)) = (flex::rows(&qc), flex::rows(&kp), flex::rows(&vp))
        {
            let out =
                semantic_voice_core::kernels::attention(qr, kr, vr, position, first_key, context);
            return flex::wrap(out, [b, t, h, d]);
        }
    }
    let device = q.device();
    let (k, v) = if kvh != h {
        let rep = h / kvh;
        let r = |x: Tensor<4>| {
            x.unsqueeze_dim::<5>(2)
                .expand([b, kvh, rep, n, d])
                .reshape([b, h, n, d])
        };
        (r(k), r(v))
    } else {
        (k, v)
    };
    let visible = |qi: usize, ki: usize| ki <= qi && context.is_none_or(|c| qi - ki < c);
    if n > 0
        && (position..position + t)
            .all(|qi| visible(qi, first_key) && visible(qi, first_key + n - 1))
    {
        // Every query sees every key (single steps over a cache trimmed to the window): burn's
        // fused attention, one kernel on the CubeCL backends.
        return module::attention(q, k, v, None, None, Default::default()).swap_dims(1, 2);
    }
    let scores = q
        .matmul(k.swap_dims(2, 3))
        .mul_scalar((d as f64).powf(-0.5));
    let mask: Vec<bool> = (position..position + t)
        .flat_map(|qi| {
            (first_key..first_key + n)
                .map(move |ki| !(ki <= qi && context.is_none_or(|c| qi - ki < c)))
        })
        .collect();
    let mask = Tensor::<4, Bool>::from_data(TensorData::new(mask, [1, 1, t, n]), &device)
        .expand([b, h, t, n]);
    let scores = scores.mask_fill(mask, f32::NEG_INFINITY);
    let weights = activation::softmax(scores, 3);
    weights.matmul(v).swap_dims(1, 2)
}

/// Interleaved rotary embedding (`rope_i`): pairs `(x[2i], x[2i+1])` rotated by
/// `positions[t] * inv_freq[i]`. `xs` is `[b, h, t, d]`.
pub fn rope(
    xs: Tensor<4>,
    cos: &[f32],
    sin: &[f32],
    tables: Option<&(Tensor<4>, Tensor<4>)>,
) -> Tensor<4> {
    let [b, h, t, d] = xs.dims();
    let half = d / 2;
    #[cfg(feature = "flex")]
    if let Some(p) = flex::get(&xs) {
        let mut v = flex::values(&p).into_owned();
        for (row, x) in v.chunks_exact_mut(d).enumerate() {
            let step = row % t;
            let (c, s) = (&cos[step * half..], &sin[step * half..]);
            for i in 0..half {
                let (a, bb) = (x[2 * i], x[2 * i + 1]);
                x[2 * i] = a * c[i] - bb * s[i];
                x[2 * i + 1] = a * s[i] + bb * c[i];
            }
        }
        return flex::wrap(v, [b, h, t, d]);
    }
    // (a, b) -> (a, b) cos + (-b, a) sin: the pairs swapped, with the sign in the sin table.
    let (cos, sin) = match tables {
        Some((c, s)) => (c.clone(), s.clone()),
        None => rope_tables(cos, sin, t, &xs.device()),
    };
    let pairs: Tensor<5> = xs.clone().reshape([b, h, t, half, 2]);
    let swapped: Tensor<4> = pairs.flip([4]).reshape([b, h, t, d]);
    let _ = half;
    xs * cos + swapped * sin
}

/// The RoPE tables of the generic path as `[1, 1, t, d]` tensors on `device`: each cosine
/// twice, and the sines as `(-s, s)`.
pub fn rope_tables(cos: &[f32], sin: &[f32], t: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
    let d = 2 * cos.len() / t;
    let cos2: Vec<f32> = cos.iter().flat_map(|c| [*c, *c]).collect();
    let sin2: Vec<f32> = sin.iter().flat_map(|s| [-*s, *s]).collect();
    (
        Tensor::<4>::from_data(TensorData::new(cos2, [1, 1, t, d]), device),
        Tensor::<4>::from_data(TensorData::new(sin2, [1, 1, t, d]), device),
    )
}

/// RMSNorm with weight `alpha`.
pub fn rms_norm<const D: usize>(xs: Tensor<D>, alpha: &Tensor<1>, eps: f64) -> Tensor<D> {
    #[cfg(feature = "flex")]
    if let (Some(p), Some(a)) = (flex::get(&xs), flex::get(alpha)) {
        let mut v = flex::values(&p).into_owned();
        let a = flex::values(&a);
        let d = a.len();
        for x in v.chunks_exact_mut(d) {
            let ms = x.iter().map(|x| x * x).sum::<f32>() / d as f32;
            let r = 1.0 / (ms + eps as f32).sqrt();
            x.iter_mut()
                .zip(a.iter())
                .for_each(|(x, a)| *x = *x * r * a);
        }
        return flex::wrap(v, xs.dims());
    }
    let ms = xs.clone().powi_scalar(2).mean_dim(D - 1);
    xs * ms.add_scalar(eps).sqrt().recip() * alpha.clone().unsqueeze::<D>()
}

/// LayerNorm over the last dimension, with optional affine weights.
pub fn layer_norm<const D: usize>(
    xs: Tensor<D>,
    weight: Option<&Tensor<1>>,
    bias: Option<&Tensor<1>>,
    eps: f64,
) -> Tensor<D> {
    let d = xs.dims()[D - 1];
    #[cfg(feature = "flex")]
    if let Some(p) = flex::get(&xs) {
        let mut v = flex::values(&p).into_owned();
        let w = weight.and_then(flex::get);
        let bp = bias.and_then(flex::get);
        let (w, bb) = (w.as_ref().map(flex::values), bp.as_ref().map(flex::values));
        for x in v.chunks_exact_mut(d) {
            let mean = x.iter().sum::<f32>() / d as f32;
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let r = 1.0 / (var + eps as f32).sqrt();
            for (i, x) in x.iter_mut().enumerate() {
                let mut y = (*x - mean) * r;
                if let Some(w) = &w {
                    y *= w[i];
                }
                if let Some(bb) = &bb {
                    y += bb[i];
                }
                *x = y;
            }
        }
        return flex::wrap(v, xs.dims());
    }
    let device = xs.device();
    let ones = Tensor::<1>::ones([d], &device);
    module::layer_norm(xs, weight.cloned().unwrap_or(ones), bias.cloned(), eps)
}

/// `[batch, channels * kernel, len]` taps of `previous ++ xs`, see
/// [`semantic_voice_core::kernels::im2col`]. `None` off flex.
pub fn im2col(
    previous: Option<&Tensor<3>>,
    xs: &Tensor<3>,
    kernel: usize,
    stride: usize,
    dilation: usize,
) -> Option<Tensor<3>> {
    #[cfg(feature = "flex")]
    {
        let [b, c, t] = xs.dims();
        let x = flex::get(xs)?;
        let pp = match previous {
            Some(p) => Some(flex::get(p)?),
            None => None,
        };
        let p = previous.map_or(0, |p| p.dims()[2]);
        let empty: &[f32] = &[];
        let pv = pp.as_ref().map(flex::values);
        let (out, len) = semantic_voice_core::kernels::im2col(
            pv.as_deref().unwrap_or(empty),
            p,
            &flex::values(&x),
            (b, c, t),
            kernel,
            stride,
            dilation,
        )?;
        Some(flex::wrap(out, [b, c * kernel, len]))
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (previous, xs, kernel, stride, dilation);
        None
    }
}

/// See [`semantic_voice_core::kernels::overlap_add`]. `None` off flex.
pub fn overlap_add(
    products: &Tensor<3>,
    channels: usize,
    stride: usize,
    bias: &[f32],
    partial: &Tensor<3>,
) -> Option<Tensor<3>> {
    #[cfg(feature = "flex")]
    {
        let [b, _, time] = products.dims();
        let pr = flex::get(products)?;
        let pa = flex::get(partial)?;
        let overlap = partial.dims()[2];
        let out = semantic_voice_core::kernels::overlap_add(
            &flex::values(&pr),
            (b, channels, time),
            stride,
            bias,
            &flex::values(&pa),
        );
        Some(flex::wrap(out, [b, channels, time * stride + overlap]))
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (products, channels, stride, bias, partial);
        None
    }
}

/// Rows of `table` (`[n, d]`) at `ids`, as `[1, ids.len(), d]`.
pub fn embedding(table: &Tensor<2>, ids: &[u32]) -> Tensor<3> {
    let [_, d] = table.dims();
    #[cfg(feature = "flex")]
    if let Some(p) = flex::get(table) {
        let t = flex::values(&p);
        let mut out = Vec::with_capacity(ids.len() * d);
        for &i in ids {
            out.extend_from_slice(&t[i as usize * d..(i as usize + 1) * d]);
        }
        return flex::wrap(out, [1, ids.len(), d]);
    }
    let device = table.device();
    let ids: Vec<i64> = ids.iter().map(|&i| i as i64).collect();
    let n = ids.len();
    table
        .clone()
        .select(
            0,
            Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), &device),
        )
        .reshape([1, n, d])
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    fn both<T>(f: impl Fn() -> T) -> (T, T) {
        let fast = f();
        FORCE_GENERIC.with(|g| g.set(true));
        let generic = f();
        FORCE_GENERIC.with(|g| g.set(false));
        (fast, generic)
    }

    fn diff<const D: usize>((a, b): (Tensor<D>, Tensor<D>)) -> f32 {
        assert_eq!(a.dims(), b.dims());
        host(a)
            .iter()
            .zip(host(b))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    fn rand<const D: usize>(shape: [usize; D]) -> Tensor<D> {
        Tensor::random(shape, Distribution::Normal(0.0, 1.0), &Device::flex())
    }

    #[test]
    fn generic_paths_match_kernels() {
        let x = rand([1, 3, 64]);
        let w = rand([48, 64]);
        let b = rand([48]);
        let dense = LinearWeight::Dense(w.clone());
        let x1 = rand([1, 1, 64]);
        assert!(
            diff(both(|| linear(x1.clone(), &dense, Some(&b)))) < 1e-4,
            "linear"
        );
        assert!(
            diff(both(|| linear(x.clone(), &dense, Some(&b)))) < 1e-4,
            "linear rows"
        );
        let q = LinearWeight::quantized(crate::nn::quantize_q8(w.clone()));
        let d = diff(both(|| linear(x1.clone(), &q, None)));
        assert!(d < 0.2, "q8 linear {d}");
        for act in [Activation::Elu, Activation::GeluTanh, Activation::Silu] {
            assert!(diff(both(|| activate(act, x.clone()))) < 1e-5, "{act:?}");
        }
        let alpha = rand([64]);
        assert!(
            diff(both(|| rms_norm(x.clone(), &alpha, 1e-8))) < 1e-4,
            "rms"
        );
        assert!(
            diff(both(|| layer_norm(
                x.clone(),
                Some(&alpha),
                Some(&alpha.clone().mul_scalar(0.5)),
                1e-5
            ))) < 1e-4,
            "ln"
        );
        assert!(
            diff(both(|| layer_norm(x.clone(), None, None, 1e-6))) < 1e-4,
            "ln plain"
        );
        // RoPE on a transposed view, as in attention.
        let t = 3;
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..t * 4)
            .map(|i| ((i as f32).cos(), (i as f32).sin()))
            .unzip();
        let qv: Tensor<4> = rand([1, t, 2, 8]).swap_dims(1, 2);
        assert!(
            diff(both(|| rope(qv.clone(), &cos, &sin, None))) < 1e-5,
            "rope"
        );
        // Attention: windowed, grouped, over views.
        let q4: Tensor<4> = rand([1, 3, 4, 8]).swap_dims(1, 2);
        let kbuf = rand([1, 2, 20, 8]);
        let vbuf = rand([1, 2, 20, 8]);
        for (position, first, n, ctx) in [(10, 3, 11, None), (10, 5, 8, Some(6)), (0, 0, 3, None)] {
            let k = kbuf.clone().narrow(2, 2, n);
            let v = vbuf.clone().narrow(2, 2, n);
            let q = q4.clone().narrow(2, 0, 3.min(n));
            let d = diff(both(|| {
                attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    position + 3 - 3.min(n),
                    first,
                    ctx,
                )
            }));
            assert!(d < 1e-4, "attention {position} {first} {n} {ctx:?}: {d}");
        }
        let table = rand([10, 6]);
        assert!(
            diff(both(|| embedding(&table, &[3, 0, 9]))) < 1e-6,
            "embedding"
        );
    }
}
