//! The data movement around the matrix multiplications of streaming convolutions, in single
//! passes instead of chains of tensor operations.

/// The columns of a convolution as a matrix multiplication. `previous` (`[batch, channels,
/// p]`) followed by `xs` (`[batch, channels, t]`) is the input; returns the `[batch, channels *
/// kernel, len]` taps and `len`, tap `j` of output `l` being input `l * stride + j * dilation`.
#[allow(clippy::too_many_arguments)]
pub fn im2col(
    previous: &[f32],
    p: usize,
    xs: &[f32],
    (b, c, t): (usize, usize, usize),
    kernel: usize,
    stride: usize,
    dilation: usize,
) -> Option<(Vec<f32>, usize)> {
    let span = (kernel - 1) * dilation + 1;
    if p + t < span {
        return None;
    }
    let len = (p + t - span) / stride + 1;
    let mut out = vec![0f32; b * c * kernel * len];
    let mut row = Vec::with_capacity(p + t);
    for (i, out) in out.chunks_exact_mut(kernel * len).enumerate() {
        row.clear();
        row.extend_from_slice(&previous[i * p..(i + 1) * p]);
        row.extend_from_slice(&xs[i * t..(i + 1) * t]);
        for (j, out) in out.chunks_exact_mut(len).enumerate() {
            let taps = &row[j * dilation..];
            if stride == 1 {
                out.copy_from_slice(&taps[..len]);
            } else {
                out.iter_mut()
                    .zip(taps.iter().step_by(stride))
                    .for_each(|(o, x)| *o = *x);
            }
        }
    }
    Some((out, len))
}

/// The output of a transposed convolution from the products of its inputs with each tap:
/// `products` is `[batch, channels * kernel, time]`, tap `j` of step `t` landing on output
/// `t * stride + j`. Adds `bias` (`channels`) to the first `time * stride` outputs (the
/// complete ones) and `partial` (`[batch, channels, overlap]`, the incomplete outputs of the
/// previous chunk) to the first ones. Returns `[batch, channels, time * stride + overlap]`.
pub fn overlap_add(
    products: &[f32],
    (batch, channels, time): (usize, usize, usize),
    stride: usize,
    bias: &[f32],
    partial: &[f32],
) -> Vec<f32> {
    let overlap = partial.len() / (batch * channels).max(1);
    let kernel = stride + overlap;
    assert_eq!(products.len(), batch * channels * kernel * time);
    assert_eq!(bias.len(), channels);
    let complete = time * stride;
    let len = complete + overlap;
    let mut out = vec![0f32; batch * channels * len];
    for (row, out) in out.chunks_exact_mut(len).enumerate() {
        out[..complete].fill(bias[row % channels]);
        let partial = &partial[row * overlap..(row + 1) * overlap];
        out.iter_mut().zip(partial).for_each(|(o, p)| *o += p);
        let products = &products[row * kernel * time..(row + 1) * kernel * time];
        for (tap, products) in products.chunks_exact(time).enumerate() {
            for (step, &value) in products.iter().enumerate() {
                out[step * stride + tap] += value;
            }
        }
    }
    out
}
