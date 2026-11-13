//! 8-bit matrix-vector products with int8 dot products, the arithmetic of ggml's `Q8_0` (blocks
//! of 32 values sharing one scale): the input row is quantized in blocks too, and each block
//! pair contributes `scale_w * scale_x * Σ w_i x_i`, the sum over integers.

use rayon::prelude::*;

/// Values per block.
pub const Q8_BLOCK: usize = 32;

/// A row-major `[n, k]` matrix of 8-bit values, one scale per block of [`Q8_BLOCK`] consecutive
/// values of a row (`k` is a multiple of the block size).
#[derive(Debug, Clone, Copy)]
pub struct Q8Matrix<'a> {
    pub values: &'a [i8],
    pub scales: &'a [f32],
    pub n: usize,
    pub k: usize,
}

impl Q8Matrix<'_> {
    fn check(&self) {
        assert!(
            self.k.is_multiple_of(Q8_BLOCK),
            "q8: width {} not a multiple of 32",
            self.k
        );
        assert_eq!(self.values.len(), self.n * self.k, "q8: values");
        assert_eq!(self.scales.len(), self.n * self.k / Q8_BLOCK, "q8: scales");
    }
}

/// Quantizes `x` as candle/ggml do for `Q8_0` products: per block, the scale is
/// `max |x| / 127` rounded to f16, the values `round(x / scale)`.
fn quantize_row(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut values = vec![0i8; x.len()];
    let mut scales = vec![0f32; x.len() / Q8_BLOCK];
    for ((x, q), scale) in x
        .as_chunks::<Q8_BLOCK>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<Q8_BLOCK>().0)
        .zip(&mut scales)
    {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        for (q, v) in q.iter_mut().zip(x) {
            *q = (v * id).round() as i8;
        }
        *scale = half::f16::from_f32(d).to_f32();
    }
    (values, scales)
}

/// `out = x · wᵀ (+ bias)` for a single row `x` (`k` values), over the rayon pool.
pub fn q8_matvec(x: &[f32], w: Q8Matrix, bias: Option<&[f32]>, out: &mut [f32]) {
    q8_matmul(x, w, bias, out)
}

/// `out = x · wᵀ (+ bias)` for the rows of `x` (`[m, k]`), into `out` (`[m, n]`), over the
/// rayon pool. Each task takes a block of weight rows through all the input rows, so that the
/// weights are read from memory once.
pub fn q8_matmul(x: &[f32], w: Q8Matrix, bias: Option<&[f32]>, out: &mut [f32]) {
    w.check();
    let (n, k) = (w.n, w.k);
    assert!(x.len().is_multiple_of(k), "q8: input width");
    let m = x.len() / k;
    assert_eq!(out.len(), m * n);
    let quantized: Vec<(Vec<i8>, Vec<f32>)> = x.chunks_exact(k).map(quantize_row).collect();
    let blocks = k / Q8_BLOCK;
    let rows = (n / (4 * rayon::current_num_threads())).clamp(8, 256);
    let compute = |chunk: usize, out: &mut [f32]| {
        // `out` holds, for each input row, the outputs `chunk * rows..`.
        let first = chunk * rows;
        let count = out.len() / m;
        for j in 0..count {
            let r = first + j;
            let values = &w.values[r * k..(r + 1) * k];
            let scales = &w.scales[r * blocks..(r + 1) * blocks];
            let b = bias.map_or(0.0, |b| b[r]);
            for (i, (xq, xs)) in quantized.iter().enumerate() {
                out[i * count + j] = dot_q8(values, scales, xq, xs) + b;
            }
        }
    };
    if m == 1 {
        out.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(chunk, out)| compute(chunk, out));
    } else {
        // Per chunk of weight rows, `[m, rows]`, scattered into `[m, n]` afterwards.
        let chunks: Vec<Vec<f32>> = (0..n.div_ceil(rows))
            .into_par_iter()
            .map(|chunk| {
                let count = rows.min(n - chunk * rows);
                let mut part = vec![0f32; m * count];
                compute(chunk, &mut part);
                part
            })
            .collect();
        for (chunk, part) in chunks.iter().enumerate() {
            let count = part.len() / m;
            for i in 0..m {
                out[i * n + chunk * rows..i * n + chunk * rows + count]
                    .copy_from_slice(&part[i * count..(i + 1) * count]);
            }
        }
    }
}

/// Σ over blocks of `ws_b xs_b Σ w_i x_i`.
#[inline]
fn dot_q8(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU supports the features enabled for the function.
        return unsafe { dot_q8_avx2(w, ws, x, xs) };
    }
    dot_q8_generic(w, ws, x, xs)
}

#[inline(always)]
fn dot_q8_generic(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> f32 {
    let mut sum = 0f32;
    for (((w, x), ws), xs) in w
        .as_chunks::<Q8_BLOCK>()
        .0
        .iter()
        .zip(x.as_chunks::<Q8_BLOCK>().0)
        .zip(ws)
        .zip(xs)
    {
        let dot: i32 = w.iter().zip(x).map(|(&a, &b)| a as i32 * b as i32).sum();
        sum += ws * xs * dot as f32;
    }
    sum
}

/// The AVX2 kernel of ggml's `ggml_vec_dot_q8_0_q8_0`: signs moved onto `x` so that
/// `maddubs` (unsigned × signed) multiplies 32 pairs at once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_q8_avx2(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = ws.len();
    debug_assert!(w.len() == blocks * Q8_BLOCK && x.len() == w.len() && xs.len() == blocks);
    let mut acc = _mm256_setzero_ps();
    let ones = _mm256_set1_epi16(1);
    for b in 0..blocks {
        // SAFETY: both slices hold `blocks` whole blocks; loads are unaligned.
        let (wv, xv) = unsafe {
            (
                _mm256_loadu_si256(w.as_ptr().add(b * Q8_BLOCK) as *const __m256i),
                _mm256_loadu_si256(x.as_ptr().add(b * Q8_BLOCK) as *const __m256i),
            )
        };
        let abs_w = _mm256_sign_epi8(wv, wv);
        let signed_x = _mm256_sign_epi8(xv, wv);
        let pairs = _mm256_maddubs_epi16(abs_w, signed_x);
        let quads = _mm256_madd_epi16(pairs, ones);
        let scale = _mm256_set1_ps(ws[b] * xs[b]);
        acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(quads), acc);
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s = _mm_add_ps(hi, lo);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantize_matrix(w: &[f32]) -> (Vec<i8>, Vec<f32>) {
        let mut values = vec![0i8; w.len()];
        let mut scales = vec![];
        for (w, q) in w
            .as_chunks::<Q8_BLOCK>()
            .0
            .iter()
            .zip(values.as_chunks_mut::<Q8_BLOCK>().0)
        {
            let d = w.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            for (q, v) in q.iter_mut().zip(w) {
                *q = (v / d).round() as i8;
            }
            scales.push(d);
        }
        (values, scales)
    }

    #[test]
    fn q8_matvec_is_close_to_f32() {
        let (n, k) = (300, 256);
        let mut seed = 1u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let w: Vec<f32> = (0..n * k).map(|_| rand()).collect();
        let x: Vec<f32> = (0..k).map(|_| rand()).collect();
        let bias: Vec<f32> = (0..n).map(|_| rand()).collect();
        let (values, scales) = quantize_matrix(&w);
        let m2: Vec<f32> = x.iter().chain(&x).map(|v| v * 0.5).collect();
        let mut out2 = vec![0f32; 2 * n];
        let m = Q8Matrix {
            values: &values,
            scales: &scales,
            n,
            k,
        };
        let mut out = vec![0f32; n];
        q8_matvec(&x, m, Some(&bias), &mut out);
        q8_matmul(&m2, m, None, &mut out2);
        for j in 0..n {
            assert!((out2[j] - out2[n + j]).abs() < 1e-6);
            assert!((2.0 * out2[j] - (out[j] - bias[j])).abs() < 0.05);
        }
        let (xq, xs) = quantize_row(&x);
        for j in 0..n {
            let exact: f32 = w[j * k..(j + 1) * k]
                .iter()
                .zip(&x)
                .map(|(a, b)| a * b)
                .sum();
            let generic = dot_q8_generic(
                &values[j * k..(j + 1) * k],
                &scales[j * 8..(j + 1) * 8],
                &xq,
                &xs,
            );
            assert!(
                (out[j] - bias[j] - exact).abs() < 0.06,
                "{j}: {} vs {exact}, generic {generic}",
                out[j] - bias[j]
            );
            assert!((out[j] - bias[j] - generic).abs() < 1e-4);
        }
    }
}
