use rayon::prelude::*;

use super::dot;

/// `out = x · wᵀ (+ bias)` for a single row `x` (`k` values) and `w` (`[n, k]`, row-major):
/// the products of streaming inference, bound by memory bandwidth, split over the threads of
/// the current rayon pool.
pub fn matvec(x: &[f32], w: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    let k = x.len();
    let n = out.len();
    assert_eq!(w.len(), n * k, "matvec: weight is not [{n}, {k}]");
    // Enough rows per task to amortize scheduling, enough tasks to balance the cores.
    let rows = (n / (4 * rayon::current_num_threads())).clamp(8, 256);
    out.par_chunks_mut(rows)
        .zip(w.par_chunks(rows * k))
        .enumerate()
        .for_each(|(block, (out, ws))| {
            dot_rows(x, ws, out);
            if let Some(bias) = bias {
                let bias = &bias[block * rows..];
                out.iter_mut().zip(bias).for_each(|(o, b)| *o += b);
            }
        });
}

with_fma! {
    /// `out[j] = x · ws[j]` for the rows of `ws`.
    fn dot_rows(x: &[f32], ws: &[f32], out: &mut [f32]) {
        for (o, w) in out.iter_mut().zip(ws.chunks_exact(x.len())) {
            *o = dot::<FMA>(x, w);
        }
    }
}
