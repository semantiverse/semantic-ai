use rayon::prelude::*;

use super::{dot, exp, mul_add};

/// A rank-4 f32 tensor whose rows (last dimension) are contiguous: a view into `data`.
#[derive(Debug, Clone, Copy)]
pub struct Rows<'a> {
    pub data: &'a [f32],
    pub offset: usize,
    /// Strides of the first three dimensions; the last one is 1.
    pub strides: [usize; 3],
    pub dims: [usize; 4],
}

impl<'a> Rows<'a> {
    /// Rows `rows` of matrix `(i, j)`, as a slice starting at the first one, with the stride
    /// between rows.
    fn rows(&self, i: usize, j: usize, rows: std::ops::Range<usize>) -> (&'a [f32], usize) {
        let start = self.offset + i * self.strides[0] + j * self.strides[1];
        let stride = self.strides[2];
        let end = start + rows.end.saturating_sub(1) * stride + self.dims[3];
        let data = if rows.is_empty() {
            &[][..]
        } else {
            &self.data[start + rows.start * stride..end]
        };
        (data, stride)
    }
}

/// Causal attention of the queries `q` (`[batch, heads, t, head_dim]`, at absolute positions
/// `position..position + t`) over the keys and values `k`, `v` (`[batch, kv_heads, n,
/// head_dim]`, at absolute positions `first_key..first_key + n`). Query `p` sees key `j` when
/// `j <= p` and `p - j < context`: a contiguous range of keys, so no mask is built. Heads share
/// key-value heads in groups of `heads / kv_heads`.
///
/// Returns `[batch, t, heads, head_dim]`, contiguous.
pub fn attention(
    q: Rows,
    k: Rows,
    v: Rows,
    position: usize,
    first_key: usize,
    context: Option<usize>,
) -> Vec<f32> {
    let context = context.unwrap_or(usize::MAX);
    let [b, h, t, d] = q.dims;
    let [_, kv_heads, n, _] = k.dims;
    assert!(
        k.dims == v.dims && k.dims[0] == b && k.dims[3] == d && h % kv_heads == 0,
        "attention: shapes {:?} {:?} {:?}",
        q.dims,
        k.dims,
        v.dims
    );
    let scale = (d as f32).powf(-0.5);
    let mut out = vec![0f32; b * t * h * d];
    // One task per query, in the `[batch, t, heads]` order of the output.
    let run = |index: usize, out: &mut [f32]| {
        let (batch, rest) = (index / (t * h), index % (t * h));
        let (step, head) = (rest / h, rest % h);
        let kv_head = head / (h / kv_heads);
        let query = position + step;
        // Visible keys, as indices into `k` and `v`.
        let first = query
            .saturating_sub(context.saturating_sub(1))
            .max(first_key)
            - first_key;
        let end = (query + 1).saturating_sub(first_key).min(n);
        let (q, _) = q.rows(batch, head, step..step + 1);
        let (keys, key_stride) = k.rows(batch, kv_head, first..end);
        let (values, value_stride) = v.rows(batch, kv_head, first..end);
        attend(
            q,
            (keys, key_stride),
            (values, value_stride),
            end.saturating_sub(first),
            scale,
            out,
        );
    };
    if b * t * h * n * d >= 1 << 16 {
        out.par_chunks_mut(d)
            .enumerate()
            .for_each(|(i, out)| run(i, out));
    } else {
        out.chunks_mut(d)
            .enumerate()
            .for_each(|(i, out)| run(i, out));
    }
    out
}

with_fma! {
    /// `out = softmax(scale q · keys) · values` over `count` keys and values, given as slices
    /// with the stride between their rows. Leaves `out` at zero when there are none.
    fn attend(
        q: &[f32],
        keys: (&[f32], usize),
        values: (&[f32], usize),
        count: usize,
        scale: f32,
        out: &mut [f32]
    ) {
        fn row((data, stride): (&[f32], usize), j: usize, len: usize) -> &[f32] {
            &data[j * stride..j * stride + len]
        }
        let d = q.len();
        let mut weights: Vec<f32> = (0..count)
            .map(|j| scale * dot::<FMA>(q, row(keys, j, d)))
            .collect();
        let Some(max) = weights.iter().copied().reduce(f32::max) else {
            return;
        };
        weights.iter_mut().for_each(|w| *w = exp::<FMA>(*w - max));
        let sum: f32 = weights.iter().sum();
        for (j, w) in weights.iter().enumerate() {
            let w = w / sum;
            for (o, v) in out.iter_mut().zip(row(values, j, d)) {
                *o = mul_add::<FMA>(w, *v, *o);
            }
        }
    }
}
