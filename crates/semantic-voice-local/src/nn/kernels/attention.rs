use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape, Tensor};
use semantic_voice_core::kernels as core;

use super::is_cpu_f32;

/// Causal attention of the queries `q` (`[batch, heads, t, head_dim]`, at absolute positions
/// `position..position + t`) over the keys and values `k`, `v` (`[batch, kv_heads, n,
/// head_dim]`, at absolute positions `first_key..first_key + n`, rows contiguous). Query `p`
/// sees key `j` when `j <= p` and `p - j < context`: a contiguous range of keys, so no mask is
/// built. Heads share key-value heads in groups of `heads / kv_heads`.
///
/// Returns `[batch, t, heads, head_dim]`, or `None` when the inputs are not f32 on CPU.
pub fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    position: usize,
    first_key: usize,
    context: Option<usize>,
) -> Result<Option<Tensor>> {
    if !(is_cpu_f32(q) && is_cpu_f32(k) && is_cpu_f32(v)) {
        return Ok(None);
    }
    let op = Attention {
        position,
        first_key,
        context: context.unwrap_or(usize::MAX),
    };
    q.contiguous()?.apply_op3_no_bwd(k, v, &op).map(Some)
}

struct Attention {
    position: usize,
    first_key: usize,
    context: usize,
}

/// A rank-4 tensor whose rows (last dimension) are contiguous.
fn rows<'a>(storage: &'a CpuStorage, layout: &Layout, what: &str) -> Result<core::Rows<'a>> {
    let (CpuStorage::F32(data), &[s0, s1, s2, 1], &[d0, d1, d2, d3]) =
        (storage, layout.stride(), layout.dims())
    else {
        candle_core::bail!("attention: {what} must be rank-4 f32 with contiguous rows");
    };
    Ok(core::Rows {
        data,
        offset: layout.start_offset(),
        strides: [s0, s1, s2],
        dims: [d0, d1, d2, d3],
    })
}

impl CustomOp3 for Attention {
    fn name(&self) -> &'static str {
        "attention-f32"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (q, k, v) = (
            rows(s1, l1, "queries")?,
            rows(s2, l2, "keys")?,
            rows(s3, l3, "values")?,
        );
        let [b, h, t, d] = q.dims;
        let [_, kv_heads, _, _] = k.dims;
        if k.dims != v.dims || k.dims[0] != b || k.dims[3] != d || h % kv_heads != 0 {
            candle_core::bail!("attention: shapes {:?} {:?} {:?}", q.dims, k.dims, v.dims);
        }
        let context = (self.context != usize::MAX).then_some(self.context);
        let out = core::attention(q, k, v, self.position, self.first_key, context);
        Ok((CpuStorage::F32(out), Shape::from((b, t, h, d))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::kernels::max_diff;
    use candle_core::Device;

    #[test]
    fn attention_matches_candle() {
        let dev = Device::Cpu;
        let (heads, kv_heads, d) = (4, 2, 8);
        // (queries, keys, position of the first query, position of the first key, context)
        for (t, n, position, first_key, context) in [
            (1, 1, 0, 0, None),
            (1, 9, 8, 0, None),
            (5, 12, 7, 0, None),
            (5, 12, 10, 3, Some(4)),
            (3, 6, 20, 17, Some(6)),
        ] {
            let q = Tensor::randn(0f32, 1.0, (1, heads, t, d), &dev).unwrap();
            // Views into larger buffers, as handed out by the caches.
            let buffer = |_| Tensor::randn(0f32, 1.0, (1, kv_heads, n + 5, d), &dev).unwrap();
            let (k, v) = (buffer(0), buffer(1));
            let (k, v) = (k.narrow(2, 2, n).unwrap(), v.narrow(2, 2, n).unwrap());
            let got = attention(&q, &k, &v, position, first_key, context)
                .unwrap()
                .unwrap();

            let repeat = |x: &Tensor| {
                x.unsqueeze(2)
                    .unwrap()
                    .broadcast_as((1, kv_heads, heads / kv_heads, n, d))
                    .unwrap()
                    .reshape((1, heads, n, d))
                    .unwrap()
            };
            let mask: Vec<f32> = (position..position + t)
                .flat_map(|q| {
                    (first_key..first_key + n).map(move |k| {
                        let visible = k <= q && context.is_none_or(|c| q - k < c);
                        if visible { 0.0 } else { f32::NEG_INFINITY }
                    })
                })
                .collect();
            let mask = Tensor::from_vec(mask, (1, 1, t, n), &dev).unwrap();
            let scores = (q.matmul(&repeat(&k).t().unwrap()).unwrap() / (d as f64).sqrt())
                .unwrap()
                .broadcast_add(&mask)
                .unwrap();
            let weights = candle_nn::ops::softmax_last_dim(&scores).unwrap();
            let expected = weights
                .matmul(&repeat(&v))
                .unwrap()
                .transpose(1, 2)
                .unwrap();
            assert!(max_diff(&got, &expected) < 1e-5, "t {t}, n {n}");
        }
    }
}
