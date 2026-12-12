//! Scaled dot-product attention, shared by the text encoder, the DiT and the VAE.
//!
//! On Metal, candle's fused SDPA is used where it applies (head dims 32 to 512 from a fixed
//! set, native GQA). Elsewhere attention is computed with matmuls, chunked over queries so the
//! score matrix stays small.

use candle_core::{Device, Tensor};

use crate::Result;

/// The most queries per chunk of the matmul path.
const QUERY_CHUNK: usize = 1024;

/// The score elements per chunk (`B * H * queries * keys`): 64 Mi, 256 MB in f32, however
/// long the sequence (a 8192-token prompt has 32 heads x 8192 keys, so 256-query chunks).
const SCORE_BUDGET: usize = 64 << 20;

/// Head dims candle's Metal SDPA supports.
const SDPA_HEAD_DIMS: [usize; 8] = [32, 64, 72, 80, 96, 128, 256, 512];

/// `softmax(q k^T * scale) v` over q `[B, H, Lq, D]`, k and v `[B, KV, Lk, D]`, with `H` a
/// multiple of `KV`: kv head `j` serves q heads `j * H/KV ..`. If `causal`, query `i` attends
/// to keys up to `i + Lk - Lq`. Returns `[B, H, Lq, D]`.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, causal: bool) -> Result<Tensor> {
    let (_, heads, _, head_dim) = q.dims4()?;
    // candle's f32 SDPA tiles at head dim >= 256 exceed the 32 KB of threadgroup memory
    // ("Failed to create pipeline"; Qwen3.5's full attention has 256): matmul path instead.
    let f32_wide = q.dtype() == candle_core::DType::F32 && head_dim >= 256;
    if q.device().is_metal() && SDPA_HEAD_DIMS.contains(&head_dim) && !f32_wide {
        return Ok(candle_nn::ops::sdpa(
            q,
            k,
            v,
            None,
            causal,
            scale as f32,
            1.0,
        )?);
    }

    let (b, kv_heads, kv_len, _) = k.dims4()?;
    let repeat = |t: &Tensor| -> Result<Tensor> {
        if heads == kv_heads {
            return Ok(t.contiguous()?);
        }
        let n = heads / kv_heads;
        Ok(t.unsqueeze(2)?
            .expand((b, kv_heads, n, kv_len, head_dim))?
            .reshape((b, heads, kv_len, head_dim))?)
    };
    let k_t = repeat(k)?.t()?.contiguous()?;
    let v = repeat(v)?;
    let q_len = q.dim(2)?;
    let chunk = (SCORE_BUDGET / (b * heads * kv_len).max(1)).clamp(16, QUERY_CHUNK);
    let mut chunks = Vec::with_capacity(q_len.div_ceil(chunk));
    for start in (0..q_len).step_by(chunk) {
        let len = chunk.min(q_len - start);
        let qc = q.narrow(2, start, len)?.contiguous()?;
        let mut scores = (qc.matmul(&k_t)? * scale)?;
        if causal {
            let offset = start + kv_len - q_len;
            let mask = causal_mask(len, kv_len, offset, q.device())?;
            scores = scores.broadcast_add(&mask.to_dtype(scores.dtype())?)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        chunks.push(probs.matmul(&v)?);
    }
    Ok(Tensor::cat(&chunks, 2)?)
}

/// `[rows, cols]` additive mask: 0 where `col <= row + offset`, -inf elsewhere.
fn causal_mask(rows: usize, cols: usize, offset: usize, device: &Device) -> Result<Tensor> {
    let mask: Vec<f32> = (0..rows)
        .flat_map(|r| {
            (0..cols).map(move |c| {
                if c <= r + offset {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();
    Ok(Tensor::from_vec(mask, (rows, cols), device)?)
}

/// Naive single-chunk attention, the reference for tests.
#[cfg(test)]
fn reference(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, causal: bool) -> Tensor {
    let (_, heads, q_len, _) = q.dims4().unwrap();
    let kv_heads = k.dim(1).unwrap();
    let n = heads / kv_heads;
    let mut out = Vec::new();
    for h in 0..heads {
        let qh = q.narrow(1, h, 1).unwrap();
        let kh = k.narrow(1, h / n, 1).unwrap();
        let vh = v.narrow(1, h / n, 1).unwrap();
        let mut s = (qh.matmul(&kh.t().unwrap()).unwrap() * scale).unwrap();
        if causal {
            let kv_len = k.dim(2).unwrap();
            let m = causal_mask(q_len, kv_len, kv_len - q_len, &Device::Cpu).unwrap();
            s = s.broadcast_add(&m).unwrap();
        }
        let p = candle_nn::ops::softmax(
            &s.to_dtype(candle_core::DType::F64).unwrap(),
            candle_core::D::Minus1,
        )
        .unwrap();
        let p = p.to_dtype(candle_core::DType::F32).unwrap();
        out.push(p.matmul(&vh).unwrap());
    }
    Tensor::cat(&out, 1).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};

    #[test]
    fn gqa_chunked_causal_matches_reference() {
        let q = randn(&[1, 4, 1100, 32], 1);
        let k = randn(&[1, 2, 1100, 32], 2);
        let v = randn(&[1, 2, 1100, 32], 3);
        for causal in [false, true] {
            let y = attention(&q, &k, &v, 0.2, causal).unwrap();
            let r = reference(&q, &k, &v, 0.2, causal);
            assert!(rel_l2(&y, &r) < 1e-5, "causal {causal}: {}", rel_l2(&y, &r));
        }
    }
}
