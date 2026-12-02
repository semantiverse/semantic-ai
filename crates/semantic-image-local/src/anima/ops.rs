//! The Anima DiT's hot ops: a fused Metal kernel where it applies, candle ops elsewhere (the
//! CPU path is the reference for tests).

use candle_core::{D, DType, Tensor};

use crate::Result;

#[cfg(feature = "metal")]
fn fused(x: &Tensor) -> bool {
    super::metal::applies(x)
}

/// `layer_norm(x) * (1 + scale) + shift` over the last dim (no affine), x f32; out `dtype`.
pub fn ln_modulate(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f64,
    dtype: DType,
) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(x) && matches!(dtype, DType::F32 | DType::F16) {
        return Ok(super::metal::ln_modulate(x, scale, shift, eps, dtype)?);
    }
    let y = layer_norm(x, eps)?;
    let y = y.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(shift)?;
    Ok(y.to_dtype(dtype)?)
}

/// LayerNorm without affine parameters, in f32.
pub fn layer_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let mean = x.mean_keepdim(D::Minus1)?;
    let c = x.broadcast_sub(&mean)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(c.broadcast_div(&(var + eps)?.sqrt()?)?)
}

/// RMSNorm with weight `w`, in f32.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    Ok(candle_nn::ops::rms_norm(
        &x,
        &w.to_dtype(DType::F32)?,
        eps as f32,
    )?)
}

/// `x + y * gate`; in place in `x` on Metal (x f32).
pub fn add_gated(x: Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(&x) && x.is_contiguous() && x.dtype() == DType::F32 {
        super::metal::add_gated(&x, gate, y)?;
        return Ok(x);
    }
    Ok((&x + y.to_dtype(x.dtype())?.broadcast_mul(gate)?)?)
}

/// Rope tables: f32 cos and sin `[L, D/2]`, and both stacked `[2, L, D/2]` for the kernel.
#[derive(Debug, Clone)]
pub struct Rope {
    pub cos: Tensor,
    pub sin: Tensor,
    pub cos_sin: Tensor,
}

impl Rope {
    /// From angles `[L, D/2]` (row-major).
    pub fn from_angles(angles: &[f32], len: usize, device: &candle_core::Device) -> Result<Self> {
        let half = angles.len() / len.max(1);
        let cos: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
        let sin: Vec<f32> = angles.iter().map(|a| a.sin()).collect();
        let cos = Tensor::from_vec(cos, (len, half), device)?;
        let sin = Tensor::from_vec(sin, (len, half), device)?;
        let cos_sin = Tensor::stack(&[&cos, &sin], 0)?;
        Ok(Self { cos, sin, cos_sin })
    }
}

/// The `[L, H * D]` part `x` (a column range of a fused projection) as heads `[1, H, L, D]`
/// in `out`, RMS-normalized by `norm` and rotated (half-split) by `rope` if given.
pub fn to_heads(
    x: &Tensor,
    heads: usize,
    norm: Option<&Tensor>,
    rope: Option<&Rope>,
    eps: f64,
    out: DType,
) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(x)
        && matches!(x.dtype(), DType::F32 | DType::F16)
        && matches!(out, DType::F32 | DType::F16)
    {
        return Ok(super::metal::to_heads(
            x,
            heads,
            norm,
            rope.map(|r| &r.cos_sin),
            eps,
            out,
        )?);
    }
    let (l, w) = x.dims2()?;
    let d = w / heads;
    let t = x.reshape((1, l, heads, d))?;
    let t = match norm {
        Some(n) => rms_norm(&t, n, eps)?,
        None => t.to_dtype(DType::F32)?,
    };
    let t = t.transpose(1, 2)?.contiguous()?;
    let t = match rope {
        Some(r) => candle_nn::rotary_emb::rope(&t, &r.cos, &r.sin)?,
        None => t,
    };
    Ok(t.to_dtype(out)?)
}

/// `[1, H, L, D]` to `[L, H * D]`.
pub fn from_heads(x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(x) && matches!(x.dtype(), DType::F32 | DType::F16) {
        return Ok(super::metal::from_heads(x)?);
    }
    let (_, h, l, d) = x.dims4()?;
    Ok(x.transpose(1, 2)?.reshape((l, h * d))?)
}

/// Exact (erf) GELU; in place on Metal.
pub fn gelu(x: Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if fused(&x) && x.is_contiguous() && matches!(x.dtype(), DType::F32 | DType::F16) {
        super::metal::gelu_erf_(&x)?;
        return Ok(x);
    }
    Ok(x.gelu_erf()?)
}

/// A bias-free (or biased) linear layer `y = x W^T (+ b)` on a dense weight, computed in the
/// weight's dtype; the output keeps it.
#[derive(Debug, Clone)]
pub struct Lin {
    pub w: Tensor,
    pub b: Option<Tensor>,
}

impl Lin {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (n, k) = self.w.dims2()?;
        let mut dims = x.dims().to_vec();
        dims.pop();
        dims.push(n);
        let x2 = x.to_dtype(self.w.dtype())?.reshape(((), k))?;
        let y = x2.matmul(&self.w.t()?)?.reshape(dims)?;
        Ok(match &self.b {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }

    pub fn out_features(&self) -> usize {
        self.w.dim(0).unwrap_or(0)
    }
}

/// Attention over heads `[1, H, L, D]`.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let d = q.dim(3)?;
    crate::attention::attention(q, k, v, 1.0 / (d as f64).sqrt(), false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};
    use candle_core::Device;

    #[test]
    fn to_heads_matches_manual() {
        let x = randn(&[5, 12], 1);
        let h = to_heads(&x.narrow(1, 4, 8).unwrap(), 2, None, None, 1e-6, DType::F32).unwrap();
        assert_eq!(h.dims(), [1, 2, 5, 4]);
        let back = from_heads(&h).unwrap();
        assert_eq!(rel_l2(&back, &x.narrow(1, 4, 8).unwrap()), 0.0);
        let angles: Vec<f32> = (0..10).map(|i| i as f32 * 0.1).collect();
        let rope = Rope::from_angles(&angles, 5, &Device::Cpu).unwrap();
        let w = randn(&[4], 2);
        let r = to_heads(
            &x.narrow(1, 0, 8).unwrap(),
            2,
            Some(&w),
            Some(&rope),
            1e-6,
            DType::F32,
        )
        .unwrap();
        // Head 1 of token 3: norm then rotate pairs (j, j + 2).
        let row: Vec<f32> = x
            .narrow(1, 4, 4)
            .unwrap()
            .get(3)
            .unwrap()
            .to_vec1()
            .unwrap();
        let wv: Vec<f32> = w.to_vec1().unwrap();
        let ms = row.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let n: Vec<f32> = row
            .iter()
            .zip(&wv)
            .map(|(v, w)| v / (ms + 1e-6).sqrt() * w)
            .collect();
        let got: Vec<f32> = r
            .get(0)
            .unwrap()
            .get(1)
            .unwrap()
            .get(3)
            .unwrap()
            .to_vec1()
            .unwrap();
        for j in 0..2 {
            let a = angles[3 * 2 + j];
            let (c, s) = (a.cos(), a.sin());
            assert!((got[j] - (n[j] * c - n[j + 2] * s)).abs() < 1e-5);
            assert!((got[j + 2] - (n[j] * s + n[j + 2] * c)).abs() < 1e-5);
        }
    }
}
