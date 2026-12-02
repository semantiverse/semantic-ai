//! 3-axis interleaved (Flux) rope tables (plan §5.2).
//!
//! Flux rotates interleaved pairs `(x[2j], x[2j+1])`. We instead permute the query and key
//! projection rows of every head once at load time, so pair `j` sits at `(j, j + D/2)`, and use
//! candle's half-split `rope_thd` kernel, which works on the `[B, L, H, D]` layout the
//! projections produce: no transposes or copies before attention. Attention scores are
//! invariant under a permutation applied to both q and k, and the per-head RMSNorm is
//! permutation-equivariant (its scale is permuted along).

use candle_core::{DType, Device, Tensor};

use crate::Result;

/// The permutation taking the interleaved pair layout to the half-split one, for one head of
/// dim `d`: new index `i` takes old index `perm[i]`.
pub fn interleaved_to_half(d: usize) -> Vec<usize> {
    let half = d / 2;
    (0..d)
        .map(|i| if i < half { 2 * i } else { 2 * (i - half) + 1 })
        .collect()
}

/// [`interleaved_to_half`] repeated over `heads` consecutive heads.
pub fn interleaved_to_half_heads(heads: usize, d: usize) -> Vec<usize> {
    let p = interleaved_to_half(d);
    (0..heads)
        .flat_map(|h| p.iter().map(move |&i| h * d + i))
        .collect()
}

/// Position ids `(index, row, col)` of Krea 2's sequence: `txt_len` text tokens at the origin,
/// then the `h x w` image patches at `(0, row, col)`.
pub fn krea2_ids(txt_len: usize, h: usize, w: usize) -> Vec<[f64; 3]> {
    let mut ids = vec![[0.0; 3]; txt_len];
    for r in 0..h {
        for c in 0..w {
            ids.push([0.0, r as f64, c as f64]);
        }
    }
    ids
}

/// The rotation angles, `[ids.len(), sum(axes) / 2]` row-major: for each axis with dim `d`,
/// `pos * theta^(-2j/d)` for `j < d/2`, the axes concatenated (Flux `EmbedND`).
pub fn angles(ids: &[[f64; 3]], axes: [usize; 3], theta: f64) -> Vec<f64> {
    let omegas: Vec<(usize, f64)> = axes
        .iter()
        .enumerate()
        .flat_map(|(a, &d)| {
            (0..d / 2).map(move |j| (a, 1.0 / theta.powf(2.0 * j as f64 / d as f64)))
        })
        .collect();
    ids.iter()
        .flat_map(|id| omegas.iter().map(|&(a, w)| id[a] * w))
        .collect()
}

/// Cos and sin tables `[L, D/2]` for `rope_thd`, on the device in `dtype`.
#[derive(Debug, Clone)]
pub struct RopeTable {
    pub cos: Tensor,
    pub sin: Tensor,
    /// `[2, L, D/2]` f32 cos and sin, for the fused Metal kernel.
    pub cos_sin: Tensor,
}

impl RopeTable {
    pub fn new(
        ids: &[[f64; 3]],
        axes: [usize; 3],
        theta: f64,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let a = angles(ids, axes, theta);
        let half = a.len() / ids.len().max(1);
        let cos: Vec<f32> = a.iter().map(|x| x.cos() as f32).collect();
        let sin: Vec<f32> = a.iter().map(|x| x.sin() as f32).collect();
        let shape = (ids.len(), half);
        let cos = Tensor::from_vec(cos, shape, device)?;
        let sin = Tensor::from_vec(sin, shape, device)?;
        let cos_sin = Tensor::stack(&[&cos, &sin], 0)?;
        Ok(Self {
            cos: cos.to_dtype(dtype)?,
            sin: sin.to_dtype(dtype)?,
            cos_sin,
        })
    }

    /// Rotates `x` `[B, L, H, D]` (contiguous, pairs in the half-split layout).
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        Ok(candle_nn::rotary_emb::rope_thd(
            x,
            &self.cos.to_dtype(dt)?,
            &self.sin.to_dtype(dt)?,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};

    /// Flux `apply_rope` on interleaved pairs, scalar.
    fn flux_rope(x: &[f32], ang: &[f64], l: usize, h: usize, d: usize) -> Vec<f32> {
        let mut out = x.to_vec();
        for t in 0..l {
            for hh in 0..h {
                for j in 0..d / 2 {
                    let (c, s) = (ang[t * d / 2 + j].cos(), ang[t * d / 2 + j].sin());
                    let i = (t * h + hh) * d + 2 * j;
                    let (x0, x1) = (x[i] as f64, x[i + 1] as f64);
                    out[i] = (c * x0 - s * x1) as f32;
                    out[i + 1] = (s * x0 + c * x1) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn permuted_half_rope_matches_flux() {
        let (l, h, d) = (2 + 3 * 4, 3, 32);
        let ids = krea2_ids(2, 3, 4);
        let axes = [d - 12 * (d / 16), 6 * (d / 16), 6 * (d / 16)];
        let ang = angles(&ids, axes, 1000.0);
        // Text ids give the identity.
        assert!(ang[..2 * d / 2].iter().all(|&a| a == 0.0));

        let x = randn(&[1, l, h, d], 11);
        let reference = flux_rope(&x.flatten_all().unwrap().to_vec1().unwrap(), &ang, l, h, d);
        let reference = Tensor::from_vec(reference, (1, l, h, d), &Device::Cpu).unwrap();

        let perm = Tensor::new(
            interleaved_to_half(d)
                .iter()
                .map(|&i| i as u32)
                .collect::<Vec<_>>(),
            &Device::Cpu,
        )
        .unwrap();
        let table = RopeTable::new(&ids, axes, 1000.0, DType::F32, &Device::Cpu).unwrap();
        let xp = x.index_select(&perm, 3).unwrap();
        let y = table.apply(&xp).unwrap();
        let expected = reference.index_select(&perm, 3).unwrap();
        assert!(rel_l2(&y, &expected) < 1e-6, "{}", rel_l2(&y, &expected));
    }

    #[test]
    fn head_permutation() {
        assert_eq!(interleaved_to_half(4), [0, 2, 1, 3]);
        assert_eq!(interleaved_to_half_heads(2, 4), [0, 2, 1, 3, 4, 6, 5, 7]);
    }
}
