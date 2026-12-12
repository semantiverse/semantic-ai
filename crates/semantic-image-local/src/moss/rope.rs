//! MOSS-Image rope (`_RoPE` in `pipeline_moss_image.py`; ComfyUI `EmbedND(axes_dim=[hd/4]*4)`):
//! four axes `(r, f, h, w)` with `head_dim / 8` bands `1 / base^(i / bands)` each, the 64
//! frequencies (at head_dim 128) axis-major, rotating the half-split pairs `(j, j + hd/2)`.
//!
//! The tables use [`RopeTable`]'s `[L, hd/2]` cos/sin layout, so the fused QK-norm + rope
//! kernel and candle's `rope_thd` apply them unchanged. Phases are computed like the reference:
//! f32 positions times f32 bands, rounded to f32.

use candle_core::{DType, Device, Tensor};

use crate::Result;
use crate::dit::rope::RopeTable;

/// Position ids `(r, f, h, w)` of the joint sequence: the `h x w` image tokens first (row
/// major) at `(0, t, i - (h-1)/2, j - (w-1)/2)`, then the `t` text tokens at `(0, k, 0, 0)`.
pub fn joint_ids(t: usize, h: usize, w: usize) -> Vec<[f32; 4]> {
    let (ch, cw) = ((h as f32 - 1.0) / 2.0, (w as f32 - 1.0) / 2.0);
    let mut ids = Vec::with_capacity(h * w + t);
    for i in 0..h {
        for j in 0..w {
            ids.push([0.0, t as f32, i as f32 - ch, j as f32 - cw]);
        }
    }
    ids.extend(text_ids(t));
    ids
}

/// Position ids of `t` text tokens alone (the text embedder's part of the joint table).
pub fn text_ids(t: usize) -> Vec<[f32; 4]> {
    (0..t).map(|k| [0.0, k as f32, 0.0, 0.0]).collect()
}

/// The bands `1 / base^(i / n)` in f32, as `_RoPE._default_bands`.
pub fn bands(n: usize, base: f64) -> Vec<f32> {
    (0..n)
        .map(|i| 1.0 / (base as f32).powf(i as f32 / n as f32))
        .collect()
}

/// The cos/sin tables of `ids` for heads of `head_dim` (a multiple of 8). `cos`/`sin` are in
/// `dtype`, `cos_sin` f32.
pub fn table(
    ids: &[[f32; 4]],
    head_dim: usize,
    base: f64,
    dtype: DType,
    device: &Device,
) -> Result<RopeTable> {
    let n = head_dim / 8;
    let b = bands(n, base);
    let half = 4 * n;
    let mut cos = Vec::with_capacity(ids.len() * half);
    let mut sin = Vec::with_capacity(ids.len() * half);
    for id in ids {
        for axis in id {
            for &f in &b {
                let phase = (axis * f) as f64;
                cos.push(phase.cos() as f32);
                sin.push(phase.sin() as f32);
            }
        }
    }
    let shape = (ids.len(), half);
    let cos = Tensor::from_vec(cos, shape, device)?;
    let sin = Tensor::from_vec(sin, shape, device)?;
    let cos_sin = Tensor::stack(&[&cos, &sin], 0)?;
    Ok(RopeTable {
        cos: cos.to_dtype(dtype)?,
        sin: sin.to_dtype(dtype)?,
        cos_sin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centred_image_then_text() {
        let ids = joint_ids(3, 2, 3);
        assert_eq!(ids.len(), 9);
        assert_eq!(ids[0], [0.0, 3.0, -0.5, -1.0]);
        assert_eq!(ids[5], [0.0, 3.0, 0.5, 1.0]);
        assert_eq!(&ids[6..], &text_ids(3)[..]);
        assert_eq!(ids[8], [0.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn table_layout_is_axis_major() {
        let ids = [[0.0, 2.0, -1.5, 0.5]];
        let t = table(&ids, 32, 10000.0, DType::F32, &Device::Cpu).unwrap();
        let c: Vec<f32> = t.cos.flatten_all().unwrap().to_vec1().unwrap();
        let b = bands(4, 10000.0);
        assert_eq!(c.len(), 16);
        assert_eq!(c[0], 1.0);
        assert!((c[4 + 1] - (2.0 * b[1]).cos()).abs() < 1e-6);
        assert!((c[8 + 2] - (-1.5 * b[2]).cos()).abs() < 1e-6);
        assert!((c[12 + 3] - (0.5 * b[3]).cos()).abs() < 1e-6);
    }
}
