//! `Krea2DitConfig`: the Krea 2 SingleStreamDiT hyperparameters (plan §5.2).
//!
//! Derived from tensor shapes, as ComfyUI's `detect_unet_config` does (`comfy/model_detection.py`,
//! "Krea 2 (K2)"), with the constructor defaults of `SingleStreamDiT` for what the weights do
//! not encode.

use crate::{Error, Result, TensorMeta};

/// The Krea 2 SingleStreamDiT hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Krea2DitConfig {
    /// Model width `F` (6144).
    pub features: usize,
    /// Latent channels `C` (16).
    pub channels: usize,
    /// Patch size (2).
    pub patch: usize,
    /// Number of single-stream blocks (28).
    pub layers: usize,
    /// Query heads (48).
    pub heads: usize,
    /// Key/value heads (12).
    pub kv_heads: usize,
    /// Head dim `D` (128), for the image and the text blocks.
    pub head_dim: usize,
    /// SwiGLU hidden width of the blocks (16384).
    pub mlp_hidden: usize,
    /// Sinusoidal timestep embedding width (256).
    pub tdim: usize,
    /// RoPE base (1000).
    pub theta: f64,
    /// RMSNorm epsilon (1e-5).
    pub eps: f64,
    /// Number of text encoder layer taps fused by the projector (12).
    pub txt_layers: usize,
    /// Text encoder width (2560).
    pub txt_dim: usize,
    /// Text fusion heads (20).
    pub txt_heads: usize,
    /// Text fusion key/value heads (20).
    pub txt_kv_heads: usize,
    /// SwiGLU hidden width of the text fusion blocks (6912).
    pub txt_mlp_hidden: usize,
    /// Text fusion blocks attending across the layer taps of each token (2).
    pub txt_layerwise_blocks: usize,
    /// Text fusion blocks over the token sequence (2).
    pub txt_refiner_blocks: usize,
}

impl Default for Krea2DitConfig {
    /// The released Krea 2 model.
    fn default() -> Self {
        Self {
            features: 6144,
            channels: 16,
            patch: 2,
            layers: 28,
            heads: 48,
            kv_heads: 12,
            head_dim: 128,
            mlp_hidden: 16384,
            tdim: 256,
            theta: 1000.0,
            eps: 1e-5,
            txt_layers: 12,
            txt_dim: 2560,
            txt_heads: 20,
            txt_kv_heads: 20,
            txt_mlp_hidden: 6912,
            txt_layerwise_blocks: 2,
            txt_refiner_blocks: 2,
        }
    }
}

impl Krea2DitConfig {
    /// Derives the configuration from a tensor listing whose names have the model prefix
    /// stripped (`first.weight`, `blocks.0.attn.wq.weight`, ...). Extra tensors are ignored.
    pub fn from_tensors(tensors: &[TensorMeta]) -> Result<Self> {
        let shape = |name: &str| -> Result<&[usize]> {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| Error::config(format!("krea2: tensor {name:?} not found")))
        };
        let dim = |name: &str, i: usize| -> Result<usize> {
            let s = shape(name)?;
            s.get(i).copied().ok_or_else(|| {
                Error::config(format!(
                    "krea2: tensor {name:?} has shape {s:?}, no dim {i}"
                ))
            })
        };
        let count = |prefix: &str| -> usize {
            let mut n = 0;
            while tensors
                .iter()
                .any(|t| t.name.starts_with(&format!("{prefix}{n}.")))
            {
                n += 1;
            }
            n
        };

        let patch = 2;
        let head_dim = dim("blocks.0.attn.qknorm.qnorm.scale", 0)?;
        let features = dim("first.weight", 0)?;
        let first_in = dim("first.weight", 1)?;
        let txt_dim = dim("txtfusion.layerwise_blocks.0.prenorm.scale", 0)?;
        let txt_head_dim = dim("txtfusion.layerwise_blocks.0.attn.qknorm.qnorm.scale", 0)?;
        let div = |a: usize, b: usize, what: &str| -> Result<usize> {
            if b == 0 || !a.is_multiple_of(b) {
                return Err(Error::config(format!(
                    "krea2: {what}: {a} is not a multiple of {b}"
                )));
            }
            Ok(a / b)
        };
        let cfg = Self {
            features,
            channels: div(first_in, patch * patch, "first.weight input")?,
            patch,
            layers: count("blocks."),
            heads: div(dim("blocks.0.attn.wq.weight", 0)?, head_dim, "heads")?,
            kv_heads: div(dim("blocks.0.attn.wk.weight", 0)?, head_dim, "kv heads")?,
            head_dim,
            mlp_hidden: dim("blocks.0.mlp.gate.weight", 0)?,
            tdim: dim("tmlp.0.weight", 1)?,
            theta: 1000.0,
            eps: 1e-5,
            txt_layers: dim("txtfusion.projector.weight", 1)?,
            txt_dim,
            txt_heads: div(
                dim("txtfusion.layerwise_blocks.0.attn.wq.weight", 0)?,
                txt_head_dim,
                "text heads",
            )?,
            txt_kv_heads: div(
                dim("txtfusion.layerwise_blocks.0.attn.wk.weight", 0)?,
                txt_head_dim,
                "text kv heads",
            )?,
            txt_mlp_hidden: dim("txtfusion.layerwise_blocks.0.mlp.gate.weight", 0)?,
            txt_layerwise_blocks: count("txtfusion.layerwise_blocks."),
            txt_refiner_blocks: count("txtfusion.refiner_blocks."),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Checks the invariants the implementation relies on.
    pub fn validate(&self) -> Result<()> {
        let fail = |msg: String| Err(Error::config(format!("krea2: {msg}")));
        if self.layers == 0 {
            return fail("no blocks".into());
        }
        if self.heads * self.head_dim != self.features {
            return fail(format!(
                "{} heads x {} != {} features",
                self.heads, self.head_dim, self.features
            ));
        }
        if self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
            return fail(format!(
                "{} heads not a multiple of {} kv heads",
                self.heads, self.kv_heads
            ));
        }
        if self.txt_heads * self.head_dim != self.txt_dim {
            return fail(format!(
                "{} text heads x {} != {} text dim",
                self.txt_heads, self.head_dim, self.txt_dim
            ));
        }
        if self.txt_kv_heads == 0 || !self.txt_heads.is_multiple_of(self.txt_kv_heads) {
            return fail("text heads not a multiple of text kv heads".into());
        }
        if !self.head_dim.is_multiple_of(16) || !self.tdim.is_multiple_of(2) {
            return fail(format!(
                "head dim {} must be a multiple of 16 and tdim {} even",
                self.head_dim, self.tdim
            ));
        }
        Ok(())
    }

    /// RoPE dims per position axis `(index, row, col)`: `[D - 12 D/16, 6 D/16, 6 D/16]`,
    /// `[32, 48, 48]` for `D = 128`.
    pub fn axes_dim(&self) -> [usize; 3] {
        let d = self.head_dim;
        [d - 12 * (d / 16), 6 * (d / 16), 6 * (d / 16)]
    }

    /// Image tokens for a latent of `h x w` (after padding to the patch size).
    pub fn image_tokens(&self, h: usize, w: usize) -> usize {
        h.div_ceil(self.patch) * w.div_ceil(self.patch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_axes() {
        let cfg = Krea2DitConfig::default();
        cfg.validate().unwrap();
        assert_eq!(cfg.axes_dim(), [32, 48, 48]);
        assert_eq!(cfg.image_tokens(128, 128), 4096);
        assert_eq!(cfg.image_tokens(127, 129), 64 * 65);
    }
}
