//! `MossConfig`: the hyperparameters of the MOSS-Image DiT (`MOSSImageTransformer`), derived
//! from tensor shapes as ComfyUI's `detect_unet_config` does (`comfy/model_detection.py`,
//! "MOSS-Image"), with the constructor defaults for what the weights do not encode. See
//! `crates/semantic-image-local/MOSS.md`.

use crate::{Error, Result, TensorMeta};

/// The MOSS-Image DiT.
#[derive(Debug, Clone, PartialEq)]
pub struct MossConfig {
    /// Model width (3072).
    pub dim: usize,
    /// SiTU MLP hidden width (8192); `ffn_up_gate` has twice as many rows.
    pub ffn_dim: usize,
    pub num_heads: usize,
    /// 128: the length of `layers.0.q_norm.weight` (ComfyUI assumes 128 and derives the heads
    /// as `dim / 128`); 128 when that tensor is absent.
    pub head_dim: usize,
    pub num_layers: usize,
    /// Text encoder width (4096, Qwen3.5-9B).
    pub text_dim: usize,
    /// Refiner blocks of the text embedder (2).
    pub text_blocks: usize,
    /// Timestep sinusoid width (256).
    pub freq_dim: usize,
    /// Latent channels (128: the FLUX.2 VAE's 32, patchified 2x2).
    pub latent_channels: usize,
    /// Rope base (10000).
    pub rope_base: f64,
    /// RMSNorm epsilon (1e-6).
    pub eps: f64,
    /// Whether the block attention projections are fused into `proj.qkv` (Comfy-Org repacks)
    /// rather than separate `proj.q/k/v` (official diffusers files).
    pub fused_qkv: bool,
}

/// The time shift of MOSS-Image (`supported_models.MOSSImage.sampling_settings`, the official
/// scheduler's `shift`).
pub const MOSS_SHIFT: f64 = 5.0;

/// The timestep fed to the sinusoid is `TIME_FACTOR * sigma` (ComfyUI
/// `flux.layers.timestep_embedding`, the official pipeline's `scheduler.timesteps`).
pub const MOSS_TIME_FACTOR: f64 = 1000.0;

impl MossConfig {
    /// Derives the configuration from a tensor listing with the model prefix stripped
    /// (`shared_block_modulation.weight`, `layers.0.proj.ffn_up_gate.weight`, ...).
    pub fn from_tensors(tensors: &[TensorMeta]) -> Result<Self> {
        let shape = |name: &str| -> Result<&[usize]> {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| Error::config(format!("moss: tensor {name:?} not found")))
        };
        let dim0 = |name: &str, i: usize| -> Result<usize> {
            let s = shape(name)?;
            s.get(i).copied().ok_or_else(|| {
                Error::config(format!("moss: tensor {name:?} has shape {s:?}, no dim {i}"))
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
        let modulation = dim0("shared_block_modulation.weight", 0)?;
        if modulation % 6 != 0 {
            return Err(Error::config(format!(
                "moss: shared_block_modulation has {modulation} rows (not 6 x dim)"
            )));
        }
        let dim = modulation / 6;
        let head_dim = match shape("layers.0.q_norm.weight") {
            Ok(&[d]) if d > 0 => d,
            _ => 128,
        };
        if dim % head_dim != 0 {
            return Err(Error::config(format!(
                "moss: width {dim} is not a multiple of the head size {head_dim}"
            )));
        }
        let up_gate = dim0("layers.0.proj.ffn_up_gate.weight", 0)?;
        let num_layers = count("layers.");
        let text_blocks = count("text_embedder.blocks.");
        let fused_qkv = tensors.iter().any(|t| t.name == "layers.0.proj.qkv.weight");
        let cfg = Self {
            dim,
            ffn_dim: up_gate / 2,
            num_heads: dim / head_dim,
            head_dim,
            num_layers,
            text_dim: dim0("text_embedder.proj.weight", 1)?,
            text_blocks,
            freq_dim: dim0("time_embedding.0.weight", 1)?,
            latent_channels: dim0("video_embedder.weight", 1)?,
            rope_base: 10000.0,
            eps: 1e-6,
            fused_qkv,
        };
        if cfg.num_layers == 0 || cfg.ffn_dim == 0 || !cfg.freq_dim.is_multiple_of(2) {
            return Err(Error::config(format!("moss: implausible config {cfg:?}")));
        }
        if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(8) {
            return Err(Error::config(
                "moss: head size not divisible by 8 (4 rope axes)",
            ));
        }
        Ok(cfg)
    }

    /// Rope bands per axis (`head_dim / 8`): 4 axes x bands frequencies fill half a head.
    pub fn rope_bands(&self) -> usize {
        self.head_dim / 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(name: &str, shape: &[usize]) -> TensorMeta {
        TensorMeta {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: "BF16".into(),
        }
    }

    #[test]
    fn derives_the_release_config() {
        let mut ts = vec![
            t("shared_block_modulation.weight", &[18432, 3072]),
            t("text_embedder.proj.weight", &[3072, 4096]),
            t("time_embedding.0.weight", &[3072, 256]),
            t("video_embedder.weight", &[3072, 128]),
            t("text_embedder.blocks.0.qkv.weight", &[9216, 3072]),
            t("text_embedder.blocks.1.qkv.weight", &[9216, 3072]),
            t("layers.0.q_norm.weight", &[128]),
        ];
        for i in 0..42 {
            ts.push(t(
                &format!("layers.{i}.proj.ffn_up_gate.weight"),
                &[16384, 3072],
            ));
            ts.push(t(&format!("layers.{i}.proj.qkv.weight"), &[9216, 3072]));
        }
        let c = MossConfig::from_tensors(&ts).unwrap();
        assert_eq!(
            (
                c.dim,
                c.ffn_dim,
                c.num_heads,
                c.num_layers,
                c.text_dim,
                c.text_blocks
            ),
            (3072, 8192, 24, 42, 4096, 2)
        );
        assert_eq!(
            (c.freq_dim, c.latent_channels, c.rope_bands()),
            (256, 128, 16)
        );
        assert!(c.fused_qkv);
        assert_eq!(c.head_dim, 128);
    }
}
