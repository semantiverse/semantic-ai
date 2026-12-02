//! `WanVaeConfig`: the Wan 2.1 VAE decoder hyperparameters (plan §5.3).
//!
//! Source: `comfy/ldm/wan/vae.py` (`Decoder3d`, `WanVAE`) and the Wan 2.1 branch of
//! `comfy/sd.py`. Qwen-Image ships the same VAE as `qwen_image_vae.safetensors`.

use crate::{Error, Result, TensorMeta};

/// `comfy/latent_formats.py` `Wan21.latents_mean`.
pub const WAN21_LATENT_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];

/// `comfy/latent_formats.py` `Wan21.latents_std` (the scale factor is 1).
pub const WAN21_LATENT_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

/// The hyperparameters of the Wan 2.1 VAE decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WanVaeConfig {
    /// Base width; `decoder.head.0.gamma` has this many channels (96 for Wan 2.1).
    pub dim: usize,
    /// Latent channels (16).
    pub z_dim: usize,
    /// Channel multipliers of the encoder stages, `[1, 2, 4, 4]`; the decoder runs them in
    /// reverse.
    pub dim_mult: Vec<usize>,
    /// Residual blocks per encoder stage; the decoder has one more per stage.
    pub num_res_blocks: usize,
    /// Image channels the decoder produces (3).
    pub out_channels: usize,
}

/// One entry of `decoder.upsamples`, in the 2D reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpLayer {
    /// `ResidualBlock(in, out)`, with a 1x1 shortcut if the widths differ.
    Res { in_dim: usize, out_dim: usize },
    /// `Resample(dim, upsample2d|upsample3d)`: nearest 2x, then a 3x3 conv to `dim / 2`. For a
    /// single frame the 3D variant's `time_conv` is not run.
    Up { dim: usize },
}

/// One entry of `encoder.downsamples`, in the 2D reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownLayer {
    /// `ResidualBlock(in, out)`, with a 1x1 shortcut if the widths differ.
    Res { in_dim: usize, out_dim: usize },
    /// `Resample(dim, downsample2d|downsample3d)`: zero pad right and bottom by one, then a
    /// 3x3 stride-2 conv `dim -> dim`. For a single frame the 3D variant's `time_conv` is not
    /// run.
    Down { dim: usize },
}

impl WanVaeConfig {
    /// The Wan 2.1 VAE as used by Qwen-Image and Krea 2.
    pub fn wan21() -> Self {
        Self {
            dim: 96,
            z_dim: 16,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            out_channels: 3,
        }
    }

    /// Derives the configuration from the tensors of a VAE file, given without prefix
    /// (`decoder.head.0.gamma`, `conv2.weight`, ...). The multipliers and block counts are
    /// the fixed Wan 2.1 ones, as in Comfy; the tensor shapes are checked against them.
    pub fn from_tensors(tensors: &[TensorMeta]) -> Result<Self> {
        let shape = |name: &str| {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| Error::config(format!("Wan VAE: tensor {name} not found")))
        };
        if tensors
            .iter()
            .any(|t| t.name == "decoder.upsamples.0.upsamples.0.residual.2.weight")
        {
            return Err(Error::config(
                "this is a Wan 2.2 VAE, only the Wan 2.1 VAE is supported",
            ));
        }
        let config = Self {
            dim: shape("decoder.head.0.gamma")?[0],
            z_dim: shape("conv2.weight")?[0],
            out_channels: shape("decoder.head.2.weight")?[0],
            ..Self::wan21()
        };
        let expect = |name: &str, dims: &[usize]| -> Result<()> {
            let found = shape(name)?;
            match found.starts_with(dims) {
                true => Ok(()),
                false => Err(Error::config(format!(
                    "Wan VAE: {name} has shape {found:?}, expected {dims:?}"
                ))),
            }
        };
        let dims = config.decoder_dims();
        expect("decoder.conv1.weight", &[dims[0], config.z_dim])?;
        for (i, layer) in config.up_layers().into_iter().enumerate() {
            match layer {
                UpLayer::Res { in_dim, out_dim } => expect(
                    &format!("decoder.upsamples.{i}.residual.2.weight"),
                    &[out_dim, in_dim],
                )?,
                UpLayer::Up { dim } => expect(
                    &format!("decoder.upsamples.{i}.resample.1.weight"),
                    &[dim / 2, dim],
                )?,
            }
        }
        Ok(config)
    }

    /// The decoder stage widths: `dim * [m_last, m_last, ..., m_0]`, `[384, 384, 384, 192, 96]`
    /// for Wan 2.1.
    pub fn decoder_dims(&self) -> Vec<usize> {
        let last = *self.dim_mult.last().unwrap_or(&1);
        std::iter::once(last)
            .chain(self.dim_mult.iter().rev().copied())
            .map(|m| self.dim * m)
            .collect()
    }

    /// The entries of `decoder.upsamples` in order, matching the safetensors indices.
    pub fn up_layers(&self) -> Vec<UpLayer> {
        let dims = self.decoder_dims();
        let stages = self.dim_mult.len();
        let mut layers = Vec::new();
        for i in 0..stages {
            let mut in_dim = if i > 0 { dims[i] / 2 } else { dims[i] };
            let out_dim = dims[i + 1];
            for _ in 0..self.num_res_blocks + 1 {
                layers.push(UpLayer::Res { in_dim, out_dim });
                in_dim = out_dim;
            }
            if i != stages - 1 {
                layers.push(UpLayer::Up { dim: out_dim });
            }
        }
        layers
    }

    /// The encoder stage widths: `dim * [1, m_0, m_1, ...]`, `[96, 96, 192, 384, 384]` for
    /// Wan 2.1.
    pub fn encoder_dims(&self) -> Vec<usize> {
        std::iter::once(1)
            .chain(self.dim_mult.iter().copied())
            .map(|m| self.dim * m)
            .collect()
    }

    /// The entries of `encoder.downsamples` in order, matching the safetensors indices.
    pub fn down_layers(&self) -> Vec<DownLayer> {
        let dims = self.encoder_dims();
        let stages = self.dim_mult.len();
        let mut layers = Vec::new();
        for i in 0..stages {
            let (mut in_dim, out_dim) = (dims[i], dims[i + 1]);
            for _ in 0..self.num_res_blocks {
                layers.push(DownLayer::Res { in_dim, out_dim });
                in_dim = out_dim;
            }
            if i != stages - 1 {
                layers.push(DownLayer::Down { dim: out_dim });
            }
        }
        layers
    }

    /// Checks the encoder tensors (`encoder.*`, `conv1.*`) against this configuration.
    pub fn check_encoder(&self, tensors: &[TensorMeta]) -> Result<()> {
        let shape = |name: &str| {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| Error::config(format!("Wan VAE: tensor {name} not found")))
        };
        let expect = |name: &str, dims: &[usize]| -> Result<()> {
            let found = shape(name)?;
            match found.starts_with(dims) {
                true => Ok(()),
                false => Err(Error::config(format!(
                    "Wan VAE: {name} has shape {found:?}, expected {dims:?}"
                ))),
            }
        };
        let dims = self.encoder_dims();
        let last = *dims.last().unwrap_or(&self.dim);
        expect("encoder.conv1.weight", &[dims[0], self.out_channels])?;
        expect("encoder.head.2.weight", &[2 * self.z_dim, last])?;
        expect("conv1.weight", &[2 * self.z_dim, 2 * self.z_dim])?;
        for (i, layer) in self.down_layers().into_iter().enumerate() {
            match layer {
                DownLayer::Res { in_dim, out_dim } => expect(
                    &format!("encoder.downsamples.{i}.residual.2.weight"),
                    &[out_dim, in_dim],
                )?,
                DownLayer::Down { dim } => expect(
                    &format!("encoder.downsamples.{i}.resample.1.weight"),
                    &[dim, dim],
                )?,
            }
        }
        Ok(())
    }

    /// Pixels per latent along each spatial axis (8).
    pub fn upscale(&self) -> usize {
        1 << self.dim_mult.len().saturating_sub(1)
    }

    /// Width of the full-resolution stage (the head's input, 96).
    pub fn head_dim(&self) -> usize {
        *self.decoder_dims().last().unwrap_or(&self.dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wan21_layout() {
        let c = WanVaeConfig::wan21();
        assert_eq!(c.decoder_dims(), [384, 384, 384, 192, 96]);
        assert_eq!(c.upscale(), 8);
        let layers = c.up_layers();
        assert_eq!(layers.len(), 15);
        assert_eq!(layers[3], UpLayer::Up { dim: 384 });
        assert_eq!(
            layers[4],
            UpLayer::Res {
                in_dim: 192,
                out_dim: 384
            }
        );
        assert_eq!(layers[7], UpLayer::Up { dim: 384 });
        assert_eq!(
            layers[8],
            UpLayer::Res {
                in_dim: 192,
                out_dim: 192
            }
        );
        assert_eq!(layers[11], UpLayer::Up { dim: 192 });
        let down = c.down_layers();
        assert_eq!(c.encoder_dims(), [96, 96, 192, 384, 384]);
        assert_eq!(down.len(), 11);
        assert_eq!(down[2], DownLayer::Down { dim: 96 });
        assert_eq!(
            down[3],
            DownLayer::Res {
                in_dim: 96,
                out_dim: 192
            }
        );
        assert_eq!(down[8], DownLayer::Down { dim: 384 });
        assert_eq!(
            down[10],
            DownLayer::Res {
                in_dim: 384,
                out_dim: 384
            }
        );
        assert_eq!(
            layers[12],
            UpLayer::Res {
                in_dim: 96,
                out_dim: 96
            }
        );
    }

    #[test]
    fn from_header_listing() {
        // A few lines of the real listing (`qwen_image_vae.tensors.txt`) plus what the
        // shape checks need, generated from the layout.
        let c = WanVaeConfig::wan21();
        let meta = |name: String, shape: Vec<usize>| TensorMeta {
            name,
            shape,
            dtype: "BF16".into(),
        };
        let mut tensors = vec![
            meta("decoder.head.0.gamma".into(), vec![96, 1, 1, 1]),
            meta("decoder.head.2.weight".into(), vec![3, 96, 3, 3, 3]),
            meta("conv2.weight".into(), vec![16, 16, 1, 1, 1]),
            meta("decoder.conv1.weight".into(), vec![384, 16, 3, 3, 3]),
        ];
        for (i, l) in c.up_layers().into_iter().enumerate() {
            tensors.push(match l {
                UpLayer::Res { in_dim, out_dim } => meta(
                    format!("decoder.upsamples.{i}.residual.2.weight"),
                    vec![out_dim, in_dim, 3, 3, 3],
                ),
                UpLayer::Up { dim } => meta(
                    format!("decoder.upsamples.{i}.resample.1.weight"),
                    vec![dim / 2, dim, 3, 3],
                ),
            });
        }
        assert_eq!(WanVaeConfig::from_tensors(&tensors).unwrap(), c);

        tensors[3].shape = vec![384, 32, 3, 3, 3];
        assert!(WanVaeConfig::from_tensors(&tensors).is_err());
    }
}
