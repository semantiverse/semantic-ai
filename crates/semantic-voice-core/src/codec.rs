//! Configuration of the Mimi codec and its SEANet convolutional networks.
//!
//! Pocket TTS and Kyutai STT use different Mimi variants; both are described by [`MimiConfig`].

use serde::Deserialize;

/// How a convolution is padded on the left before its first chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum PadMode {
    #[default]
    Constant,
    Replicate,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct SeanetConfig {
    /// Channels of the latent side.
    pub dimension: usize,
    /// Audio channels.
    pub channels: usize,
    pub n_filters: usize,
    pub n_residual_layers: usize,
    /// Up-sampling ratios, from latent to waveform.
    pub ratios: Vec<usize>,
    pub kernel_size: usize,
    pub residual_kernel_size: usize,
    pub last_kernel_size: usize,
    pub dilation_base: usize,
    pub pad_mode: PadMode,
    pub compress: usize,
}

impl SeanetConfig {
    /// Waveform samples per latent frame.
    pub fn hop_length(&self) -> usize {
        self.ratios.iter().product()
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ProjectedTransformerConfig {
    pub d_model: usize,
    pub input_dimension: usize,
    pub output_dimensions: Vec<usize>,
    pub num_heads: usize,
    pub num_layers: usize,
    pub layer_scale: f64,
    pub context: usize,
    #[serde(default = "default_max_period")]
    pub max_period: f64,
    pub dim_feedforward: usize,
}

fn default_max_period() -> f64 {
    10_000.0
}

#[derive(Debug, Clone, PartialEq)]
pub struct MimiConfig {
    pub sample_rate: u32,
    pub frame_rate: f64,
    pub encoder: SeanetConfig,
    pub decoder: SeanetConfig,
    pub encoder_transformer: ProjectedTransformerConfig,
    pub decoder_transformer: ProjectedTransformerConfig,
    /// Channels after downsampling to the codec frame rate.
    pub inner_dim: usize,
    /// Channels before upsampling from the codec frame rate.
    pub outer_dim: usize,
    /// Erf GELU in the transformers (moshi); the tanh approximation otherwise (Pocket TTS).
    pub exact_gelu: bool,
}

impl MimiConfig {
    /// Audio samples per codec frame.
    pub fn frame_size(&self) -> usize {
        (self.sample_rate as f64 / self.frame_rate).round() as usize
    }

    /// SEANet frames per codec frame.
    pub fn resample_stride(&self, seanet: &SeanetConfig) -> usize {
        let seanet_rate = self.sample_rate as f64 / seanet.hop_length() as f64;
        (seanet_rate / self.frame_rate).round() as usize
    }
}
