//! The Mimi neural audio codec (without quantizer), as in the candle crate.

use burn::tensor::Tensor;

use super::Linear;
use super::conv::{
    Conv1dConfig, Conv1dState, ConvTranspose1dState, PadMode, StreamingConv1d,
    StreamingConvTranspose1d,
};
use super::seanet::{SeanetDecoder, SeanetEncoder, SeanetState};
use super::transformer::{FeedForward, Norm, Transformer, TransformerConfig, TransformerState};
use crate::weights::Weights;
use crate::{Error, Result};

pub use semantic_voice_core::codec::{MimiConfig, ProjectedTransformerConfig};

#[derive(Debug, Clone)]
struct ProjectedTransformer {
    input_proj: Option<Linear>,
    transformer: Transformer,
    output_proj: Option<Linear>,
}

impl ProjectedTransformer {
    fn new(cfg: &ProjectedTransformerConfig, exact_gelu: bool, w: &Weights) -> Result<Self> {
        let [output_dim] = cfg.output_dimensions[..] else {
            return Err(Error::config(
                "mimi transformers must have exactly one output",
            ));
        };
        let input_proj = (cfg.input_dimension != cfg.d_model)
            .then(|| Linear::load(&w.pp("input_proj"), cfg.d_model, cfg.input_dimension, false))
            .transpose()?;
        let output_proj = (output_dim != cfg.d_model)
            .then(|| Linear::load(&w.pp("output_projs").pp(0), output_dim, cfg.d_model, false))
            .transpose()?;
        let tcfg = TransformerConfig {
            d_model: cfg.d_model,
            num_layers: cfg.num_layers,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_heads,
            head_dim: cfg.d_model / cfg.num_heads,
            feed_forward: FeedForward::Plain {
                hidden: cfg.dim_feedforward,
                exact_gelu,
            },
            norm: Norm::LayerNorm { eps: 1e-5 },
            layer_scale: true,
            context: Some(cfg.context),
            max_period: cfg.max_period,
            quantize: false,
        };
        Ok(Self {
            input_proj,
            transformer: Transformer::new(&tcfg, &w.pp("transformer"))?,
            output_proj,
        })
    }

    fn forward(&self, xs: Tensor<3>, state: &mut TransformerState) -> Tensor<3> {
        let mut xs = xs.swap_dims(1, 2);
        if let Some(p) = &self.input_proj {
            xs = p.forward(xs);
        }
        let mut ys = self.transformer.forward(xs, state);
        if let Some(p) = &self.output_proj {
            ys = p.forward(ys);
        }
        ys.swap_dims(1, 2)
    }
}

#[derive(Debug, Clone)]
pub struct MimiEncoder {
    seanet: SeanetEncoder,
    transformer: ProjectedTransformer,
    downsample: Option<StreamingConv1d>,
    frame_size: usize,
}

#[derive(Debug, Clone)]
pub struct MimiEncoderState {
    seanet: SeanetState,
    transformer: TransformerState,
    downsample: Conv1dState,
}

impl MimiEncoder {
    pub fn new(cfg: &MimiConfig, w: &Weights) -> Result<Self> {
        let stride = cfg.resample_stride(&cfg.encoder);
        let downsample = (stride > 1)
            .then(|| {
                StreamingConv1d::new(
                    cfg.encoder.dimension,
                    cfg.inner_dim,
                    Conv1dConfig::new(2 * stride)
                        .stride(stride)
                        .no_bias()
                        .pad_mode(PadMode::Replicate),
                    &w.pp("downsample").pp("conv"),
                )
            })
            .transpose()?;
        Ok(Self {
            seanet: SeanetEncoder::new(&cfg.encoder, &w.pp("encoder"))?,
            transformer: ProjectedTransformer::new(
                &cfg.encoder_transformer,
                cfg.exact_gelu,
                &w.pp("encoder_transformer"),
            )?,
            downsample,
            frame_size: cfg.frame_size(),
        })
    }

    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    pub fn init_state(&self) -> MimiEncoderState {
        MimiEncoderState {
            seanet: self.seanet.init_state(),
            transformer: self.transformer.transformer.init_state(),
            downsample: Conv1dState::default(),
        }
    }

    /// `[batch, channels, samples]` (a multiple of the frame size) to `[batch, dim, frames]`.
    pub fn encode_step(&self, xs: Tensor<3>, state: &mut MimiEncoderState) -> Result<Tensor<3>> {
        let xs = self.seanet.forward(xs, &mut state.seanet)?;
        let xs = self.transformer.forward(xs, &mut state.transformer);
        match &self.downsample {
            Some(conv) => conv.forward(xs, &mut state.downsample),
            None => Ok(xs),
        }
    }

    /// Encodes a whole waveform, zero-padded to a multiple of the frame size.
    pub fn encode(&self, xs: Tensor<3>) -> Result<Tensor<3>> {
        const FRAMES_PER_CHUNK: usize = 64;
        let [b, c, len] = xs.dims();
        let padded = len.div_ceil(self.frame_size).max(1) * self.frame_size;
        let xs = if padded > len {
            Tensor::cat(
                vec![
                    xs.clone(),
                    Tensor::zeros([b, c, padded - len], &xs.device()),
                ],
                2,
            )
        } else {
            xs
        };
        let mut state = self.init_state();
        let chunk = FRAMES_PER_CHUNK * self.frame_size;
        let frames = (0..padded)
            .step_by(chunk)
            .map(|s| self.encode_step(xs.clone().narrow(2, s, chunk.min(padded - s)), &mut state))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(frames, 2))
    }
}

#[derive(Debug, Clone)]
pub struct MimiDecoder {
    upsample: Option<StreamingConvTranspose1d>,
    transformer: ProjectedTransformer,
    seanet: SeanetDecoder,
}

#[derive(Debug, Clone)]
pub struct MimiDecoderState {
    upsample: ConvTranspose1dState,
    transformer: TransformerState,
    seanet: SeanetState,
}

impl MimiDecoder {
    pub fn new(cfg: &MimiConfig, w: &Weights) -> Result<Self> {
        let stride = cfg.resample_stride(&cfg.decoder);
        let dim = cfg.decoder.dimension;
        let upsample = (stride > 1)
            .then(|| {
                StreamingConvTranspose1d::new(
                    cfg.outer_dim,
                    dim,
                    2 * stride,
                    stride,
                    dim,
                    false,
                    &w.pp("upsample").pp("convtr"),
                )
            })
            .transpose()?;
        Ok(Self {
            upsample,
            transformer: ProjectedTransformer::new(
                &cfg.decoder_transformer,
                cfg.exact_gelu,
                &w.pp("decoder_transformer"),
            )?,
            seanet: SeanetDecoder::new(&cfg.decoder, &w.pp("decoder"))?,
        })
    }

    pub fn init_state(&self) -> MimiDecoderState {
        MimiDecoderState {
            upsample: ConvTranspose1dState::default(),
            transformer: self.transformer.transformer.init_state(),
            seanet: self.seanet.init_state(),
        }
    }

    /// `[batch, outer_dim, frames]` to `[batch, channels, samples]`.
    pub fn decode_step(&self, xs: Tensor<3>, state: &mut MimiDecoderState) -> Result<Tensor<3>> {
        let xs = match &self.upsample {
            Some(conv) => conv.forward(xs, &mut state.upsample),
            None => xs,
        };
        let xs = self.transformer.forward(xs, &mut state.transformer);
        self.seanet.forward(xs, &mut state.seanet)
    }
}

/// Loads a Mimi checkpoint, renaming moshi's tensor names (`conv.conv`, `convtr.convtr`) to the
/// layout of this module, as the candle crate does.
pub fn load_weights(path: &std::path::Path, device: &burn::tensor::Device) -> Result<Weights> {
    // Pocket TTS bundles prefix the codec with `mimi.`: probe the names first.
    let probe = Weights::open(path, |n| Some(n.to_string()), device)?;
    let has_prefix = probe.names().any(|k| k.starts_with("mimi."));
    drop(probe);
    Weights::open(
        path,
        |name| {
            let name = if has_prefix {
                name.strip_prefix("mimi.")?
            } else {
                name
            };
            let name = name.strip_prefix("model.").unwrap_or(name);
            Some(
                name.replace(".conv.conv.", ".conv.")
                    .replace(".convtr.convtr.", ".convtr."),
            )
        },
        device,
    )
}
