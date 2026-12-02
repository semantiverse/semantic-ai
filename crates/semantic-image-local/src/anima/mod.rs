//! Anima (CircleStone Labs) and its finetunes: a 2B Cosmos-Predict2 DiT conditioned through
//! an LLM adapter on Qwen3-0.6B, with the Wan 2.1 / Qwen-Image VAE (see `ANIMA.md`).

pub mod dit;
pub mod load;
#[cfg(feature = "metal")]
pub mod metal;
pub mod ops;
pub mod te;

use semantic_image_core::schedule::{ANIMA_SHIFT, FluxSampling};

pub use dit::{AnimaDit, AnimaDitOptions, detect};
pub use te::{AnimaTeOptions, AnimaTextEncoder, LlmAdapter};

use crate::model::LatentFormat;
use crate::pipeline::{
    BoxDecoder, BoxDenoiser, BoxEncoder, BoxTextEncoder, ModelLoader, ModelPaths, PipelineOptions,
};
use crate::{Error, Result};

/// Loads Anima from [`ModelPaths`]: the DiT, Qwen3-0.6B with its `tokenizer.json`, the T5
/// `tokenizer.json` of the adapter, and the Wan 2.1 VAE.
pub struct AnimaLoader {
    paths: ModelPaths,
    prefix: String,
}

impl AnimaLoader {
    /// Checks the files and detects the DiT from its header (no weights are read).
    pub fn new(paths: ModelPaths) -> Result<Self> {
        for path in [&paths.dit, &paths.text_encoder, &paths.vae]
            .into_iter()
            .chain(&paths.tokenizer)
            .chain(&paths.t5_tokenizer)
            .chain(paths.loras.iter().map(|l| &l.path))
        {
            if !path.is_file() {
                return Err(Error::invalid_input(format!(
                    "model file {} not found",
                    path.display()
                )));
            }
        }
        if paths.tokenizer.is_none() || paths.t5_tokenizer.is_none() {
            return Err(Error::invalid_input(
                "Anima needs the Qwen tokenizer.json and the T5 tokenizer.json",
            ));
        }
        let src = crate::weights::open(&paths.dit)?;
        let det = detect(src.as_ref()).ok_or_else(|| {
            Error::unsupported(format!(
                "{} is not an Anima diffusion model",
                paths.dit.display()
            ))
        })?;
        let loader = Self {
            paths,
            prefix: det.prefix,
        };
        // Checks that the LoRAs fit (headers only).
        loader.dit_source()?;
        Ok(loader)
    }

    /// The DiT's weights (names relative to the model prefix) with the LoRAs merged.
    fn dit_source(&self) -> Result<std::sync::Arc<dyn crate::weights::WeightSource>> {
        let src = load::open_prefixed(&self.paths.dit, &self.prefix)?;
        crate::lora::LoraSource::wrap(std::sync::Arc::from(src), &self.paths.loras)
    }

    pub fn paths(&self) -> &ModelPaths {
        &self.paths
    }
}

impl ModelLoader for AnimaLoader {
    fn latent_format(&self) -> LatentFormat {
        // `latent_formats.Wan21`.
        LatentFormat {
            channels: 16,
            downscale: 8,
        }
    }

    fn default_shift(&self) -> f64 {
        ANIMA_SHIFT
    }

    fn sampling(&self, shift: Option<f64>) -> FluxSampling {
        FluxSampling::discrete_flow(shift.unwrap_or(ANIMA_SHIFT))
    }

    fn text_encoder(&self, opts: &PipelineOptions) -> Result<BoxTextEncoder> {
        let te_opts = AnimaTeOptions {
            tokenizer: self.paths.tokenizer.clone().expect("checked in new"),
            t5_tokenizer: self.paths.t5_tokenizer.clone().expect("checked in new"),
            dense_weights: crate::te::DenseWeights::Keep(candle_core::DType::F32),
            max_prompt_tokens: opts.max_prompt_tokens,
        };
        Ok(Box::new(AnimaTextEncoder::load(
            &self.paths.text_encoder,
            self.dit_source()?,
            &te_opts,
            opts.text_encoder_device(),
        )?))
    }

    fn denoiser(&self, opts: &PipelineOptions) -> Result<BoxDenoiser> {
        let mut dit_opts = AnimaDitOptions::for_device(&opts.device);
        if opts.exact_denoiser {
            dit_opts = AnimaDitOptions {
                dtype: candle_core::DType::F32,
                attn_dtype: candle_core::DType::F32,
            };
        }
        Ok(Box::new(AnimaDit::from_source(
            self.dit_source()?,
            &opts.device,
            dit_opts,
        )?))
    }

    fn encoder(&self, opts: &PipelineOptions) -> Result<BoxEncoder> {
        use crate::vae::{WanVaeEncoder, WanVaeOptions};
        let src = crate::weights::open(&self.paths.vae)?;
        Ok(Box::new(WanVaeEncoder::load(
            src.as_ref(),
            &opts.device,
            WanVaeOptions::for_device(&opts.device),
        )?))
    }

    fn decoder(&self, opts: &PipelineOptions) -> Result<BoxDecoder> {
        use crate::vae::{Tiling, WanVaeDecoder, WanVaeOptions};
        let mut vae_opts = WanVaeOptions::for_device(&opts.device);
        if let Some(tile) = opts.vae_tile {
            vae_opts.tiling = Tiling::Tiles {
                tile: (tile as usize / 8).max(16),
                overlap: 8,
            };
        }
        let src = crate::weights::open(&self.paths.vae)?;
        Ok(Box::new(WanVaeDecoder::load(
            src.as_ref(),
            &opts.device,
            vae_opts,
        )?))
    }
}
