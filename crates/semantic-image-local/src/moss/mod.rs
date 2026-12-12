//! MOSS-Image (OpenMOSS) and its finetunes: a 5B single-stream DiT conditioned on the last
//! hidden state of Qwen3.5-9B, with the FLUX.2 VAE (see `MOSS.md`).

pub mod dit;
pub mod lora;
pub mod merge;
#[cfg(feature = "metal")]
pub mod metal;
pub mod ops;
pub mod rope;
pub mod te;

use std::sync::{Arc, Mutex};

use semantic_image_core::schedule::{FluxSampling, MOSS_SHIFT};

pub use dit::{LoraMode, MossDit, MossDitOptions};
pub use lora::MossLoras;
pub use te::{MossTeOptions, MossTextEncoder};

use crate::convert::ResolvedModel;
use crate::model::LatentFormat;
use crate::pipeline::{
    BoxDecoder, BoxDenoiser, BoxEncoder, BoxTextEncoder, ModelLoader, ModelPaths, PipelineOptions,
    Stage,
};
use crate::{Error, Result};

/// The latent space of MOSS-Image (ComfyUI `latent_formats.Flux2`): the FLUX.2 VAE's 32
/// channels at /8, patchified 2x2 to 128 channels at /16 and BatchNorm-normalized.
pub const LATENT_FORMAT: LatentFormat = LatentFormat {
    channels: 128,
    downscale: 16,
};

/// Loads MOSS-Image from [`ModelPaths`]: the DiT (safetensors are converted once to a Q8_0
/// GGUF), Qwen3.5-9B (converted once to a Q8_0 GGUF of the language model) with its
/// `tokenizer.json`, the FLUX.2 VAE, and LoRAs (applied unmerged, see [`dit`]).
pub struct MossLoader {
    paths: ModelPaths,
    dit: Mutex<Option<Arc<ResolvedModel>>>,
    te: Mutex<Option<Arc<ResolvedModel>>>,
}

impl MossLoader {
    /// Checks the files and detects the DiT from its header (no weights are read).
    pub fn new(paths: ModelPaths) -> Result<Self> {
        use semantic_image_core::gguf_meta::{ModelFamily, detect_diffusion_model};
        for path in [&paths.dit, &paths.text_encoder, &paths.vae]
            .into_iter()
            .chain(&paths.tokenizer)
            .chain(paths.loras.iter().map(|l| &l.path))
        {
            if !path.is_file() {
                return Err(Error::invalid_input(format!(
                    "model file {} not found",
                    path.display()
                )));
            }
        }
        if paths.tokenizer.is_none() {
            return Err(Error::invalid_input(
                "MOSS-Image needs the Qwen3.5 tokenizer.json",
            ));
        }
        if paths.reference.is_some() {
            return Err(Error::unsupported("reference images with MOSS-Image"));
        }
        let src = crate::weights::open(&paths.dit)?;
        let names = src.list();
        match detect_diffusion_model(names.iter().map(|m| m.name.as_str())) {
            Some(d) if d.family == ModelFamily::Moss => {}
            _ => {
                return Err(Error::unsupported(format!(
                    "{} is not a MOSS-Image diffusion model",
                    paths.dit.display()
                )));
            }
        }
        Ok(Self {
            paths,
            dit: Default::default(),
            te: Default::default(),
        })
    }

    pub fn paths(&self) -> &ModelPaths {
        &self.paths
    }

    /// The DiT as a GGUF (the file itself, or converted once from safetensors).
    fn dit_file(&self, opts: &PipelineOptions) -> Result<Arc<ResolvedModel>> {
        let mut dit = self.dit.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = dit.as_ref() {
            return Ok(d.clone());
        }
        let resolved = Arc::new(crate::convert::resolve_diffusion_model(
            &self.paths.dit,
            &opts.dit_convert,
        )?);
        *dit = Some(resolved.clone());
        Ok(resolved)
    }

    /// The text encoder as a GGUF of the language model (converted once from safetensors at
    /// the text encoder quantization: Q8_0 by default, Q4_K with `te_quant q4km`).
    fn te_file(&self, opts: &PipelineOptions) -> Result<Arc<ResolvedModel>> {
        let mut te = self.te.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = te.as_ref() {
            return Ok(t.clone());
        }
        let quant = match opts.text_encoder_weights {
            crate::te::DenseWeights::Quantize(q) => q,
            crate::te::DenseWeights::Keep(_) => candle_core::quantized::GgmlDType::F32,
        };
        let convert = crate::convert::ConvertOptions {
            quant: Some(quant),
            cache: opts.dit_convert.cache.clone(),
        };
        let resolved = Arc::new(crate::convert::resolve_text_encoder(
            &self.paths.text_encoder,
            &convert,
        )?);
        *te = Some(resolved.clone());
        Ok(resolved)
    }
}

impl ModelLoader for MossLoader {
    fn latent_format(&self) -> LatentFormat {
        LATENT_FORMAT
    }

    fn default_shift(&self) -> f64 {
        MOSS_SHIFT
    }

    fn sampling(&self, shift: Option<f64>) -> FluxSampling {
        FluxSampling::discrete_flow(shift.unwrap_or(MOSS_SHIFT))
    }

    fn text_encoder(&self, opts: &PipelineOptions) -> Result<BoxTextEncoder> {
        let te_opts = MossTeOptions {
            tokenizer: self.paths.tokenizer.clone().expect("checked in new"),
            max_prompt_tokens: opts.max_prompt_tokens,
        };
        let file = self.te_file(opts)?;
        Ok(Box::new(MossTextEncoder::load(
            file.path(),
            &te_opts,
            opts.text_encoder_device(),
        )?))
    }

    fn denoiser(&self, opts: &PipelineOptions) -> Result<BoxDenoiser> {
        let mut dit_opts = MossDitOptions::for_device(&opts.device);
        if opts.exact_denoiser {
            dit_opts = MossDitOptions::exact();
        }
        let file = self.dit_file(opts)?;
        Ok(Box::new(MossDit::load(
            file.path(),
            &self.paths.loras,
            &opts.device,
            dit_opts,
        )?))
    }

    fn encoder(&self, opts: &PipelineOptions) -> Result<BoxEncoder> {
        use crate::vae::{Flux2VaeEncoder, Flux2VaeOptions};
        let src = crate::weights::open(&self.paths.vae)?;
        Ok(Box::new(Flux2VaeEncoder::load(
            src.as_ref(),
            &opts.device,
            Flux2VaeOptions::for_device(&opts.device),
        )?))
    }

    fn decoder(&self, opts: &PipelineOptions) -> Result<BoxDecoder> {
        use crate::vae::{Flux2VaeDecoder, Flux2VaeOptions};
        let mut vae_opts = Flux2VaeOptions::for_device(&opts.device);
        if let Some(tile) = opts.vae_tile {
            vae_opts.tile = Some(tile as usize);
        }
        let src = crate::weights::open(&self.paths.vae)?;
        Ok(Box::new(Flux2VaeDecoder::load(
            src.as_ref(),
            &opts.device,
            vae_opts,
        )?))
    }

    fn stage_bytes(&self, stage: Stage) -> Option<u64> {
        const GB: u64 = 1_000_000_000;
        match stage {
            // Qwen3.5-9B language model at Q8_0 (~8.4 GB incl. the embedding read by rows)
            // plus activations; Q4_K roughly halves the weights.
            Stage::TextEncoder => Some(match self.paths.text_encoder.extension() {
                Some(e) if e == "gguf" => file_len(&self.paths.text_encoder) + GB,
                _ => 9 * GB,
            }),
            // The DiT at Q8_0 (~5.6 GB) plus the step scratch at ~1152x1440.
            Stage::Denoiser => {
                let loras: u64 = self.paths.loras.iter().map(|l| file_len(&l.path)).sum();
                Some(
                    match self.paths.dit.extension() {
                        Some(e) if e == "gguf" => file_len(&self.paths.dit),
                        _ => 5_700_000_000,
                    } + loras
                        + 2 * GB,
                )
            }
            _ => None,
        }
    }
}

fn file_len(path: &std::path::Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}
