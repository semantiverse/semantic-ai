//! The `Txt2Img` pipeline: stage loading and unloading, progress and cancellation (plan §4,
//! §5.4, §13.3, §15).
//!
//! Stages run strictly one after another so that only one model is resident at a time (plan
//! §7, for 16 GB machines):
//!
//! 1. text encoder: load, encode the prompt (and the negative prompt only if cfg != 1), drop,
//!    trim the device's buffer pool;
//! 2. VAE encoder, only with input images: load, encode the init image and the reference
//!    images, drop, trim;
//! 3. denoiser: load, `prepare` (hoists everything that depends only on the prompt and the
//!    sigmas), sample, drop, trim;
//! 4. VAE decoder: load, decode, drop, trim.
//!
//! With reference images ([`GenerateRequest::references`], `REFERENCE_PLAN.md`) the order
//! is: VAE encoder for the views (cache misses only), vision tower (misses), text encoder
//! with the image spans, denoiser with the reference K/V prefill (miss) and the steps, VAE
//! decoder; see [`crate::reference`].
//!
//! [`KeepLoaded`] keeps models across [`Txt2Img::generate`] calls instead. A `Txt2Img` is
//! `Send`, so a server can own one in a worker thread and feed it requests from a queue.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use candle_core::{DType, Device, IndexOp, Tensor};
use semantic_image_core::image_io::RgbImage;
use semantic_image_core::schedule::{FluxSampling, KREA2_SHIFT, Scheduler};

use crate::exec::plan::KeepPolicy;
use crate::exec::pool::{Env, ModelPool};
use crate::exec::{ExecPlan, InputImage, Inputs, ModelRole};
use crate::model::{
    Cond, Decoder, Denoiser, Encoder, LatentFormat, RefMethod, StepCache, TextEncoder,
};
use crate::sampler::{LatentUpscale, NoiseSource, SamplerKind, TerminalCapture, TerminalStep};
use crate::{Error, Result};
use semantic_image_core::workflow::build::{self, JobDescription};
use semantic_image_core::workflow::ops::{FileRef, ModelSetRef, OpGraph, RefAdapterRef};
use semantic_image_core::workflow::{self, Graph, JobOptions};

/// The model files of a pipeline (Krea 2 or Anima, detected from the diffusion model).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPaths {
    /// The diffusion model (GGUF or safetensors).
    pub dit: PathBuf,
    /// The text encoder: Qwen3-VL-4B for Krea 2 (GGUF, or safetensors with
    /// [`Self::tokenizer`]), Qwen3-0.6B for Anima.
    pub text_encoder: PathBuf,
    /// A Qwen `tokenizer.json`; not needed for GGUF text encoders, which embed the
    /// vocabulary.
    pub tokenizer: Option<PathBuf>,
    /// Anima only: the T5 `tokenizer.json` of the LLM adapter.
    pub t5_tokenizer: Option<PathBuf>,
    /// LoRAs merged into the diffusion model at load time (Anima; see [`crate::lora`]).
    pub loras: Vec<crate::lora::LoraSpec>,
    /// The Wan 2.1 / Qwen-Image VAE (safetensors).
    pub vae: PathBuf,
    /// Reference-image support (Krea 2 with ReID): the adapter and the vision tower.
    pub reference: Option<ReferencePaths>,
}

/// The extra files of a reference-capable model set.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferencePaths {
    /// The identity adapter (ReID r32 safetensors), applied unmerged at `adapter_strength`.
    pub adapter: PathBuf,
    pub adapter_strength: f32,
    /// The Qwen3-VL vision projector (`mmproj-…-F16.gguf`).
    pub vision: PathBuf,
    /// How the adapter takes its views ([`crate::reference::REID`] for the ReID adapter).
    pub recipe: crate::ReferenceRecipe,
}

/// Which models stay loaded between [`Txt2Img::generate`] calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeepLoaded {
    /// Load each model for its stage only (lowest memory).
    #[default]
    None,
    /// Keep the text encoder (it is small next to the denoiser).
    TextEncoder,
    /// Keep the denoiser and the VAE; the text encoder is loaded per request and released
    /// before the denoiser runs (for machines where all three do not fit).
    Models,
    /// Keep all models (needs memory for all of them at once).
    All,
}

impl KeepLoaded {
    pub fn text_encoder(self) -> bool {
        matches!(self, Self::TextEncoder | Self::All)
    }

    /// The denoiser, and the VAE encoder and decoder.
    pub fn models(self) -> bool {
        matches!(self, Self::Models | Self::All)
    }
}

/// How the pipeline runs.
#[derive(Debug, Clone)]
pub struct PipelineOptions {
    /// The device of the denoiser and the VAE.
    pub device: Device,
    /// The text encoder's device, if not [`Self::device`]. The CPU keeps the text encoder out
    /// of GPU memory entirely, at a small cost in time (plan §9 risk 3).
    pub text_encoder_device: Option<Device>,
    pub keep_loaded: KeepLoaded,
    /// The activation dtype of the denoiser (F32 or F16).
    pub activation_dtype: DType,
    /// The VAE decoder's tile size in pixels; `None` lets the decoder choose.
    pub vae_tile: Option<u32>,
    /// How the text encoder stores dense (safetensors) projection weights: Q8_0 by default;
    /// Q4_K halves its memory and load time.
    pub text_encoder_weights: crate::te::DenseWeights,
    /// The longest prompt accepted, in tokens (default
    /// [`crate::te::krea2::DEFAULT_MAX_PROMPT_TOKENS`]).
    pub max_prompt_tokens: usize,
    /// Keep the denoiser's prompt/timestep-only weights between requests (faster `prepare`,
    /// ~1.3 GB more resident memory).
    pub retain_prep_weights: bool,
    /// Pass reference images to the denoiser as reference latents only. Off by default:
    /// without the vision-encoder conditioning the references are not followed (plan §16.2),
    /// so requests with references fail instead.
    pub experimental_ref_latents: bool,
    /// How a safetensors diffusion model (bf16, fp8_scaled, int8 ConvRot) is re-quantized to
    /// a GGUF before loading, and where the result is cached.
    pub dit_convert: crate::convert::ConvertOptions,
    /// Run the denoiser in f32 throughout (Anima; for parity tests). Default: f16 weights and
    /// branches on Metal.
    pub exact_denoiser: bool,
    /// The in-memory cache of reference conditioning (shared between pipelines so that one
    /// budget bounds them all).
    pub reference_cache: Arc<crate::RefCache>,
    /// Memory admission: before loading a model, the free memory must cover its estimated
    /// need plus this many bytes, or caches are released, kept models unloaded and the
    /// pipeline waits up to [`Self::memory_wait`] before failing with
    /// [`Error::OutOfMemory`] (instead of swapping). `None` turns the check off.
    pub memory_headroom: Option<u64>,
    pub memory_wait: std::time::Duration,
}

/// The default [`PipelineOptions::memory_headroom`] of the CLI and the server: 1.5 GB.
pub const DEFAULT_MEMORY_HEADROOM: u64 = 1_500_000_000;

impl PipelineOptions {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            text_encoder_device: None,
            keep_loaded: KeepLoaded::None,
            activation_dtype: DType::F32,
            vae_tile: None,
            retain_prep_weights: false,
            max_prompt_tokens: crate::te::krea2::DEFAULT_MAX_PROMPT_TOKENS,
            text_encoder_weights: crate::te::DenseWeights::default(),
            experimental_ref_latents: false,
            dit_convert: Default::default(),
            exact_denoiser: false,
            reference_cache: Default::default(),
            memory_headroom: None,
            memory_wait: std::time::Duration::from_secs(15),
        }
    }

    pub fn text_encoder_device(&self) -> &Device {
        self.text_encoder_device.as_ref().unwrap_or(&self.device)
    }
}

/// An init image for img2img.
#[derive(Debug, Clone, PartialEq)]
pub struct InitImage {
    /// Center-cropped to the target aspect and resized to the target size.
    pub image: RgbImage,
    /// ComfyUI `denoise` in `[0, 1]`: the part of the schedule that is run. Above 0.9999 the
    /// image is ignored (pure txt2img); at 0 nothing is sampled and the result is the image's
    /// VAE round trip.
    pub strength: f32,
}

/// An inpainting mask for the init image: only where it is white is the image regenerated;
/// elsewhere the result is the init image's pixels (pasted back after decoding, through the
/// blurred mask).
#[derive(Debug, Clone, PartialEq)]
pub struct InpaintMask {
    /// Gray (the red channel is read), white = repaint; the init image's size, so that it
    /// is fit (center-cropped and resized) exactly like it.
    pub image: RgbImage,
    /// The blur of the mask's edge in pixels (a soft seam), at the output size.
    pub blur: u32,
}

/// The default [`InpaintMask::blur`].
pub const DEFAULT_MASK_BLUR: u32 = 8;

/// One image to generate.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    pub prompt: String,
    /// The negative prompt; only used when `cfg != 1`. `None` is the empty prompt.
    pub negative: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    /// Classifier-free guidance scale. At 1 the negative prompt is not evaluated at all.
    pub cfg: f32,
    pub seed: u64,
    pub sampler: SamplerKind,
    pub scheduler: Scheduler,
    /// The Flux time shift; `None` uses the model's (1.15 for Krea 2).
    pub shift: Option<f64>,
    /// Run the first steps at a lower resolution (see [`MultiRes`]).
    pub multires: Option<MultiRes>,
    /// img2img: start from this image instead of pure noise.
    pub init_image: Option<InitImage>,
    /// Inpainting (with [`Self::init_image`]): regenerate only the masked area. The strength
    /// may then be 1 (the masked area from pure noise).
    pub mask: Option<InpaintMask>,
    /// Inpainting on a region of a larger image ([`crate::inpaint`]): every output is resized
    /// back and blended into the original. Not with upscaling.
    pub stitch: Option<crate::inpaint::Stitch>,
    /// Reference views for character consistency, in order (`REFERENCE_PLAN.md`; needs a
    /// model set with a [`crate::ReferenceRecipe`]). Decoded and oriented RGB.
    pub references: Vec<crate::reference::ReferenceImage>,
    /// Experimental in-context reference latents (plan §15), passed to the denoiser as extra
    /// tokens without the vision path (see [`PipelineOptions::experimental_ref_latents`]).
    pub ref_images: Vec<RgbImage>,
    pub ref_method: RefMethod,
    /// The reference images are downscaled (never upscaled) to this many pixels in total,
    /// since each adds its tokens to every step.
    pub ref_max_pixels: u32,
    /// The last sampling step. Default [`TerminalStep::Skip`]: the last model call only
    /// moves the latent by `sigma_last * v` (sigma_last ~0.001 at 10 steps), so it is skipped
    /// (A/B on the quality preset: 57–62 dB PSNR vs evaluating it, one step faster).
    /// [`TerminalStep::Evaluate`] matches ComfyUI exactly.
    pub terminal: TerminalStep,
    /// Record the last step's alternatives for [`Txt2Img::take_terminal_captures`] (A/B
    /// comparisons of [`Self::terminal`]).
    pub capture_terminal: bool,
    /// Step caching (opt-in, approximate; see [`StepCache`]).
    pub cache: Option<StepCache>,
    /// Guidance truncation: with `cfg != 1`, apply guidance only in the first
    /// `ceil(cfg_until * steps)` steps and evaluate only the conditional branch after that
    /// (one model call per step instead of two). `None` guides every step.
    pub cfg_until: Option<f32>,
    /// Skip-layer guidance on the negative branch (MOSS-Image's default: block 22 for the
    /// first half of the sampling; ComfyUI `SkipLayerGuidanceDiTSimple`). Only with cfg != 1.
    pub uncond_skip: Option<crate::model::UncondSkip>,
    /// Upscale each decoded image with a super-resolution model (Real-ESRGAN), as a stage of
    /// its own after the VAE decoder. The output is `factor` times the requested size.
    pub upscale: Option<crate::upscale::Upscale>,
}

impl Default for GenerateRequest {
    /// The parameters of the reference ComfyUI workflow: 1024², 10 steps of ER-SDE on the
    /// `normal` schedule at cfg 1.
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: None,
            width: 1024,
            height: 1024,
            steps: 10,
            cfg: 1.0,
            seed: 0,
            sampler: SamplerKind::ErSde,
            scheduler: Scheduler::Normal,
            shift: None,
            multires: None,
            init_image: None,
            mask: None,
            stitch: None,
            references: Vec::new(),
            ref_images: Vec::new(),
            ref_method: RefMethod::default(),
            ref_max_pixels: 1024 * 1024,
            terminal: TerminalStep::Skip,
            capture_terminal: false,
            cache: None,
            cfg_until: None,
            uncond_skip: None,
            upscale: None,
        }
    }
}

impl GenerateRequest {
    /// Whether guidance is off (ComfyUI `math.isclose(cfg, 1)`): one model pass per step and no
    /// negative prompt.
    pub fn unguided(&self) -> bool {
        (self.cfg as f64 - 1.0).abs() <= 1e-9
    }

    /// Whether this is an inpainting request (an init image with a mask).
    pub fn inpainting(&self) -> bool {
        self.mask.is_some() && self.init_image.as_ref().is_some_and(|i| i.strength > 0.0)
    }

    /// The img2img strength if it is below 1 (ComfyUI ignores the image above 0.9999).
    pub fn denoise(&self) -> Option<f64> {
        self.init_image
            .as_ref()
            .map(|i| i.strength as f64)
            .filter(|&s| s <= 0.9999)
    }
}

/// Multi-resolution sampling (plan §13.3): the first [`Self::steps`] steps run at a lower
/// resolution, the rest at the request's. With N image tokens per step costing ~N (plus N² of
/// attention), 7 of 8 Krea 2 steps at 640² and 1 at 1024² take ~40% of the full-resolution
/// time.
///
/// For a schedule `s_0 > ... > s_{n-1} > s_n = 0` and a switch after `k` low-resolution steps:
///
/// - [`MultiResMode::Renoise`] (default): the low stage samples `s_0 .. s_{k-1}` and then
///   jumps to 0, so its result is the denoised prediction `x̂0` at `s_{k-1}`. That is
///   upscaled and put back on the flow path at `s_k` with fresh noise,
///   `x = (1 - s_k) up(x̂0) + s_k eps`, and the high stage samples `s_k .. s_n`. The noise
///   at full resolution has the right statistics, which interpolated noise would not.
/// - [`MultiResMode::Latent`]: the low stage samples `s_0 .. s_k` and its noisy latent is
///   upscaled as is (ComfyUI "upscale latent, then a second KSampler"); the upscaled noise
///   is spatially correlated, which tends to soften detail.
///
/// Either way the model runs exactly `n` times, `k` of them at low resolution, and multistep
/// samplers restart their history at the switch. A switch at sigma ≈ 0.3–0.4 keeps the
/// composition of the low stage and leaves the detail to the high one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiRes {
    /// The low resolution in pixels; multiples of 16, at most the request's.
    pub width: u32,
    pub height: u32,
    /// Steps at the low resolution, `1..steps`.
    pub steps: u32,
    pub mode: MultiResMode,
    pub upscale: LatentUpscale,
}

/// How multi-resolution sampling switches resolution; see [`MultiRes`].
pub use semantic_image_core::schedule::MultiResMode;

/// One resolution of a [`SamplingPlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlanStage {
    pub latent_width: usize,
    pub latent_height: usize,
    /// The sigmas this stage's sampler runs over (a scheduler-style list).
    pub sigmas: Vec<f64>,
    /// The global index of this stage's first step.
    pub offset: usize,
}

/// The sampling stages of a request and the sigmas the model is evaluated at.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingPlan {
    pub stages: Vec<PlanStage>,
    /// One per step over all stages; what [`Denoiser::prepare`] gets, with
    /// `Denoiser::velocity(x, i)` called at `model_sigmas[i]`.
    pub model_sigmas: Vec<f64>,
    pub mode: MultiResMode,
    pub upscale: LatentUpscale,
}

impl SamplingPlan {
    pub fn new(
        req: &GenerateRequest,
        sampling: &FluxSampling,
        format: LatentFormat,
    ) -> Result<Self> {
        let steps = req.steps as usize;
        let sigmas = match req.denoise() {
            None => req.scheduler.sigmas(sampling, steps),
            // ComfyUI `KSampler.set_steps`: the last `steps` steps of a longer schedule.
            // The tail is computed by index: `steps / d` can be arbitrarily large.
            Some(d) if d > 0.0 => {
                let total = (steps as f64 / d).floor();
                let total = match total < (usize::MAX / 4) as f64 {
                    true => (total as usize).max(steps),
                    false => usize::MAX / 4,
                };
                req.scheduler.sigmas_tail(sampling, total, steps)
            }
            Some(d) => {
                return Err(Error::invalid_input(format!(
                    "an init image strength of {d} runs no sampling steps"
                )));
            }
        };
        let latent =
            |w: u32, h: u32| (w as usize / format.downscale, h as usize / format.downscale);
        let (width, height) = latent(req.width, req.height);
        let Some(mr) = req.multires else {
            return Ok(Self {
                model_sigmas: req.sampler.model_sigmas(&sigmas, sampling),
                stages: vec![PlanStage {
                    latent_width: width,
                    latent_height: height,
                    sigmas,
                    offset: 0,
                }],
                mode: MultiResMode::default(),
                upscale: LatentUpscale::default(),
            });
        };
        let k = mr.steps as usize;
        if k == 0 || k >= steps {
            return Err(Error::invalid_input(format!(
                "multi-resolution low steps must be in 1..{steps}, got {k}"
            )));
        }
        if mr.width > req.width || mr.height > req.height {
            return Err(Error::invalid_input(
                "the multi-resolution low resolution exceeds the image size",
            ));
        }
        let (low_sigmas, high_sigmas) = match mr.mode {
            MultiResMode::Renoise => {
                let mut low = sigmas[..k].to_vec();
                low.push(0.0);
                (low, sigmas[k..].to_vec())
            }
            MultiResMode::Latent => (sigmas[..=k].to_vec(), sigmas[k..].to_vec()),
        };
        let (low_w, low_h) = latent(mr.width, mr.height);
        let mut model_sigmas = req.sampler.model_sigmas(&low_sigmas, sampling);
        model_sigmas.extend(req.sampler.model_sigmas(&high_sigmas, sampling));
        debug_assert_eq!(model_sigmas.len(), steps);
        Ok(Self {
            stages: vec![
                PlanStage {
                    latent_width: low_w,
                    latent_height: low_h,
                    sigmas: low_sigmas,
                    offset: 0,
                },
                PlanStage {
                    latent_width: width,
                    latent_height: height,
                    sigmas: high_sigmas,
                    offset: k,
                },
            ],
            model_sigmas,
            mode: mr.mode,
            upscale: mr.upscale,
        })
    }
}

/// The pipeline stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    TextEncoder,
    /// The VAE encoder, for input images.
    ImageEncoder,
    /// The vision tower, for reference images.
    VisionEncoder,
    Denoiser,
    Decoder,
    /// The super-resolution upscaler ([`GenerateRequest::upscale`]).
    Upscaler,
}

/// Progress reports of [`Txt2Img::generate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Progress {
    /// A model is being loaded (not reported for a model kept loaded).
    Loading {
        stage: Stage,
    },
    /// Encoding the prompt (and the negative prompt, with guidance).
    Encoding,
    /// VAE-encoding the init image and the reference images.
    EncodingImages {
        images: usize,
    },
    /// Not enough free memory for the next stage: caches were released and the pipeline waits
    /// briefly for the system to reclaim memory (bytes).
    WaitingForMemory {
        need: u64,
        available: u64,
    },
    /// Running reference views through the vision tower (cache misses only).
    EncodingReferences {
        images: usize,
    },
    /// Computing the reference K/V of the ordered views in the denoiser (cache miss only).
    PrefillingReferences {
        images: usize,
    },
    /// Preparing the denoiser (conditioning and timestep embeddings).
    Preparing,
    /// Image `i` of `n` (0-based) of a batch is about to be sampled.
    Image {
        i: u32,
        n: u32,
    },
    /// Step `i` of `n` (0-based) is about to run at `sigma`.
    Step {
        i: u32,
        n: u32,
        sigma: f64,
    },
    /// Multi-resolution sampling moves to the next resolution (in pixels).
    Upscaling {
        width: usize,
        height: usize,
    },
    /// The sampling steps are queued; waiting for the device to finish them.
    Finishing,
    Decoding,
    /// Decoding tile `i` of `n` (0-based); a one-pass decode is one tile.
    DecodingTile {
        i: u32,
        n: u32,
    },
    /// Upscaling the next decoded image by `factor` ([`GenerateRequest::upscale`]).
    UpscalingImage {
        factor: u32,
    },
    /// Upscaling tile `i` of `n` (0-based); reported only for more than one tile.
    UpscalingTile {
        i: u32,
        n: u32,
    },
    Done,
}

/// Cancels a running generation from another thread. It is checked between stages and before
/// each sampling step; a cancelled generation returns [`Error::Cancelled`].
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// Clears the flag, to reuse the token.
    pub fn reset(&self) {
        self.0.store(false, Ordering::Relaxed);
    }

    pub fn check(&self) -> Result<()> {
        match self.is_cancelled() {
            true => Err(Error::Cancelled),
            false => Ok(()),
        }
    }
}

pub type BoxTextEncoder = Box<dyn TextEncoder + Send>;
pub type BoxDenoiser = Box<dyn Denoiser + Send>;
pub type BoxEncoder = Box<dyn Encoder + Send>;
pub type BoxDecoder = Box<dyn Decoder + Send>;

/// Creates the models of a pipeline. [`Krea2Loader`] loads them from files; tests supply
/// their own.
pub trait ModelLoader {
    /// The latent space of the denoiser and the VAE; known without loading them.
    fn latent_format(&self) -> LatentFormat;

    /// The model's default Flux time shift.
    fn default_shift(&self) -> f64 {
        KREA2_SHIFT
    }

    /// The model sampling (sigma as a function of time) for a requested shift, `None` for the
    /// model's default.
    fn sampling(&self, shift: Option<f64>) -> FluxSampling {
        FluxSampling::new(shift.unwrap_or_else(|| self.default_shift()))
    }

    fn text_encoder(&self, opts: &PipelineOptions) -> Result<BoxTextEncoder>;

    fn denoiser(&self, opts: &PipelineOptions) -> Result<BoxDenoiser>;

    /// The VAE encoder; needed only for input images.
    fn encoder(&self, opts: &PipelineOptions) -> Result<BoxEncoder>;

    fn decoder(&self, opts: &PipelineOptions) -> Result<BoxDecoder>;

    /// How this model set takes reference images, if it does.
    fn reference_recipe(&self) -> Option<crate::ReferenceRecipe> {
        None
    }

    /// The vision tower, for reference images.
    fn vision_encoder(&self, opts: &PipelineOptions) -> Result<crate::BoxVisionEncoder> {
        let _ = opts;
        Err(Error::unsupported("reference images with this model"))
    }

    /// The identities of the weights cached reference conditioning depends on.
    fn model_ids(&self, opts: &PipelineOptions) -> crate::ModelIds {
        let _ = opts;
        crate::ModelIds::default()
    }

    /// The memory a stage needs while it runs (weights and working memory), if known better
    /// than the estimate from the model files.
    fn stage_bytes(&self, stage: Stage) -> Option<u64> {
        let _ = stage;
        None
    }
}

fn file_len(path: &std::path::Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

/// The memory a stage of a model set needs while it runs, estimated from its files: weights
/// as stored (Q4/Q8 GGUF load as is; Krea 2 safetensors are converted to Q4_0, ~8.4 GB) plus
/// measured working memory at 1024² (M2 Pro).
pub fn estimate_stage_bytes(paths: &ModelPaths, stage: Stage) -> u64 {
    const GB: u64 = 1_000_000_000;
    match stage {
        Stage::TextEncoder => file_len(&paths.text_encoder) + GB * 8 / 10,
        Stage::ImageEncoder | Stage::Decoder => GB * 18 / 10,
        Stage::VisionEncoder => GB * 18 / 10,
        // ~67 MB of weights, activations bounded by the tile budget (1 GiB).
        Stage::Upscaler => GB * 13 / 10,
        Stage::Denoiser => {
            let gguf = paths.dit.extension().is_some_and(|e| e == "gguf");
            let krea2 = matches!(
                detect_family(&paths.dit),
                Ok(semantic_image_core::gguf_meta::ModelFamily::Krea2)
            );
            let dit = match (gguf, krea2) {
                (false, true) => 8_400_000_000,
                _ => file_len(&paths.dit),
            };
            let loras: u64 = paths.loras.iter().map(|l| file_len(&l.path)).sum();
            let adapter = paths.reference.as_ref().map_or(0, |r| file_len(&r.adapter));
            dit + loras + adapter + GB * 15 / 10
        }
    }
}

/// The last sigma (before 0) up to which skipping the last model call is allowed: it moves
/// the result by `sigma_last * v`, negligible for Krea 2's ER-SDE / normal (~0.001), not for a
/// `simple` schedule at 8 steps and shift 3 (0.3).
pub const MAX_SKIPPED_TERMINAL_SIGMA: f64 = 0.01;

/// `terminal`, or [`TerminalStep::Evaluate`] if the schedule's last nonzero sigma is above
/// [`MAX_SKIPPED_TERMINAL_SIGMA`].
/// The steps that get guidance ([`GenerateRequest::cfg_until`]); later steps evaluate only
/// the conditional branch.
pub fn guided_steps(req: &GenerateRequest) -> usize {
    match req.cfg_until {
        None => usize::MAX,
        Some(f) => (f.clamp(0.0, 1.0) as f64 * req.steps as f64).ceil() as usize,
    }
}

pub fn terminal_for(terminal: TerminalStep, sigmas: &[f64]) -> TerminalStep {
    let last = sigmas
        .iter()
        .rev()
        .copied()
        .find(|&s| s > 0.0)
        .unwrap_or(0.0);
    match terminal {
        TerminalStep::Evaluate => TerminalStep::Evaluate,
        _ if last > MAX_SKIPPED_TERMINAL_SIGMA => TerminalStep::Evaluate,
        t => t,
    }
}

/// The diffusion model family of a file, from its tensor names (header only).
pub fn detect_family(dit: &std::path::Path) -> Result<semantic_image_core::gguf_meta::ModelFamily> {
    let src = crate::weights::open(dit)?;
    let list = src.list();
    semantic_image_core::gguf_meta::detect_diffusion_model(list.iter().map(|m| m.name.as_str()))
        .map(|d| d.family)
        .ok_or_else(|| {
            Error::unsupported(format!(
                "{} is not a known diffusion model (not Krea 2, Anima or MOSS-Image)",
                dit.display()
            ))
        })
}

/// The loader for the family of `paths.dit` (a missing file is an error).
pub fn loader_for(paths: ModelPaths) -> Result<Box<dyn ModelLoader + Send>> {
    use semantic_image_core::gguf_meta::ModelFamily;
    if !paths.dit.is_file() {
        return Err(Error::invalid_input(format!(
            "model file {} not found",
            paths.dit.display()
        )));
    }
    Ok(match detect_family(&paths.dit)? {
        ModelFamily::Krea2 => Box::new(Krea2Loader::new(paths)?),
        ModelFamily::Anima => Box::new(crate::anima::AnimaLoader::new(paths)?),
        ModelFamily::Moss => Box::new(crate::moss::MossLoader::new(paths)?),
    })
}

/// Loads Krea 2 with the Qwen3-VL text encoder and the Wan 2.1 VAE from [`ModelPaths`].
pub struct Krea2Loader {
    paths: ModelPaths,
    /// The diffusion model as a GGUF (converted from safetensors on first use).
    dit: std::sync::Mutex<Option<std::sync::Arc<crate::convert::ResolvedModel>>>,
}

impl Krea2Loader {
    /// Checks the files and detects the diffusion model from its header (no weights are read).
    pub fn new(paths: ModelPaths) -> Result<Self> {
        use semantic_image_core::gguf_meta::ModelFamily;

        for path in [&paths.dit, &paths.text_encoder, &paths.vae]
            .into_iter()
            .chain(&paths.tokenizer)
        {
            if !path.is_file() {
                return Err(Error::invalid_input(format!(
                    "model file {} not found",
                    path.display()
                )));
            }
        }
        if !paths.loras.is_empty() {
            return Err(Error::unsupported("LoRAs with Krea 2 (not yet wired up)"));
        }
        // TODO(lora): wrap the DiT source in `crate::lora::LoraSource` (it merges dense
        // weights; Q4_0 tensors would need requantizing). LoRAs merged at load time (a Turbo distillation LoRA on a Raw-lineage
        // finetune, plan §13.1) go here: per 2-D weight `W += strength * (up @ down) * alpha /
        // rank` (dequantize, add, requantize to the stored GGUF type), tensor by tensor inside
        // `denoiser()` so the merged weights never exist twice in memory.
        let dit = crate::weights::open(&paths.dit)?;
        let detection = crate::dit::detect(dit.as_ref()).ok_or_else(|| {
            Error::unsupported(format!(
                "{} is not a known diffusion model (no Krea 2 tensors)",
                paths.dit.display()
            ))
        })?;
        #[allow(unreachable_patterns)]
        match detection.family {
            ModelFamily::Krea2 => {}
            family => {
                return Err(Error::unsupported(format!(
                    "{} is a {family:?} model, not Krea 2",
                    paths.dit.display()
                )));
            }
        }
        Ok(Self {
            paths,
            dit: Default::default(),
        })
    }

    /// The diffusion model file to load: the GGUF as given, or the safetensors checkpoint
    /// converted once (see [`crate::convert`]).
    fn dit_file(
        &self,
        opts: &crate::convert::ConvertOptions,
    ) -> Result<std::sync::Arc<crate::convert::ResolvedModel>> {
        let mut dit = self.dit.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = dit.as_ref() {
            return Ok(d.clone());
        }
        let resolved = std::sync::Arc::new(crate::convert::resolve_diffusion_model(
            &self.paths.dit,
            opts,
        )?);
        *dit = Some(resolved.clone());
        Ok(resolved)
    }

    pub fn paths(&self) -> &ModelPaths {
        &self.paths
    }
}

impl ModelLoader for Krea2Loader {
    fn latent_format(&self) -> LatentFormat {
        // Wan 2.1 (`comfy/latent_formats.py` `Wan21`).
        LatentFormat {
            channels: 16,
            downscale: 8,
        }
    }

    fn text_encoder(&self, opts: &PipelineOptions) -> Result<BoxTextEncoder> {
        use crate::te::{Krea2TeOptions, Krea2TextEncoder};
        let mut te_opts = Krea2TeOptions {
            tokenizer: self.paths.tokenizer.clone(),
            ..Default::default()
        };
        te_opts.load.dense_weights = opts.text_encoder_weights;
        te_opts.max_prompt_tokens = Some(opts.max_prompt_tokens);
        let mut te = Krea2TextEncoder::load(
            &self.paths.text_encoder,
            &te_opts,
            opts.text_encoder_device(),
        )?;
        if let Some(recipe) = self.reference_recipe() {
            te.set_deepstack_in_taps(recipe.deepstack_in_taps);
        }
        Ok(Box::new(te))
    }

    fn denoiser(&self, opts: &PipelineOptions) -> Result<BoxDenoiser> {
        use crate::dit::{Krea2Dit, Krea2Options};
        let dit_opts = Krea2Options {
            dtype: opts.activation_dtype,
            // The prompt/timestep-only weights (~1.3 GB f32) are dropped after `prepare` and
            // re-read from the (page-cached) file by the next one, ~1 s: on 16 GB, keeping
            // them makes a resident denoiser plus the VAE run out of Metal memory.
            retain_prep_weights: opts.retain_prep_weights,
            // The ReID adapter, unmerged on every projection (blocks and text fusion).
            lora: self
                .paths
                .reference
                .as_ref()
                .map(|r| crate::lora::LoraSpec::new(&r.adapter, r.adapter_strength)),
            ..Default::default()
        };
        let dit = self.dit_file(&opts.dit_convert)?;
        Ok(Box::new(Krea2Dit::load(
            dit.path(),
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

    fn reference_recipe(&self) -> Option<crate::ReferenceRecipe> {
        self.paths.reference.as_ref().map(|r| r.recipe)
    }

    fn vision_encoder(&self, opts: &PipelineOptions) -> Result<crate::BoxVisionEncoder> {
        // The projector GGUF (`v.*`) or a safetensors file with `model.visual.*` (ComfyUI's
        // qwen3vl_4b_*.safetensors carry the tower in BF16).
        let reference =
            self.paths.reference.as_ref().ok_or_else(|| {
                Error::unsupported("reference images: no vision tower configured")
            })?;
        Ok(Box::new(crate::te::Qwen3VisionTower::load(
            &reference.vision,
            &crate::te::VisionLoadOptions::for_device(&opts.device),
            &opts.device,
        )?))
    }

    fn model_ids(&self, opts: &PipelineOptions) -> crate::ModelIds {
        use crate::reference::file_id;
        let reference = self.paths.reference.as_ref();
        // What changes the cached values besides the pixels: the weights' content and the
        // dtypes / tiling they are computed with.
        let vae_opts = crate::vae::WanVaeOptions::for_device(&opts.device);
        let vision_dtype = crate::te::VisionLoadOptions::for_device(&opts.device).dtype;
        crate::ModelIds {
            vae: format!("{}|wan21-mean|{vae_opts:?}", file_id(&self.paths.vae)),
            vision: reference
                .map(|r| format!("{}|{vision_dtype:?}", file_id(&r.vision)))
                .unwrap_or_default(),
            denoiser: format!(
                "{}|{}|{:?}|{:?}",
                file_id(&self.paths.dit),
                reference
                    .map(|r| format!("{}@{}", file_id(&r.adapter), r.adapter_strength))
                    .unwrap_or_default(),
                opts.activation_dtype,
                opts.dit_convert,
            ),
        }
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

// The Wan encoder takes `[B, 3, H, W]` in `[0, 1]` and returns sampler-space latents
// (posterior mean, Wan21 `process_in`), the `Encoder` contract.
impl Encoder for crate::vae::WanVaeEncoder {
    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        crate::vae::WanVaeEncoder::encode(self, image)
    }

    fn encode_with(
        &self,
        image: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        crate::vae::WanVaeEncoder::encode_with(self, image, on_tile)
    }
}

/// The inputs of [`Txt2Img::denoise`] besides the request.
#[derive(Debug, Clone, Copy)]
pub struct DenoiseInputs<'a> {
    pub cond: &'a Cond,
    /// The negative conditioning, for guidance (`cfg != 1`).
    pub uncond: Option<&'a Cond>,
    /// img2img: the init latent at the first stage's resolution.
    pub init_latent: Option<&'a Tensor>,
    /// Inpainting: the mask in pixels, `[1, 1, H, W]` in `[0, 1]` (1 = repaint), with
    /// `init_latent`. Outside it the latent is kept at the init latent at every step.
    pub mask: Option<&'a Tensor>,
    pub ref_latents: &'a [Tensor],
    /// Reference views: the cached K/V, or the latents to prefill it from.
    pub references: Option<&'a ReferenceInputs>,
}

/// The denoiser's reference inputs of a request.
#[derive(Debug, Clone)]
pub struct ReferenceInputs {
    /// The cache key of the ordered set's K/V.
    pub kv_key: crate::reference::Digest,
    /// The K/V if cached.
    pub kv: Option<crate::RefKv>,
    /// The views' latents (empty if the K/V is cached).
    pub latents: Vec<Tensor>,
}

/// Text (and optional images) to image.
pub struct Txt2Img {
    loader: Box<dyn ModelLoader + Send>,
    opts: PipelineOptions,
    /// The resident models and their measured footprints.
    pool: ModelPool,
    /// The last-step alternatives of the latest request with `capture_terminal`, per image.
    terminal_captures: Vec<TerminalCapture>,
    /// The steps the latest request reused the step cache for.
    skipped_steps: Vec<usize>,
    step_cache_changes: Vec<(usize, f32)>,
    /// Receives a preview of each step's denoised prediction, if set.
    preview: Option<PreviewSink>,
    /// The model files, if known (for memory estimates).
    paths: Option<ModelPaths>,
    /// The diffusion model's family, if known (for the workflow's model sampling node).
    family: Option<semantic_image_core::gguf_meta::ModelFamily>,
}

/// A live preview: step `step` (0-based) of image `image`, the denoised prediction projected
/// to RGB at latent resolution (1/8 of the image size).
#[derive(Debug, Clone)]
pub struct Preview {
    pub image: u32,
    pub step: u32,
    pub rgb: RgbImage,
}

/// Where previews go.
pub type PreviewSink = Box<dyn FnMut(Preview) + Send>;

/// ComfyUI's `Wan21.latent_rgb_factors` (`comfy/latent_formats.py`): a linear map from the 16
/// latent channels (model space) to RGB in about [-1, 1], plus a bias. Krea 2 and Anima both
/// use the Wan 2.1 latent space.
const WAN21_LATENT_RGB: [[f32; 3]; 16] = [
    [-0.1299, -0.1692, 0.2932],
    [0.0671, 0.0406, 0.0442],
    [0.3568, 0.2548, 0.1747],
    [0.0372, 0.2344, 0.1420],
    [0.0313, 0.0189, -0.0328],
    [0.0296, -0.0956, -0.0665],
    [-0.3477, -0.4059, -0.2925],
    [0.0166, 0.1902, 0.1975],
    [-0.0412, 0.0267, -0.1364],
    [-0.1293, 0.0740, 0.1636],
    [0.0680, 0.3019, 0.1128],
    [0.0032, 0.0581, 0.0639],
    [-0.1251, 0.0927, 0.1699],
    [0.0060, -0.0633, 0.0005],
    [0.3477, 0.2275, 0.2950],
    [0.1984, 0.0913, 0.1861],
];
const WAN21_LATENT_RGB_BIAS: [f32; 3] = [-0.1835, -0.0868, -0.3360];

/// ComfyUI `latent_formats.Flux2.latent_rgb_factors` (+ bias): RGB from the 32 unpatchified
/// channels of MOSS-Image's (BatchNorm-normalized) sampler space.
const FLUX2_LATENT_RGB: [[f32; 3]; 32] = [
    [0.0058, 0.0113, 0.0073],
    [0.0495, 0.0443, 0.0836],
    [-0.0099, 0.0096, 0.0644],
    [0.2144, 0.3009, 0.3652],
    [0.0166, -0.0039, -0.0054],
    [0.0157, 0.0103, -0.0160],
    [-0.0398, 0.0902, -0.0235],
    [-0.0052, 0.0095, 0.0109],
    [-0.3527, -0.2712, -0.1666],
    [-0.0301, -0.0356, -0.0180],
    [-0.0107, 0.0078, 0.0013],
    [0.0746, 0.0090, -0.0941],
    [0.0156, 0.0169, 0.0070],
    [-0.0034, -0.0040, -0.0114],
    [0.0032, 0.0181, 0.0080],
    [-0.0939, -0.0008, 0.0186],
    [0.0018, 0.0043, 0.0104],
    [0.0284, 0.0056, -0.0127],
    [-0.0024, -0.0022, -0.0030],
    [0.1207, -0.0026, 0.0065],
    [0.0128, 0.0101, 0.0142],
    [0.0137, -0.0072, -0.0007],
    [0.0095, 0.0092, -0.0059],
    [0.0000, -0.0077, -0.0049],
    [-0.0465, -0.0204, -0.0312],
    [0.0095, 0.0012, -0.0066],
    [0.0290, -0.0034, 0.0025],
    [0.0220, 0.0169, -0.0048],
    [-0.0332, -0.0457, -0.0468],
    [-0.0085, 0.0389, 0.0609],
    [-0.0076, 0.0003, -0.0043],
    [-0.0111, -0.0460, -0.0614],
];
const FLUX2_LATENT_RGB_BIAS: [f32; 3] = [-0.0329, -0.0718, -0.0851];

/// A cheap preview of latents (model space) as an RGB image, like ComfyUI's
/// `Latent2RGBPreviewer`: Wan 2.1 `[1, 16, h, w]` gives `w x h`, FLUX.2 `[1, 128, h, w]`
/// (MOSS-Image) `2w x 2h`. The projection runs on the latents' device; only the RGB result is
/// copied back. `None` for other latent formats.
pub fn latent_preview(x0: &Tensor) -> Result<Option<RgbImage>> {
    let (_, c, h, w) = x0.dims4()?;
    let (x0, table, bias): (Tensor, &[[f32; 3]], &[f32; 3]) = match c {
        16 => (x0.clone(), &WAN21_LATENT_RGB, &WAN21_LATENT_RGB_BIAS),
        // FLUX.2 (MOSS-Image): unpatchify `[128, h, w]` to `[32, 2h, 2w]` first (ComfyUI
        // `latent_rgb_factors_reshape`).
        128 => (
            x0.i(0..1)?
                .reshape((1, 32, 2, 2, h, w))?
                .permute((0, 1, 4, 2, 5, 3))?
                .reshape((1, 32, 2 * h, 2 * w))?,
            &FLUX2_LATENT_RGB,
            &FLUX2_LATENT_RGB_BIAS,
        ),
        _ => return Ok(None),
    };
    let (_, c, h, w) = x0.dims4()?;
    let device = x0.device();
    let factors: Vec<f32> = table.iter().flatten().copied().collect();
    let factors = Tensor::from_vec(factors, (c, 3), device)?;
    let bias = Tensor::from_slice(bias, (1, 3), device)?;
    let pixels = x0
        .i(0)?
        .to_dtype(DType::F32)?
        .reshape((c, h * w))?
        .t()?
        .matmul(&factors)?
        .broadcast_add(&bias)?;
    // [-1, 1] to [0, 1], channels first.
    let rgb = ((pixels + 1.0)? * 0.5)?
        .clamp(0f32, 1f32)?
        .t()?
        .contiguous()?;
    let chw: Vec<f32> = rgb.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
    Ok(Some(RgbImage::from_chw_f32(&chw, w as u32, h as u32)?))
}

impl Txt2Img {
    /// Sends a preview of each step's denoised prediction to `sink` (or stops with `None`).
    /// Costs a small projection and copy per step.
    pub fn set_preview(&mut self, sink: Option<PreviewSink>) {
        self.preview = sink;
    }

    /// A pipeline over model files, Krea 2 or Anima as detected from the diffusion model.
    /// Only reads headers; models load on first use.
    pub fn new(paths: ModelPaths, opts: PipelineOptions) -> Result<Self> {
        let mut pipeline = Self::with_loader(loader_for(paths.clone())?, opts);
        pipeline.family = detect_family(&paths.dit).ok();
        pipeline.paths = Some(paths);
        Ok(pipeline)
    }

    fn env(&self) -> Env<'_> {
        Env {
            loader: &*self.loader,
            opts: &self.opts,
            paths: self.paths.as_ref(),
        }
    }

    /// The memory a stage needs: the loader's figure, or the estimate from the files, or what
    /// this process measured for it before if more.
    pub fn stage_need(&self, stage: Stage) -> u64 {
        self.pool.stage_need(self.env(), stage)
    }

    /// After a job: drops models not kept, waits for the device, frees its unused buffers and
    /// returns freed host memory to the system. Returns the memory status afterwards (Metal
    /// releases freed buffers asynchronously: the footprint keeps falling for a few seconds).
    pub fn release_idle(&mut self) -> crate::memory::MemoryStatus {
        if !self.opts.keep_loaded.text_encoder() {
            self.pool.text_encoder = None;
        }
        if !self.opts.keep_loaded.models() {
            self.pool.encoder = None;
            self.pool.denoiser = None;
            self.pool.decoder = None;
        }
        self.pool.vision = None;
        self.terminal_captures.clear();
        crate::memory::release(&self.opts.device);
        crate::memory::release(self.opts.text_encoder_device());
        crate::memory::MemoryStatus::now(&self.opts.device)
    }

    /// A pipeline over the models of any loader.
    pub fn with_loader(loader: Box<dyn ModelLoader + Send>, opts: PipelineOptions) -> Self {
        Self {
            loader,
            opts,
            pool: ModelPool::default(),
            terminal_captures: Vec::new(),
            skipped_steps: Vec::new(),
            step_cache_changes: Vec::new(),
            preview: None,
            paths: None,
            family: None,
        }
    }

    /// The steps for which the latest request reused the step cache
    /// ([`GenerateRequest::cache`]), one entry per skipped step and image.
    pub fn last_skipped_steps(&self) -> &[usize] {
        &self.skipped_steps
    }

    /// `(step, first-block change)` of the latest request with step caching (see
    /// [`crate::Denoiser::step_cache_changes`]).
    pub fn last_step_cache_changes(&self) -> &[(usize, f32)] {
        &self.step_cache_changes
    }

    /// The last-step alternatives recorded by the latest request with
    /// [`GenerateRequest::capture_terminal`], one per image (latents to [`Self::decode`]).
    pub fn take_terminal_captures(&mut self) -> Vec<TerminalCapture> {
        std::mem::take(&mut self.terminal_captures)
    }

    pub fn options(&self) -> &PipelineOptions {
        &self.opts
    }

    /// The model files, if known.
    pub fn paths(&self) -> Option<&ModelPaths> {
        self.paths.as_ref()
    }

    /// Generates one image.
    pub fn generate(
        &mut self,
        req: &GenerateRequest,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelToken,
    ) -> Result<RgbImage> {
        let mut out = None;
        self.generate_batch(req, 1, progress, cancel, &mut |_, image| {
            out = Some(image);
            Ok(())
        })?;
        Ok(out.expect("one image was generated"))
    }

    /// Generates `count` images with seeds `req.seed`, `req.seed + 1`, ... The prompt and the
    /// input images are encoded once, the denoiser is loaded and prepared once and samples all
    /// latents, then the decoder decodes them; `on_image(i, image)` gets each image as soon as
    /// it is decoded.
    ///
    /// The request runs as a workflow graph (WORKFLOW_GRAPH_PLAN.md): request → graph
    /// ([`semantic_image_core::workflow::build`]) → fused ops → plan → interpreter.
    pub fn generate_batch(
        &mut self,
        req: &GenerateRequest,
        count: u32,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelToken,
        on_image: &mut dyn FnMut(u32, RgbImage) -> Result<()>,
    ) -> Result<()> {
        let started = Instant::now();
        self.validate(req)?;
        if count == 0 {
            return Err(Error::invalid_input("count must be at least 1"));
        }
        cancel.check()?;
        let (ops, inputs) = self.compile_request(req, count)?;
        match &req.stitch {
            Some(s) => self.run_ops(&ops, &inputs, progress, cancel, &mut |i, image| {
                on_image(i, s.apply(&image))
            })?,
            None => self.run_ops(&ops, &inputs, progress, cancel, on_image)?,
        }
        tracing::info!("generated {count} in {:.1?}", started.elapsed());
        Ok(())
    }

    /// The model set of this pipeline as a workflow sees it (paths as names; placeholders
    /// for a loader without files), with the request's upscaler.
    pub fn model_set_ref(&self, req: &GenerateRequest) -> ModelSetRef {
        let name = |p: &std::path::Path| FileRef::Name(p.to_string_lossy().into_owned());
        let upscaler = req.upscale.as_ref().map(|u| name(&u.weights));
        match &self.paths {
            Some(p) => ModelSetRef {
                dit: name(&p.dit),
                te: name(&p.text_encoder),
                vae: name(&p.vae),
                loras: p
                    .loras
                    .iter()
                    .map(|l| (name(&l.path), l.strength))
                    .collect(),
                reference: p.reference.as_ref().map(|r| RefAdapterRef {
                    adapter: name(&r.adapter),
                    strength: r.adapter_strength,
                    vision: Some(name(&r.vision)),
                }),
                upscaler,
            },
            None => ModelSetRef {
                dit: FileRef::Name("model.gguf".into()),
                te: FileRef::Name("text_encoder.gguf".into()),
                vae: FileRef::Name("vae.safetensors".into()),
                loras: vec![],
                reference: self.loader.reference_recipe().map(|_| RefAdapterRef {
                    adapter: FileRef::Name("reference_adapter.safetensors".into()),
                    strength: 1.0,
                    vision: Some(FileRef::Name("vision.gguf".into())),
                }),
                upscaler,
            },
        }
    }

    /// The workflow graph of a request and its named input images.
    pub fn request_graph(&self, req: &GenerateRequest, count: u32) -> (Graph, Inputs) {
        let recipe = self
            .loader
            .reference_recipe()
            .map_or(crate::reference::REID.name, |r| r.name);
        let (job, inputs) = req.as_description(count, recipe);
        let graph = build::request_graph(&job, &self.model_set_ref(req), self.family);
        (graph, inputs)
    }

    /// The fused ops of a request (validated first).
    pub fn compile_request(&self, req: &GenerateRequest, count: u32) -> Result<(OpGraph, Inputs)> {
        let (graph, inputs) = self.request_graph(req, count);
        let (ops, warnings) = workflow::compile(&graph, &workflow::PathResolver)
            .map_err(|d| Error::invalid_input(d.to_string()))?;
        for w in warnings.warnings() {
            tracing::debug!("{w}");
        }
        Ok((ops, inputs))
    }

    /// The execution plan of a request against the models resident now (for ETAs and
    /// `generate --dry-run`).
    pub fn plan(&self, req: &GenerateRequest, count: u32) -> Result<ExecPlan> {
        self.validate(req)?;
        let (ops, inputs) = self.compile_request(req, count)?;
        self.plan_ops(&ops, &inputs)
    }

    /// Plans fused ops against the resident models, the memory budget, the keep policy and the
    /// reference cache.
    pub fn plan_ops(&self, ops: &OpGraph, inputs: &Inputs) -> Result<ExecPlan> {
        use crate::exec::plan::{MemoryView, PlanInputs};
        let env = self.env();
        let mut memory = MemoryView {
            headroom: self.opts.memory_headroom,
            available: self
                .opts
                .memory_headroom
                .and_then(|_| crate::memory::available_bytes()),
            ..Default::default()
        };
        for role in ModelRole::ALL {
            let stage = crate::exec::stage(role);
            memory.need.insert(role, self.pool.stage_need(env, stage));
            if let Some(&b) = self.pool.measured.get(&stage) {
                memory.bytes.insert(role, b);
            }
        }
        let refs = ops.ops.iter().any(|o| {
            matches!(
                o.op,
                semantic_image_core::workflow::Op::PrepareReferences { .. }
            )
        });
        let upscaler = ops
            .set
            .upscaler
            .as_ref()
            .map(|f| PathBuf::from(f.as_input()));
        crate::exec::plan::plan(PlanInputs {
            graph: ops,
            inputs,
            residents: self.pool.residents(upscaler.as_deref()),
            memory,
            keep: KeepPolicy(self.opts.keep_loaded),
            cache: &self.opts.reference_cache,
            ids: match refs {
                true => self.loader.model_ids(&self.opts),
                false => Default::default(),
            },
            recipe: self.loader.reference_recipe(),
            multiple: self.loader.latent_format().downscale * 2,
        })
    }

    /// Runs fused ops (a compiled request or user workflow) on this pipeline's models. The op
    /// graph's model set must be this pipeline's (the caller picks the pipeline by it); only
    /// its upscaler file is read from it.
    pub fn run_ops(
        &mut self,
        ops: &OpGraph,
        inputs: &Inputs,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelToken,
        on_image: &mut dyn FnMut(u32, RgbImage) -> Result<()>,
    ) -> Result<()> {
        let plan = self.plan_ops(ops, inputs)?;
        tracing::debug!("plan:\n{plan}");
        self.run_plan(&plan, ops, progress, cancel, on_image)
    }

    /// Runs a plan made by [`Self::plan_ops`] for `ops` (values it pinned stay valid even if
    /// the cache is cleared in between).
    pub fn run_plan(
        &mut self,
        plan: &ExecPlan,
        ops: &OpGraph,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelToken,
        on_image: &mut dyn FnMut(u32, RgbImage) -> Result<()>,
    ) -> Result<()> {
        let keep = KeepPolicy(self.opts.keep_loaded);
        let Self {
            loader,
            opts,
            pool,
            preview,
            paths,
            ..
        } = self;
        let env = Env {
            loader: &**loader,
            opts,
            paths: paths.as_ref(),
        };
        let ctx = crate::exec::Ctx {
            progress,
            cancel,
            preview,
            on_image,
        };
        let report = crate::exec::interp::run(plan, ops, pool, env, keep, ctx)?;
        if report.sampled {
            self.terminal_captures = report.terminal_captures;
            self.skipped_steps = report.skipped_steps;
            self.step_cache_changes = report.step_cache_changes;
        }
        Ok(())
    }

    fn validate(&self, req: &GenerateRequest) -> Result<()> {
        let multiple = self.loader.latent_format().downscale as u32 * 2;
        let check = |what: &str, w: u32, h: u32| {
            if w == 0 || h == 0 || !w.is_multiple_of(multiple) || !h.is_multiple_of(multiple) {
                return Err(Error::invalid_input(format!(
                    "{what} must be positive multiples of {multiple}, got {w}x{h}"
                )));
            }
            Ok(())
        };
        check("width and height", req.width, req.height)?;
        if let Some(up) = &req.upscale
            && !(2..=8).contains(&up.factor)
        {
            return Err(Error::invalid_input(format!(
                "the upscale factor must be 2 to 8, got {}",
                up.factor
            )));
        }
        if let Some(mr) = &req.multires {
            check("the multi-resolution size", mr.width, mr.height)?;
        }
        if req.steps == 0 {
            return Err(Error::invalid_input("steps must be at least 1"));
        }
        if !req.cfg.is_finite() {
            return Err(Error::invalid_input("cfg must be finite"));
        }
        if req.shift.is_some_and(|s| !s.is_finite()) {
            return Err(Error::invalid_input("shift must be finite"));
        }
        if let Some(init) = &req.init_image
            && !(0.0..=1.0).contains(&init.strength)
        {
            return Err(Error::invalid_input(format!(
                "the init image strength must be in [0, 1], got {}",
                init.strength
            )));
        }
        if let Some(mask) = &req.mask {
            let Some(init) = &req.init_image else {
                return Err(Error::invalid_input(
                    "an inpainting mask needs an init image",
                ));
            };
            if (mask.image.width, mask.image.height) != (init.image.width, init.image.height) {
                return Err(Error::invalid_input(format!(
                    "the mask ({}x{}) must have the init image's size ({}x{})",
                    mask.image.width, mask.image.height, init.image.width, init.image.height
                )));
            }
            if init.strength <= 0.0 {
                return Err(Error::invalid_input(
                    "inpainting needs a strength above 0 (0 changes nothing)",
                ));
            }
            if mask.blur > 256 {
                return Err(Error::invalid_input("the mask blur must be at most 256"));
            }
            if req.stitch.is_some() && req.upscale.is_some() {
                return Err(Error::unsupported(
                    "upscaling an inpainting result pasted into a larger image",
                ));
            }
            if req.multires.is_some() {
                return Err(Error::unsupported(
                    "inpainting with multi-resolution sampling",
                ));
            }
        }
        if let Some(recipe) = self.loader.reference_recipe().filter(|r| r.inpaint) {
            if req.mask.is_none() {
                return Err(Error::invalid_input(
                    "this mode repaints a masked area: give an init image and a mask",
                ));
            }
            if !req.references.is_empty() || !req.ref_images.is_empty() {
                return Err(Error::invalid_input(format!(
                    "the {} recipe takes no reference images (the masked init image is its \
                     reference)",
                    recipe.name
                )));
            }
            if !req.unguided() {
                return Err(Error::unsupported("inpainting with this mode needs cfg 1"));
            }
        }
        if !req.ref_images.is_empty() && !self.opts.experimental_ref_latents {
            // Plan §16.2: reference workflows also need the Qwen3-VL vision path, the edit
            // template and a LoRA; reference latents alone would silently not follow the
            // references.
            return Err(Error::unsupported(
                "reference images are not supported yet (they need the Qwen3-VL vision \
                 encoder); use an init image (img2img) instead",
            ));
        }
        if !req.ref_images.is_empty() && req.ref_max_pixels < 256 {
            return Err(Error::invalid_input("ref_max_pixels is too small"));
        }
        if !req.references.is_empty() {
            let Some(recipe) = self.loader.reference_recipe() else {
                return Err(Error::unsupported(
                    "this model does not take reference images (choose a reference mode)",
                ));
            };
            if req.references.len() > recipe.max_images {
                return Err(Error::invalid_input(format!(
                    "at most {} reference images, got {}",
                    recipe.max_images,
                    req.references.len()
                )));
            }
            if req.init_image.is_some() || !req.ref_images.is_empty() {
                return Err(Error::invalid_input(
                    "reference images cannot be combined with an init image",
                ));
            }
            if !req.unguided() {
                return Err(Error::unsupported("reference images need cfg 1"));
            }
            if req.multires.is_some() {
                return Err(Error::unsupported(
                    "reference images with multi-resolution sampling",
                ));
            }
        }
        Ok(())
    }

    /// Encodes the prompt, and the negative prompt if given, then releases the text encoder
    /// unless it is kept. The conditionings are moved to the main device.
    pub fn encode(
        &mut self,
        prompt: &str,
        negative: Option<&str>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<(Cond, Option<Cond>)> {
        let role = ModelRole::TextEncoder;
        let Self {
            loader,
            opts,
            pool,
            paths,
            ..
        } = self;
        let env = Env {
            loader: &**loader,
            opts,
            paths: paths.as_ref(),
        };
        pool.load(env, role, None, progress)?;
        let te = pool.text_encoder.as_mut().expect("loaded above");
        let result = crate::exec::ops::text::encode(te, opts, prompt, negative, &[], progress);
        pool.learn(Stage::TextEncoder);
        if !opts.keep_loaded.text_encoder() {
            pool.release(env, role);
        }
        let (cond, uncond) = result?;
        crate::exec::ops::text::to_device(opts, cond, uncond)
    }

    /// Samples a latent `[1, C, H/8, W/8]` for the request, from noise or from an init
    /// latent, then releases the denoiser unless all models are kept. With `uncond`, applies
    /// guidance at `req.cfg`.
    pub fn denoise(
        &mut self,
        inputs: DenoiseInputs<'_>,
        req: &GenerateRequest,
        noise: &mut dyn NoiseSource,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelToken,
    ) -> Result<Tensor> {
        let mut latents = self.denoise_batch(inputs, req, &mut [noise], progress, cancel)?;
        Ok(latents.remove(0))
    }

    /// Like [`Self::denoise`] for one latent per noise source, with the denoiser loaded and
    /// prepared once.
    pub fn denoise_batch(
        &mut self,
        inputs: DenoiseInputs<'_>,
        req: &GenerateRequest,
        noises: &mut [&mut dyn NoiseSource],
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelToken,
    ) -> Result<Vec<Tensor>> {
        let role = ModelRole::Denoiser;
        let Self {
            loader,
            opts,
            pool,
            paths,
            preview,
            ..
        } = self;
        let env = Env {
            loader: &**loader,
            opts,
            paths: paths.as_ref(),
        };
        pool.load(env, role, None, progress)?;
        let dit = pool.denoiser.as_mut().expect("loaded above");
        let (result, report) = crate::exec::ops::sample::sample(
            dit, &**loader, opts, inputs, req, noises, progress, cancel, preview,
        );
        self.terminal_captures = report.captures;
        self.skipped_steps = report.skipped_steps;
        self.step_cache_changes = report.step_cache_changes;
        self.pool.learn(Stage::Denoiser);
        if !self.opts.keep_loaded.models() {
            self.pool.drop_model(role);
            crate::exec::pool::trim(&self.opts.device);
        }
        result
    }

    /// Decodes latents to images `[B, 3, H, W]` in `[0, 1]`, then releases the decoder unless
    /// all models are kept.
    pub fn decode(
        &mut self,
        latent: &Tensor,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Tensor> {
        let role = ModelRole::Decoder;
        let Self {
            loader,
            opts,
            pool,
            paths,
            ..
        } = self;
        let env = Env {
            loader: &**loader,
            opts,
            paths: paths.as_ref(),
        };
        pool.load(env, role, None, progress)?;
        let decoder = pool.decoder.as_ref().expect("loaded above");
        let mut out = None;
        let result = crate::exec::ops::decode::decode_each(
            decoder,
            &opts.device,
            std::slice::from_ref(latent),
            progress,
            &CancelToken::new(),
            &mut |_, image| {
                out = Some(image);
                Ok(())
            },
        );
        pool.learn(Stage::Decoder);
        if !opts.keep_loaded.models() {
            pool.release(env, role);
        }
        result?;
        Ok(out.expect("one latent was decoded"))
    }

    /// Drops all loaded models.
    pub fn unload(&mut self) -> Result<()> {
        self.pool.unload();
        crate::exec::pool::trim(&self.opts.device);
        crate::exec::pool::trim(self.opts.text_encoder_device());
        Ok(())
    }
}

impl GenerateRequest {
    /// The tensor-free description of `count` images of this request and its input images
    /// (`init`, `ref_1`…, `joint_1`…), for the workflow builder.
    pub fn as_description(&self, count: u32, recipe: &str) -> (JobDescription, Inputs) {
        use semantic_image_core::workflow::build::{
            INIT_INPUT, InitDesc, JointRefDesc, MASK_INPUT, MaskDesc, MultiResDesc, RefDesc,
            UpscaleDesc, joint_input, ref_input,
        };
        let mut inputs = Inputs::new();
        let init = self.init_image.as_ref().map(|i| {
            inputs.insert(INIT_INPUT.into(), InputImage::Rgb(i.image.clone()));
            let mask = self.mask.as_ref().map(|m| {
                inputs.insert(MASK_INPUT.into(), InputImage::Rgb(m.image.clone()));
                MaskDesc {
                    input: MASK_INPUT.into(),
                    blur: m.blur,
                    edit: crate::reference::recipe_by_name(recipe)
                        .filter(|r| r.inpaint)
                        .map(|r| r.name.to_string()),
                }
            });
            InitDesc {
                input: INIT_INPUT.into(),
                strength: i.strength,
                mask,
            }
        });
        let references = (!self.references.is_empty()).then(|| {
            let names: Vec<String> = (0..self.references.len()).map(ref_input).collect();
            for (n, r) in names.iter().zip(&self.references) {
                inputs.insert(n.clone(), InputImage::Reference(r.clone()));
            }
            RefDesc {
                recipe: recipe.to_string(),
                crops: vec![None; names.len()],
                inputs: names,
            }
        });
        let joint_refs = (!self.ref_images.is_empty()).then(|| {
            let names: Vec<String> = (0..self.ref_images.len()).map(joint_input).collect();
            for (n, r) in names.iter().zip(&self.ref_images) {
                inputs.insert(n.clone(), InputImage::Rgb(r.clone()));
            }
            JointRefDesc {
                inputs: names,
                max_pixels: self.ref_max_pixels,
                method: self.ref_method,
            }
        });
        let job = JobDescription {
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            width: self.width,
            height: self.height,
            steps: self.steps,
            cfg: self.cfg,
            seed: self.seed,
            sampler: self.sampler,
            scheduler: self.scheduler,
            shift: self.shift,
            multires: self.multires.map(|m| MultiResDesc {
                width: m.width,
                height: m.height,
                steps: m.steps,
                mode: m.mode,
                upscale: m.upscale,
            }),
            init,
            references,
            joint_refs,
            upscale: self
                .upscale
                .as_ref()
                .map(|u| UpscaleDesc { factor: u.factor }),
            uncond_skip: self.uncond_skip.clone(),
            count,
            options: JobOptions {
                terminal: self.terminal,
                capture_terminal: self.capture_terminal,
                step_cache: self.cache,
                cfg_until: self.cfg_until,
                preview: false,
                max_prompt_tokens: None,
                experimental_ref_latents: !self.ref_images.is_empty(),
            },
        };
        (job, inputs)
    }
}

pub use crate::exec::ops::pixel::{fit_cover, ref_size};

/// The first image of a `[B, 3, H, W]` batch in `[0, 1]` as 8-bit RGB (what
/// [`Txt2Img::decode`] returns, as an image).
pub fn to_rgb_image(image: &Tensor) -> Result<RgbImage> {
    to_rgb(image)
}

/// The first image of a `[B, 3, H, W]` batch in `[0, 1]` as 8-bit RGB.
fn to_rgb(image: &Tensor) -> Result<RgbImage> {
    let (_, c, h, w) = image.dims4()?;
    if c != 3 {
        return Err(Error::invalid_input(format!(
            "decoder returned {c} channels, expected 3"
        )));
    }
    let chw: Vec<f32> = image
        .i(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1()?;
    Ok(RgbImage::from_chw_f32(&chw, w as u32, h as u32)?)
}

#[cfg(test)]
mod tests {
    #[test]
    fn latent_previews() {
        // Zero latents preview as the bias: (bias + 1) / 2.
        let x0 = Tensor::zeros((1, 16, 3, 5), DType::F32, &Device::Cpu).unwrap();
        let rgb = latent_preview(&x0).unwrap().unwrap();
        assert_eq!((rgb.width, rgb.height), (5, 3));
        let expected: Vec<u8> = WAN21_LATENT_RGB_BIAS
            .iter()
            .map(|b| (((b + 1.0) / 2.0) * 255.0) as u8)
            .collect();
        assert_eq!(&rgb.data[..3], &expected[..]);
        // Channel 14 (factors ~0.35, 0.23, 0.30) pushes all of R, G, B up.
        let mut v = vec![0f32; 16 * 15];
        v[14 * 15..15 * 15].fill(1.0);
        let x0 = Tensor::from_vec(v, (1, 16, 3, 5), &Device::Cpu).unwrap();
        let brighter = latent_preview(&x0).unwrap().unwrap();
        assert!(brighter.data[..3].iter().zip(&expected).all(|(a, b)| a > b));
        // MOSS-Image: 128 channels preview at twice the latent size.
        let x0 = Tensor::zeros((1, 128, 3, 5), DType::F32, &Device::Cpu).unwrap();
        let rgb = latent_preview(&x0).unwrap().unwrap();
        assert_eq!((rgb.width, rgb.height), (10, 6));
        // Channel 3 of the 32 (factors ~0.21, 0.30, 0.37) is patch channels 12..16.
        let mut v = vec![0f32; 128 * 15];
        v[12 * 15..16 * 15].fill(1.0);
        let x0 = Tensor::from_vec(v, (1, 128, 3, 5), &Device::Cpu).unwrap();
        let brighter = latent_preview(&x0).unwrap().unwrap();
        assert!(brighter.data.iter().zip(&rgb.data).all(|(a, b)| a > b));
        // Other latent formats get no preview.
        let x = Tensor::zeros((1, 4, 2, 2), DType::F32, &Device::Cpu).unwrap();
        assert!(latent_preview(&x).unwrap().is_none());
    }

    use candle_core::quantized::GgmlDType;

    use super::*;
    use crate::test_util::{GgufWriter, SafetensorsWriter, randn, tempdir};

    #[test]
    fn krea2_loader_detects_from_headers() {
        let dir = tempdir().unwrap();
        let dit = dir.path().join("dit.gguf");
        let mut writer = GgufWriter::new();
        for name in [
            "txtfusion.projector.weight",
            "first.weight",
            "blocks.0.attn.wq.weight",
            "tproj.1.weight",
        ] {
            writer
                .tensor(
                    &format!("model.diffusion_model.{name}"),
                    &randn(&[2, 32], 0),
                    GgmlDType::F32,
                )
                .unwrap();
        }
        writer.write(&dit).unwrap();
        let other = dir.path().join("vae.safetensors");
        let mut writer = SafetensorsWriter::new();
        writer.tensor("decoder.conv1.weight", randn(&[2, 2], 1));
        writer.write(&other).unwrap();

        let paths = ModelPaths {
            dit: dit.clone(),
            text_encoder: other.clone(),
            tokenizer: None,
            t5_tokenizer: None,
            loras: Vec::new(),
            vae: other.clone(),
            reference: None,
        };
        let loader = Krea2Loader::new(paths.clone()).unwrap();
        assert_eq!(loader.latent_format().channels, 16);

        let wrong = ModelPaths {
            dit: other.clone(),
            ..paths.clone()
        };
        assert!(matches!(
            Krea2Loader::new(wrong),
            Err(Error::Unsupported(_))
        ));
        let missing = ModelPaths {
            tokenizer: Some(dir.path().join("tokenizer.json")),
            t5_tokenizer: None,
            loras: Vec::new(),
            ..paths
        };
        assert!(matches!(
            Krea2Loader::new(missing),
            Err(Error::InvalidInput(_))
        ));
    }

    fn format() -> LatentFormat {
        LatentFormat {
            channels: 16,
            downscale: 8,
        }
    }

    #[test]
    fn plans() {
        let s = FluxSampling::default();
        let mut req = GenerateRequest {
            steps: 8,
            sampler: SamplerKind::Euler,
            scheduler: Scheduler::Simple,
            ..Default::default()
        };
        let full = SamplingPlan::new(&req, &s, format()).unwrap();
        assert_eq!(full.stages.len(), 1);
        assert_eq!(full.model_sigmas.len(), 8);
        let sigmas = full.stages[0].sigmas.clone();

        for mode in [MultiResMode::Renoise, MultiResMode::Latent] {
            req.multires = Some(MultiRes {
                width: 640,
                height: 640,
                steps: 7,
                mode,
                upscale: LatentUpscale::Bicubic,
            });
            let plan = SamplingPlan::new(&req, &s, format()).unwrap();
            assert_eq!(plan.model_sigmas, full.model_sigmas, "{mode:?}");
            let (low, high) = (&plan.stages[0], &plan.stages[1]);
            assert_eq!((low.latent_width, high.latent_width), (80, 128));
            assert_eq!(high.offset, 7);
            assert_eq!(high.sigmas, sigmas[7..]);
            match mode {
                MultiResMode::Renoise => assert_eq!(*low.sigmas.last().unwrap(), 0.0),
                MultiResMode::Latent => assert_eq!(low.sigmas, sigmas[..=7]),
            }
            // The switch is at sigma ≈ 0.31 (plan §13.3).
            assert!((high.sigmas[0] - 0.311).abs() < 1e-3, "{}", high.sigmas[0]);
        }
        req.multires.as_mut().unwrap().steps = 8;
        assert!(SamplingPlan::new(&req, &s, format()).is_err());
        req.multires = None;

        // img2img: ComfyUI's denoise truncation, the last 8 sigmas of a 16-step schedule.
        req.init_image = Some(InitImage {
            image: RgbImage::new(1, 1, vec![0; 3]).unwrap(),
            strength: 0.5,
        });
        let plan = SamplingPlan::new(&req, &s, format()).unwrap();
        let all = Scheduler::Simple.sigmas(&s, 16);
        assert_eq!(plan.stages[0].sigmas, all[8..]);
        req.init_image.as_mut().unwrap().strength = 1.0;
        assert_eq!(SamplingPlan::new(&req, &s, format()).unwrap(), full);

        // Both sides of ComfyUI's 0.9999 cutoff: at 0.9999 the schedule is the tail of
        // floor(8 / 0.9999) = 8 steps, the full one; just above, the image is ignored.
        for strength in [0.9999f32, 0.999_95, 0.9998] {
            req.init_image.as_mut().unwrap().strength = strength;
            let plan = SamplingPlan::new(&req, &s, format()).unwrap();
            assert_eq!(plan.stages[0].sigmas, sigmas, "{strength}");
        }
        // Tiny strengths: a tail of a huge schedule, computed by index.
        req.init_image.as_mut().unwrap().strength = 1e-30;
        let plan = SamplingPlan::new(&req, &s, format()).unwrap();
        assert_eq!(plan.stages[0].sigmas.len(), 9);
        assert!(plan.stages[0].sigmas[0] < 1e-3);
        req.init_image.as_mut().unwrap().strength = 0.0;
        assert!(SamplingPlan::new(&req, &s, format()).is_err());
    }

    #[test]
    fn image_fitting() {
        // A 4x2 image with a distinct left and right half.
        let mut data = vec![];
        for _ in 0..2 {
            for x in 0..4 {
                let v = if x < 2 { 0 } else { 255 };
                data.extend([v, v, v]);
            }
        }
        let image = RgbImage::new(4, 2, data).unwrap();
        // Square target: the center 2x2 crop, columns 1 and 2.
        let t = fit_cover(&image, 2, 2).unwrap();
        let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(&v[..4], &[0.0, 1.0, 0.0, 1.0]);
        assert_eq!(fit_cover(&image, 8, 4).unwrap().dims(), [1, 3, 4, 8]);

        // A fine checkerboard averages to grey instead of aliasing.
        let (w, h) = (640u32, 480u32);
        let data = (0..w * h)
            .flat_map(|i| {
                let v = if (i % w + i / w) % 2 == 0 { 255 } else { 0 };
                [v, v, v]
            })
            .collect();
        let board = RgbImage::new(w, h, data).unwrap();
        let t = fit_cover(&board, 64, 48).unwrap();
        let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
        assert!(v.iter().all(|x| (x - 0.5).abs() < 0.01), "{:?}", &v[..4]);

        assert_eq!(ref_size(2048, 1024, 1 << 20, 16), (1456, 720));
        assert_eq!(ref_size(512, 256, 1 << 20, 16), (512, 256));
    }
}
