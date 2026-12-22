//! `semantic-image`: local text-to-image.

/// Large host buffers go back to the system when freed: macOS's allocator otherwise keeps
/// every freed large block in the footprint (GBs after loading a model), and the next job
/// loads on top of it (see `semantic_image_local::memory::ReturningAllocator`).
#[cfg(target_os = "macos")]
#[global_allocator]
static ALLOC: semantic_image_local::memory::ReturningAllocator =
    semantic_image_local::memory::ReturningAllocator;

mod catalog;
mod input;
mod output;
mod presets;
mod serve;
mod workflow;

use serve::registry::{PresetState, Registry};
use std::sync::Arc;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use presets::{Kind, Status, TeQuant};
use semantic_image_core::gguf_meta::ModelFamily;
use semantic_image_local::{
    CancelToken, Device, DeviceKind, GenerateRequest, InitImage, KeepLoaded, LatentUpscale,
    ModelPaths, MultiRes, MultiResMode, PipelineOptions, Progress, RgbImage, SamplerKind,
    Scheduler, Stage, StepCache, TerminalStep, Txt2Img,
};

#[derive(Parser)]
#[command(version, about = "Local text-to-image (Krea 2)")]
struct Cli {
    /// Device to run the models on.
    /// Device to run the models on [default: metal on macOS, else cpu].
    #[arg(long, global = true, value_enum, default_value_t = DeviceArg::platform_default())]
    device: DeviceArg,

    /// CPU threads; defaults to `RAYON_NUM_THREADS`, or all cores.
    #[arg(long, global = true)]
    threads: Option<usize>,

    /// The models directory: searched first (in `DiffusionModels/`, `TextEncoders/`, `VAE/`,
    /// or ComfyUI's `diffusion_models/`, `unet/`, `text_encoders/`, `clip/`, `vae/`), and
    /// where missing models are downloaded to [default: ~/Library/Application
    /// Support/semantic-image/models on macOS, ~/.local/share/semantic-image/models on Linux].
    /// Files already in the Hugging Face cache are used too.
    #[arg(long, global = true, env = presets::MODELS_DIR_ENV)]
    models_dir: Option<PathBuf>,

    /// A model catalog file (YAML) to use instead of the built-in one: the models, modes,
    /// example prompts, shared files and upscalers with their download sources. Same format as
    /// the built-in `crates/semantic-image-cli/catalog/public.yaml` (see the README there).
    #[arg(long, global = true, env = catalog::CATALOG_ENV)]
    catalog: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the known model presets and their download status.
    Models,
    /// Download the model files of a preset (skipping those already available).
    Download(DownloadArgs),
    /// Generate images from a prompt into an output directory.
    Generate(Box<GenerateArgs>),
    /// Serve the OpenAI Images API (`/v1/images/generations`, `/v1/images/edits`,
    /// `/v1/models`) from local models. Model files must be present (see `download`).
    Serve(Box<ServeArgs>),
    /// Convert a safetensors diffusion model (bf16, fp8_scaled, int8 ConvRot, nvfp4) to the
    /// cached GGUF that `generate` and `serve` load, and print its path. They convert on first
    /// use anyway; this does it ahead of time.
    Convert(ConvertArgs),
    /// ComfyUI workflows (API format JSON, or a PNG with the workflow): check them, export a
    /// preset as one, list the supported nodes. `generate --workflow FILE` runs one.
    Workflow(WorkflowArgs),
}

#[derive(Args)]
struct WorkflowArgs {
    #[command(subcommand)]
    command: WorkflowCommand,
}

#[derive(Subcommand)]
enum WorkflowCommand {
    /// Parse, type-check and fuse a workflow and resolve its files (never loads models).
    Check {
        file: PathBuf,
        /// Also print the fused ops and the execution plan.
        #[arg(long)]
        plan: bool,
    },
    /// Print a preset as a portable ComfyUI workflow (API format).
    Export {
        preset: String,
        /// Write to this file instead of stdout.
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// List the supported node types.
    Nodes,
}

#[derive(Args)]
struct ConvertArgs {
    /// The safetensors checkpoint (a path or a file name in the models directory).
    model: String,

    /// Quantization of the transformer blocks' linear weights (default: the model's, Q4_0 for
    /// Krea 2, Q8_0 for MOSS-Image).
    #[arg(long, value_enum)]
    dit_quant: Option<DitQuant>,
}

#[derive(Args)]
struct ServeArgs {
    /// The address to listen on.
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: String,

    /// A preset to serve (repeatable; the first is the default model). Defaults to every
    /// preset whose model files are present.
    #[arg(long = "preset")]
    presets: Vec<String>,

    /// Require `Authorization: Bearer <key>` on /v1 requests.
    #[arg(long, env = "SEMANTIC_IMAGE_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// How long `response_format=url` images can be fetched, in seconds. They are kept in
    /// memory only; the server writes nothing to disk.
    #[arg(long, default_value_t = 3600)]
    url_ttl: u64,

    /// The memory for `response_format=url` images, in MiB (least recently used evicted).
    #[arg(long, default_value_t = 256)]
    url_store_mb: usize,

    /// The memory for cached reference-image conditioning (vision features, latents and
    /// reference K/V of recent reference images), in MiB; 0 disables the cache. Memory only.
    #[arg(long, default_value_t = 512)]
    reference_cache_mb: usize,

    /// How long an unused reference-image cache entry is kept, in seconds.
    #[arg(long, default_value_t = 1800)]
    reference_cache_ttl: u64,

    /// The base of image URLs [default: http://<Host header>].
    #[arg(long)]
    public_url: Option<String>,

    /// Requests waiting behind the running one before answering 429 (the web UI queues
    /// submissions on the server).
    #[arg(long, default_value_t = 16)]
    queue: usize,

    /// Hold an exclusive advisory lock (`flock`) on this file while a job runs on the GPU,
    /// so that other GPU work using the same lock file (e.g. `flock(1)` around benchmark
    /// scripts) and the server take turns. Waiting jobs show "waiting for the GPU".
    #[arg(long)]
    gpu_lock: Option<PathBuf>,

    /// The largest `n` of a request.
    #[arg(long, default_value_t = 4)]
    max_n: u32,

    /// The largest `/v1/images/edits` request, in MiB.
    #[arg(long, default_value_t = 64)]
    max_upload_mb: usize,

    /// A diffusion model for every preset (path, file name in the models directory or
    /// reference), instead of the presets' own; they keep their sampling settings.
    #[arg(long)]
    dit: Option<String>,

    /// Models kept loaded between requests. `auto` keeps all with 32 GB of memory or more and
    /// nothing below, the lowest warm latency measured on 16 GB.
    #[arg(long, value_enum, default_value_t = ServeKeepArg::Auto)]
    keep_loaded: ServeKeepArg,

    /// ComfyUI workflows: `on` (`/v1/workflows/run`, `wf-*` presets from the models
    /// directory's `Workflows/`), `validate-only`, or `off`.
    #[arg(long, default_value = "on")]
    workflows: serve::workflows::WorkflowsMode,

    #[command(flatten)]
    models: ModelArgs,
}

#[derive(Clone, Copy, ValueEnum)]
enum ServeKeepArg {
    Auto,
    None,
    Te,
    /// The denoiser and the VAE; the text encoder is reloaded per request.
    Models,
    All,
}

#[derive(Args)]
struct DownloadArgs {
    /// The preset whose diffusion model to download [default: the catalog's `default_preset`,
    /// stableyogi-quality in the built-in one].
    #[arg(long)]
    preset: Option<String>,

    /// The text encoder quantization.
    #[arg(long, value_enum, default_value_t = TeQuant::Q8)]
    te_quant: TeQuant,
}

#[derive(Args)]
struct GenerateArgs {
    /// The prompt (with --workflow: replaces the workflow's prompt if given).
    #[arg(required_unless_present = "workflow")]
    prompt: Option<String>,

    /// Run a ComfyUI workflow (API-format JSON, or a PNG saved by ComfyUI) instead of a
    /// preset. Its `LoadImage` images are read from --input-dir; --seed and -n replace the
    /// workflow's.
    #[arg(long, conflicts_with_all = ["init_image", "reference_images"])]
    workflow: Option<PathBuf>,

    /// The directory of the workflow's `LoadImage` files (by file name).
    #[arg(long, requires = "workflow")]
    input_dir: Option<PathBuf>,

    /// Print the execution plan (model loads and releases, ops) and exit without generating.
    #[arg(long)]
    dry_run: bool,

    /// The number of images, with seeds seed, seed+1, ...
    #[arg(short = 'n', long, default_value_t = 1)]
    count: u32,

    /// The negative prompt (only used when --cfg is not 1).
    #[arg(long)]
    negative: Option<String>,

    /// The preset: the diffusion model and the default settings (see `semantic-image models`)
    /// [default: the catalog's `default_preset`, stableyogi-quality in the built-in one].
    #[arg(long)]
    preset: Option<String>,

    /// The directory the images (and their parameter sidecars) are written to.
    #[arg(short, long, default_value = ".")]
    out_dir: PathBuf,

    /// Do not write a `.json` file with the parameters next to each image.
    #[arg(long)]
    no_sidecar: bool,

    /// Image width in pixels, a multiple of 16 [default: the preset's].
    #[arg(short = 'W', long)]
    width: Option<u32>,

    /// Image height in pixels, a multiple of 16 [default: the preset's].
    #[arg(short = 'H', long)]
    height: Option<u32>,

    /// Sampling steps [default: the preset's].
    #[arg(long)]
    steps: Option<u32>,

    /// Classifier-free guidance scale; 1 disables guidance and the negative prompt
    /// [default: the preset's].
    #[arg(long)]
    cfg: Option<f32>,

    /// The seed; random if not given. Seeds do not reproduce ComfyUI images.
    #[arg(long)]
    seed: Option<u64>,

    /// The sampler [default: the preset's].
    #[arg(long, value_enum)]
    sampler: Option<SamplerArg>,

    /// The scheduler [default: the preset's].
    #[arg(long, value_enum)]
    scheduler: Option<SchedulerArg>,

    /// The Flux time shift [default: the model's, 1.15].
    #[arg(long)]
    shift: Option<f64>,

    /// Multi-resolution sampling: the low resolution, `640` or `640x480`
    /// [default: the preset's].
    #[arg(long, value_parser = parse_size)]
    low_size: Option<(u32, u32)>,

    /// Multi-resolution sampling: the steps at the low resolution [default: the preset's,
    /// or all but the last 2].
    #[arg(long)]
    low_steps: Option<u32>,

    /// Disable the preset's multi-resolution sampling.
    #[arg(long, conflicts_with_all = ["low_size", "low_steps"])]
    no_multires: bool,

    /// How multi-resolution sampling changes resolution.
    #[arg(long, value_enum, default_value_t = MultiResArg::Renoise)]
    multires_mode: MultiResArg,

    /// img2img: the init image (PNG, JPEG or WebP), center-cropped to the output aspect.
    #[arg(long)]
    init_image: Option<PathBuf>,

    /// img2img: how much of the schedule to run, in (0, 1]; lower keeps more of the image.
    #[arg(long, default_value_t = 0.6, requires = "init_image")]
    strength: f32,

    /// Inpainting: a mask of the init image (its aspect ratio); only the masked area is
    /// regenerated, the rest is kept pixel for pixel. Transparent pixels (alpha 0) of a mask
    /// with transparency are repainted, or white ones of an opaque mask. `--strength 1`
    /// regenerates the masked area from pure noise.
    #[arg(long, requires = "init_image")]
    mask: Option<PathBuf>,

    /// Inpainting: the blur of the mask's edge in pixels (a soft seam).
    #[arg(long, default_value_t = semantic_image_local::DEFAULT_MASK_BLUR, requires = "mask")]
    mask_blur: u32,

    /// Inpainting: generate the whole image at its own size (the output size options do not
    /// apply) or only a region around the mask (as much of the image as the model's native
    /// resolution holds at 1:1, for context); either way the result is pasted into the
    /// original image. Not with --upscale (the output size then
    /// applies, as for img2img).
    #[arg(long, value_enum, default_value_t = InpaintAreaArg::Image, requires = "mask")]
    inpaint_area: InpaintAreaArg,

    /// A photo of the character (PNG or JPEG) for a reference mode such as
    /// `krea2turbo-reference`: one character; repeat for more views of the same character (up
    /// to 3, in order; more than one is experimental). Append `#crop=x,y,width,height` to use
    /// part of the image. Describe the new scene in the prompt and refer to the character
    /// naturally ("the woman"); the views are numbered "Picture 1: ..." automatically.
    #[arg(
        long = "reference-image",
        value_name = "PATH",
        conflicts_with = "init_image"
    )]
    reference_images: Vec<PathBuf>,

    /// The diffusion model: a path, a file name in the models directory, or an `hf://` or
    /// `civitai://` reference. Overrides the preset's.
    #[arg(long)]
    dit: Option<String>,

    /// Evaluate the model at the last sampling step too (exactly like ComfyUI). By default
    /// that call is skipped: it only moves the result by sigma_last * v (~0.001 v).
    #[arg(long)]
    eval_last_step: bool,

    /// Step caching (approximate, opt-in): reuse the later DiT blocks of the previous step
    /// when the first block's residual changed by less than this relative amount, e.g. 0.1.
    #[arg(long)]
    cache: Option<f32>,

    /// Guidance truncation: with --cfg != 1, guide only the first fraction of the steps (e.g.
    /// 0.5) and evaluate only the prompt after that [default: the preset's, else all steps].
    #[arg(long)]
    cfg_until: Option<f32>,

    /// Turn off the preset's skip-layer guidance on the negative branch (MOSS-Image modes skip
    /// block 22 in the unconditional pass for the first half of the steps).
    #[arg(long)]
    no_uncond_skip: bool,

    /// Step caching: never reuse the cache in the first this-many steps.
    #[arg(long, default_value_t = 2, requires = "cache")]
    cache_warmup: usize,

    /// Step caching: at most this many reused steps in a row.
    #[arg(long, default_value_t = 1, requires = "cache")]
    cache_max_consecutive: usize,

    /// Upscale each image after decoding with a GAN super-resolution model (Real-ESRGAN):
    /// none, 2x or 4x. Generate at a lower size for speed, e.g. `-W 512 -H 512 --upscale 2x`.
    #[arg(long, default_value = "none")]
    upscale: String,

    /// The upscaler: a catalog id (`semantic-image models`), a path, or a file name in the
    /// models directory's `Upscalers/` [default: realesrgan-x2plus for 2x, realesrgan-x4plus
    /// for 4x]. Downloaded on first use.
    #[arg(long)]
    upscaler: Option<String>,

    #[command(flatten)]
    models: ModelArgs,
}

/// Model files and how they run, shared by `generate` and `serve`.
#[derive(Args, Clone)]
struct ModelArgs {
    /// The text encoder (path, file name in the models directory, or reference).
    #[arg(long)]
    te: Option<String>,

    /// The text encoder quantization, when --te is not given.
    #[arg(long, value_enum, default_value_t = TeQuant::Q8)]
    te_quant: TeQuant,

    /// A tokenizer.json, for safetensors text encoders (GGUF ones embed theirs). Found
    /// automatically next to the text encoder (tokenizer.json, qwen3vl_tokenizer.json), in
    /// the models directory, or downloaded once into the Hugging Face cache.
    #[arg(long)]
    tokenizer: Option<String>,

    /// The longest prompt accepted, in tokens (a safety limit; the default is far beyond any
    /// real prompt). Every prompt token is also part of each denoiser step.
    #[arg(long, default_value_t = semantic_image_local::te::krea2::DEFAULT_MAX_PROMPT_TOKENS)]
    max_prompt_tokens: usize,

    /// Memory admission: before loading each model, the free memory must cover its estimated
    /// need plus this headroom, in GB; otherwise caches are released and the job waits a few
    /// seconds, then fails with "not enough free memory" instead of swapping. 0 turns the
    /// check off.
    #[arg(long, default_value_t = 1.5)]
    memory_headroom_gb: f64,

    /// The VAE (path, file name in the models directory, or reference).
    #[arg(long)]
    vae: Option<String>,

    /// A LoRA merged into the diffusion model at load (Anima), as `FILE[:STRENGTH]` (a path,
    /// a file name in the models directory's `Loras/`, or a reference; strength 1 by
    /// default). Repeatable; added to the preset's own LoRAs.
    #[arg(long = "lora")]
    loras: Vec<String>,

    /// Do not merge the preset's own LoRAs.
    #[arg(long)]
    no_preset_loras: bool,

    /// Never download; fail if a model file is missing (the fast/turbo presets then use the
    /// quality model when the Turbo model is absent).
    #[arg(long)]
    offline: bool,

    /// Run the text encoder on the CPU, keeping it out of GPU memory.
    #[arg(long)]
    te_cpu: bool,

    /// VAE tile size in pixels [default: the decoder's choice].
    #[arg(long)]
    vae_tile: Option<u32>,

    /// Quantization of a safetensors diffusion model (bf16, fp8_scaled, int8 ConvRot), which
    /// is converted once to a GGUF before loading (default: the model's, Q4_0 for Krea 2,
    /// Q8_0 for MOSS-Image).
    #[arg(long, value_enum)]
    dit_quant: Option<DitQuant>,

    /// Do not cache converted diffusion models (convert into a temporary file on every
    /// start). The cache is ~/Library/Caches/semantic-image/converted on macOS,
    /// $XDG_CACHE_HOME/semantic-image/converted elsewhere, or $SEMANTIC_IMAGE_CACHE.
    #[arg(long)]
    no_convert_cache: bool,
}

/// The tokenizer for a safetensors text encoder: next to it, in the models directory, or from
/// the Hugging Face cache (downloaded once if allowed).
pub(crate) fn find_tokenizer(
    te: &Path,
    models_dir: Option<&Path>,
    download: bool,
) -> Result<PathBuf> {
    if let Some(dir) = te.parent() {
        let stem = te.file_stem().unwrap_or_default().to_string_lossy();
        let names = [
            "tokenizer.json".to_string(),
            "qwen3vl_tokenizer.json".to_string(),
            format!("{stem}.tokenizer.json"),
            format!("{stem}_tokenizer.json"),
        ];
        if let Some(found) = names.iter().map(|n| dir.join(n)).find(|p| p.is_file()) {
            return Ok(found);
        }
    }
    presets::tokenizer().obtain(models_dir, download)
}

/// The tokenizer for a family's text encoder. MOSS-Image's Qwen3.5 vocabulary differs from
/// Qwen3-VL's, so only its own names count: `<te stem>.tokenizer.json` /
/// `<te stem>_tokenizer.json` next to the file, else the catalog's `moss-tokenizer`.
pub(crate) fn find_tokenizer_for(
    family: ModelFamily,
    te: &Path,
    models_dir: Option<&Path>,
    download: bool,
) -> Result<PathBuf> {
    if family != ModelFamily::Moss {
        return find_tokenizer(te, models_dir, download);
    }
    if let Some(dir) = te.parent() {
        let stem = te.file_stem().unwrap_or_default().to_string_lossy();
        let names = [
            format!("{stem}.tokenizer.json"),
            format!("{stem}_tokenizer.json"),
        ];
        if let Some(found) = names.iter().map(|n| dir.join(n)).find(|p| p.is_file()) {
            return Ok(found);
        }
    }
    presets::moss_tokenizer().obtain(models_dir, download)
}

/// The family of the diffusion model a preset runs: that of `--dit` if it can be read, else
/// the preset's.
fn dit_family(
    preset: &presets::Preset,
    dit: Option<&str>,
    models_dir: Option<&Path>,
) -> ModelFamily {
    dit.and_then(|d| presets::user_file(d, Kind::Dit, models_dir).ok())
        .and_then(|p| semantic_image_local::detect_family(&p).ok())
        .unwrap_or(preset.family)
}

/// `FILE[:STRENGTH]`.
fn parse_lora(arg: &str, models_dir: Option<&Path>) -> Result<semantic_image_local::LoraSpec> {
    let (file, strength) = match arg.rsplit_once(':') {
        Some((f, s)) if !f.is_empty() && s.parse::<f32>().is_ok() => (f, s.parse::<f32>()?),
        _ => (arg, 1.0),
    };
    if !strength.is_finite() {
        bail!("invalid LoRA strength in {arg:?}");
    }
    let path = presets::user_file(file, Kind::Lora, models_dir)?;
    Ok(semantic_image_local::LoraSpec::new(path, strength))
}

fn convert(args: &ConvertArgs, models_dir: Option<&Path>) -> Result<()> {
    use semantic_image_local::convert::{ConvertOptions, resolve_diffusion_model};
    let path = presets::user_file(&args.model, Kind::Dit, models_dir)?;
    let opts = ConvertOptions {
        quant: args.dit_quant.map(DitQuant::ggml),
        ..Default::default()
    };
    let t = Instant::now();
    let resolved = resolve_diffusion_model(&path, &opts)?;
    let what = match resolved.converted {
        true => "converted",
        false => "already converted (or a GGUF)",
    };
    eprintln!("{what} in {:.1} s", t.elapsed().as_secs_f64());
    println!("{}", resolved.path().display());
    Ok(())
}

#[derive(Clone, Copy, ValueEnum)]
enum DitQuant {
    #[value(name = "q4_0")]
    Q4_0,
    #[value(name = "q5_k")]
    Q5K,
    #[value(name = "q8_0")]
    Q8_0,
}

impl DitQuant {
    fn ggml(self) -> semantic_image_local::convert::GgmlDType {
        use semantic_image_local::convert::GgmlDType;
        match self {
            Self::Q4_0 => GgmlDType::Q4_0,
            Self::Q5K => GgmlDType::Q5K,
            Self::Q8_0 => GgmlDType::Q8_0,
        }
    }
}

impl ModelArgs {
    /// The model files for a preset (or the `--dit` override), downloading missing ones
    /// unless `--offline`.
    fn paths(
        &self,
        preset: &presets::Preset,
        dit: Option<&str>,
        models_dir: Option<&Path>,
    ) -> Result<ModelPaths> {
        // Without downloads, fast/turbo may run on the quality model.
        self.paths_with(preset, dit, models_dir, self.offline)
    }

    /// The preset's model files (its own, `--te`/`--vae` overrides aside) that are neither in
    /// the models directory nor cached, so a download would make it servable.
    fn missing_files(
        &self,
        preset: &presets::Preset,
        dit: Option<&str>,
        models_dir: Option<&Path>,
    ) -> Vec<presets::ModelFile> {
        let missing = |f: &presets::ModelFile| f.status(models_dir) == presets::Status::Missing;
        let mut files = vec![];
        if dit.is_none() && missing(&preset.dit) {
            files.push(preset.dit);
        }
        let family = dit_family(preset, dit, models_dir);
        let te_file = self.te_file(family);
        if self.te.is_none() && missing(&te_file) {
            files.push(te_file);
        }
        match family {
            ModelFamily::Anima => {
                for f in [presets::tokenizer(), presets::t5_tokenizer()] {
                    if missing(&f) {
                        files.push(f);
                    }
                }
            }
            ModelFamily::Moss => {
                if self.tokenizer.is_none() && missing(&presets::moss_tokenizer()) {
                    files.push(presets::moss_tokenizer());
                }
            }
            ModelFamily::Krea2 => {}
        }
        if !self.no_preset_loras {
            files.extend(preset.loras.iter().map(|(l, _)| *l).filter(|l| missing(l)));
        }
        if let Some(r) = &preset.reference {
            files.extend([r.adapter, r.vision].into_iter().filter(|f| missing(f)));
        }
        if self.vae.is_none() && missing(&presets::vae_for(family)) {
            files.push(presets::vae_for(family));
        }
        // A safetensors text encoder without a tokenizer anywhere.
        if self.tokenizer.is_none()
            && family != ModelFamily::Moss
            && let Some(te) = &self.te
            && let Ok(te) = presets::user_file(te, Kind::TextEncoder, models_dir)
            && !te.extension().is_some_and(|e| e == "gguf")
            && find_tokenizer(&te, models_dir, false).is_err()
        {
            files.push(presets::tokenizer());
        }
        files
    }

    /// The model files.
    fn paths_with(
        &self,
        preset: &presets::Preset,
        dit: Option<&str>,
        models_dir: Option<&Path>,
        offline: bool,
    ) -> Result<ModelPaths> {
        let dit = resolve(dit, &preset.dit, models_dir, offline)?;
        // The family of the model actually used (`--dit` may name another family).
        // An unreadable header fails later, when the model loads.
        let family = semantic_image_local::detect_family(&dit).unwrap_or(preset.family);
        let te = resolve(
            self.te.as_deref(),
            &self.te_file(family),
            models_dir,
            offline,
        )?;
        let vae = resolve(
            self.vae.as_deref(),
            &presets::vae_for(family),
            models_dir,
            offline,
        )?;
        let gguf = te.extension().is_some_and(|e| e == "gguf");
        let tokenizer = match (&self.tokenizer, gguf) {
            (Some(t), _) => Some(presets::user_file(t, Kind::Tokenizer, models_dir)?),
            // A tokenizer is a small model file: fetched even when the models themselves must
            // not be (the server), unless --offline.
            _ if family == ModelFamily::Moss => {
                Some(find_tokenizer_for(family, &te, models_dir, !self.offline)?)
            }
            (None, true) => None,
            (None, false) => Some(find_tokenizer(&te, models_dir, !self.offline)?),
        };
        let t5_tokenizer = match family {
            ModelFamily::Anima => Some(presets::t5_tokenizer().obtain(models_dir, !self.offline)?),
            ModelFamily::Krea2 | ModelFamily::Moss => None,
        };
        let mut loras = Vec::new();
        if !self.no_preset_loras {
            for (file, strength) in preset.loras {
                loras.push(semantic_image_local::LoraSpec::new(
                    resolve(None, file, models_dir, offline)?,
                    *strength,
                ));
            }
        }
        for arg in &self.loras {
            loras.push(parse_lora(arg, models_dir)?);
        }
        let reference = match &preset.reference {
            Some(r) => Some(
                (|| -> Result<_> {
                    Ok(semantic_image_local::pipeline::ReferencePaths {
                        adapter: resolve(None, &r.adapter, models_dir, offline)?,
                        adapter_strength: r.adapter_strength,
                        vision: resolve(None, &r.vision, models_dir, offline)?,
                        recipe: semantic_image_local::reference::recipe_by_name(r.recipe)
                            .context("unknown reference recipe")?,
                    })
                })()
                .with_context(|| {
                    format!(
                        "{} needs the reference adapter ({}) and the vision encoder ({}); \
                         run `semantic-image download --preset {}`",
                        preset.name, r.adapter.local_names[0], r.vision.local_names[0], preset.name
                    )
                })?,
            ),
            None => None,
        };
        Ok(ModelPaths {
            dit,
            text_encoder: te,
            tokenizer,
            t5_tokenizer,
            loras,
            vae,
            reference,
        })
    }

    /// The default text encoder of a family.
    fn te_file(&self, family: ModelFamily) -> presets::ModelFile {
        match family {
            ModelFamily::Krea2 => self.te_quant.file(),
            ModelFamily::Anima => presets::anima_te(),
            ModelFamily::Moss => presets::moss_te(),
        }
    }

    fn options(&self, device: Device, keep_loaded: KeepLoaded) -> PipelineOptions {
        let mut opts = PipelineOptions::new(device);
        if self.te_cpu {
            opts.text_encoder_device = Some(Device::Cpu);
        }
        opts.keep_loaded = keep_loaded;
        opts.vae_tile = self.vae_tile;
        opts.max_prompt_tokens = self.max_prompt_tokens.max(1);
        opts.dit_convert.quant = self.dit_quant.map(DitQuant::ggml);
        opts.memory_headroom =
            (self.memory_headroom_gb > 0.0).then_some((self.memory_headroom_gb * 1e9) as u64);
        if self.no_convert_cache {
            opts.dit_convert.cache = semantic_image_local::convert::ConvertCache::Off;
        }
        opts
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    Cpu,
    Cuda,
    Metal,
}

impl DeviceArg {
    fn platform_default() -> Self {
        match cfg!(target_os = "macos") {
            true => Self::Metal,
            false => Self::Cpu,
        }
    }

    fn device(self) -> Result<Device> {
        let kind = match self {
            Self::Cpu => DeviceKind::Cpu,
            Self::Cuda => DeviceKind::Cuda,
            Self::Metal => DeviceKind::Metal,
        };
        Ok(kind.device()?)
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum SamplerArg {
    ErSde,
    Euler,
}

#[derive(Clone, Copy, ValueEnum)]
enum SchedulerArg {
    Normal,
    Simple,
    /// ComfyUI `beta` (0.6, 0.6).
    Beta,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum InpaintAreaArg {
    /// The whole image at its own size.
    Image,
    /// A region around the mask at the model's resolution (more detail for small areas).
    Mask,
}

/// The largest generation side of CLI inpainting.
const INPAINT_MAX_SIDE: u32 = 4096;

#[derive(Clone, Copy, ValueEnum)]
enum MultiResArg {
    /// Upscale the denoised low-resolution image and add fresh noise.
    Renoise,
    /// Upscale the noisy latent as is.
    Latent,
}

fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let parse = |v: &str| v.trim().parse::<u32>().map_err(|e| format!("{v:?}: {e}"));
    match s.split_once(['x', 'X']) {
        Some((w, h)) => Ok((parse(w)?, parse(h)?)),
        None => parse(s).map(|v| (v, v)),
    }
}

/// When the process started, for the phase timestamps of [`mark`].
static PROCESS_START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Logs `what` with the seconds since the process started (`RUST_LOG=semantic_image=info`), to
/// see where wall time outside the pipeline goes.
fn mark(what: &str) {
    let t = PROCESS_START.get_or_init(Instant::now).elapsed();
    tracing::info!("[{:7.2} s] {what}", t.as_secs_f64());
}

fn main() -> Result<()> {
    PROCESS_START.get_or_init(Instant::now);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn,semantic_image_local::convert=info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    if let Some(threads) = cli.threads {
        // SAFETY: no other thread exists yet. candle sizes its thread pools from this variable.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", threads.to_string()) };
    }
    catalog::load(cli.catalog.as_deref())?;
    let models_dir = presets::models_dir(cli.models_dir);
    let models_dir = models_dir.as_deref();
    // The catalog plus the checkpoints found in the models directory.
    mark("start");
    presets::init(models_dir);
    mark("presets discovered");
    match cli.command {
        Command::Models => models(models_dir),
        Command::Download(args) => download(&args, models_dir),
        Command::Generate(args) => {
            let r = generate(&args, cli.device, models_dir);
            mark("generate returned (models dropped)");
            r
        }
        Command::Serve(args) => serve(&args, cli.device, models_dir),
        Command::Convert(args) => convert(&args, models_dir),
        Command::Workflow(args) => match &args.command {
            WorkflowCommand::Check { file, plan } => workflow::check(file, *plan, models_dir),
            WorkflowCommand::Export { preset, out } => workflow::export(preset, out.as_deref()),
            WorkflowCommand::Nodes => workflow::nodes(),
        },
    }
}

fn status_line(file: &presets::ModelFile, models_dir: Option<&Path>) -> String {
    match file.status(models_dir) {
        Status::Local(path) => format!("local   {}", path.display()),
        Status::Cached(path) => format!("cached  {}", path.display()),
        Status::Missing => format!(
            "missing ({:.2} GB) {}",
            file.size_gb,
            file.reference.split('?').next().unwrap_or("")
        ),
    }
}

fn models(models_dir: Option<&Path>) -> Result<()> {
    match models_dir {
        Some(dir) => println!("models directory: {}", dir.display()),
        None => println!(
            "models directory: none (set --models-dir or {})",
            presets::MODELS_DIR_ENV
        ),
    }
    println!("\npresets:");
    for p in presets::all_presets() {
        let default = match p.name == presets::default_preset() {
            true => " [default]",
            false => "",
        };
        println!("  {}{default}", p.name);
        println!("    {}", p.description);
        let multires = match p.multires {
            Some((size, steps)) => format!(", first {steps} steps at {size}x{size}"),
            None => String::new(),
        };
        println!(
            "    defaults: {}x{}, {} steps, cfg {}, {} / {}{multires}",
            p.width, p.height, p.steps, p.cfg, p.sampler, p.scheduler
        );
        println!("    {}", status_line(&p.dit, models_dir));
        for (lora, strength) in p.loras {
            println!("    LoRA {strength}: {}", status_line(lora, models_dir));
        }
        if let Some(r) = &p.reference {
            println!(
                "    reference images: up to {} ({} validated), {}",
                r.max_images, r.validated_images, r.recipe
            );
            println!("    adapter: {}", status_line(&r.adapter, models_dir));
            println!("    vision: {}", status_line(&r.vision, models_dir));
        }
    }
    println!("\ntext encoders (--te-quant):");
    for q in [TeQuant::Q8, TeQuant::Q4km] {
        let name = q.to_possible_value().expect("not skipped");
        println!(
            "  {:<6} {}",
            name.get_name(),
            status_line(&q.file(), models_dir)
        );
    }
    println!(
        "\nAnima text encoder:\n  {}",
        status_line(&presets::anima_te(), models_dir)
    );
    println!(
        "\nMOSS-Image text encoder:\n  {}",
        status_line(&presets::moss_te(), models_dir)
    );
    println!("\nupscalers (--upscale 2x|4x, --upscaler ID):");
    for u in presets::upscalers() {
        let default = match presets::default_upscaler(u.scale).map(|d| d.id) == Some(u.id) {
            true => format!(" [default for {}x]", u.scale),
            false => String::new(),
        };
        println!("  {}{default}: {}, {}", u.id, u.name, u.description);
        println!("    {}", status_line(&u.file, models_dir));
    }
    println!(
        "\ntokenizers:\n  {}\n  {}\n  {}",
        status_line(&presets::tokenizer(), models_dir),
        status_line(&presets::t5_tokenizer(), models_dir),
        status_line(&presets::moss_tokenizer(), models_dir)
    );
    println!(
        "\nVAE:\n  {}\n  {}",
        status_line(&presets::vae(), models_dir),
        status_line(&presets::vae_for(ModelFamily::Moss), models_dir)
    );
    Ok(())
}

fn download(args: &DownloadArgs, models_dir: Option<&Path>) -> Result<()> {
    let preset = presets::preset(
        args.preset
            .as_deref()
            .unwrap_or_else(|| presets::default_preset()),
    )?;
    let mut files = vec![preset.dit];
    files.extend(preset.loras.iter().map(|(l, _)| *l));
    if let Some(r) = &preset.reference {
        files.extend([r.adapter, r.vision]);
    }
    match preset.family {
        ModelFamily::Krea2 => files.push(args.te_quant.file()),
        ModelFamily::Anima => files.extend([
            presets::anima_te(),
            presets::tokenizer(),
            presets::t5_tokenizer(),
        ]),
        ModelFamily::Moss => files.extend([presets::moss_te(), presets::moss_tokenizer()]),
    }
    files.push(presets::vae_for(preset.family));
    for file in files {
        let path = file.obtain(models_dir, true)?;
        println!("{:<16} {}", file.kind.label(), path.display());
    }
    Ok(())
}

fn resolve(
    arg: Option<&str>,
    default: &presets::ModelFile,
    models_dir: Option<&Path>,
    offline: bool,
) -> Result<PathBuf> {
    match arg {
        Some(arg) => presets::user_file(arg, default.kind, models_dir),
        None => default.obtain(models_dir, !offline),
    }
}

/// Whether `preset` takes `n` reference images (none is fine for any preset but a reference
/// mode, which needs at least one).
pub(crate) fn check_references(preset: &presets::Preset, n: usize) -> Result<()> {
    match &preset.reference {
        None if n > 0 => bail!(
            "{} does not take reference images; reference modes: {}",
            preset.name,
            presets::all_presets()
                .filter(|p| p.reference.is_some())
                .map(|p| p.name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Some(_) if n == 0 => bail!("{} needs at least one reference image", preset.name),
        Some(r) if n > r.max_images => bail!(
            "{} takes at most {} reference images, got {n}",
            preset.name,
            r.max_images
        ),
        Some(r) if n > r.validated_images => {
            tracing::warn!(
                "{n} reference images: more than {} is experimental",
                r.validated_images
            );
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The request for the arguments and the preset (the seed is set per image).
fn request(args: &GenerateArgs, preset: &presets::Preset) -> Result<GenerateRequest> {
    let width = args.width.unwrap_or(preset.width);
    let height = args.height.unwrap_or(preset.height);
    let steps = args.steps.unwrap_or(preset.steps);
    let multires = match (args.no_multires, args.low_size, preset.multires) {
        (true, ..) => None,
        (false, None, None) if args.low_steps.is_none() => None,
        (false, size, preset_mr) => {
            let (w, h) = size
                .or(preset_mr.map(|(s, _)| (s, s)))
                .context("--low-steps needs --low-size")?;
            let low_steps = args
                .low_steps
                .or(preset_mr.map(|(_, k)| k))
                .unwrap_or(steps.saturating_sub(2).max(1));
            // A low size of at least the output size means no multi-resolution.
            (w < width || h < height).then_some(MultiRes {
                width: w.min(width),
                height: h.min(height),
                steps: low_steps.min(steps.saturating_sub(1)),
                mode: match args.multires_mode {
                    MultiResArg::Renoise => MultiResMode::Renoise,
                    MultiResArg::Latent => MultiResMode::Latent,
                },
                upscale: LatentUpscale::Bicubic,
            })
        }
    };
    // Inpainting runs in one pass (no multi-resolution sampling).
    let multires = multires.filter(|m| m.steps > 0 && args.mask.is_none());
    if args.cfg_until.is_some_and(|f| !(0.0..=1.0).contains(&f)) {
        bail!("--cfg-until must be in 0..=1");
    }
    let init_image = match &args.init_image {
        Some(path) => Some(InitImage {
            image: input::load_image(path)?,
            strength: args.strength,
        }),
        None => None,
    };
    let mask = match (&args.mask, &init_image) {
        (Some(path), Some(init)) => {
            let bytes =
                std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
            let image = input::decode_mask(&bytes, 64 << 20, init.image.width, init.image.height)
                .with_context(|| format!("mask {}", path.display()))?;
            Some(semantic_image_local::InpaintMask {
                image,
                blur: args.mask_blur,
            })
        }
        _ => None,
    };
    let references = args
        .reference_images
        .iter()
        .map(|p| {
            // `PATH` or `PATH#crop=x,y,width,height`.
            let s = p.to_string_lossy();
            match s.rsplit_once("#crop=") {
                Some((path, crop)) => {
                    input::load_reference(Path::new(path), Some(input::parse_crop(crop)?))
                }
                None => input::load_reference(p, None),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    check_references(preset, references.len())?;
    Ok(GenerateRequest {
        prompt: preset.prompt(args.prompt.as_deref().unwrap_or_default()),
        negative: args
            .negative
            .clone()
            .or_else(|| preset.negative.map(str::to_string)),
        width,
        height,
        steps,
        cfg: args.cfg.unwrap_or(preset.cfg),
        cfg_until: args.cfg_until.or(preset.cfg_until),
        uncond_skip: preset
            .uncond_skip
            .filter(|_| !args.no_uncond_skip)
            .map(presets::UncondSkipCap::spec),
        seed: 0,
        sampler: match args.sampler {
            Some(SamplerArg::ErSde) => SamplerKind::ErSde,
            Some(SamplerArg::Euler) => SamplerKind::Euler,
            None => preset.sampler,
        },
        scheduler: match args.scheduler {
            Some(SchedulerArg::Normal) => Scheduler::Normal,
            Some(SchedulerArg::Simple) => Scheduler::Simple,
            Some(SchedulerArg::Beta) => Scheduler::Beta,
            None => preset.scheduler,
        },
        shift: args.shift.or(preset.shift),
        multires,
        init_image,
        mask,
        references,
        terminal: match args.eval_last_step {
            true => TerminalStep::Evaluate,
            false => TerminalStep::Skip,
        },
        cache: args.cache.map(|threshold| StepCache {
            threshold,
            warmup_steps: args.cache_warmup,
            max_consecutive: args.cache_max_consecutive,
        }),
        ..Default::default()
    })
}

/// The upscale stage of a request: `factor` (`none`, `2x`, `4x`) with `model` (a catalog id,
/// a path or a file in the models directory; default: the factor's catalog default), its file
/// downloaded if missing (unless `offline`).
fn upscale_request(
    factor: &str,
    model: Option<&str>,
    models_dir: Option<&Path>,
    offline: bool,
) -> Result<Option<semantic_image_local::Upscale>> {
    let Some(factor) = presets::parse_upscale(factor)? else {
        if model.is_some() {
            bail!("--upscaler needs --upscale 2x or 4x");
        }
        return Ok(None);
    };
    let weights = match model {
        Some(m) if presets::upscaler(m).is_err() => {
            presets::user_file(m, Kind::Upscaler, models_dir)?
        }
        m => presets::upscaler_for(factor, m)?
            .file
            .obtain(models_dir, !offline)?,
    };
    Ok(Some(semantic_image_local::Upscale { weights, factor }))
}

/// Keeps a macOS machine fully awake while this process runs.
///
/// An idle-sleep assertion (`caffeinate -i`) is not enough: a Mac that already went to sleep
/// (between jobs) stays in a DarkWake / "Maintenance Sleep" cycle (~10 s awake, 6-11 s asleep,
/// seen in `pmset -g log`) that freezes the process, which in-process timers do not even see
/// (`Instant` stops during sleep); a 512² run took 94 s of wall time for 77 s of pipeline time,
/// one 1024² run 991 s for 251 s. A user-activity assertion (`-u`) brings the machine to a
/// full wake and a system-sleep assertion (`-s`, on AC power) keeps it there.
fn keep_awake() {
    if cfg!(target_os = "macos") {
        let pid = std::process::id().to_string();
        let _ = std::process::Command::new("caffeinate")
            .args(["-u", "-t", "2"])
            .spawn();
        let _ = std::process::Command::new("caffeinate")
            .args(["-s", "-i", "-w", &pid])
            .spawn();
    }
}

fn generate(args: &GenerateArgs, device: DeviceArg, models_dir: Option<&Path>) -> Result<()> {
    keep_awake();
    if let Some(file) = &args.workflow {
        return generate_workflow(args, file, &Default::default(), device, models_dir);
    }
    let preset_id = args
        .preset
        .as_deref()
        .unwrap_or_else(|| presets::default_preset());
    // A workflow preset of the models directory.
    if preset_id.starts_with("wf-")
        && let Some(w) = workflow::discover(models_dir)
            .into_iter()
            .find(|w| w.id == preset_id)
    {
        return generate_workflow(args, &w.path, &w.bind, device, models_dir);
    }
    let preset = presets::preset(preset_id)?;
    if args.count == 0 {
        bail!("--count must be at least 1");
    }
    let mut req = request(args, preset)?;

    mark("request built");
    let paths = args.models.paths(preset, args.dit.as_deref(), models_dir)?;
    mark("model paths resolved");
    req.upscale = upscale_request(
        &args.upscale,
        args.upscaler.as_deref(),
        models_dir,
        args.models.offline,
    )?;
    if let (Some(init), Some(mask)) = (&req.init_image, &req.mask) {
        use semantic_image_local::inpaint::{InpaintArea, prepare};
        let area = match args.inpaint_area {
            InpaintAreaArg::Image => InpaintArea::Image,
            InpaintAreaArg::Mask => InpaintArea::Mask,
        };
        match req.upscale {
            Some(_) if area == InpaintArea::Mask => {
                bail!("--inpaint-area mask cannot be combined with --upscale")
            }
            Some(_) => {}
            None => {
                let p = prepare(
                    &init.image,
                    &mask.image,
                    mask.blur,
                    area,
                    preset.width as u64 * preset.height as u64,
                    INPAINT_MAX_SIDE,
                )?;
                eprintln!(
                    "inpainting       {}x{} at {}x{}",
                    p.stitch.rect.2, p.stitch.rect.3, p.width, p.height
                );
                req.width = p.width;
                req.height = p.height;
                req.init_image = Some(InitImage {
                    image: p.init,
                    strength: init.strength,
                });
                req.mask = Some(semantic_image_local::InpaintMask {
                    image: p.mask,
                    blur: p.blur,
                });
                req.stitch = Some(p.stitch);
            }
        }
    }
    for (label, path) in [
        ("diffusion model", &paths.dit),
        ("text encoder", &paths.text_encoder),
        ("VAE", &paths.vae),
    ] {
        eprintln!("{label:<16} {}", path.display());
    }
    if let Some(up) = &req.upscale {
        eprintln!(
            "{:<16} {} ({}x)",
            "upscaler",
            up.weights.display(),
            up.factor
        );
    }
    // One batch loads each model once anyway; nothing needs to stay loaded after it.
    let opts = args.models.options(device.device()?, KeepLoaded::None);
    mark("device ready");
    let mut pipeline = Txt2Img::new(paths.clone(), opts)?;
    mark("pipeline created");
    if args.dry_run {
        req.seed = args.seed.unwrap_or(0);
        let (ops, _) = pipeline.compile_request(&req, args.count)?;
        println!(
            "{}\n\nops:\n{ops}\nplan:\n{}",
            ops.summary(),
            pipeline.plan(&req, args.count)?
        );
        return Ok(());
    }

    if req.unguided() && args.negative.is_some() {
        eprintln!("note: the negative prompt is ignored at cfg 1");
    }
    std::fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("creating {}", args.out_dir.display()))?;
    let seed = args.seed.unwrap_or_else(random_seed);
    req.seed = seed;
    let multires = match &req.multires {
        Some(m) => format!(" (first {} at {}x{})", m.steps, m.width, m.height),
        None => String::new(),
    };
    eprintln!(
        "{} image(s) {}x{}, {} steps{multires} of {} / {}, cfg {}, seeds from {}",
        args.count, req.width, req.height, req.steps, req.sampler, req.scheduler, req.cfg, req.seed
    );
    let started = Instant::now();
    let mut reporter = Reporter::default();
    let cancel = CancelToken::new();
    let write = |i: u32, image: RgbImage| -> Result<()> {
        let mut params = req.clone();
        params.seed = seed.wrapping_add(i as u64);
        let png = output::unique_path(&args.out_dir, params.seed)?;
        image
            .save_png(&png)
            .with_context(|| format!("writing {}", png.display()))?;
        if !args.no_sidecar {
            let sidecar = png.with_extension("json");
            let json = output::params_json(&output::Params {
                req: &params,
                preset: preset.name,
                paths: &paths,
                init_image: args.init_image.as_deref(),
                references: &args.reference_images,
                seconds: started.elapsed().as_secs_f64(),
            });
            std::fs::write(&sidecar, serde_json::to_string_pretty(&json)? + "\n")
                .with_context(|| format!("writing {}", sidecar.display()))?;
        }
        println!("{}", png.display());
        Ok(())
    };
    let mut write_error = None;
    let result = pipeline.generate_batch(
        &req,
        args.count,
        &mut |p| reporter.report(p),
        &cancel,
        &mut |i, image| {
            write(i, image).map_err(|e| {
                let message = format!("{e:#}");
                write_error = Some(e);
                semantic_image_local::Error::Image(message)
            })
        },
    );
    if let Some(e) = write_error {
        return Err(e);
    }
    result?;
    if req.cache.is_some() {
        eprintln!(
            "step cache reused steps {:?}",
            pipeline.last_skipped_steps()
        );
    }
    eprintln!("done in {:.1?}", started.elapsed());
    mark("images written");
    Ok(())
}

/// `generate --workflow FILE`: binds the prompt, seed and count, compiles, resolves the files
/// (never downloading) and runs it.
fn generate_workflow(
    args: &GenerateArgs,
    file: &Path,
    overrides: &std::collections::BTreeMap<String, String>,
    device: DeviceArg,
    models_dir: Option<&Path>,
) -> Result<()> {
    let mut graph = workflow::read(file)?;
    let seed = args.seed.unwrap_or_else(random_seed);
    let params = semantic_image_core::workflow::bind::BindParams {
        prompt: args.prompt.clone(),
        seed: Some(seed),
        n: (args.count != 1).then_some(args.count),
        size: args.width.zip(args.height),
        steps: args.steps,
        cfg: args.cfg,
        eval_last_step: args.eval_last_step.then_some(true),
        cfg_until: args.cfg_until,
        ..Default::default()
    };
    let mut params = params;
    // `--upscale`: the upscale tail, with the upscaler by file name (resolved like the
    // workflow's other files).
    if let Some(up) = upscale_request(
        &args.upscale,
        args.upscaler.as_deref(),
        models_dir,
        args.models.offline,
    )? {
        let name = up
            .weights
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        params.upscale = Some((name, up.factor));
    }
    semantic_image_core::workflow::bind::bind(&mut graph, &params, overrides)
        .map_err(|d| anyhow::anyhow!("{}:\n{d}", file.display()))?;
    let (ops, warnings) = workflow::compile_resolved(&graph, models_dir)
        .map_err(|d| anyhow::anyhow!("{}:\n{d}", file.display()))?;
    for w in warnings.warnings() {
        eprintln!("warning[{}]: {w}", w.code.name());
    }
    eprintln!("{}", ops.summary());
    let paths = workflow::model_paths(&ops, models_dir, args.models.offline)?;
    for (label, path) in [
        ("diffusion model", &paths.dit),
        ("text encoder", &paths.text_encoder),
        ("VAE", &paths.vae),
    ] {
        eprintln!("{label:<16} {}", path.display());
    }
    let mut opts = args.models.options(device.device()?, KeepLoaded::None);
    opts.experimental_ref_latents |= ops.options.experimental_ref_latents;
    let mut pipeline = Txt2Img::new(paths, opts)?;
    let inputs = workflow::input_images(&ops, args.input_dir.as_deref())?;
    if args.dry_run {
        println!("ops:\n{ops}\nplan:\n{}", pipeline.plan_ops(&ops, &inputs)?);
        return Ok(());
    }
    std::fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("creating {}", args.out_dir.display()))?;
    let started = Instant::now();
    let mut reporter = Reporter::default();
    let workflow_json = graph.to_json();
    let mut write_error = None;
    let result = pipeline.run_ops(
        &ops,
        &inputs,
        &mut |p| reporter.report(p),
        &CancelToken::new(),
        &mut |i, image| {
            let write = || -> Result<()> {
                let image_seed = seed.wrapping_add(i as u64);
                let png = output::unique_path(&args.out_dir, image_seed)?;
                image
                    .save_png(&png)
                    .with_context(|| format!("writing {}", png.display()))?;
                if !args.no_sidecar {
                    let json = serde_json::json!({
                        "workflow": workflow_json,
                        "seed": image_seed,
                        "file": file.file_name().map(|f| f.to_string_lossy().into_owned()),
                        "seconds": started.elapsed().as_secs_f64(),
                    });
                    std::fs::write(
                        png.with_extension("json"),
                        serde_json::to_string_pretty(&json)? + "\n",
                    )?;
                }
                println!("{}", png.display());
                Ok(())
            };
            write().map_err(|e| {
                let message = format!("{e:#}");
                write_error = Some(e);
                semantic_image_local::Error::Image(message)
            })
        },
    );
    if let Some(e) = write_error {
        return Err(e);
    }
    result?;
    eprintln!("done in {:.1?}", started.elapsed());
    Ok(())
}

fn serve(args: &ServeArgs, device: DeviceArg, models_dir: Option<&Path>) -> Result<()> {
    let names: Vec<&str> = match args.presets.is_empty() {
        true => presets::all_presets().map(|p| p.name).collect(),
        false => args.presets.iter().map(String::as_str).collect(),
    };
    let preset_list = names
        .iter()
        .map(|n| presets::preset(n))
        .collect::<Result<Vec<_>>>()?;
    let registry = Arc::new(Registry::new(preset_list.clone()));
    let dit = args.dit.as_deref();
    let can_download = !args.models.offline && models_dir.is_some();
    // Present files serve at once. A missing model downloads as the first phase of its first
    // job (presets named with --preset start downloading at startup).
    let mut download_now = vec![];
    for (i, preset) in preset_list.iter().enumerate() {
        let error = match args.models.paths_with(preset, dit, models_dir, true) {
            Ok(p) => {
                eprintln!("serving {:<24} {}", preset.name, p.dit.display());
                registry.set_ready(i, p);
                continue;
            }
            Err(e) => e,
        };
        let missing = match can_download {
            true => args.models.missing_files(preset, dit, models_dir),
            false => vec![],
        };
        if !missing.is_empty() && missing.iter().all(|f| f.downloadable()) {
            let download_gb = missing.iter().map(|f| f.size_gb).sum();
            registry.set_state(i, PresetState::Missing { download_gb });
            if !args.presets.is_empty() {
                download_now.push(i);
            }
        } else {
            tracing::info!("not serving {}: {error:#}", preset.name);
            registry.set_state(
                i,
                PresetState::Failed {
                    error: format!("{error:#}"),
                },
            );
        }
    }
    if !registry.any_usable() {
        bail!("no preset has its model files and none can be downloaded");
    }
    let ready = (0..registry.len())
        .filter(|&i| matches!(registry.state(i), PresetState::Ready { .. }))
        .count();
    let missing = (0..registry.len())
        .filter(|&i| matches!(registry.state(i), PresetState::Missing { .. }))
        .count();
    eprintln!(
        "{ready} presets ready, {missing} downloaded on first use, {} unavailable",
        registry.len() - ready - missing
    );
    // Makes a preset ready (downloading what is missing) and returns its model set, with
    // request LoRAs added. Used by jobs and the startup downloads.
    let ensure_fn = {
        let registry = registry.clone();
        let models = args.models.clone();
        let dit = args.dit.clone();
        let dir = models_dir.map(Path::to_path_buf);
        let presets = preset_list.clone();
        move |i: usize,
              loras: &[semantic_image_local::LoraSpec],
              report: &mut dyn FnMut(&serve::registry::Transfer)|
              -> Result<usize, semantic_image_local::Error> {
            let fail = |e: String| semantic_image_local::Error::Download {
                path: presets[i].name.to_string(),
                reason: e,
            };
            let missing = models.missing_files(presets[i], dit.as_deref(), dir.as_deref());
            let set = match &dir {
                Some(dir) => registry.ensure(
                    i,
                    missing,
                    &|file, progress| file.download_into(dir, progress).map(|_| ()),
                    &|| {
                        models
                            .paths_with(presets[i], dit.as_deref(), Some(dir), true)
                            .map_err(|e| format!("{e:#}"))
                    },
                    report,
                ),
                None => Err("there is no models directory to download into".into()),
            }
            .map_err(fail)?;
            if loras.is_empty() {
                return Ok(set);
            }
            let mut paths = registry
                .model_paths(set)
                .ok_or_else(|| fail("unknown model set".into()))?;
            paths.loras.extend(loras.iter().cloned());
            Ok(registry.add_model_set(paths))
        }
    };
    let ensure_fn = Arc::new(ensure_fn);
    if !download_now.is_empty() {
        let ensure_fn = ensure_fn.clone();
        std::thread::Builder::new()
            .name("model-downloads".into())
            .spawn(move || {
                for i in download_now {
                    if let Err(e) = ensure_fn(i, &[], &mut |_| {}) {
                        eprintln!("{e}");
                    }
                }
            })?;
    }
    let ensure: serve::worker::EnsureFn = {
        let ensure_fn = ensure_fn.clone();
        Box::new(move |i, loras, send| {
            ensure_fn(i, loras, &mut |t| {
                send(serve::worker::JobEvent::Download(t.clone()))
            })
        })
    };
    let keep_loaded = match args.keep_loaded {
        ServeKeepArg::None => KeepLoaded::None,
        ServeKeepArg::Te => KeepLoaded::TextEncoder,
        ServeKeepArg::Models => KeepLoaded::Models,
        ServeKeepArg::All => KeepLoaded::All,
        ServeKeepArg::Auto => {
            let memory = total_memory();
            let keep = match memory {
                // Measured on a 16 GB M2 Pro (1024², Krea 2 Q4_0, Q8_0 text encoder): all
                // three models exceed the Metal working set (OOM); keeping the denoiser and
                // the VAE makes the per-request text encoder load slow under memory pressure
                // (13 s instead of 3.6 s), more than the 2.7 s denoiser load it saves. So
                // below 32 GB nothing stays loaded.
                Some(m) if m >= 32 << 30 => KeepLoaded::All,
                _ => KeepLoaded::None,
            };
            eprintln!(
                "memory {:.0} GB: keeping {keep:?} loaded",
                memory.unwrap_or(0) as f64 / 1e9
            );
            keep
        }
    };
    let mut cfg = serve::ServeConfig::with_registry(registry.clone());
    cfg.max_prompt_tokens = args.models.max_prompt_tokens.max(1);
    cfg.models_dir = models_dir.map(Path::to_path_buf);
    cfg.url_store = serve::store::StoreLimits {
        ttl: std::time::Duration::from_secs(args.url_ttl.max(1)),
        max_bytes: args.url_store_mb << 20,
    };
    cfg.api_key = args.api_key.clone().filter(|k| !k.is_empty());
    cfg.public_url = args.public_url.clone();
    cfg.max_n = args.max_n.max(1);
    cfg.max_upload_bytes = args.max_upload_mb << 20;
    let reference_cache = Arc::new(semantic_image_local::RefCache::new(
        args.reference_cache_mb << 20,
        std::time::Duration::from_secs(args.reference_cache_ttl),
    ));
    cfg.reference_cache = Some(reference_cache.clone());
    cfg.workflows = args.workflows;
    if args.workflows == serve::workflows::WorkflowsMode::On {
        cfg.workflow_presets = workflow::discover(models_dir);
        for w in &cfg.workflow_presets {
            eprintln!("workflow preset {} ({})", w.id, w.path.display());
        }
    }
    if cfg.api_key.is_none()
        && !args.listen.starts_with("127.")
        && !args.listen.starts_with("localhost")
    {
        eprintln!("warning: listening beyond localhost without --api-key");
    }
    keep_awake();
    let device = device.device()?;
    let mut opts = args.models.options(device, keep_loaded);
    // One budget for all pipelines.
    opts.reference_cache = reference_cache;
    let factory: serve::worker::PipelineFactory = Box::new(move |i| {
        let paths = registry.model_paths(i).context("unknown model set")?;
        Ok(Txt2Img::new(paths, opts.clone())?)
    });
    serve::run(
        cfg,
        &args.listen,
        factory,
        ensure,
        args.queue,
        args.gpu_lock.clone(),
    )
}

/// The machine's physical memory in bytes.
fn total_memory() -> Option<u64> {
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        String::from_utf8(out.stdout).ok()?.trim().parse().ok()
    } else {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = info
            .lines()
            .find_map(|l| l.strip_prefix("MemTotal:"))?
            .trim()
            .trim_end_matches("kB")
            .trim()
            .parse()
            .ok()?;
        Some(kb * 1024)
    }
}

/// Prints progress to stderr, one line per stage and step with its duration.
#[derive(Default)]
struct Reporter {
    step: Option<Instant>,
}

impl Reporter {
    fn report(&mut self, p: Progress) {
        if let Some(started) = self.step.take() {
            eprintln!(" {:.1?}", started.elapsed());
        }
        match p {
            Progress::Loading { stage } => {
                let name = match stage {
                    Stage::TextEncoder => "text encoder",
                    Stage::ImageEncoder => "VAE encoder",
                    Stage::VisionEncoder => "vision encoder",
                    Stage::Denoiser => "diffusion model",
                    Stage::Decoder => "VAE decoder",
                    Stage::Upscaler => "upscaler",
                };
                eprintln!("loading the {name}...");
            }
            Progress::Encoding => eprintln!("encoding the prompt..."),
            Progress::EncodingImages { images } => eprintln!("encoding {images} image(s)..."),
            Progress::EncodingReferences { images } => {
                eprintln!("{images} reference image(s) through the vision encoder...")
            }
            Progress::WaitingForMemory { need, available } => eprintln!(
                "waiting for memory: {:.1} GB free, {:.1} GB needed...",
                available as f64 / 1e9,
                need as f64 / 1e9
            ),
            Progress::PrefillingReferences { images } => {
                eprintln!("preparing {images} reference image(s) in the diffusion model...")
            }
            Progress::Preparing => eprintln!("preparing..."),
            Progress::Image { i, n } => eprintln!("image {}/{n}", i + 1),
            Progress::Step { i, n, sigma } => {
                eprint!("step {}/{n} (sigma {sigma:.4})", i + 1);
                self.step = Some(Instant::now());
            }
            Progress::Upscaling { width, height } => {
                eprintln!("continuing at {width}x{height}...")
            }
            Progress::Finishing => eprintln!("finishing the last step..."),
            Progress::Decoding => eprintln!("decoding..."),
            Progress::DecodingTile { i, n } => eprintln!("decoding tile {}/{n}...", i + 1),
            Progress::UpscalingImage { factor } => eprintln!("upscaling {factor}x..."),
            Progress::UpscalingTile { i, n } => eprintln!("upscaling tile {}/{n}...", i + 1),
            Progress::Done => {}
        }
    }
}

/// A random seed of 53 bits, exact as a JSON number in JavaScript too.
pub(crate) fn random_seed() -> u64 {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the system random source failed");
    u64::from_le_bytes(bytes) >> 11
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(extra: &[&str]) -> GenerateArgs {
        let mut argv = vec!["semantic-image", "generate", "a fox"];
        argv.extend(extra);
        match Cli::parse_from(argv).command {
            Command::Generate(args) => *args,
            _ => unreachable!(),
        }
    }

    #[test]
    fn reference_images_on_the_command_line() {
        let dir = std::env::temp_dir().join(format!("si-ref-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("face.png");
        std::fs::write(
            &path,
            crate::input::tests::png(96, 128, |_, y| [y as u8, 0, 0], None),
        )
        .unwrap();
        let p = path.to_str().unwrap();
        let preset = presets::preset("krea2turbo-reference").unwrap();
        let a = args(&[
            "--preset",
            "krea2turbo-reference",
            "--reference-image",
            p,
            "--reference-image",
            p,
        ]);
        let req = request(&a, preset).unwrap();
        assert_eq!(req.references.len(), 2);
        // Prepared at the recipe's ~384² area, aspect kept.
        assert_eq!(req.references[0].size(), (336, 448));
        let cropped = format!("{p}#crop=0,0,96,96");
        let a = args(&[
            "--preset",
            "krea2turbo-reference",
            "--reference-image",
            &cropped,
        ]);
        assert_eq!(
            request(&a, preset).unwrap().references[0].size(),
            (384, 384)
        );
        let bad = format!("{p}#crop=50,50,96,96");
        let a = args(&[
            "--preset",
            "krea2turbo-reference",
            "--reference-image",
            &bad,
        ]);
        assert!(request(&a, preset).is_err());
        assert_eq!((req.steps, req.cfg, req.shift), (8, 1.0, Some(1.15)));
        // A reference mode needs images; other modes take none; at most 3.
        assert!(request(&args(&["--preset", "krea2turbo-reference"]), preset).is_err());
        let turbo = presets::preset("turbo").unwrap();
        assert!(request(&args(&["--reference-image", p]), turbo).is_err());
        let four = ["--reference-image", p].repeat(4);
        let mut four_args = vec!["--preset", "krea2turbo-reference"];
        four_args.extend(four);
        assert!(request(&args(&four_args), preset).is_err());
        // Not together with an init image.
        let mut cmd = vec!["semantic-image", "generate", "a fox", "--init-image", p];
        cmd.extend(["--reference-image", p]);
        assert!(Cli::try_parse_from(cmd).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn requests_from_presets_and_flags() {
        let quality = presets::preset("quality").unwrap();
        let req = request(&args(&[]), quality).unwrap();
        assert_eq!((req.steps, req.cfg, req.width), (10, 1.0, 1024));
        assert_eq!(req.sampler, SamplerKind::ErSde);
        assert!(req.multires.is_none());

        let fast = presets::preset("fast").unwrap();
        let req = request(&args(&["--preset", "fast"]), fast).unwrap();
        let mr = req.multires.unwrap();
        assert_eq!((mr.width, mr.height, mr.steps), (640, 640, 7));
        assert_eq!((req.steps, req.sampler), (8, SamplerKind::Euler));
        let req = request(&args(&["--preset", "fast", "--no-multires"]), fast).unwrap();
        assert!(req.multires.is_none());

        let req = request(&args(&["--low-size", "512x384", "--steps", "6"]), quality).unwrap();
        let mr = req.multires.unwrap();
        assert_eq!((mr.width, mr.height, mr.steps), (512, 384, 4));
        assert!(request(&args(&["--low-steps", "3"]), quality).is_err());
        assert_eq!(parse_size("640"), Ok((640, 640)));
        assert!(parse_size("64x").is_err());

        let a = args(&["-n", "3", "--out-dir", "x"]);
        assert_eq!(a.count, 3);
        // Reference images are not offered until they work.
        assert!(
            Cli::try_parse_from(["semantic-image", "generate", "p", "--image", "a.png"]).is_err()
        );
    }

    #[test]
    fn reference_modes_offline_name_their_missing_files() {
        let dir = std::env::temp_dir().join(format!("si-ref-offline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (sub, name) in [
            ("DiffusionModels", "krea2_turbo_bf16-Q4_0.gguf"),
            ("TextEncoders", "Qwen3VL-4B-Instruct-Q8_0.gguf"),
            ("VAE", "qwen_image_vae.safetensors"),
        ] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
            std::fs::write(dir.join(sub).join(name), b"x").unwrap();
        }
        let Command::Serve(args) =
            Cli::parse_from(["semantic-image", "serve", "--offline"]).command
        else {
            unreachable!()
        };
        let preset = presets::preset("krea2turbo-reference").unwrap();
        let err = args
            .models
            .paths_with(preset, None, Some(&dir), true)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("reference adapter"), "{msg}");
        assert!(
            msg.contains("download --preset krea2turbo-reference"),
            "{msg}"
        );
        // The adapter present, the vision encoder from ComfyUI's full Qwen3-VL file.
        std::fs::create_dir_all(dir.join("Loras")).unwrap();
        std::fs::write(dir.join("Loras/krea2_reid_rank32.safetensors"), b"x").unwrap();
        let err = args
            .models
            .paths_with(preset, None, Some(&dir), true)
            .unwrap_err();
        assert!(format!("{err:#}").contains("vision encoder"), "{err:#}");
        std::fs::write(
            dir.join("TextEncoders/qwen3vl_4b_fp8_scaled.safetensors"),
            b"x",
        )
        .unwrap();
        let paths = args
            .models
            .paths_with(preset, None, Some(&dir), true)
            .unwrap();
        let r = paths.reference.unwrap();
        assert!(r.vision.ends_with("qwen3vl_4b_fp8_scaled.safetensors"));
        assert_eq!(r.adapter_strength, 1.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn serve_resolves_models_and_tokenizers() {
        let dir =
            std::env::temp_dir().join(format!("semantic-image-resolve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (sub, name) in [
            ("DiffusionModels", presets::STABLE_YOGI_NAME),
            ("TextEncoders", "qwen3vl_4b_fp8_scaled.safetensors"),
            ("TextEncoders", "tokenizer.json"),
            ("VAE", "qwen_image_vae.safetensors"),
        ] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
            std::fs::write(dir.join(sub).join(name), b"x").unwrap();
        }
        let Command::Serve(args) = Cli::parse_from(["semantic-image", "serve"]).command else {
            unreachable!()
        };
        assert_eq!(
            args.models.max_prompt_tokens,
            semantic_image_local::te::krea2::DEFAULT_MAX_PROMPT_TOKENS
        );
        let quality = presets::preset("quality").unwrap();
        let paths = args
            .models
            .paths_with(quality, None, Some(&dir), true)
            .unwrap();
        assert!(paths.dit.ends_with(presets::STABLE_YOGI_NAME));
        assert_eq!(
            paths.tokenizer,
            Some(dir.join("TextEncoders/tokenizer.json"))
        );
        // No fallbacks: the Turbo presets need the Turbo model, which a download fetches.
        let fast = presets::preset("fast").unwrap();
        assert!(
            args.models
                .paths_with(fast, None, Some(&dir), true)
                .is_err()
        );
        let raw = presets::preset("raw").unwrap();
        let missing = args.models.missing_files(fast, None, Some(&dir));
        let names: Vec<_> = missing.iter().map(|f| f.local_names[0]).collect();
        // (the text encoder is found as the fp8 safetensors, the VAE is present)
        assert_eq!(names, ["krea2_turbo_bf16-Q4_0.gguf"]);
        // --dit overrides any preset's model.
        let paths = args
            .models
            .paths_with(raw, Some(presets::STABLE_YOGI_NAME), Some(&dir), true)
            .unwrap();
        assert!(paths.dit.ends_with(presets::STABLE_YOGI_NAME));
        std::fs::remove_dir_all(&dir).unwrap();

        let expected = match cfg!(target_os = "macos") {
            true => "metal",
            false => "cpu",
        };
        let name = DeviceArg::platform_default().to_possible_value().unwrap();
        assert_eq!(name.get_name(), expected);
    }
}
