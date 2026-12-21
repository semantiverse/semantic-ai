//! Model presets and model file lookup: an existing file in a models directory, the download
//! cache, or a download. The models, modes and files come from the catalog ([`crate::catalog`]).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use semantic_image_core::gguf_meta::ModelFamily;
use semantic_image_core::hub::{DownloadProgress, ModelRef};
use semantic_image_local::{SamplerKind, Scheduler};

use crate::catalog::catalog;

/// The environment variable naming a models directory.
pub const MODELS_DIR_ENV: &str = "SEMANTIC_IMAGE_MODELS";

/// The kinds of model files, each with its own subdirectory of a models directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Dit,
    TextEncoder,
    Tokenizer,
    Vae,
    Lora,
    /// A reference mode's identity adapter (a LoRA file).
    Adapter,
    /// A reference mode's vision encoder (the Qwen3-VL projector, or a full Qwen3-VL
    /// safetensors that contains it).
    Vision,
    /// A super-resolution upscaler (Real-ESRGAN).
    Upscaler,
}

impl Kind {
    /// Subdirectories searched in a models directory, in order: the `DiffusionModels/`,
    /// `TextEncoders/`, `VAE/` layout, then ComfyUI's `models/` names.
    fn subdirs(self) -> &'static [&'static str] {
        match self {
            Self::Dit => &["DiffusionModels", "diffusion_models", "unet", ""],
            Self::TextEncoder | Self::Tokenizer | Self::Vision => {
                &["TextEncoders", "text_encoders", "clip", ""]
            }
            Self::Vae => &["VAE", "vae", ""],
            Self::Lora | Self::Adapter => &["Loras", "loras", "Lora", "lora", ""],
            Self::Upscaler => &["Upscalers", "upscale_models", "RealESRGAN", "ESRGAN", ""],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dit => "diffusion model",
            Self::TextEncoder => "text encoder",
            Self::Tokenizer => "tokenizer",
            Self::Vae => "VAE",
            Self::Lora => "LoRA",
            Self::Adapter => "reference adapter",
            Self::Vision => "vision encoder",
            Self::Upscaler => "upscaler",
        }
    }
}

/// A model file: where to download it and the names it may have in a models directory.
#[derive(Debug, Clone, Copy)]
pub struct ModelFile {
    pub kind: Kind,
    /// An `hf://` or `civitai://` reference.
    pub reference: &'static str,
    /// File names to look for in a models directory, preferred first.
    pub local_names: &'static [&'static str],
    /// Approximate download size.
    pub size_gb: f32,
}

/// A runnable preset: one catalog model in one of its modes, flattened. Its `name` is the
/// id `<model>-<mode>` that requests and the UI use.
#[derive(Debug, Clone, Copy)]
pub struct Preset {
    /// `<model>-<mode>`.
    pub name: &'static str,
    /// The catalog model's id (`stableyogi`) and display name.
    pub model: &'static str,
    pub model_name: &'static str,
    /// The mode (`quality`, `fast`, `turbo`, ...) and whether it is the model's default.
    pub mode: &'static str,
    pub default_mode: bool,
    /// The model's description and the mode's.
    pub model_description: &'static str,
    pub description: &'static str,
    /// The model family; decides the text encoder, tokenizers and sampling.
    pub family: ModelFamily,
    pub dit: ModelFile,
    /// LoRAs merged into the diffusion model at load, with their strengths.
    pub loras: &'static [(ModelFile, f32)],
    pub steps: u32,
    pub cfg: f32,
    pub sampler: SamplerKind,
    pub scheduler: Scheduler,
    /// The Flux time shift; `None` uses the family's.
    pub shift: Option<f64>,
    /// The default image size in pixels.
    pub width: u32,
    pub height: u32,
    /// The negative prompt used when a request gives none (only matters at cfg != 1).
    pub negative: Option<&'static str>,
    /// Guidance truncation: guide only the first fraction of the steps (`GenerateRequest::cfg_until`).
    pub cfg_until: Option<f32>,
    /// Skip-layer guidance on the negative branch (MOSS-Image; `GenerateRequest::uncond_skip`).
    pub uncond_skip: Option<UncondSkipCap>,
    /// Tags put in front of the prompt unless it already starts with them (always applied).
    pub prompt_prefix: Option<&'static str>,
    /// A short example prompt in the model's recommended style (offered by the UI when the
    /// prompt field is empty; never applied automatically).
    pub example_prompt: Option<&'static str>,
    /// Multi-resolution sampling: `(low size in pixels, steps at the low size)`.
    pub multires: Option<(u32, u32)>,
    /// Reference images (character consistency), if this mode takes them.
    pub reference: Option<ReferenceCap>,
    /// Found in the models directory rather than listed in the catalog.
    pub discovered: bool,
}

/// A mode's reference-image capability: the recipe, its extra files and the image counts.
/// Reference modes keep one character; several images are views of that same character.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceCap {
    /// The recipe name (`reid-r32`).
    pub recipe: &'static str,
    /// The identity adapter, applied unmerged at `adapter_strength`.
    pub adapter: ModelFile,
    pub adapter_strength: f32,
    /// The Qwen3-VL vision projector.
    pub vision: ModelFile,
    /// The most reference images accepted.
    pub max_images: usize,
    /// The most validated for identity; more are experimental.
    pub validated_images: usize,
}

/// ReID r32, the reference adapter (catalog file `reid-adapter`).
pub fn reid_adapter() -> ModelFile {
    catalog().file("reid-adapter")
}

/// The Qwen3-VL-4B vision tower and mergers (catalog file `vision-projector`).
pub fn vision_projector() -> ModelFile {
    catalog().file("vision-projector")
}

impl ReferenceCap {
    /// An inpainting recipe (the masked init image is the one view), not reference images.
    pub fn inpaint(&self) -> bool {
        semantic_image_local::reference::recipe_by_name(self.recipe).is_some_and(|r| r.inpaint)
    }
}

impl Preset {
    /// Whether this mode takes reference images of a character.
    pub fn takes_references(&self) -> bool {
        self.reference.is_some_and(|r| !r.inpaint())
    }

    /// Whether this mode inpaints with an edit recipe (an init image and a mask).
    pub fn inpaint_mode(&self) -> bool {
        self.reference.is_some_and(|r| r.inpaint())
    }

    /// The prompt with the mode's prompt prefix.
    pub fn prompt(&self, prompt: &str) -> String {
        match self.prompt_prefix {
            Some(prefix) if !prompt.trim_start().starts_with(prefix.trim()) => {
                format!("{prefix}{prompt}")
            }
            _ => prompt.to_string(),
        }
    }
}

/// A model of the catalog: one diffusion checkpoint and the modes it runs in.
#[derive(Debug, Clone, Copy)]
pub struct ModelEntry {
    /// A short id: lower case, digits and `-` (`stableyogi`, `illustrij-a1`).
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub family: ModelFamily,
    /// The checkpoint; an empty `reference` means local only (never downloaded).
    pub dit: ModelFile,
    /// Its modes; the first is the default (what the plain model id selects).
    pub modes: &'static [Mode],
    /// An example prompt in the model's recommended style (a mode may override it).
    pub prompt: Option<&'static str>,
}

/// Recommended settings of a model in one mode.
#[derive(Debug, Clone, Copy)]
pub struct Mode {
    pub name: &'static str,
    pub description: &'static str,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: SamplerKind,
    pub scheduler: Scheduler,
    pub shift: Option<f64>,
    pub width: u32,
    pub height: u32,
    pub multires: Option<(u32, u32)>,
    pub loras: &'static [(ModelFile, f32)],
    pub negative: Option<&'static str>,
    pub cfg_until: Option<f32>,
    pub uncond_skip: Option<UncondSkipCap>,
    pub prompt_prefix: Option<&'static str>,
    /// An example prompt for this mode, instead of the model's.
    pub prompt: Option<&'static str>,
    /// A checkpoint for this mode, instead of the model's (e.g. a distilled release).
    pub dit: Option<ModelFile>,
    /// Reference images, if this mode takes them.
    pub reference: Option<ReferenceCap>,
}

/// Skip-layer guidance on the negative branch: the uncond pass skips `layers` while the
/// sampling progress is in `start..=end` (ComfyUI `SkipLayerGuidanceDiTSimple`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncondSkipCap {
    pub layers: &'static [usize],
    pub start: f64,
    pub end: f64,
}

impl UncondSkipCap {
    /// The engine's form.
    pub fn spec(self) -> semantic_image_local::model::UncondSkip {
        semantic_image_local::model::UncondSkip {
            layers: self.layers.to_vec(),
            start: self.start,
            end: self.end,
        }
    }
}

/// The example prompt of a checkpoint found in the models directory, by family.
pub fn family_prompt(family: ModelFamily) -> &'static str {
    catalog().family(family).1
}

/// The modes of a checkpoint found in the models directory, by family.
pub fn family_modes(family: ModelFamily) -> &'static [Mode] {
    catalog().family(family).0
}

/// Earlier preset names, still accepted.
pub fn aliases() -> &'static [(&'static str, &'static str)] {
    catalog().aliases
}

/// The preset used when none is given.
pub fn default_preset() -> &'static str {
    catalog().default_preset
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// The presets of catalog entries: one per (model, mode).
pub(crate) fn flatten(entries: &[ModelEntry], discovered: bool) -> Vec<Preset> {
    let mut out = vec![];
    for e in entries {
        for (k, m) in e.modes.iter().enumerate() {
            out.push(Preset {
                name: leak(format!("{}-{}", e.id, m.name)),
                model: e.id,
                model_name: e.name,
                mode: m.name,
                default_mode: k == 0,
                model_description: e.description,
                description: m.description,
                family: e.family,
                dit: m.dit.unwrap_or(e.dit),
                loras: m.loras,
                steps: m.steps,
                cfg: m.cfg,
                sampler: m.sampler,
                scheduler: m.scheduler,
                shift: m.shift,
                width: m.width,
                height: m.height,
                negative: m.negative,
                cfg_until: m.cfg_until,
                uncond_skip: m.uncond_skip,
                prompt_prefix: m.prompt_prefix,
                example_prompt: m.prompt.or(e.prompt),
                multires: m.multires,
                reference: m.reference,
                discovered,
            });
        }
    }
    out
}

static PRESETS: std::sync::OnceLock<Vec<Preset>> = std::sync::OnceLock::new();

/// Builds the preset list once: the catalog plus the checkpoints found in the models directory
/// whose family is known (named after their files, with the family's modes). Without a call
/// the list is the catalog alone.
pub fn init(models_dir: Option<&Path>) -> &'static [Preset] {
    PRESETS.get_or_init(|| {
        let mut presets = flatten(catalog().models, false);
        if let Some(dir) = models_dir {
            presets.extend(flatten(&discover(dir), true));
        }
        presets
    })
}

/// Every preset (catalog, then discovered).
pub fn all_presets() -> impl Iterator<Item = &'static Preset> {
    init(None).iter()
}

/// Diffusion checkpoints in the models directory that no catalog entry names and whose family
/// is detected from their tensor names (headers only).
pub fn discover(models_dir: &Path) -> Vec<ModelEntry> {
    let known: Vec<&str> = catalog()
        .models
        .iter()
        .flat_map(|e| std::iter::once(&e.dit).chain(e.modes.iter().filter_map(|m| m.dit.as_ref())))
        .flat_map(|f| f.local_names.iter().copied())
        .collect();
    let mut entries = vec![];
    let mut ids: Vec<String> = catalog().models.iter().map(|e| e.id.to_string()).collect();
    for sub in Kind::Dit.subdirs().iter().filter(|s| !s.is_empty()) {
        let Ok(dir) = std::fs::read_dir(models_dir.join(sub)) else {
            continue;
        };
        let mut files: Vec<PathBuf> = dir.filter_map(|e| Some(e.ok()?.path())).collect();
        files.sort();
        for path in files {
            let Some(file) = path.file_name().and_then(|f| f.to_str()) else {
                continue;
            };
            let is_model = file.ends_with(".gguf") || file.ends_with(".safetensors");
            if !is_model || known.contains(&file) || !path.is_file() {
                continue;
            }
            let Ok(family) = semantic_image_local::detect_family(&path) else {
                continue;
            };
            let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
            let mut id = slug(stem);
            while ids.contains(&id) {
                id.push_str("-local");
            }
            ids.push(id.clone());
            let file: &'static str = leak(file.to_string());
            entries.push(ModelEntry {
                id: leak(id),
                name: leak(stem.to_string()),
                description: leak(format!(
                    "{file}: a {} checkpoint found in the models directory, with the \
                     family's default settings.",
                    family.name()
                )),
                family,
                dit: ModelFile {
                    kind: Kind::Dit,
                    reference: "",
                    local_names: Box::leak(Box::new([file])),
                    size_gb: 0.0,
                },
                modes: family_modes(family),
                prompt: Some(family_prompt(family)),
            });
        }
    }
    entries
}

/// `Ultra Realistic v1.5 (Q4_0)` → `ultra-realistic-v1-5-q4-0`.
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        match c.is_ascii_alphanumeric() {
            true => out.push(c.to_ascii_lowercase()),
            false if !out.ends_with('-') && !out.is_empty() => out.push('-'),
            false => {}
        }
    }
    out.trim_end_matches('-').to_string()
}

/// Text encoder quantizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum TeQuant {
    /// Qwen3-VL-4B-Instruct Q8_0 GGUF (4.3 GB), near-lossless.
    Q8,
    /// Qwen3-VL-4B-Instruct Q4_K_M GGUF (2.5 GB).
    Q4km,
}

impl TeQuant {
    /// The catalog file (`te-q8`, `te-q4km`).
    pub fn file(self) -> ModelFile {
        catalog().file(match self {
            Self::Q8 => "te-q8",
            Self::Q4km => "te-q4km",
        })
    }
}

/// The VAE (catalog file `vae`): Krea 2's and Anima's Wan 2.1 / Qwen-Image VAE.
pub fn vae() -> ModelFile {
    catalog().file("vae")
}

/// The VAE of a family: the FLUX.2 VAE (`moss-vae`) for MOSS-Image, else [`vae`].
pub fn vae_for(family: ModelFamily) -> ModelFile {
    match family {
        ModelFamily::Moss => catalog().file("moss-vae"),
        ModelFamily::Krea2 | ModelFamily::Anima => vae(),
    }
}

/// MOSS-Image's text encoder, Qwen3.5-9B (catalog file `moss-te`).
pub fn moss_te() -> ModelFile {
    catalog().file("moss-te")
}

/// MOSS-Image's Qwen3.5 tokenizer (catalog file `moss-tokenizer`).
pub fn moss_tokenizer() -> ModelFile {
    catalog().file("moss-tokenizer")
}

/// Anima's text encoder, Qwen3-0.6B Base (catalog file `anima-te`).
pub fn anima_te() -> ModelFile {
    catalog().file("anima-te")
}

/// The T5 tokenizer of Anima's LLM adapter (catalog file `t5-tokenizer`).
pub fn t5_tokenizer() -> ModelFile {
    catalog().file("t5-tokenizer")
}

/// The tokenizer for safetensors text encoders (catalog file `tokenizer`; GGUF files embed
/// theirs).
pub fn tokenizer() -> ModelFile {
    catalog().file("tokenizer")
}

/// A super-resolution upscaler of the catalog (Real-ESRGAN, BSD-3-Clause weights).
#[derive(Debug, Clone, Copy)]
pub struct UpscalerEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    /// The model's own scale; it also gives every divisor (a 4x model downscaled for 2x).
    pub scale: u32,
    pub file: ModelFile,
}

/// The upscalers, the default of each factor first (see [`default_upscaler`]).
pub fn upscalers() -> &'static [UpscalerEntry] {
    catalog().upscalers
}

/// The upscale factors offered.
pub const UPSCALE_FACTORS: &[u32] = &[2, 4];

/// An upscaler by id.
pub fn upscaler(id: &str) -> Result<&'static UpscalerEntry> {
    upscalers().iter().find(|u| u.id == id).with_context(|| {
        let ids: Vec<_> = upscalers().iter().map(|u| u.id).collect();
        format!(
            "unknown upscaler {id:?}, expected one of {}",
            ids.join(", ")
        )
    })
}

/// The default upscaler for `factor`: the first whose scale is exactly the factor.
pub fn default_upscaler(factor: u32) -> Option<&'static UpscalerEntry> {
    upscalers().iter().find(|u| u.scale == factor)
}

/// `none`, `off`, `1`, `1x` → `None`; `2x`/`2`, `4x`/`4` → the factor.
pub fn parse_upscale(s: &str) -> Result<Option<u32>> {
    let t = s.trim().to_ascii_lowercase();
    if matches!(t.as_str(), "" | "none" | "off" | "1" | "1x") {
        return Ok(None);
    }
    let n = t.strip_suffix('x').unwrap_or(&t);
    match n.parse::<u32>() {
        Ok(f) if UPSCALE_FACTORS.contains(&f) => Ok(Some(f)),
        _ => bail!("invalid upscale {s:?}: expected none, 2x or 4x"),
    }
}

/// The upscaler for `factor`: `model` (a catalog id) or the factor's default; checks that
/// the model gives the factor.
pub fn upscaler_for(factor: u32, model: Option<&str>) -> Result<&'static UpscalerEntry> {
    let entry = match model {
        Some(id) => upscaler(id)?,
        None => default_upscaler(factor).with_context(|| format!("no upscaler for {factor}x"))?,
    };
    if !entry.scale.is_multiple_of(factor) {
        bail!(
            "the upscaler {} is {}x and cannot upscale by {factor}x",
            entry.id,
            entry.scale
        );
    }
    Ok(entry)
}

/// A preset by id (`<model>-<mode>`), by model id (its default mode) or by an old alias.
pub fn preset(name: &str) -> Result<&'static Preset> {
    let name = aliases()
        .iter()
        .find(|(alias, _)| *alias == name)
        .map_or(name, |(_, target)| *target);
    all_presets()
        .find(|p| p.name == name)
        .or_else(|| all_presets().find(|p| p.model == name && p.default_mode))
        .with_context(|| {
            let names: Vec<_> = all_presets().map(|p| p.name).collect();
            format!(
                "unknown model or preset {name:?}, expected one of {}",
                names.join(", ")
            )
        })
}

/// The models directory: the flag, [`MODELS_DIR_ENV`], or [`default_models_dir`]. Downloads
/// go here, in its `DiffusionModels/`, `TextEncoders/`, `VAE/` layout.
pub fn models_dir(flag: Option<PathBuf>) -> Option<PathBuf> {
    flag.or_else(|| std::env::var_os(MODELS_DIR_ENV).map(PathBuf::from))
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(default_models_dir)
}

/// `~/Library/Application Support/semantic-image/models` on macOS,
/// `$XDG_DATA_HOME/semantic-image/models` (`~/.local/share/...`) on Linux.
pub fn default_models_dir() -> Option<PathBuf> {
    Some(dirs::data_dir()?.join("semantic-image").join("models"))
}

/// A file `name` in the models directory, under the kind's subdirectories.
pub(crate) fn in_models_dir(models_dir: Option<&Path>, kind: Kind, name: &str) -> Option<PathBuf> {
    let dir = models_dir?;
    kind.subdirs()
        .iter()
        .map(|sub| dir.join(sub).join(name))
        .find(|p| p.is_file())
}

/// Where a file is available without downloading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// In the models directory.
    Local(PathBuf),
    /// In the download cache.
    Cached(PathBuf),
    Missing,
}

impl ModelFile {
    /// Whether the file can be downloaded (local-only checkpoints cannot).
    pub fn downloadable(&self) -> bool {
        !self.reference.is_empty()
    }

    pub fn status(&self, models_dir: Option<&Path>) -> Status {
        if let Some(path) = self
            .local_names
            .iter()
            .find_map(|n| in_models_dir(models_dir, self.kind, n))
        {
            return Status::Local(path);
        }
        match ModelRef::parse(self.reference)
            .ok()
            .and_then(|r| r.cached())
        {
            Some(path) => Status::Cached(path),
            None => Status::Missing,
        }
    }

    /// The local file, downloading it if it is neither in the models directory nor cached.
    pub fn obtain(&self, models_dir: Option<&Path>, download: bool) -> Result<PathBuf> {
        match self.status(models_dir) {
            Status::Local(path) | Status::Cached(path) => Ok(path),
            Status::Missing if self.reference.is_empty() => bail!(
                "the {} {} is not in the models directory (it cannot be downloaded)",
                self.kind.label(),
                self.local_names[0]
            ),
            Status::Missing if !download => bail!(
                "the {} is missing; run `semantic-image download` or drop --offline \
                 (or put {} into the models directory)",
                self.kind.label(),
                self.local_names[0]
            ),
            Status::Missing => {
                eprintln!(
                    "downloading the {} ({:.1} GB) from {}",
                    self.kind.label(),
                    self.size_gb,
                    self.reference.split('?').next().unwrap_or(self.reference)
                );
                let mut printer = ProgressPrinter::default();
                let path = match models_dir {
                    Some(dir) => self.download_into(dir, &mut |p| printer.report(p))?,
                    None => ModelRef::parse(self.reference)?.fetch(&mut |p| printer.report(p))?,
                };
                printer.finish();
                Ok(path)
            }
        }
    }

    /// Where a download of this file goes in a models directory.
    pub fn download_path(&self, models_dir: &Path) -> PathBuf {
        models_dir
            .join(self.kind.subdirs()[0])
            .join(self.local_names[0])
    }

    /// Downloads the file into the models directory (resuming a partial download, checking a
    /// pinned SHA-256) and returns its path.
    pub fn download_into(
        &self,
        models_dir: &Path,
        progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<PathBuf> {
        let dest = self.download_path(models_dir);
        ModelRef::parse(self.reference)?
            .download_to(&dest, progress)
            .with_context(|| format!("downloading the {}", self.kind.label()))?;
        Ok(dest)
    }
}

/// Resolves a user-given model: a path, a file name in the models directory, or an `hf://` /
/// `civitai://` reference.
pub fn user_file(arg: &str, kind: Kind, models_dir: Option<&Path>) -> Result<PathBuf> {
    let path = Path::new(arg);
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if let Some(found) = in_models_dir(models_dir, kind, arg) {
        return Ok(found);
    }
    match ModelRef::parse(arg)? {
        ModelRef::Local(_) => bail!(
            "{} {arg:?} not found{}",
            kind.label(),
            match models_dir {
                Some(dir) => format!(" (also looked in {})", dir.display()),
                None => String::new(),
            }
        ),
        remote => Ok(match remote.cached() {
            Some(path) => path,
            None => fetch(arg)?,
        }),
    }
}

fn fetch(reference: &str) -> Result<PathBuf> {
    let reference_ = ModelRef::parse(reference)?;
    let mut printer = ProgressPrinter::default();
    let path = reference_.fetch(&mut |p| printer.report(p))?;
    printer.finish();
    Ok(path)
}

#[derive(Default)]
struct ProgressPrinter {
    printed: bool,
}

impl ProgressPrinter {
    fn report(&mut self, p: DownloadProgress) {
        let gb = |b: u64| b as f64 / 1e9;
        if p.verifying {
            eprint!("\r  verifying SHA-256...                           ");
        } else {
            match p.total {
                Some(total) if total > 0 => eprint!(
                    "\r  {:.2} / {:.2} GB ({:.0}%)   ",
                    gb(p.downloaded),
                    gb(total),
                    100.0 * p.downloaded as f64 / total as f64
                ),
                _ => eprint!("\r  {:.2} GB   ", gb(p.downloaded)),
            }
        }
        self.printed = true;
    }

    fn finish(&self) {
        if self.printed {
            eprintln!("\r  done.                                            ");
        }
    }
}

/// The default checkpoint's file name (the tests use it).
#[cfg(test)]
pub const STABLE_YOGI_NAME: &str = "Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf";

#[cfg(test)]
mod tests;
