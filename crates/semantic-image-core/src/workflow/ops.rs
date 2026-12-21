//! The fused op graph (WORKFLOW_GRAPH_PLAN.md §6.1): what fusion produces and the engine's
//! planner and interpreter consume. Tensor-free.

use std::fmt;
use std::path::PathBuf;

use super::graph::{JobOptions, NodeId};
use crate::reference::CropRect;
use crate::schedule::{
    LatentUpscale, MultiResMode, RefMethod, SamplerKind, Scheduler, StepCache, TerminalStep,
};

/// A value produced by one op and read by others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotId(pub u32);

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// The model an op runs (one per role and model set).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelRole {
    TextEncoder,
    /// The VAE encoder.
    ImageEncoder,
    VisionEncoder,
    Denoiser,
    /// The VAE decoder.
    Decoder,
    Upscaler,
}

impl ModelRole {
    pub const ALL: [ModelRole; 6] = [
        Self::TextEncoder,
        Self::ImageEncoder,
        Self::VisionEncoder,
        Self::Denoiser,
        Self::Decoder,
        Self::Upscaler,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::TextEncoder => "text-encoder",
            Self::ImageEncoder => "vae-encoder",
            Self::VisionEncoder => "vision-encoder",
            Self::Denoiser => "denoiser",
            Self::Decoder => "vae-decoder",
            Self::Upscaler => "upscaler",
        }
    }
}

/// A model file: a ComfyUI-style name (resolved by a [`super::Resolver`]) or a path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FileRef {
    Name(String),
    Path(PathBuf),
}

impl FileRef {
    /// The string a workflow carries for this file.
    pub fn as_input(&self) -> String {
        match self {
            Self::Name(n) => n.clone(),
            Self::Path(p) => p.to_string_lossy().into_owned(),
        }
    }

    /// The file name only (portable exports).
    pub fn basename(&self) -> String {
        match self {
            Self::Name(n) => std::path::Path::new(n)
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_else(|| n.clone()),
            Self::Path(p) => p
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default(),
        }
    }

    pub fn path(&self) -> Option<&std::path::Path> {
        match self {
            Self::Path(p) => Some(p),
            Self::Name(_) => None,
        }
    }
}

impl fmt::Display for FileRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_input())
    }
}

/// A reference recipe's adapter, applied unmerged.
#[derive(Debug, Clone, PartialEq)]
pub struct RefAdapterRef {
    pub adapter: FileRef,
    pub strength: f32,
    /// The vision tower; `None` when the workflow does not name it (the oracle chain), for
    /// the resolver to find.
    pub vision: Option<FileRef>,
}

/// The models of a job (one model set per job in this change).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSetRef {
    pub dit: FileRef,
    pub te: FileRef,
    pub vae: FileRef,
    /// LoRAs merged at load, in chain order.
    pub loras: Vec<(FileRef, f32)>,
    pub reference: Option<RefAdapterRef>,
    pub upscaler: Option<FileRef>,
}

impl ModelSetRef {
    /// Every file with what it is, for resolving.
    pub fn files(&self) -> Vec<(FileKind, &FileRef)> {
        let mut v = vec![
            (FileKind::DiffusionModel, &self.dit),
            (FileKind::TextEncoder, &self.te),
            (FileKind::Vae, &self.vae),
        ];
        v.extend(self.loras.iter().map(|(f, _)| (FileKind::Lora, f)));
        if let Some(r) = &self.reference {
            v.push((FileKind::Lora, &r.adapter));
            if let Some(vision) = &r.vision {
                v.push((FileKind::Vision, vision));
            }
        }
        if let Some(u) = &self.upscaler {
            v.push((FileKind::Upscaler, u));
        }
        v
    }
}

/// What a model file is (its ComfyUI folders).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FileKind {
    DiffusionModel,
    TextEncoder,
    Vae,
    Lora,
    Vision,
    Upscaler,
}

impl FileKind {
    /// ComfyUI's folder names (`models/<folder>`).
    pub fn comfy_folders(self) -> &'static [&'static str] {
        match self {
            Self::DiffusionModel => &["diffusion_models", "unet"],
            Self::TextEncoder => &["text_encoders", "clip"],
            Self::Vae => &["vae"],
            Self::Lora => &["loras"],
            Self::Vision => &["text_encoders", "clip", "clip_vision"],
            Self::Upscaler => &["upscale_models"],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::DiffusionModel => "diffusion model",
            Self::TextEncoder => "text encoder",
            Self::Vae => "VAE",
            Self::Lora => "LoRA",
            Self::Vision => "vision tower",
            Self::Upscaler => "upscaler",
        }
    }
}

/// An image resize filter (ComfyUI's `upscale_method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeMethod {
    Nearest,
    Bilinear,
    Bicubic,
    Area,
    Lanczos,
}

impl ResizeMethod {
    pub fn from_comfy(s: &str) -> Option<Self> {
        Some(match s {
            "nearest-exact" | "nearest" => Self::Nearest,
            "bilinear" => Self::Bilinear,
            "bicubic" => Self::Bicubic,
            "area" => Self::Area,
            "lanczos" => Self::Lanczos,
            _ => return None,
        })
    }

    pub fn comfy_name(self) -> &'static str {
        match self {
            Self::Nearest => "nearest-exact",
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
            Self::Area => "area",
            Self::Lanczos => "lanczos",
        }
    }
}

/// A CPU pixel operation.
#[derive(Debug, Clone, PartialEq)]
pub enum PixelOp {
    /// `SIFitCover`: center-crop to the aspect, box filter, bicubic; gives the f32 pixels the
    /// VAE encoder takes (not rounded to 8 bits).
    FitCover { width: u32, height: u32 },
    /// `SIFitReference`: scaled down (never up) to `max_pixels / count`, sides rounded to the
    /// latent format's multiple, then fit-covered.
    FitReference { max_pixels: u32, count: u32 },
    /// `ImageScale` (`crop`: center-crop to the aspect first).
    Scale {
        width: u32,
        height: u32,
        method: ResizeMethod,
        crop: bool,
    },
    /// `ImageScaleBy`.
    ScaleBy { factor: f64, method: ResizeMethod },
    /// `ImageScaleToTotalPixels`.
    ScaleToTotal {
        megapixels: f64,
        method: ResizeMethod,
        steps: u32,
    },
}

/// An inpainting mask from an input image (`LoadImageMask` → `SIFitMask`): one color
/// channel (1 = repaint), fit-covered like the init image, then blurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskFit {
    /// 0, 1, 2: red, green, blue.
    pub channel: u8,
    pub width: u32,
    pub height: u32,
    /// The blur radius in pixels (0: none).
    pub blur: u32,
}

/// Multi-resolution sampling: the first `steps` steps at `width x height`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiResSpec {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub mode: MultiResMode,
    pub upscale: LatentUpscale,
}

/// The sampling state of a `Sample` op: exactly the engine's request fields, so that its
/// `SamplingPlan` and sampling loop are unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleSpec {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: SamplerKind,
    pub scheduler: Scheduler,
    /// `None`: the model's default.
    pub shift: Option<f64>,
    pub seed: u64,
    /// img2img strength (ComfyUI `denoise`), with an init latent.
    pub denoise: Option<f32>,
    pub multires: Option<MultiResSpec>,
    pub ref_method: RefMethod,
    pub terminal: TerminalStep,
    pub capture_terminal: bool,
    pub cache: Option<StepCache>,
    pub cfg_until: Option<f32>,
    /// Skip-layer guidance on the negative branch (`SkipLayerGuidanceDiTSimple`, MOSS-Image).
    pub uncond_skip: Option<crate::schedule::UncondSkip>,
}

impl SampleSpec {
    /// ComfyUI `math.isclose(cfg, 1)`.
    pub fn unguided(&self) -> bool {
        (self.cfg as f64 - 1.0).abs() <= 1e-9
    }
}

/// A reference set's inputs to the sampler.
#[derive(Debug, Clone, PartialEq)]
pub struct RefSampleInputs {
    /// The prepared views (their keys).
    pub views: SlotId,
    /// The views' VAE latents, or the cached K/V the planner pinned into this slot.
    pub latents: SlotId,
}

/// One output node of the final image.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputSpec {
    pub node: NodeId,
    /// `SaveImage` (true) or `PreviewImage`.
    pub save: bool,
    pub prefix: Option<String>,
    /// Resizes applied to this output only.
    pub pixel: Vec<PixelOp>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// A request attachment (by `LoadImage` name) → an RGB image.
    LoadInput { name: String, out: SlotId },
    Pixel {
        input: SlotId,
        op: PixelOp,
        out: SlotId,
    },
    /// An inpainting mask from an input image.
    Mask {
        input: SlotId,
        fit: MaskFit,
        out: SlotId,
    },
    /// `SIMaskFill`: the image with its masked area (mask at least 0.5) painted black, the
    /// input of the edit inpainting LoRA. The mask has the image's size.
    FillMask {
        image: SlotId,
        mask: SlotId,
        out: SlotId,
    },
    /// The positive prompt (grounded on reference views if `views`), and the negative one
    /// with guidance, in one text encoder load.
    EncodeText {
        prompt: String,
        negative: Option<String>,
        views: Option<SlotId>,
        out: SlotId,
    },
    /// VAE-encodes images (the init image and joint reference images, in one encoder load),
    /// one output slot per input.
    EncodeImages {
        inputs: Vec<SlotId>,
        outs: Vec<SlotId>,
    },
    /// Prepares the ordered reference views for both branches with the recipe; gives their
    /// digests and cache keys.
    PrepareReferences {
        recipe: String,
        inputs: Vec<SlotId>,
        crops: Vec<Option<CropRect>>,
        out: SlotId,
    },
    /// VAE latents of the views (latent-cache misses only).
    ReferenceLatents { views: SlotId, out: SlotId },
    /// The vision tower over the views (vision-cache misses only).
    VisionEncode { views: SlotId, out: SlotId },
    Sample {
        spec: SampleSpec,
        cond: SlotId,
        init: Option<SlotId>,
        /// Inpainting: only the masked area of `init` is sampled (`SetLatentNoiseMask`).
        mask: Option<SlotId>,
        joint_refs: Vec<SlotId>,
        references: Option<RefSampleInputs>,
        count: u32,
        out: SlotId,
    },
    /// Decodes a batch of latents. `stream`: deliver each image as soon as it is decoded
    /// (nothing but outputs without pixel ops follow).
    Decode {
        latents: SlotId,
        out: SlotId,
        stream: bool,
    },
    /// Inpainting (`ImageCompositeMasked`): each decoded image pasted into `destination`
    /// (the fit init image) through `mask`, so that the unmasked area is the init image's.
    Composite {
        images: SlotId,
        destination: SlotId,
        mask: SlotId,
        out: SlotId,
    },
    /// GAN upscale of each image by `factor` (`None`: the model's scale).
    Upscale {
        images: SlotId,
        factor: Option<u32>,
        out: SlotId,
        stream: bool,
    },
    /// The outputs: per-output pixel ops; each image is delivered `repeat` times (a VAE round
    /// trip of several images), unless an earlier op streamed them.
    Emit {
        images: SlotId,
        outputs: Vec<OutputSpec>,
        repeat: u32,
    },
}

impl Op {
    /// The slots this op reads.
    pub fn reads(&self) -> Vec<SlotId> {
        match self {
            Self::LoadInput { .. } => vec![],
            Self::Pixel { input, .. } | Self::Mask { input, .. } => vec![*input],
            Self::EncodeText { views, .. } => views.iter().copied().collect(),
            Self::EncodeImages { inputs, .. } => inputs.clone(),
            Self::PrepareReferences { inputs, .. } => inputs.clone(),
            Self::ReferenceLatents { views, .. } | Self::VisionEncode { views, .. } => {
                vec![*views]
            }
            Self::Sample {
                cond,
                init,
                mask,
                joint_refs,
                references,
                ..
            } => {
                let mut v = vec![*cond];
                v.extend(init);
                v.extend(mask);
                v.extend(joint_refs);
                if let Some(r) = references {
                    v.push(r.views);
                    v.push(r.latents);
                }
                v
            }
            Self::Decode { latents, .. } => vec![*latents],
            Self::FillMask { image, mask, .. } => vec![*image, *mask],
            Self::Composite {
                images,
                destination,
                mask,
                ..
            } => vec![*images, *destination, *mask],
            Self::Upscale { images, .. } => vec![*images],
            Self::Emit { images, .. } => vec![*images],
        }
    }

    /// The slots this op writes.
    pub fn writes(&self) -> Vec<SlotId> {
        match self {
            Self::LoadInput { out, .. }
            | Self::Pixel { out, .. }
            | Self::Mask { out, .. }
            | Self::FillMask { out, .. }
            | Self::Composite { out, .. }
            | Self::EncodeText { out, .. }
            | Self::PrepareReferences { out, .. }
            | Self::ReferenceLatents { out, .. }
            | Self::VisionEncode { out, .. }
            | Self::Sample { out, .. }
            | Self::Decode { out, .. }
            | Self::Upscale { out, .. } => vec![*out],
            Self::EncodeImages { outs, .. } => outs.clone(),
            Self::Emit { .. } => vec![],
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::LoadInput { .. } => "LoadInput",
            Self::Pixel { .. } => "Pixel",
            Self::Mask { .. } => "Mask",
            Self::FillMask { .. } => "FillMask",
            Self::Composite { .. } => "Composite",
            Self::EncodeText { .. } => "EncodeText",
            Self::EncodeImages { .. } => "EncodeImages",
            Self::PrepareReferences { .. } => "PrepareReferences",
            Self::ReferenceLatents { .. } => "ReferenceLatents",
            Self::VisionEncode { .. } => "VisionEncode",
            Self::Sample { .. } => "Sample",
            Self::Decode { .. } => "Decode",
            Self::Upscale { .. } => "Upscale",
            Self::Emit { .. } => "Emit",
        }
    }

    /// The model the op runs.
    pub fn model(&self) -> Option<ModelRole> {
        match self {
            Self::EncodeText { .. } => Some(ModelRole::TextEncoder),
            Self::EncodeImages { .. } | Self::ReferenceLatents { .. } => {
                Some(ModelRole::ImageEncoder)
            }
            Self::VisionEncode { .. } => Some(ModelRole::VisionEncoder),
            Self::Sample { .. } => Some(ModelRole::Denoiser),
            Self::Decode { .. } => Some(ModelRole::Decoder),
            Self::Upscale { .. } => Some(ModelRole::Upscaler),
            _ => None,
        }
    }

    /// The scheduling tie-break (§6.1), so that today's stage order comes out; pixel ops and
    /// inputs take their first consumer's rank.
    pub fn rank(&self) -> u8 {
        match self {
            Self::PrepareReferences { .. } => 0,
            Self::ReferenceLatents { .. } => 1,
            Self::VisionEncode { .. } => 2,
            Self::EncodeText { .. } => 3,
            Self::EncodeImages { .. } => 4,
            Self::Sample { .. } => 5,
            Self::Decode { .. } => 6,
            Self::Upscale { .. } => 7,
            Self::Emit { .. } => 8,
            Self::Composite { .. } => 7,
            Self::LoadInput { .. }
            | Self::Pixel { .. }
            | Self::Mask { .. }
            | Self::FillMask { .. } => u8::MAX,
        }
    }

    /// A key for a result cache (§7.2: none in this change; a conditioning cache would be
    /// `EncodeText`'s).
    pub fn cache_key(&self) -> Option<[u8; 32]> {
        None
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpNode {
    pub op: Op,
    pub model: Option<ModelRole>,
    pub rank: u8,
    /// The workflow nodes this op came from.
    pub origin: Vec<NodeId>,
}

/// The fused graph of a job.
#[derive(Debug, Clone, PartialEq)]
pub struct OpGraph {
    pub set: ModelSetRef,
    pub ops: Vec<OpNode>,
    pub slots: u32,
    pub options: JobOptions,
}

impl OpGraph {
    /// The `LoadImage` names the job needs.
    pub fn input_names(&self) -> Vec<&str> {
        self.ops
            .iter()
            .filter_map(|o| match &o.op {
                Op::LoadInput { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The single `Sample` op's spec, if any.
    pub fn sample_spec(&self) -> Option<&SampleSpec> {
        self.ops.iter().find_map(|o| match &o.op {
            Op::Sample { spec, .. } => Some(spec),
            _ => None,
        })
    }

    /// The number of images the job delivers.
    pub fn image_count(&self) -> u32 {
        self.ops
            .iter()
            .find_map(|o| match &o.op {
                Op::Sample { count, .. } => Some(*count),
                Op::Emit { repeat, .. } if *repeat > 1 => Some(*repeat),
                _ => None,
            })
            .unwrap_or(1)
    }

    /// A short summary for logs and `workflow check`.
    pub fn summary(&self) -> String {
        let mut parts = vec![];
        match self.sample_spec() {
            Some(s) => {
                let inpaint = self
                    .ops
                    .iter()
                    .any(|o| matches!(o.op, Op::Sample { mask: Some(_), .. }));
                let mode = match (s.denoise, s.multires) {
                    _ if inpaint => match s.denoise {
                        Some(d) => format!("inpainting (denoise {d})"),
                        None => "inpainting".to_string(),
                    },
                    (Some(d), _) => format!("img2img (denoise {d})"),
                    (None, Some(m)) => format!(
                        "txt2img, first {} steps at {}x{} ({:?})",
                        m.steps, m.width, m.height, m.mode
                    ),
                    (None, None) => "txt2img".to_string(),
                };
                parts.push(format!(
                    "{mode} {}x{}, {} steps of {} / {}, cfg {}, seed {}",
                    s.width, s.height, s.steps, s.sampler, s.scheduler, s.cfg, s.seed
                ));
            }
            None => parts.push("VAE round trip".to_string()),
        }
        let n = self.image_count();
        if n > 1 {
            parts.push(format!("{n} images"));
        }
        if self
            .ops
            .iter()
            .any(|o| matches!(o.op, Op::PrepareReferences { .. }))
        {
            parts.push("reference views".into());
        }
        if let Some(f) = self.ops.iter().find_map(|o| match o.op {
            Op::Upscale { factor, .. } => Some(factor),
            _ => None,
        }) {
            parts.push(match f {
                Some(f) => format!("upscale {f}x"),
                None => "upscale (model scale)".into(),
            });
        }
        if !self.set.loras.is_empty() {
            parts.push(format!("{} LoRA(s)", self.set.loras.len()));
        }
        parts.join(", ")
    }
}

impl fmt::Display for OpGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, o) in self.ops.iter().enumerate() {
            let reads: Vec<String> = o.op.reads().iter().map(|s| s.to_string()).collect();
            let writes: Vec<String> = o.op.writes().iter().map(|s| s.to_string()).collect();
            writeln!(
                f,
                "{i:>3} {:<17} {} -> {}{}",
                o.op.name(),
                reads.join(","),
                writes.join(","),
                o.model
                    .map(|m| format!("  [{}]", m.name()))
                    .unwrap_or_default()
            )?;
        }
        Ok(())
    }
}
