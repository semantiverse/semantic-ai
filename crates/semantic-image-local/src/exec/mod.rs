//! Running workflow graphs (WORKFLOW_GRAPH_PLAN.md §7, §8): the fused op graph of
//! [`semantic_image_core::workflow`] is planned against the resident models, the memory
//! budget, the keep policy and the reference cache ([`plan`]), and the plan is interpreted op
//! by op ([`interp`]) with the stage code of [`ops`], today's progress events and
//! cancellation.

pub mod interp;
pub mod ops;
pub mod plan;
pub mod pool;

use std::collections::BTreeMap;

use candle_core::Tensor;
use semantic_image_core::image_io::RgbImage;
pub use semantic_image_core::workflow::ops::{ModelRole, SlotId};

use crate::model::Cond;
use crate::pipeline::Stage;
use crate::reference::{Digest, PreparedReference, ReferenceImage};
use crate::{RefKv, VisionFeatures};

pub use interp::{Ctx, RunReport};
pub use plan::{ExecPlan, KeepPolicy, PlanOutline, PlannedPhase, Step};
pub use pool::ModelPool;

/// An image a job takes (by `LoadImage` name).
#[derive(Debug, Clone)]
pub enum InputImage {
    Rgb(RgbImage),
    /// Decoded with its EXIF orientation (an upload), for references and as RGB.
    Source(semantic_image_core::reference::SourceImage),
    /// A reference view already prepared (crop applied) by the request parser.
    Reference(ReferenceImage),
}

impl InputImage {
    pub fn rgb(&self) -> Option<&RgbImage> {
        match self {
            Self::Rgb(i) => Some(i),
            Self::Source(s) => Some(&s.image),
            Self::Reference(_) => None,
        }
    }
}

/// The images of a job, by name.
pub type Inputs = BTreeMap<String, InputImage>;

/// The prepared reference views of a job and what the cache had for them.
#[derive(Debug, Clone)]
pub struct RefViews {
    pub views: Vec<PreparedReference>,
    pub latent_keys: Vec<Digest>,
    pub vision_keys: Vec<Digest>,
    pub kv_key: Digest,
    /// Cache hits, pinned at plan time.
    pub latents: Vec<Option<Tensor>>,
    pub vision: Vec<Option<VisionFeatures>>,
}

/// The value of a slot.
#[derive(Debug, Clone)]
pub enum Value {
    Input(InputImage),
    Image(RgbImage),
    /// `[1, 3, H, W]` f32 in `[0, 1]` on the CPU (fit-covered, not rounded to 8 bits).
    Pixels(Tensor),
    Cond(Cond, Option<Cond>),
    Latent(Tensor),
    Latents(Vec<Tensor>),
    Views(Box<RefViews>),
    Vision(Vec<VisionFeatures>),
    /// The reference views' latents, in order.
    RefLatents(Vec<Tensor>),
    /// A cached reference K/V (pinned by the planner).
    Kv(RefKv),
    Images(Vec<RgbImage>),
    /// An inpainting mask, `[1, 1, H, W]` f32 in `[0, 1]` on the CPU (1 = repaint).
    Mask(Tensor),
}

impl Value {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Input(_) => "input",
            Self::Image(_) => "image",
            Self::Pixels(_) => "pixels",
            Self::Cond(..) => "conditioning",
            Self::Latent(_) => "latent",
            Self::Latents(_) => "latents",
            Self::Views(_) => "reference views",
            Self::Vision(_) => "vision features",
            Self::RefLatents(_) => "reference latents",
            Self::Kv(_) => "reference K/V",
            Self::Images(_) => "images",
            Self::Mask(_) => "mask",
        }
    }
}

/// The pipeline stage of a model role (one-to-one).
pub fn stage(role: ModelRole) -> Stage {
    match role {
        ModelRole::TextEncoder => Stage::TextEncoder,
        ModelRole::ImageEncoder => Stage::ImageEncoder,
        ModelRole::VisionEncoder => Stage::VisionEncoder,
        ModelRole::Denoiser => Stage::Denoiser,
        ModelRole::Decoder => Stage::Decoder,
        ModelRole::Upscaler => Stage::Upscaler,
    }
}

pub fn role(stage: Stage) -> ModelRole {
    match stage {
        Stage::TextEncoder => ModelRole::TextEncoder,
        Stage::ImageEncoder => ModelRole::ImageEncoder,
        Stage::VisionEncoder => ModelRole::VisionEncoder,
        Stage::Denoiser => ModelRole::Denoiser,
        Stage::Decoder => ModelRole::Decoder,
        Stage::Upscaler => ModelRole::Upscaler,
    }
}
