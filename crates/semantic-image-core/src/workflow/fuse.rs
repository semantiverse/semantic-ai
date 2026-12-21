//! Fusion (WORKFLOW_GRAPH_PLAN.md §6.2): rewrite rules from typed node patterns to fused ops.
//!
//! The rules start at the outputs and walk upstream: outputs → (upscale) → decode → sampler
//! (or a VAE round trip) → conditioning, latent input and model chain. Every node a rule
//! matches is consumed; a reachable node no rule consumed is an `UnsupportedTopology` error.
//! There is no unfused fallback: an unmatched graph is rejected.

use std::collections::{BTreeMap, BTreeSet};

use super::Resolver;
use super::diag::{Code, Diag, Diagnostics};
use super::graph::{JobOptions, NodeId};
use super::ops::*;
use super::typed::{TypedGraph, TypedNode};
use crate::gguf_meta::ModelFamily;
use crate::reference::CropRect;
use crate::schedule::{LatentUpscale, MultiResMode, RefMethod, SamplerKind, Scheduler};

/// The most reference views of the `reid-r32` recipe.
pub const MAX_REFERENCE_VIEWS: usize = 3;

/// `ModelSamplingFlux`'s `mu` (ComfyUI `comfy_extras/nodes_model_advanced.py`).
pub fn flux_mu(max_shift: f64, base_shift: f64, width: f64, height: f64) -> f64 {
    let (x1, x2) = (256.0, 4096.0);
    let m = (max_shift - base_shift) / (x2 - x1);
    let b = base_shift - m * x1;
    (width * height / (8.0 * 8.0 * 2.0 * 2.0)) * m + b
}

/// The schedule length the engine derives from `steps` and an img2img strength (ComfyUI
/// `KSampler.set_steps`: `floor(steps / denoise)`, at least `steps`).
pub fn denoise_total(steps: u32, denoise: f32) -> u64 {
    let total = (steps as f64 / denoise as f64).floor();
    match total < (usize::MAX / 4) as f64 {
        true => (total as u64).max(steps as u64),
        false => (usize::MAX / 4) as u64,
    }
}

/// A strength whose schedule is the last `steps` of `total` (the inverse of
/// [`denoise_total`]), for `KSamplerAdvanced` pairs that start inside the schedule.
pub fn denoise_for(steps: u32, total: u64) -> Option<f32> {
    if total <= steps as u64 || steps == 0 {
        return None;
    }
    let d = (steps as f64 / total as f64) as f32;
    let mut bits = d.to_bits();
    // Nudge by ulps until the engine computes the same total.
    for _ in 0..64 {
        let d = f32::from_bits(bits);
        match denoise_total(steps, d).cmp(&total) {
            std::cmp::Ordering::Equal => return Some(d),
            // Too long a schedule: a larger strength.
            std::cmp::Ordering::Greater => bits += 1,
            std::cmp::Ordering::Less => bits -= 1,
        }
    }
    None
}

fn round16(v: f64) -> u32 {
    ((v / 16.0).round() as u32).max(1) * 16
}

/// What fusion found for the model chain of a sampler.
#[derive(Debug, Clone, PartialEq)]
struct ModelChain {
    dit: FileRef,
    loras: Vec<(FileRef, f32)>,
    shift: Option<f64>,
    reference: Option<RefAdapterRef>,
    /// The oracle's `Krea2OstrisEditModelPatch` was in the chain.
    oracle_patch: bool,
    /// `SkipLayerGuidanceDiTSimple` in the chain.
    uncond_skip: Option<crate::schedule::UncondSkip>,
}

/// The positive conditioning of a sampler.
enum Positive {
    Text {
        text: String,
    },
    References {
        text: String,
        images: Vec<(NodeId, u32)>,
        crops: Vec<Option<CropRect>>,
        recipe: String,
        oracle: bool,
    },
    Joint {
        text: String,
        /// The VAEEncode pixel inputs, inner first.
        images: Vec<(NodeId, u32)>,
        method: RefMethod,
    },
}

struct Fuser<'a> {
    g: &'a TypedGraph,
    r: &'a dyn Resolver,
    opts: &'a JobOptions,
    diags: Diagnostics,
    used: BTreeSet<NodeId>,
    ops: Vec<OpNode>,
    slots: u32,
    /// Image slots by producing node output (each image is loaded/resized once).
    images: BTreeMap<(NodeId, u32), SlotId>,
    te: Option<FileRef>,
    vae: Option<FileRef>,
    upscaler: Option<FileRef>,
    /// The sampler's model chain.
    model: Option<ModelChain>,
}

type R<T> = Result<T, ()>;

impl<'a> Fuser<'a> {
    fn err(&mut self, d: Diag) {
        self.diags.push(d);
    }

    fn slot(&mut self) -> SlotId {
        let s = SlotId(self.slots);
        self.slots += 1;
        s
    }

    fn emit(&mut self, op: Op, origin: Vec<NodeId>) {
        let model = op.model();
        let rank = op.rank();
        self.ops.push(OpNode {
            op,
            model,
            rank,
            origin,
        });
    }

    fn use_node(&mut self, n: &TypedNode) {
        self.used.insert(n.id.clone());
    }

    /// The node feeding `input` (required by the registry, so present after typing unless
    /// optional).
    fn src(&self, n: &TypedNode, input: &str) -> Option<(&'a TypedNode, u32)> {
        self.g.source(n, input)
    }

    fn need(&mut self, n: &TypedNode, input: &str) -> R<(&'a TypedNode, u32)> {
        match self.g.source(n, input) {
            Some(s) => Ok(s),
            None => {
                self.err(
                    n.diag(Code::MissingInput, "this input must be connected")
                        .input(input),
                );
                Err(())
            }
        }
    }

    fn unsupported(&mut self, n: &TypedNode, input: Option<&str>, msg: impl Into<String>) {
        let mut d = n.diag(Code::UnsupportedTopology, msg);
        if let Some(i) = input {
            d = d.input(i);
        }
        self.err(d);
    }

    fn bad_value(&mut self, n: &TypedNode, input: &str, msg: impl Into<String>) {
        self.err(n.diag(Code::UnsupportedValue, msg).input(input));
    }

    // ---- loaders -------------------------------------------------------------------------

    fn file_input(&mut self, n: &TypedNode, input: &str) -> R<FileRef> {
        let name = n.str(input).trim().to_string();
        if name.is_empty() {
            self.bad_value(n, input, "a file name is required");
            return Err(());
        }
        Ok(FileRef::Name(name))
    }

    /// The text encoder behind a `CLIP` link (through `LoraLoader`'s CLIP output).
    fn clip(&mut self, n: &TypedNode, input: &str) -> R<()> {
        let (mut src, _) = self.need(n, input)?;
        loop {
            self.use_node(src);
            match src.class.as_str() {
                "CLIPLoader" | "CLIPLoaderGGUF" => break,
                "LoraLoader" => {
                    src = self.need(src, "clip")?.0;
                }
                other => {
                    let m = format!("a text encoder must come from CLIPLoader, not {other}");
                    self.unsupported(n, Some(input), m);
                    return Err(());
                }
            }
        }
        let file = self.file_input(src, "clip_name")?;
        match &self.te {
            Some(te) if *te != file => {
                self.unsupported(
                    src,
                    Some("clip_name"),
                    format!("a second text encoder ({file}, besides {te}): not supported yet"),
                );
                Err(())
            }
            _ => {
                self.te = Some(file);
                Ok(())
            }
        }
    }

    fn vae(&mut self, n: &TypedNode, input: &str) -> R<()> {
        let (src, _) = self.need(n, input)?;
        self.use_node(src);
        if src.class != "VAELoader" {
            let m = format!("a VAE must come from VAELoader, not {}", src.class);
            self.unsupported(n, Some(input), m);
            return Err(());
        }
        let file = self.file_input(src, "vae_name")?;
        match &self.vae {
            Some(v) if *v != file => {
                self.unsupported(
                    src,
                    Some("vae_name"),
                    format!("a second VAE ({file}, besides {v}): not supported yet"),
                );
                Err(())
            }
            _ => {
                self.vae = Some(file);
                Ok(())
            }
        }
    }

    /// Rule 1: loader → LoRA* → (ModelSampling*) → (SIReferenceAdapter / oracle patch).
    fn model_chain(&mut self, sampler: &TypedNode) -> R<ModelChain> {
        let (mut n, _) = self.need(sampler, "model")?;
        let mut loras_rev = vec![];
        let mut shift: Option<(f64, &TypedNode)> = None;
        let mut reference = None;
        let mut oracle_patch = false;
        let mut uncond_skip: Option<(crate::schedule::UncondSkip, &TypedNode)> = None;
        let dit = loop {
            self.use_node(n);
            match n.class.as_str() {
                "UNETLoader" | "UnetLoaderGGUF" => {
                    if n.class == "UNETLoader" && n.str("weight_dtype") != "default" {
                        self.err(
                            n.diag(
                                Code::Ignored,
                                "weight_dtype is ignored (weights are converted or quantized \
                                 by the engine)",
                            )
                            .input("weight_dtype"),
                        );
                    }
                    break self.file_input(n, "unet_name")?;
                }
                "LoraLoaderModelOnly" | "LoraLoader" => {
                    if n.class == "LoraLoader" && n.f64("strength_clip") != 0.0 {
                        self.bad_value(
                            n,
                            "strength_clip",
                            "LoRAs on the text encoder are not supported; set strength_clip \
                             to 0 or use LoraLoaderModelOnly",
                        );
                    }
                    let file = self.file_input(n, "lora_name")?;
                    let strength = n.f64("strength_model") as f32;
                    if !strength.is_finite() {
                        self.bad_value(n, "strength_model", "must be finite");
                    }
                    if self.r.is_reference_adapter(&file.as_input()) {
                        if reference.is_some() {
                            self.unsupported(n, None, "a second reference adapter");
                        }
                        reference = Some(RefAdapterRef {
                            adapter: file,
                            strength,
                            vision: None,
                        });
                    } else if strength != 0.0 {
                        loras_rev.push((file, strength));
                    }
                    n = self.need(n, "model")?.0;
                }
                "ModelSamplingFlux" | "ModelSamplingAuraFlow" => {
                    if let Some((_, other)) = shift {
                        let m = format!("two model sampling nodes (#{} and this)", other.id);
                        self.unsupported(n, None, m);
                        return Err(());
                    }
                    let s = match n.class.as_str() {
                        "ModelSamplingFlux" => flux_mu(
                            n.f64("max_shift"),
                            n.f64("base_shift"),
                            n.f64("width"),
                            n.f64("height"),
                        ),
                        _ => {
                            if let Some(s) = n.lit("sampling").and_then(|l| l.as_str())
                                && s != "flow"
                            {
                                self.bad_value(n, "sampling", "only \"flow\" is supported");
                            }
                            n.f64("shift")
                        }
                    };
                    if !s.is_finite() {
                        self.bad_value(n, "shift", "the shift must be finite");
                    }
                    shift = Some((s, n));
                    n = self.need(n, "model")?.0;
                }
                "SIReferenceAdapter" => {
                    if reference.is_some() {
                        self.unsupported(n, None, "a second reference adapter");
                    }
                    reference = Some(RefAdapterRef {
                        adapter: self.file_input(n, "adapter_name")?,
                        strength: n.f64("strength") as f32,
                        vision: Some(self.file_input(n, "vision_name")?),
                    });
                    n = self.need(n, "model")?.0;
                }
                "Krea2OstrisEditModelPatch" => {
                    oracle_patch = true;
                    n = self.need(n, "model")?.0;
                }
                "SkipLayerGuidanceDiTSimple" => {
                    if uncond_skip.is_some() {
                        self.unsupported(n, None, "a second SkipLayerGuidanceDiTSimple");
                        return Err(());
                    }
                    let layers = |s: &str| -> Vec<usize> {
                        s.split(|c: char| !c.is_ascii_digit())
                            .filter(|t| !t.is_empty())
                            .filter_map(|t| t.parse().ok())
                            .collect()
                    };
                    let double = layers(n.str("double_layers"));
                    let single = layers(n.str("single_layers"));
                    if !double.is_empty() {
                        self.bad_value(
                            n,
                            "double_layers",
                            "the supported models have no double blocks; leave double_layers \
                             empty",
                        );
                    }
                    let (start, end) = (n.f64("start_percent"), n.f64("end_percent"));
                    if !(0.0..=1.0).contains(&start) || !(0.0..=1.0).contains(&end) || start > end {
                        self.bad_value(n, "end_percent", "need 0 <= start <= end <= 1");
                    }
                    if !single.is_empty() {
                        uncond_skip = Some((
                            crate::schedule::UncondSkip {
                                layers: single,
                                start,
                                end,
                            },
                            n,
                        ));
                    }
                    n = self.need(n, "model")?.0;
                }
                other => {
                    let hint = super::registry::unsupported_hint(other);
                    let mut d = n.diag(
                        Code::UnsupportedTopology,
                        format!("{other} cannot be part of a model chain"),
                    );
                    if let Some(h) = hint {
                        d = d.hint(h);
                    }
                    self.err(d);
                    return Err(());
                }
            }
        };
        let family = self.r.family(&dit.as_input());
        if let Some((_, node)) = shift {
            // ModelSamplingFlux is Krea 2's; ModelSamplingAuraFlow (discrete flow, multiplier
            // 1) is Anima's and MOSS-Image's.
            let flux = node.class == "ModelSamplingFlux";
            if let Some(f) = family
                && flux != (f == ModelFamily::Krea2)
            {
                let want = match flux {
                    true => "Krea2",
                    false => "Anima or Moss",
                };
                let m = format!(
                    "{} is for {want}, but the diffusion model is {f:?}",
                    node.class
                );
                self.err(node.diag(Code::FamilyMismatch, m).hint(match f {
                    ModelFamily::Krea2 => "use ModelSamplingFlux",
                    ModelFamily::Anima | ModelFamily::Moss => "use ModelSamplingAuraFlow",
                }));
            }
        }
        if let Some((_, node)) = &uncond_skip
            && let Some(f) = family
            && f != ModelFamily::Moss
        {
            let m =
                format!("SkipLayerGuidanceDiTSimple is supported for MOSS-Image only, not {f:?}");
            self.err(node.diag(Code::FamilyMismatch, m));
        }
        loras_rev.reverse();
        Ok(ModelChain {
            dit,
            loras: loras_rev,
            shift: shift.map(|(s, _)| s),
            reference,
            oracle_patch,
            uncond_skip: uncond_skip.map(|(s, _)| s),
        })
    }

    // ---- images --------------------------------------------------------------------------

    fn pixel_op(&mut self, n: &TypedNode) -> R<PixelOp> {
        let method = |n: &TypedNode| ResizeMethod::from_comfy(n.str("upscale_method"));
        let size = |n: &TypedNode, f: &mut Self| -> R<(u32, u32)> {
            let (w, h) = (n.i64("width"), n.i64("height"));
            if w <= 0 || h <= 0 || w > 16384 || h > 16384 {
                f.bad_value(n, "width", format!("invalid size {w}x{h}"));
                return Err(());
            }
            Ok((w as u32, h as u32))
        };
        Ok(match n.class.as_str() {
            "SIFitCover" => {
                let (width, height) = size(n, self)?;
                PixelOp::FitCover { width, height }
            }
            "SIFitReference" => {
                let max_pixels = n.i64("max_pixels");
                let count = n.i64("count");
                if max_pixels < 256 {
                    self.bad_value(n, "max_pixels", "max_pixels is too small (at least 256)");
                    return Err(());
                }
                if !(1..=16).contains(&count) {
                    self.bad_value(n, "count", "count must be in 1..=16");
                    return Err(());
                }
                PixelOp::FitReference {
                    max_pixels: max_pixels.min(u32::MAX as i64) as u32,
                    count: count as u32,
                }
            }
            "ImageScale" => {
                let (width, height) = size(n, self)?;
                PixelOp::Scale {
                    width,
                    height,
                    method: method(n).ok_or(())?,
                    crop: n.str("crop") == "center",
                }
            }
            "ImageScaleBy" => {
                let factor = n.f64("scale_by");
                if !(factor > 0.0 && factor <= 8.0) {
                    self.bad_value(n, "scale_by", "scale_by must be in (0, 8]");
                    return Err(());
                }
                PixelOp::ScaleBy {
                    factor,
                    method: method(n).ok_or(())?,
                }
            }
            "ImageScaleToTotalPixels" => {
                let megapixels = n.f64("megapixels");
                if !(megapixels > 0.0 && megapixels <= 64.0) {
                    self.bad_value(n, "megapixels", "megapixels must be in (0, 64]");
                    return Err(());
                }
                PixelOp::ScaleToTotal {
                    megapixels,
                    method: method(n).ok_or(())?,
                    steps: n.i64("resolution_steps").clamp(1, 256) as u32,
                }
            }
            other => {
                let m = format!("{other} cannot produce an input image here");
                self.unsupported(n, None, m);
                return Err(());
            }
        })
    }

    /// An input image: `LoadImage`, then any pixel ops (each node's slot made once).
    fn image(&mut self, n: &'a TypedNode, slot: u32) -> R<SlotId> {
        if let Some(s) = self.images.get(&(n.id.clone(), slot)).copied() {
            self.use_node(n);
            return Ok(s);
        }
        self.use_node(n);
        let out = match n.class.as_str() {
            "LoadImage" => {
                if slot != 0 {
                    self.unsupported(n, None, "the LoadImage mask is not supported");
                    return Err(());
                }
                let name = n.str("image").to_string();
                if name.is_empty() {
                    self.bad_value(n, "image", "an image name is required");
                    return Err(());
                }
                let out = self.slot();
                self.emit(Op::LoadInput { name, out }, vec![n.id.clone()]);
                out
            }
            "SIMaskFill" => {
                let (src, s) = self.need(n, "image")?;
                let image = self.image(src, s)?;
                let (mn, ms) = self.need(n, "mask")?;
                // The fill checks at run time that the mask has the image's size.
                let size = |k: &str| mn.i64(k).clamp(0, u32::MAX as i64) as u32;
                let mask = self.mask(mn, ms, (size("width"), size("height")))?;
                let out = self.slot();
                self.emit(Op::FillMask { image, mask, out }, vec![n.id.clone()]);
                out
            }
            "VAEDecode" | "VAEDecodeTiled" => {
                self.unsupported(
                    n,
                    None,
                    "a decoded image used as an input is a pixel round trip between samplers \
                     (pixel hires-fix): not supported yet",
                );
                return Err(());
            }
            _ => {
                let (src, s) = self.need(n, "image")?;
                let input = self.image(src, s)?;
                let op = self.pixel_op(n)?;
                let out = self.slot();
                self.emit(Op::Pixel { input, op, out }, vec![n.id.clone()]);
                out
            }
        };
        self.images.insert((n.id.clone(), slot), out);
        Ok(out)
    }

    /// The source of an image chain without emitting anything (for shape checks).
    fn image_root(&self, mut n: &'a TypedNode) -> &'a TypedNode {
        while let Some((src, _)) = self.src(n, "image") {
            n = src;
        }
        n
    }

    // ---- conditioning ----------------------------------------------------------------------

    fn positive(&mut self, sampler: &TypedNode) -> R<Positive> {
        let (n, _) = self.need(sampler, "positive")?;
        self.use_node(n);
        match n.class.as_str() {
            "CLIPTextEncode" => {
                self.clip(n, "clip")?;
                Ok(Positive::Text {
                    text: n.str("text").to_string(),
                })
            }
            "SIReferenceEncode" => {
                self.clip(n, "clip")?;
                self.vae(n, "vae")?;
                let (set, _) = self.need(n, "refs")?;
                self.use_node(set);
                if set.class != "SIReferenceSet" {
                    self.unsupported(n, Some("refs"), "refs must come from SIReferenceSet");
                    return Err(());
                }
                let mut images = vec![];
                let mut crops = vec![];
                let mut gap = false;
                for i in 1..=MAX_REFERENCE_VIEWS {
                    let input = format!("image_{i}");
                    match self.src(set, &input) {
                        Some((src, slot)) => {
                            if gap {
                                self.unsupported(
                                    set,
                                    Some(&input),
                                    "reference images must be image_1, image_2, … without gaps",
                                );
                            }
                            images.push((src.id.clone(), slot));
                            let crop_in = format!("crop_{i}");
                            let crop = match set.lit(&crop_in).and_then(|l| l.as_str()) {
                                None | Some("") => None,
                                Some(c) => {
                                    match parse_crop(c) {
                                        Some(c) => Some(c),
                                        None => {
                                            self.bad_value(
                                            set,
                                            &crop_in,
                                            format!("invalid crop {c:?}; expected \"x,y,width,height\""),
                                        );
                                            None
                                        }
                                    }
                                }
                            };
                            crops.push(crop);
                        }
                        None => gap = true,
                    }
                }
                Ok(Positive::References {
                    text: n.str("text").to_string(),
                    images,
                    crops,
                    recipe: set.str("recipe").to_string(),
                    oracle: false,
                })
            }
            "FluxKontextMultiReferenceLatentMethod" => {
                let method = n.str("reference_latents_method").to_string();
                let (inner, _) = self.need(n, "conditioning")?;
                match inner.class.as_str() {
                    "TextEncodeKrea2OstrisEdit" => {
                        if method != "index_timestep_zero" {
                            self.bad_value(
                                n,
                                "reference_latents_method",
                                "the ReID recipe needs index_timestep_zero",
                            );
                        }
                        self.oracle_encode(inner)
                    }
                    "ReferenceLatent" => {
                        let m = match method.as_str() {
                            "index" => RefMethod::Index,
                            _ => RefMethod::IndexTimestepZero,
                        };
                        self.joint(inner, m)
                    }
                    other => {
                        let m = format!(
                            "must wrap TextEncodeKrea2OstrisEdit or ReferenceLatent, not {other}"
                        );
                        self.unsupported(n, Some("conditioning"), m);
                        Err(())
                    }
                }
            }
            "TextEncodeKrea2OstrisEdit" => self.oracle_encode(n),
            "ReferenceLatent" => self.joint(n, RefMethod::default()),
            "ConditioningZeroOut" => {
                self.unsupported(n, None, "a zeroed positive prompt is not supported");
                Err(())
            }
            other => {
                let mut d = n.diag(
                    Code::UnsupportedTopology,
                    format!("{other} cannot be a sampler's positive conditioning"),
                );
                if let Some(h) = super::registry::unsupported_hint(other) {
                    d = d.hint(h);
                }
                self.err(d);
                Err(())
            }
        }
    }

    /// The ReID oracle's `TextEncodeKrea2OstrisEdit(clip, vae, image, prompt)`.
    fn oracle_encode(&mut self, n: &'a TypedNode) -> R<Positive> {
        self.use_node(n);
        self.clip(n, "clip")?;
        self.vae(n, "vae")?;
        let (img, slot) = self.need(n, "image")?;
        // The recipe sizes the views: a resize in front of the encoder is replaced.
        let root = self.image_root(img);
        if root.class != "LoadImage" {
            let m = format!(
                "the reference image must come from LoadImage, not {}",
                root.class
            );
            self.unsupported(n, Some("image"), m);
            return Err(());
        }
        let mut cur = img;
        while cur.id != root.id {
            self.use_node(cur);
            self.err(cur.diag(
                Code::Ignored,
                "the reference recipe sizes the views itself; this resize is replaced",
            ));
            cur = self.src(cur, "image").expect("chain to the root").0;
        }
        let slot = if img.id == root.id { slot } else { 0 };
        Ok(Positive::References {
            text: n.str("prompt").to_string(),
            images: vec![(root.id.clone(), slot)],
            crops: vec![None],
            recipe: "reid-r32".into(),
            oracle: true,
        })
    }

    /// Rule 9: `ReferenceLatent` chains (joint reference latents).
    fn joint(&mut self, mut n: &'a TypedNode, method: RefMethod) -> R<Positive> {
        if !self.opts.experimental_ref_latents {
            self.err(
                n.diag(
                    Code::UnsupportedValue,
                    "reference latents without the vision path are experimental and do not \
                     follow the references",
                )
                .hint("set extra_data.semantic_image.experimental_ref_latents, or use a reference mode (SIReferenceEncode)"),
            );
            return Err(());
        }
        let mut images_rev = vec![];
        let text = loop {
            self.use_node(n);
            match n.class.as_str() {
                "ReferenceLatent" => {
                    if let Some((lat, _)) = self.src(n, "latent") {
                        self.use_node(lat);
                        if lat.class != "VAEEncode" {
                            self.unsupported(
                                n,
                                Some("latent"),
                                "the latent must come from VAEEncode",
                            );
                            return Err(());
                        }
                        self.vae(lat, "vae")?;
                        let (px, slot) = self.need(lat, "pixels")?;
                        images_rev.push((px.id.clone(), slot));
                    }
                    n = self.need(n, "conditioning")?.0;
                }
                "CLIPTextEncode" => {
                    self.clip(n, "clip")?;
                    break n.str("text").to_string();
                }
                other => {
                    let m = format!(
                        "a ReferenceLatent chain must start at CLIPTextEncode, not {other}"
                    );
                    self.unsupported(n, None, m);
                    return Err(());
                }
            }
        };
        images_rev.reverse();
        Ok(Positive::Joint {
            text,
            images: images_rev,
            method,
        })
    }

    /// The negative prompt: `None` without guidance (the branch is consumed unread).
    fn negative(&mut self, sampler: &TypedNode, guided: bool) -> R<Option<String>> {
        let (n, _) = self.need(sampler, "negative")?;
        if !guided {
            self.consume_tree(n);
            return Ok(None);
        }
        self.use_node(n);
        match n.class.as_str() {
            "CLIPTextEncode" => {
                self.clip(n, "clip")?;
                Ok(Some(n.str("text").to_string()))
            }
            "ConditioningZeroOut" => {
                self.err(
                    n.diag(
                        Code::UnsupportedValue,
                        "a zeroed negative is only supported at cfg 1 (where it is unused)",
                    )
                    .hint("use an empty CLIPTextEncode as the negative prompt"),
                );
                Err(())
            }
            other => {
                let m = format!("{other} cannot be the negative prompt with guidance (cfg != 1)");
                self.unsupported(n, None, m);
                Err(())
            }
        }
    }

    /// Marks a subtree consumed (an unused negative at cfg 1). Loaders it reaches are checked
    /// like the positive's so that a second encoder is still reported.
    fn consume_tree(&mut self, n: &'a TypedNode) {
        let mut stack = vec![n];
        while let Some(n) = stack.pop() {
            if !self.used.insert(n.id.clone()) {
                continue;
            }
            for v in n.inputs.values() {
                if let super::typed::Value::Link { node, .. } = v
                    && let Some(src) = self.g.nodes.get(node)
                {
                    match src.class.as_str() {
                        // Shared loaders are checked by the positive branch.
                        "CLIPLoader" | "CLIPLoaderGGUF" | "VAELoader" | "LoraLoader" => {
                            self.used.insert(src.id.clone());
                        }
                        _ => stack.push(src),
                    }
                }
            }
        }
    }

    // ---- sampler ---------------------------------------------------------------------------

    fn sampler_kind(&mut self, n: &TypedNode) -> SamplerKind {
        n.str("sampler_name").parse().unwrap_or_default()
    }

    fn scheduler_kind(&mut self, n: &TypedNode) -> Scheduler {
        n.str("scheduler").parse().unwrap_or_default()
    }

    fn check_size(&mut self, n: &TypedNode, input: &str, w: i64, h: i64) -> R<(u32, u32)> {
        if w <= 0 || h <= 0 || w % 16 != 0 || h % 16 != 0 || w > 16384 || h > 16384 {
            self.bad_value(
                n,
                input,
                format!("width and height must be positive multiples of 16, got {w}x{h}"),
            );
            return Err(());
        }
        Ok((w as u32, h as u32))
    }

    /// Rule 3 and its latent input; returns the Sample op's slot.
    fn sample(&mut self, b: &'a TypedNode) -> R<SlotId> {
        self.use_node(b);
        // The latent input, and a multi-resolution pair.
        let (latent, _) = self.need(b, "latent_image")?;
        let mut pair: Option<(&'a TypedNode, &'a TypedNode)> = None; // (A, upscale node)
        if matches!(latent.class.as_str(), "LatentUpscale" | "LatentUpscaleBy") {
            let (a, _) = self.need(latent, "samples")?;
            match (b.class.as_str(), a.class.as_str()) {
                ("KSamplerAdvanced", "KSamplerAdvanced") => pair = Some((a, latent)),
                ("KSampler", "KSampler" | "KSamplerAdvanced") | (_, "KSampler") => {
                    self.err(
                        b.diag(
                            Code::UnsupportedTopology,
                            "hires-fix (a KSampler after LatentUpscale): not supported yet",
                        )
                        .input("latent_image")
                        .hint(
                            "for multi-resolution sampling use the KSamplerAdvanced pair: \
                             A(end_at_step k) → LatentUpscale → B(start_at_step k)",
                        ),
                    );
                    return Err(());
                }
                _ => {
                    self.unsupported(
                        latent,
                        None,
                        "LatentUpscale is only supported between the two samplers of a \
                         multi-resolution pair",
                    );
                    return Err(());
                }
            }
        }
        let first = pair.map_or(b, |(a, _)| a);
        self.use_node(first);
        // Model chain (rule 1): one model set for all samplers.
        let chain = self.model_chain(b)?;
        if let Some((a, _)) = pair {
            let chain_a = self.model_chain(a)?;
            if chain_a != chain {
                self.unsupported(
                    a,
                    Some("model"),
                    "the samplers use different models (a refiner / second model): not \
                     supported yet",
                );
                return Err(());
            }
        }

        let steps_b = b.i64("steps");
        let cfg = b.f64("cfg") as f32;
        if !cfg.is_finite() {
            self.bad_value(b, "cfg", "cfg must be finite");
            return Err(());
        }
        let guided = (cfg as f64 - 1.0).abs() > 1e-9;
        let sampler = self.sampler_kind(b);
        let scheduler = self.scheduler_kind(b);
        if steps_b < 1 {
            self.bad_value(b, "steps", "steps must be at least 1");
            return Err(());
        }
        // Count and the start latent of the first sampler.
        let (mut init_node, mut count) = (None, 1u32);
        let start_size;
        let mut source = self.need(first, "latent_image")?.0;
        self.use_node(source);
        // Inpainting: SetLatentNoiseMask on the init latent (before or after the repeat).
        let mut noise_mask: Option<(&'a TypedNode, u32)> = None;
        if source.class == "SetLatentNoiseMask" {
            noise_mask = Some(self.need(source, "mask")?);
            source = self.need(source, "samples")?.0;
            self.use_node(source);
        }
        if source.class == "RepeatLatentBatch" {
            let amount = source.i64("amount");
            if !(1..=64).contains(&amount) {
                self.bad_value(source, "amount", "amount must be in 1..=64");
                return Err(());
            }
            count = amount as u32;
            source = self.need(source, "samples")?.0;
            self.use_node(source);
            if source.class == "SetLatentNoiseMask" && noise_mask.is_none() {
                noise_mask = Some(self.need(source, "mask")?);
                source = self.need(source, "samples")?.0;
                self.use_node(source);
            }
            if source.class != "VAEEncode" {
                self.unsupported(
                    source,
                    None,
                    "RepeatLatentBatch is only supported on an init image (VAEEncode); use \
                     batch_size for txt2img",
                );
                return Err(());
            }
        }
        match source.class.as_str() {
            "EmptySD3LatentImage" | "EmptyLatentImage" | "EmptyFlux2LatentImage" => {
                let size =
                    self.check_size(source, "width", source.i64("width"), source.i64("height"))?;
                let n = source.i64("batch_size");
                if !(1..=64).contains(&n) {
                    self.bad_value(source, "batch_size", "batch_size must be in 1..=64");
                    return Err(());
                }
                count = n as u32;
                start_size = Some(size);
            }
            "VAEEncode" => {
                self.vae(source, "vae")?;
                let (px, slot) = self.need(source, "pixels")?;
                // A decoded image as input: pixel hires-fix.
                let mut cur = Some(px);
                while let Some(c) = cur {
                    if matches!(c.class.as_str(), "VAEDecode" | "VAEDecodeTiled") {
                        self.unsupported(
                            source,
                            Some("pixels"),
                            "a second sampler after VAEDecode → VAEEncode is a pixel \
                             hires-fix: not supported yet",
                        );
                        return Err(());
                    }
                    cur = self.src(c, "image").map(|s| s.0);
                }
                start_size = match px.class.as_str() {
                    "SIFitCover" | "ImageScale" => {
                        Some(self.check_size(px, "width", px.i64("width"), px.i64("height"))?)
                    }
                    _ => {
                        self.unsupported(
                            source,
                            Some("pixels"),
                            "img2img needs an explicit size: put SIFitCover (or ImageScale) \
                             with the output size in front of VAEEncode",
                        );
                        return Err(());
                    }
                };
                init_node = Some((px, slot));
            }
            other => {
                let m =
                    format!("a sampler's latent must be an empty latent or VAEEncode, not {other}");
                self.unsupported(first, Some("latent_image"), m);
                return Err(());
            }
        }
        let start_size = start_size.expect("set above");
        if noise_mask.is_some() {
            if init_node.is_none() {
                self.unsupported(
                    first,
                    Some("latent_image"),
                    "SetLatentNoiseMask needs an init image latent (VAEEncode)",
                );
                return Err(());
            }
            if pair.is_some() {
                self.unsupported(
                    first,
                    Some("latent_image"),
                    "inpainting with multi-resolution sampling: not supported",
                );
                return Err(());
            }
            if b.class != "KSampler" {
                self.unsupported(b, None, "inpainting with KSamplerAdvanced: use KSampler");
                return Err(());
            }
        }

        // The schedule: KSampler denoise, or the KSamplerAdvanced range(s).
        let mut steps = steps_b as u32;
        let mut denoise: Option<f32> = None;
        let mut multires = None;
        let mut seed = match b.class.as_str() {
            "KSampler" => b.u64("seed"),
            _ => b.u64("noise_seed"),
        };
        let size;
        match (b.class.as_str(), pair) {
            ("KSampler", None) => {
                let d = b.f64("denoise") as f32;
                if !(d > 0.0 && d <= 1.0) {
                    self.bad_value(
                        b,
                        "denoise",
                        "denoise must be in (0, 1]; for a VAE round trip connect VAEEncode to \
                         VAEDecode without a sampler",
                    );
                    return Err(());
                }
                if init_node.is_some() {
                    denoise = (d as f64 <= 0.9999).then_some(d);
                    // With a mask, denoise 1 still keeps the unmasked area.
                    if denoise.is_none() && noise_mask.is_none() {
                        self.err(
                            b.diag(
                                Code::Ignored,
                                "at denoise 1 the init image is ignored (txt2img)",
                            )
                            .input("denoise"),
                        );
                    }
                } else if (d as f64) <= 0.9999 {
                    self.bad_value(
                        b,
                        "denoise",
                        "denoise below 1 needs an init image (VAEEncode)",
                    );
                    return Err(());
                }
                size = start_size;
            }
            ("KSamplerAdvanced", None) => {
                // The whole schedule in one sampler (equivalent to KSampler).
                let (start, end) = (b.i64("start_at_step"), b.i64("end_at_step"));
                if b.str("add_noise") != "enable" || start != 0 || end < steps_b {
                    self.unsupported(
                        b,
                        None,
                        "a single KSamplerAdvanced must run the whole schedule (add_noise \
                         enable, start_at_step 0, end_at_step ≥ steps); partial ranges are only \
                         supported as a multi-resolution pair",
                    );
                    return Err(());
                }
                if init_node.is_some() {
                    self.unsupported(
                        b,
                        Some("latent_image"),
                        "img2img with KSamplerAdvanced: use KSampler with denoise",
                    );
                    return Err(());
                }
                size = start_size;
            }
            ("KSamplerAdvanced", Some((a, up))) => {
                self.use_node(up);
                let total = a.i64("steps");
                for (input, va, vb) in [
                    (
                        "steps",
                        a.i64("steps").to_string(),
                        b.i64("steps").to_string(),
                    ),
                    ("cfg", a.f64("cfg").to_string(), b.f64("cfg").to_string()),
                    (
                        "sampler_name",
                        a.str("sampler_name").into(),
                        b.str("sampler_name").into(),
                    ),
                    (
                        "scheduler",
                        a.str("scheduler").into(),
                        b.str("scheduler").into(),
                    ),
                ] {
                    if va != vb {
                        self.unsupported(
                            b,
                            Some(input),
                            format!(
                                "the two passes differ in {input} ({va} vs {vb}): not supported yet"
                            ),
                        );
                        return Err(());
                    }
                }
                if a.link("positive") != b.link("positive")
                    || a.link("negative") != b.link("negative")
                {
                    self.unsupported(
                        b,
                        Some("positive"),
                        "the two passes must share their conditioning",
                    );
                    return Err(());
                }
                let (sa, ea) = (a.i64("start_at_step"), a.i64("end_at_step"));
                let (sb, eb) = (b.i64("start_at_step"), b.i64("end_at_step"));
                if a.str("add_noise") != "enable" {
                    self.unsupported(a, Some("add_noise"), "the first pass must add noise");
                    return Err(());
                }
                if sb != ea || eb < total || ea <= sa {
                    self.unsupported(
                        b,
                        Some("start_at_step"),
                        format!(
                            "the passes must split the schedule: A ends where B starts and B \
                             runs to the end (A {sa}..{ea}, B {sb}..{eb} of {total})"
                        ),
                    );
                    return Err(());
                }
                let mode = match (a.str("return_with_leftover_noise"), b.str("add_noise")) {
                    ("disable", "enable") => MultiResMode::Renoise,
                    ("enable", "disable") => MultiResMode::Latent,
                    (l, n) => {
                        self.unsupported(
                            b,
                            Some("add_noise"),
                            format!(
                                "A return_with_leftover_noise {l} with B add_noise {n}: \
                                 supported are disable/enable (renoise) and enable/disable \
                                 (latent)"
                            ),
                        );
                        return Err(());
                    }
                };
                if mode == MultiResMode::Renoise && b.u64("noise_seed") != a.u64("noise_seed") {
                    self.unsupported(
                        b,
                        Some("noise_seed"),
                        "different seeds per pass: not supported yet (one noise stream \
                         continues)",
                    );
                    return Err(());
                }
                seed = a.u64("noise_seed");
                let n = (total - sa) as u32;
                let k = (ea - sa) as u32;
                if k == 0 || k >= n {
                    self.bad_value(
                        a,
                        "end_at_step",
                        format!("the low-resolution steps must be in 1..{n}"),
                    );
                    return Err(());
                }
                if sa > 0 {
                    if init_node.is_none() {
                        self.bad_value(
                            a,
                            "start_at_step",
                            "starting inside the schedule needs an init image (VAEEncode)",
                        );
                        return Err(());
                    }
                    match denoise_for(n, total as u64) {
                        Some(d) => denoise = Some(d),
                        None => {
                            self.bad_value(
                                a,
                                "start_at_step",
                                "this schedule range cannot be expressed as an img2img strength",
                            );
                            return Err(());
                        }
                    }
                } else if init_node.is_some() {
                    self.err(a.diag(
                        Code::Ignored,
                        "starting at step 0 ignores the init image (txt2img)",
                    ));
                }
                steps = n;
                let method = match up.str("upscale_method") {
                    "bilinear" => LatentUpscale::Bilinear,
                    _ => LatentUpscale::Bicubic,
                };
                size = match up.class.as_str() {
                    "LatentUpscale" => {
                        if up.str("crop") != "disabled" {
                            self.bad_value(up, "crop", "only crop disabled");
                        }
                        self.check_size(up, "width", up.i64("width"), up.i64("height"))?
                    }
                    _ => {
                        let s = up.f64("scale_by");
                        if !(1.0..=8.0).contains(&s) {
                            self.bad_value(up, "scale_by", "scale_by must be in 1..=8");
                            return Err(());
                        }
                        (
                            round16(start_size.0 as f64 * s),
                            round16(start_size.1 as f64 * s),
                        )
                    }
                };
                if start_size.0 > size.0 || start_size.1 > size.1 {
                    self.bad_value(
                        a,
                        "latent_image",
                        "the low resolution exceeds the image size",
                    );
                    return Err(());
                }
                multires = Some(MultiResSpec {
                    width: start_size.0,
                    height: start_size.1,
                    steps: k,
                    mode,
                    upscale: method,
                });
            }
            _ => {
                self.unsupported(b, None, "unsupported sampler combination");
                return Err(());
            }
        }

        // Conditioning (rule 2, 8, 9).
        let positive = self.positive(b)?;
        let negative = self.negative(b, guided)?;
        if let Some((a, _)) = pair {
            // Shared with B (checked above).
            self.use_node(a);
        }

        let mut spec = SampleSpec {
            width: size.0,
            height: size.1,
            steps,
            cfg,
            sampler,
            scheduler,
            shift: chain.shift,
            seed,
            denoise,
            multires,
            ref_method: RefMethod::default(),
            terminal: self.opts.terminal,
            capture_terminal: self.opts.capture_terminal,
            cache: self.opts.step_cache,
            cfg_until: self.opts.cfg_until,
            uncond_skip: chain.uncond_skip.clone(),
        };
        let set_reference = chain.reference.clone();
        self.model = Some(chain.clone());

        // Ops, in a canonical order: references, text, images, sample.
        let origin_b = vec![b.id.clone()];
        let (cond, references, joint_nodes) = match positive {
            Positive::Text { text } => {
                let cond = self.slot();
                let mut origin = origin_b.clone();
                if let Some((n, _)) = self.src(b, "positive") {
                    origin = vec![n.id.clone()];
                }
                self.emit(
                    Op::EncodeText {
                        prompt: text,
                        negative,
                        views: None,
                        out: cond,
                    },
                    origin,
                );
                (cond, None, vec![])
            }
            Positive::References {
                text,
                images,
                crops,
                recipe,
                oracle,
            } => {
                if set_reference.is_none() {
                    self.unsupported(
                        b,
                        Some("model"),
                        "reference views need the recipe's adapter in the model chain \
                         (SIReferenceAdapter, or the ReID LoRA)",
                    );
                    return Err(());
                }
                if oracle {
                    self.err(Diag::new(
                        Code::Ignored,
                        "the ComfyUI ReID oracle chain runs with this engine's recipe: ComfyUI \
                         uses its own tap convention, so results differ slightly by design",
                    ));
                }
                if guided {
                    self.bad_value(b, "cfg", "reference views need cfg 1");
                    return Err(());
                }
                if init_node.is_some() {
                    self.unsupported(
                        b,
                        Some("latent_image"),
                        "reference views cannot be combined with an init image",
                    );
                    return Err(());
                }
                if multires.is_some() {
                    self.unsupported(b, None, "reference views with multi-resolution sampling");
                    return Err(());
                }
                if images.is_empty() || images.len() > MAX_REFERENCE_VIEWS {
                    self.bad_value(
                        b,
                        "positive",
                        format!("1 to {MAX_REFERENCE_VIEWS} reference views"),
                    );
                    return Err(());
                }
                let mut inputs = vec![];
                for (id, slot) in &images {
                    let n = self.g.get(id);
                    inputs.push(self.image(n, *slot)?);
                }
                let views = self.slot();
                let latents = self.slot();
                let vision = self.slot();
                let cond = self.slot();
                let origin = self
                    .src(b, "positive")
                    .map(|(n, _)| vec![n.id.clone()])
                    .unwrap_or_default();
                self.emit(
                    Op::PrepareReferences {
                        recipe,
                        inputs,
                        crops,
                        out: views,
                    },
                    origin.clone(),
                );
                self.emit(
                    Op::ReferenceLatents {
                        views,
                        out: latents,
                    },
                    origin.clone(),
                );
                self.emit(Op::VisionEncode { views, out: vision }, origin.clone());
                self.emit(
                    Op::EncodeText {
                        prompt: text,
                        negative: None,
                        views: Some(vision),
                        out: cond,
                    },
                    origin,
                );
                (cond, Some(RefSampleInputs { views, latents }), vec![])
            }
            Positive::Joint {
                text,
                images,
                method,
            } => {
                spec.ref_method = method;
                let cond = self.slot();
                let origin = self
                    .src(b, "positive")
                    .map(|(n, _)| vec![n.id.clone()])
                    .unwrap_or_default();
                self.emit(
                    Op::EncodeText {
                        prompt: text,
                        negative,
                        views: None,
                        out: cond,
                    },
                    origin,
                );
                (cond, None, images)
            }
        };

        // VAE encoder inputs: the init image, then the joint reference images.
        let mut enc_inputs = vec![];
        let keep_init = denoise.is_some() || noise_mask.is_some();
        if let (Some((px, slot)), true) = (init_node, keep_init) {
            enc_inputs.push(self.init_image(
                px,
                slot,
                multires.map_or(size, |m| (m.width, m.height)),
            )?);
        } else if let Some((px, _)) = init_node {
            // Ignored image (denoise 1): consume its chain.
            self.consume_tree(px);
        }
        for (id, slot) in &joint_nodes {
            let n = self.g.get(id);
            if n.class != "SIFitReference" {
                self.unsupported(
                    n,
                    None,
                    "a joint reference image must be sized by SIFitReference",
                );
                return Err(());
            }
            enc_inputs.push(self.image(n, *slot)?);
        }
        let mut init = None;
        let mut joint_refs = vec![];
        if !enc_inputs.is_empty() {
            let outs: Vec<SlotId> = enc_inputs.iter().map(|_| self.slot()).collect();
            if keep_init && init_node.is_some() {
                init = Some(outs[0]);
                joint_refs = outs[1..].to_vec();
            } else {
                joint_refs = outs.clone();
            }
            let origin = vec![source.id.clone()];
            self.emit(
                Op::EncodeImages {
                    inputs: enc_inputs,
                    outs,
                },
                origin,
            );
        }
        let mask = match noise_mask {
            Some((n, slot)) => Some(self.mask(n, slot, size)?),
            None => None,
        };
        let out = self.slot();
        let mut origin = vec![];
        if let Some((a, _)) = pair {
            origin.push(a.id.clone());
        }
        origin.push(b.id.clone());
        self.emit(
            Op::Sample {
                spec,
                cond,
                init,
                mask,
                joint_refs,
                references,
                count,
                out,
            },
            origin,
        );
        Ok(out)
    }

    /// An inpainting mask: `SIFitMask` (to the sampler's size) on `LoadImageMask` (each
    /// node's slot made once).
    fn mask(&mut self, n: &'a TypedNode, slot: u32, size: (u32, u32)) -> R<SlotId> {
        if let Some(s) = self.images.get(&(n.id.clone(), slot)).copied() {
            self.use_node(n);
            return Ok(s);
        }
        self.use_node(n);
        if n.class != "SIFitMask" {
            self.unsupported(
                n,
                None,
                "an inpainting mask must be fit to the image size by SIFitMask (on \
                 LoadImageMask)",
            );
            return Err(());
        }
        let (w, h) = self.check_size(n, "width", n.i64("width"), n.i64("height"))?;
        if (w, h) != size {
            self.bad_value(
                n,
                "width",
                format!(
                    "the mask must be fit to the image size {}x{}",
                    size.0, size.1
                ),
            );
            return Err(());
        }
        let blur = n.i64("blur");
        if !(0..=256).contains(&blur) {
            self.bad_value(n, "blur", "blur must be in 0..=256");
            return Err(());
        }
        let (src, _) = self.need(n, "mask")?;
        self.use_node(src);
        if src.class != "LoadImageMask" {
            self.unsupported(src, None, "SIFitMask's mask must come from LoadImageMask");
            return Err(());
        }
        let channel = match src.str("channel") {
            "red" => 0,
            "green" => 1,
            "blue" => 2,
            "alpha" => {
                self.unsupported(
                    src,
                    Some("channel"),
                    "alpha masks are not supported: attach a white-on-black mask image \
                     (white = repaint) and use channel red",
                );
                return Err(());
            }
            other => {
                self.bad_value(src, "channel", format!("unknown channel {other:?}"));
                return Err(());
            }
        };
        let name = src.str("image").to_string();
        if name.is_empty() {
            self.bad_value(src, "image", "a mask image name is required");
            return Err(());
        }
        let input = self.slot();
        self.emit(Op::LoadInput { name, out: input }, vec![src.id.clone()]);
        let out = self.slot();
        self.emit(
            Op::Mask {
                input,
                fit: MaskFit {
                    channel,
                    width: w,
                    height: h,
                    blur: blur as u32,
                },
                out,
            },
            vec![n.id.clone()],
        );
        self.images.insert((n.id.clone(), slot), out);
        Ok(out)
    }

    /// The init image of img2img: the chain into `SIFitCover`, or a user's `ImageScale`
    /// replaced by a fit-cover to the sampler size (today's behaviour).
    fn init_image(&mut self, px: &'a TypedNode, slot: u32, size: (u32, u32)) -> R<SlotId> {
        match px.class.as_str() {
            "SIFitCover" => {
                let (w, h) = (px.i64("width") as u32, px.i64("height") as u32);
                if (w, h) != size {
                    self.bad_value(
                        px,
                        "width",
                        format!(
                            "the init image must be fit to the first pass's size {}x{}",
                            size.0, size.1
                        ),
                    );
                    return Err(());
                }
                self.image(px, slot)
            }
            _ => {
                self.use_node(px);
                self.err(px.diag(
                    Code::Ignored,
                    format!(
                        "img2img: the init image is center-cropped and resized to {}x{} by \
                         SIFitCover; this resize is replaced",
                        size.0, size.1
                    ),
                ));
                let (src, s) = self.need(px, "image")?;
                let input = self.image(src, s)?;
                let out = self.slot();
                self.emit(
                    Op::Pixel {
                        input,
                        op: PixelOp::FitCover {
                            width: size.0,
                            height: size.1,
                        },
                        out,
                    },
                    vec![px.id.clone()],
                );
                Ok(out)
            }
        }
    }
}

/// `"x,y,width,height"`.
pub fn parse_crop(s: &str) -> Option<CropRect> {
    let v: Vec<u32> = s
        .split(',')
        .map(|p| p.trim().parse().ok())
        .collect::<Option<_>>()?;
    match v[..] {
        [x, y, width, height] if width > 0 && height > 0 => Some(CropRect {
            x,
            y,
            width,
            height,
        }),
        _ => None,
    }
}

/// The output chain of one output node: its anchor (the final image's producer) and the
/// nodes between them.
struct OutputChain<'a> {
    output: &'a TypedNode,
    anchor: &'a TypedNode,
    /// From the anchor toward the output.
    between: Vec<&'a TypedNode>,
}

fn output_chain<'a>(g: &'a TypedGraph, output: &'a TypedNode) -> Option<OutputChain<'a>> {
    let mut between = vec![];
    let (mut n, _) = g.source(output, "images")?;
    while matches!(
        n.class.as_str(),
        "ImageScale" | "ImageScaleBy" | "ImageScaleToTotalPixels" | "RepeatImageBatch"
    ) {
        between.push(n);
        n = g.source(n, "image")?.0;
    }
    between.reverse();
    Some(OutputChain {
        output,
        anchor: n,
        between,
    })
}

impl Fuser<'_> {
    /// Rules 4–7: outputs, upscale, decode, round trip.
    fn run(&mut self) -> R<()> {
        let g = self.g;
        let mut chains = vec![];
        for id in &g.outputs {
            let o = g.get(id);
            match output_chain(g, o) {
                Some(c) => chains.push(c),
                None => {
                    self.err(
                        o.diag(Code::MissingInput, "the output has no image")
                            .input("images"),
                    );
                    return Err(());
                }
            }
        }
        // The final image: the most downstream anchor; previews of an earlier image are
        // dropped.
        let main_idx = chains
            .iter()
            .position(|c| c.anchor.class == "ImageUpscaleWithModel")
            .or_else(|| chains.iter().position(|c| c.output.class == "SaveImage"))
            .unwrap_or(0);
        let main_anchor = chains[main_idx].anchor.id.clone();
        let mut kept = vec![];
        for c in chains {
            if c.anchor.id == main_anchor {
                kept.push(c);
                continue;
            }
            let upstream_of_main = g
                .source(g.get(&main_anchor), "image")
                .is_some_and(|(n, _)| n.id == c.anchor.id);
            if c.output.class == "PreviewImage" && upstream_of_main {
                self.err(c.output.diag(
                    Code::Ignored,
                    "a preview of an intermediate image is dropped (only the final image is \
                     produced)",
                ));
                self.used.insert(c.output.id.clone());
                for n in &c.between {
                    self.used.insert(n.id.clone());
                }
                continue;
            }
            self.unsupported(
                c.output,
                Some("images"),
                format!(
                    "a second output chain (from #{} instead of #{main_anchor}): one generation \
                     per workflow",
                    c.anchor.id
                ),
            );
            return Err(());
        }
        let anchor = g.get(&main_anchor);
        self.use_node(anchor);

        // Upscale (rule 6), with a scale node right after it folded into the factor.
        let mut upscale: Option<(Option<u32>, Option<&TypedNode>)> = None;
        let mut fold_node: Option<&TypedNode> = None;
        let decode = match anchor.class.as_str() {
            "ImageUpscaleWithModel" => {
                let (loader, _) = self.need(anchor, "upscale_model")?;
                self.use_node(loader);
                let name = self.file_input(loader, "model_name")?;
                let (dec, _) = self.need(anchor, "image")?;
                if !matches!(
                    dec.class.as_str(),
                    "VAEDecode" | "VAEDecodeTiled" | "ImageCompositeMasked"
                ) {
                    self.unsupported(
                        anchor,
                        Some("image"),
                        "an upscale model is only supported right after the final VAEDecode",
                    );
                    return Err(());
                }
                let first: Vec<&TypedNode> = kept
                    .iter()
                    .filter_map(|c| c.between.first().copied())
                    .collect();
                if first.len() == kept.len()
                    && first.iter().all(|n| n.id == first[0].id)
                    && matches!(first[0].class.as_str(), "ImageScale" | "ImageScaleBy")
                {
                    fold_node = Some(first[0]);
                }
                upscale = Some((None, fold_node));
                self.upscaler = Some(name);
                dec
            }
            "VAEDecode" | "VAEDecodeTiled" | "ImageCompositeMasked" => anchor,
            "LoadImage" => {
                self.unsupported(
                    anchor,
                    None,
                    "an output of an input image without generation is not supported",
                );
                return Err(());
            }
            other => {
                let mut d = anchor.diag(
                    Code::UnsupportedTopology,
                    format!("{other} cannot produce the final image"),
                );
                if let Some(h) = super::registry::unsupported_hint(other) {
                    d = d.hint(h);
                }
                self.err(d);
                return Err(());
            }
        };
        // Inpainting: the composite of the decoded image into the init image.
        let mut composite = None;
        let decode = match decode.class.as_str() {
            "ImageCompositeMasked" => {
                self.use_node(decode);
                if decode.i64("x") != 0 || decode.i64("y") != 0 {
                    self.bad_value(decode, "x", "x and y must be 0 (the images have one size)");
                    return Err(());
                }
                if decode.lit("resize_source").and_then(|l| l.as_bool()) == Some(true) {
                    self.bad_value(decode, "resize_source", "resize_source must be false");
                    return Err(());
                }
                if self.src(decode, "mask").is_none() {
                    self.unsupported(
                        decode,
                        Some("mask"),
                        "ImageCompositeMasked needs a mask (SIFitMask)",
                    );
                    return Err(());
                }
                let (src, _) = self.need(decode, "source")?;
                if !matches!(src.class.as_str(), "VAEDecode" | "VAEDecodeTiled") {
                    self.unsupported(
                        decode,
                        Some("source"),
                        "ImageCompositeMasked is only supported on the final VAEDecode",
                    );
                    return Err(());
                }
                composite = Some(decode);
                src
            }
            _ => decode,
        };
        self.use_node(decode);
        if decode.class == "VAEDecodeTiled" {
            self.err(decode.diag(
                Code::Ignored,
                "the tiling is the server's (--vae-tile); tile_size is ignored",
            ));
        }
        self.vae(decode, "vae")?;
        let (samples, _) = self.need(decode, "samples")?;

        // The latents: a sampler, or a VAE round trip (rule 4).
        let (latents, size, round_trip) = match samples.class.as_str() {
            "KSampler" | "KSamplerAdvanced" => {
                let out = self.sample(samples)?;
                let spec = self
                    .ops
                    .iter()
                    .find_map(|o| match &o.op {
                        Op::Sample { spec, .. } => Some(spec.clone()),
                        _ => None,
                    })
                    .expect("emitted");
                (out, Some((spec.width, spec.height)), None)
            }
            "VAEEncode" => {
                self.use_node(samples);
                self.vae(samples, "vae")?;
                let (px, slot) = self.need(samples, "pixels")?;
                let size = match px.class.as_str() {
                    "SIFitCover" | "ImageScale" => {
                        Some((px.i64("width") as u32, px.i64("height") as u32))
                    }
                    _ => None,
                };
                if let Some((w, h)) = size {
                    self.check_size(px, "width", w as i64, h as i64)?;
                }
                let input = self.image(px, slot)?;
                let lat = self.slot();
                self.emit(
                    Op::EncodeImages {
                        inputs: vec![input],
                        outs: vec![lat],
                    },
                    vec![samples.id.clone()],
                );
                (lat, size, Some(()))
            }
            "RepeatLatentBatch" => {
                self.unsupported(samples, None, "RepeatLatentBatch before VAEDecode without a sampler: use RepeatImageBatch after it");
                return Err(());
            }
            other => {
                let m = format!(
                    "the decoded latent must come from a sampler or VAEEncode, not {other}"
                );
                self.unsupported(decode, Some("samples"), m);
                return Err(());
            }
        };

        // Outputs (rule 7) and the repeat count.
        let mut repeat = 1u32;
        let mut outputs = vec![];
        for c in &kept {
            let mut pixel = vec![];
            for n in &c.between {
                self.use_node(n);
                if fold_node.is_some_and(|f| f.id == n.id) {
                    continue;
                }
                if n.class == "RepeatImageBatch" {
                    if round_trip.is_none() {
                        self.unsupported(n, None, "RepeatImageBatch is only supported after a VAE round trip; use batch_size");
                        return Err(());
                    }
                    let a = n.i64("amount");
                    if !(1..=64).contains(&a) {
                        self.bad_value(n, "amount", "amount must be in 1..=64");
                        return Err(());
                    }
                    if repeat != 1 && repeat != a as u32 {
                        self.unsupported(n, None, "outputs repeat the image differently");
                        return Err(());
                    }
                    repeat = a as u32;
                    continue;
                }
                pixel.push(self.pixel_op(n)?);
            }
            self.use_node(c.output);
            outputs.push(OutputSpec {
                node: c.output.id.clone(),
                save: c.output.class == "SaveImage",
                prefix: c
                    .output
                    .lit("filename_prefix")
                    .and_then(|l| l.as_str())
                    .map(str::to_string),
                pixel,
            });
        }
        let plain = outputs.len() == 1 && outputs[0].pixel.is_empty() && repeat == 1;
        let stream = plain && round_trip.is_none();
        let decoded = self.slot();
        self.emit(
            Op::Decode {
                latents,
                out: decoded,
                stream: stream && upscale.is_none() && composite.is_none(),
            },
            vec![decode.id.clone()],
        );
        let mut images = decoded;
        if let Some(c) = composite {
            // After a masked sampler (SetLatentNoiseMask) or a whole-image edit (the edit
            // inpainting LoRA, on a masked-out reference): either way the unmasked area is
            // the destination's pixels.
            let Some(size) = self.ops.iter().rev().find_map(|o| match &o.op {
                Op::Sample { spec, .. } => Some((spec.width, spec.height)),
                _ => None,
            }) else {
                self.unsupported(c, None, "ImageCompositeMasked needs a sampler");
                return Err(());
            };
            let (mn, ms) = self.need(c, "mask")?;
            let mask = self.mask(mn, ms, size)?;
            let (dn, ds) = self.need(c, "destination")?;
            let destination = self.image(dn, ds)?;
            let out = self.slot();
            self.emit(
                Op::Composite {
                    images,
                    destination,
                    mask,
                    out,
                },
                vec![c.id.clone()],
            );
            images = out;
        }
        if let Some((_, fold)) = upscale {
            let factor = match fold {
                None => self
                    .r
                    .upscaler_scale(&self.upscaler.as_ref().expect("set").as_input()),
                Some(f) if f.class == "ImageScaleBy" => {
                    let s = f.f64("scale_by");
                    let scale = self
                        .r
                        .upscaler_scale(&self.upscaler.as_ref().expect("set").as_input());
                    match scale {
                        Some(scale) => {
                            let v = scale as f64 * s;
                            if (v - v.round()).abs() > 1e-6
                                || v.round() < 1.0
                                || scale % (v.round() as u32) != 0
                            {
                                self.bad_value(f, "scale_by", format!("the upscaler's scale {scale} times {s} must be a divisor of {scale}"));
                                return Err(());
                            }
                            Some(v.round() as u32)
                        }
                        None => {
                            self.bad_value(f, "scale_by", "the upscaler's scale is unknown, so scale_by cannot be folded into it");
                            return Err(());
                        }
                    }
                }
                Some(f) => {
                    let (w, h) = (f.i64("width"), f.i64("height"));
                    match size {
                        Some((sw, sh))
                            if w % sw as i64 == 0
                                && w / sw as i64 == h / sh as i64
                                && h % sh as i64 == 0 =>
                        {
                            Some((w / sw as i64) as u32)
                        }
                        _ => {
                            self.bad_value(f, "width", "the size after the upscaler must be an integer multiple of the generated size");
                            return Err(());
                        }
                    }
                }
            };
            if let Some(f) = factor
                && !(2..=8).contains(&f)
            {
                self.bad_value(
                    anchor,
                    "upscale_model",
                    format!("the upscale factor must be 2 to 8, got {f}"),
                );
                return Err(());
            }
            let out = self.slot();
            let mut origin = vec![anchor.id.clone()];
            if let Some(f) = fold {
                origin.push(f.id.clone());
            }
            self.emit(
                Op::Upscale {
                    images,
                    factor,
                    out,
                    stream,
                },
                origin,
            );
            images = out;
        }
        let origin = outputs.iter().map(|o| o.node.clone()).collect();
        self.emit(
            Op::Emit {
                images,
                outputs,
                repeat,
            },
            origin,
        );
        Ok(())
    }
}

/// Fuses a typed graph into an [`OpGraph`].
pub fn fuse(
    g: &TypedGraph,
    opts: &JobOptions,
    resolver: &dyn Resolver,
) -> Result<(OpGraph, Diagnostics), Diagnostics> {
    let mut f = Fuser {
        g,
        r: resolver,
        opts,
        diags: Diagnostics::new(),
        used: BTreeSet::new(),
        ops: vec![],
        slots: 0,
        images: BTreeMap::new(),
        te: None,
        vae: None,
        upscaler: None,
        model: None,
    };
    let ok = f.run().is_ok();
    if ok && !f.diags.has_errors() {
        for id in &g.order {
            if !f.used.contains(id) {
                let n = g.get(id);
                let mut d = n.diag(
                    Code::UnsupportedTopology,
                    format!("{} is not used by any supported pattern", n.class),
                );
                if let Some(h) = super::registry::unsupported_hint(&n.class) {
                    d = d.hint(h);
                }
                f.diags.push(d);
            }
        }
    }
    if f.diags.has_errors() || !ok {
        if !f.diags.has_errors() {
            f.diags.push(Diag::new(
                Code::UnsupportedTopology,
                "the workflow is not supported",
            ));
        }
        return Err(f.diags);
    }
    let chain = f.model.clone();
    let set = ModelSetRef {
        dit: chain
            .as_ref()
            .map_or(FileRef::Name(String::new()), |c| c.dit.clone()),
        te: f.te.clone().unwrap_or(FileRef::Name(String::new())),
        vae: f.vae.clone().unwrap_or(FileRef::Name(String::new())),
        loras: chain.as_ref().map_or(vec![], |c| c.loras.clone()),
        reference: chain.as_ref().and_then(|c| c.reference.clone()),
        upscaler: f.upscaler.clone(),
    };
    Ok((
        OpGraph {
            set,
            ops: f.ops,
            slots: f.slots,
            options: opts.clone(),
        },
        f.diags,
    ))
}
