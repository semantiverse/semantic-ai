//! Requests and presets → graphs (WORKFLOW_GRAPH_PLAN.md §8.4).
//!
//! [`JobDescription`] is a tensor-free mirror of the engine's `GenerateRequest`; images are
//! named inputs (`init`, `ref_1`, …, `joint_1`, …) passed alongside the graph. The builder
//! emits fixed node ids and canonical shapes, and is the only producer of graphs from
//! presets, the API and the CLI. Invariant (tested): fusing the built graph gives ops that
//! reproduce the request exactly.

use serde_json::json;

use super::graph::{Graph, Input, JobOptions, Node};
use super::ops::{FileRef, ModelSetRef};
use crate::gguf_meta::ModelFamily;
use crate::reference::CropRect;
use crate::schedule::{LatentUpscale, MultiResMode, RefMethod, SamplerKind, Scheduler};

#[derive(Debug, Clone, PartialEq)]
pub struct MultiResDesc {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub mode: MultiResMode,
    pub upscale: LatentUpscale,
}

/// img2img: the input's name and the strength (ComfyUI `denoise`; 0 is a VAE round trip).
#[derive(Debug, Clone, PartialEq)]
pub struct InitDesc {
    pub input: String,
    pub strength: f32,
    /// Inpainting: only the masked area is regenerated (at any strength above 0, 1 included).
    pub mask: Option<MaskDesc>,
}

/// An inpainting mask: the input's name (a gray image, white = repaint, read from its red
/// channel) and the blur of its edge in pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskDesc {
    pub input: String,
    pub blur: u32,
    /// Edit inpainting with this reference recipe (the Krea 2 inpaint edit LoRA): the init
    /// image with the masked area painted black is the reference, sampled from noise at
    /// full strength (the strength is ignored), then composited. `None`: masked sampling of
    /// the init latent (`SetLatentNoiseMask`).
    pub edit: Option<String>,
}

/// Reference views (in order) for a recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct RefDesc {
    pub recipe: String,
    pub inputs: Vec<String>,
    pub crops: Vec<Option<CropRect>>,
}

/// Experimental joint reference latents.
#[derive(Debug, Clone, PartialEq)]
pub struct JointRefDesc {
    pub inputs: Vec<String>,
    pub max_pixels: u32,
    pub method: RefMethod,
}

/// GAN upscale after decoding, with the set's upscaler.
#[derive(Debug, Clone, PartialEq)]
pub struct UpscaleDesc {
    pub factor: u32,
}

/// A generation, without tensors.
#[derive(Debug, Clone, PartialEq)]
pub struct JobDescription {
    pub prompt: String,
    pub negative: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub seed: u64,
    pub sampler: SamplerKind,
    pub scheduler: Scheduler,
    pub shift: Option<f64>,
    pub multires: Option<MultiResDesc>,
    pub init: Option<InitDesc>,
    pub references: Option<RefDesc>,
    pub joint_refs: Option<JointRefDesc>,
    pub upscale: Option<UpscaleDesc>,
    /// Skip-layer guidance on the negative branch (MOSS-Image), with cfg != 1.
    pub uncond_skip: Option<crate::schedule::UncondSkip>,
    pub count: u32,
    pub options: JobOptions,
}

impl JobDescription {
    /// ComfyUI `math.isclose(cfg, 1)`.
    pub fn unguided(&self) -> bool {
        (self.cfg as f64 - 1.0).abs() <= 1e-9
    }
}

fn lit<T: Into<serde_json::Value>>(v: T) -> Input {
    Input::lit(v)
}

fn link(node: &str, slot: u32) -> Input {
    Input::link(node, slot)
}

/// Node ids of the canonical graph.
pub mod ids {
    pub const UNET: &str = "1";
    pub const CLIP: &str = "2";
    pub const VAE: &str = "3";
    pub const LATENT: &str = "4";
    pub const POSITIVE: &str = "5";
    pub const NEGATIVE: &str = "6";
    pub const SAMPLER: &str = "7";
    pub const LATENT_UPSCALE: &str = "8";
    pub const SAMPLER_HIGH: &str = "9";
    pub const DECODE: &str = "10";
    pub const UPSCALE_LOADER: &str = "11";
    pub const UPSCALE: &str = "12";
    pub const UPSCALE_SCALE: &str = "13";
    pub const REPEAT_IMAGE: &str = "14";
    pub const SAVE: &str = "15";
    pub const MODEL_SAMPLING: &str = "20";
    pub const REF_ADAPTER: &str = "21";
    pub const SKIP_LAYER_GUIDANCE: &str = "22";
    /// Edit inpainting: the unblurred mask and the masked-out init image.
    pub const MASK_SHARP: &str = "23";
    pub const MASK_FILL: &str = "24";
    pub const REF_SET: &str = "30";
    pub const INIT_LOAD: &str = "40";
    pub const INIT_FIT: &str = "41";
    pub const INIT_ENCODE: &str = "42";
    pub const REPEAT_LATENT: &str = "43";
    pub const MASK_LOAD: &str = "44";
    pub const MASK_FIT: &str = "45";
    pub const NOISE_MASK: &str = "46";
    pub const COMPOSITE: &str = "47";
    pub const REF_METHOD: &str = "49";
    /// `ref_i` loads at 31.., joint images at 50.. (load), 60.. (fit), 70.. (encode), 80..
    /// (ReferenceLatent); LoRAs at 100...
    pub const REF_LOAD_BASE: u32 = 31;
    pub const JOINT_BASE: u32 = 50;
    pub const LORA_BASE: u32 = 100;
}

/// The input name of reference view `i` (0-based).
pub fn ref_input(i: usize) -> String {
    format!("ref_{}", i + 1)
}

/// The input name of joint reference image `i` (0-based).
pub fn joint_input(i: usize) -> String {
    format!("joint_{}", i + 1)
}

/// The init image's input name.
pub const INIT_INPUT: &str = "init";

/// The inpainting mask's input name.
pub const MASK_INPUT: &str = "mask";

/// The graph of a job on a model set.
pub fn request_graph(
    job: &JobDescription,
    set: &ModelSetRef,
    family: Option<ModelFamily>,
) -> Graph {
    use ids::*;
    let mut g = Graph {
        extra: job.options.clone(),
        ..Default::default()
    };
    let strength = job.init.as_ref().map(|i| i.strength);
    let round_trip = strength == Some(0.0);
    // With a mask the init image is kept at strength 1 too (its unmasked area).
    let init = job
        .init
        .as_ref()
        .filter(|i| (i.strength as f64 <= 0.9999 || i.mask.is_some()) && i.strength > 0.0);
    let mask = init.and_then(|i| i.mask.as_ref());
    let edit = mask.and_then(|m| m.edit.clone());
    // The init latent of the sampler (edit inpainting samples from noise).
    let latent_init = init.filter(|_| edit.is_none());
    let file = |f: &FileRef| lit(f.as_input());

    g.add(Node::new(VAE, "VAELoader").with("vae_name", file(&set.vae)));

    // The decoded latents' source.
    let (decode_from, size) = if round_trip {
        let init = job.init.as_ref().expect("round trip has an init image");
        g.add(Node::new(INIT_LOAD, "LoadImage").with("image", lit(init.input.clone())));
        g.add(
            Node::new(INIT_FIT, "SIFitCover")
                .with("image", link(INIT_LOAD, 0))
                .with("width", lit(job.width))
                .with("height", lit(job.height)),
        );
        g.add(
            Node::new(INIT_ENCODE, "VAEEncode")
                .with("pixels", link(INIT_FIT, 0))
                .with("vae", link(VAE, 0)),
        );
        (INIT_ENCODE, (job.width, job.height))
    } else {
        // Model chain.
        let gguf = set.dit.as_input().ends_with(".gguf");
        g.add(
            Node::new(UNET, if gguf { "UnetLoaderGGUF" } else { "UNETLoader" })
                .with("unet_name", file(&set.dit)),
        );
        if !gguf {
            g.node_mut(UNET)
                .expect("added")
                .inputs
                .insert("weight_dtype".into(), lit("default"));
        }
        let mut model = UNET.to_string();
        for (i, (f, s)) in set.loras.iter().enumerate() {
            let id = (LORA_BASE + i as u32).to_string();
            g.add(
                Node::new(id.clone(), "LoraLoaderModelOnly")
                    .with("model", link(&model, 0))
                    .with("lora_name", file(f))
                    .with("strength_model", lit(*s as f64)),
            );
            model = id;
        }
        if let Some(shift) = job.shift {
            let node = match family {
                Some(ModelFamily::Anima | ModelFamily::Moss) => {
                    Node::new(MODEL_SAMPLING, "ModelSamplingAuraFlow").with("shift", lit(shift))
                }
                _ => Node::new(MODEL_SAMPLING, "ModelSamplingFlux")
                    .with("max_shift", lit(shift))
                    .with("base_shift", lit(shift))
                    .with("width", lit(job.width))
                    .with("height", lit(job.height)),
            };
            g.add(node.with("model", link(&model, 0)));
            model = MODEL_SAMPLING.to_string();
        }
        if let Some(s) = job.uncond_skip.as_ref().filter(|_| !job.unguided()) {
            let layers: Vec<String> = s.layers.iter().map(|l| l.to_string()).collect();
            g.add(
                Node::new(SKIP_LAYER_GUIDANCE, "SkipLayerGuidanceDiTSimple")
                    .with("model", link(&model, 0))
                    .with("double_layers", lit(""))
                    .with("single_layers", lit(layers.join(", ")))
                    .with("start_percent", lit(s.start))
                    .with("end_percent", lit(s.end)),
            );
            model = SKIP_LAYER_GUIDANCE.to_string();
        }
        if let Some(r) = set
            .reference
            .as_ref()
            .filter(|_| job.references.is_some() || edit.is_some())
        {
            g.add(
                Node::new(REF_ADAPTER, "SIReferenceAdapter")
                    .with("model", link(&model, 0))
                    .with("adapter_name", file(&r.adapter))
                    .with("strength", lit(r.strength as f64))
                    .with(
                        "vision_name",
                        lit(r.vision.as_ref().map(FileRef::as_input).unwrap_or_default()),
                    ),
            );
            model = REF_ADAPTER.to_string();
        }
        g.add(
            Node::new(CLIP, "CLIPLoader")
                .with("clip_name", file(&set.te))
                .with(
                    "type",
                    lit(match family {
                        Some(ModelFamily::Anima) => "stable_diffusion",
                        Some(ModelFamily::Moss) => "moss_image",
                        _ => "krea2",
                    }),
                ),
        );

        // Conditioning.
        let mut positive = POSITIVE.to_string();
        if let (Some(recipe), Some(i), Some(m)) = (&edit, init, mask) {
            g.add(Node::new(INIT_LOAD, "LoadImage").with("image", lit(i.input.clone())));
            g.add(
                Node::new(INIT_FIT, "SIFitCover")
                    .with("image", link(INIT_LOAD, 0))
                    .with("width", lit(job.width))
                    .with("height", lit(job.height)),
            );
            g.add(
                Node::new(MASK_LOAD, "LoadImageMask")
                    .with("image", lit(m.input.clone()))
                    .with("channel", lit("red")),
            );
            for (id, blur) in [(MASK_SHARP, 0), (MASK_FIT, m.blur)] {
                g.add(
                    Node::new(id, "SIFitMask")
                        .with("mask", link(MASK_LOAD, 0))
                        .with("width", lit(job.width))
                        .with("height", lit(job.height))
                        .with("blur", lit(blur)),
                );
            }
            g.add(
                Node::new(MASK_FILL, "SIMaskFill")
                    .with("image", link(INIT_FIT, 0))
                    .with("mask", link(MASK_SHARP, 0)),
            );
            g.add(
                Node::new(REF_SET, "SIReferenceSet")
                    .with("recipe", lit(recipe.clone()))
                    .with("image_1", link(MASK_FILL, 0)),
            );
            g.add(
                Node::new(POSITIVE, "SIReferenceEncode")
                    .with("clip", link(CLIP, 0))
                    .with("vae", link(VAE, 0))
                    .with("refs", link(REF_SET, 0))
                    .with("text", lit(job.prompt.clone())),
            );
        } else {
            match &job.references {
                Some(r) => {
                    let mut set_node =
                        Node::new(REF_SET, "SIReferenceSet").with("recipe", lit(r.recipe.clone()));
                    for (i, input) in r.inputs.iter().enumerate() {
                        let id = (REF_LOAD_BASE + i as u32).to_string();
                        g.add(Node::new(id.clone(), "LoadImage").with("image", lit(input.clone())));
                        set_node = set_node.with(&format!("image_{}", i + 1), link(&id, 0));
                        if let Some(Some(c)) = r.crops.get(i) {
                            set_node = set_node.with(
                                &format!("crop_{}", i + 1),
                                lit(format!("{},{},{},{}", c.x, c.y, c.width, c.height)),
                            );
                        }
                    }
                    g.add(set_node);
                    g.add(
                        Node::new(POSITIVE, "SIReferenceEncode")
                            .with("clip", link(CLIP, 0))
                            .with("vae", link(VAE, 0))
                            .with("refs", link(REF_SET, 0))
                            .with("text", lit(job.prompt.clone())),
                    );
                }
                None => {
                    g.add(
                        Node::new(POSITIVE, "CLIPTextEncode")
                            .with("clip", link(CLIP, 0))
                            .with("text", lit(job.prompt.clone())),
                    );
                }
            }
        }
        match job.unguided() {
            true => g.add(
                Node::new(NEGATIVE, "ConditioningZeroOut").with("conditioning", link(POSITIVE, 0)),
            ),
            false => g.add(
                Node::new(NEGATIVE, "CLIPTextEncode")
                    .with("clip", link(CLIP, 0))
                    .with("text", lit(job.negative.clone().unwrap_or_default())),
            ),
        }
        if let Some(j) = job.joint_refs.as_ref().filter(|j| !j.inputs.is_empty()) {
            let mut cond = POSITIVE.to_string();
            for (i, input) in j.inputs.iter().enumerate() {
                let base = JOINT_BASE + i as u32;
                let (load, fit, enc, rl) = (
                    base.to_string(),
                    (base + 10).to_string(),
                    (base + 20).to_string(),
                    (base + 30).to_string(),
                );
                g.add(Node::new(load.clone(), "LoadImage").with("image", lit(input.clone())));
                g.add(
                    Node::new(fit.clone(), "SIFitReference")
                        .with("image", link(&load, 0))
                        .with("max_pixels", lit(j.max_pixels))
                        .with("count", lit(j.inputs.len() as u32)),
                );
                g.add(
                    Node::new(enc.clone(), "VAEEncode")
                        .with("pixels", link(&fit, 0))
                        .with("vae", link(VAE, 0)),
                );
                g.add(
                    Node::new(rl.clone(), "ReferenceLatent")
                        .with("conditioning", link(&cond, 0))
                        .with("latent", link(&enc, 0)),
                );
                cond = rl;
            }
            g.add(
                Node::new(REF_METHOD, "FluxKontextMultiReferenceLatentMethod")
                    .with("conditioning", link(&cond, 0))
                    .with(
                        "reference_latents_method",
                        lit(match j.method {
                            RefMethod::IndexTimestepZero => "index_timestep_zero",
                            RefMethod::Index => "index",
                        }),
                    ),
            );
            positive = REF_METHOD.to_string();
        }

        // The latent input of the first pass.
        let first_size = job
            .multires
            .as_ref()
            .map_or((job.width, job.height), |m| (m.width, m.height));
        let latent = match latent_init {
            Some(i) => {
                g.add(Node::new(INIT_LOAD, "LoadImage").with("image", lit(i.input.clone())));
                g.add(
                    Node::new(INIT_FIT, "SIFitCover")
                        .with("image", link(INIT_LOAD, 0))
                        .with("width", lit(first_size.0))
                        .with("height", lit(first_size.1)),
                );
                g.add(
                    Node::new(INIT_ENCODE, "VAEEncode")
                        .with("pixels", link(INIT_FIT, 0))
                        .with("vae", link(VAE, 0)),
                );
                let mut encoded = INIT_ENCODE;
                if let Some(m) = mask {
                    g.add(
                        Node::new(MASK_LOAD, "LoadImageMask")
                            .with("image", lit(m.input.clone()))
                            .with("channel", lit("red")),
                    );
                    g.add(
                        Node::new(MASK_FIT, "SIFitMask")
                            .with("mask", link(MASK_LOAD, 0))
                            .with("width", lit(first_size.0))
                            .with("height", lit(first_size.1))
                            .with("blur", lit(m.blur)),
                    );
                    g.add(
                        Node::new(NOISE_MASK, "SetLatentNoiseMask")
                            .with("samples", link(INIT_ENCODE, 0))
                            .with("mask", link(MASK_FIT, 0)),
                    );
                    encoded = NOISE_MASK;
                }
                match job.count > 1 {
                    true => {
                        g.add(
                            Node::new(REPEAT_LATENT, "RepeatLatentBatch")
                                .with("samples", link(encoded, 0))
                                .with("amount", lit(job.count)),
                        );
                        REPEAT_LATENT
                    }
                    false => encoded,
                }
            }
            None => {
                g.add(
                    Node::new(
                        LATENT,
                        match family {
                            Some(ModelFamily::Moss) => "EmptyFlux2LatentImage",
                            _ => "EmptySD3LatentImage",
                        },
                    )
                    .with("width", lit(first_size.0))
                    .with("height", lit(first_size.1))
                    .with("batch_size", lit(job.count)),
                );
                LATENT
            }
        };

        let common = |n: Node| {
            n.with("model", link(&model, 0))
                .with("cfg", lit(job.cfg as f64))
                .with("sampler_name", lit(job.sampler.name()))
                .with("scheduler", lit(job.scheduler.name()))
                .with("positive", link(&positive, 0))
                .with("negative", link(NEGATIVE, 0))
        };
        let out = match &job.multires {
            None => {
                g.add(
                    common(Node::new(SAMPLER, "KSampler"))
                        .with("seed", lit(job.seed))
                        .with("steps", lit(job.steps))
                        .with("latent_image", link(latent, 0))
                        .with(
                            "denoise",
                            lit(latent_init.map_or(1.0, |i| i.strength as f64)),
                        ),
                );
                SAMPLER
            }
            Some(m) => {
                // An img2img pair runs the tail of the longer schedule (ComfyUI's denoise).
                let total = match latent_init {
                    Some(i) => super::fuse::denoise_total(job.steps, i.strength),
                    None => job.steps as u64,
                };
                let start = total - job.steps as u64;
                let (leftover, add_noise) = match m.mode {
                    MultiResMode::Renoise => ("disable", "enable"),
                    MultiResMode::Latent => ("enable", "disable"),
                };
                g.add(
                    common(Node::new(SAMPLER, "KSamplerAdvanced"))
                        .with("add_noise", lit("enable"))
                        .with("noise_seed", lit(job.seed))
                        .with("steps", lit(total))
                        .with("latent_image", link(latent, 0))
                        .with("start_at_step", lit(start))
                        .with("end_at_step", lit(start + m.steps as u64))
                        .with("return_with_leftover_noise", lit(leftover)),
                );
                g.add(
                    Node::new(LATENT_UPSCALE, "LatentUpscale")
                        .with("samples", link(SAMPLER, 0))
                        .with(
                            "upscale_method",
                            lit(match m.upscale {
                                LatentUpscale::Bicubic => "bicubic",
                                LatentUpscale::Bilinear => "bilinear",
                            }),
                        )
                        .with("width", lit(job.width))
                        .with("height", lit(job.height))
                        .with("crop", lit("disabled")),
                );
                g.add(
                    common(Node::new(SAMPLER_HIGH, "KSamplerAdvanced"))
                        .with("add_noise", lit(add_noise))
                        .with("noise_seed", lit(job.seed))
                        .with("steps", lit(total))
                        .with("latent_image", link(LATENT_UPSCALE, 0))
                        .with("start_at_step", lit(start + m.steps as u64))
                        .with("end_at_step", lit(10000))
                        .with("return_with_leftover_noise", lit("disable")),
                );
                SAMPLER_HIGH
            }
        };
        (out, (job.width, job.height))
    };

    // Decode, upscale, outputs.
    g.add(
        Node::new(DECODE, "VAEDecode")
            .with("samples", link(decode_from, 0))
            .with("vae", link(VAE, 0)),
    );
    let mut image = DECODE;
    if !round_trip && mask.is_some() {
        // Inpainting: the unmasked area is the init image's pixels, not their VAE round trip.
        g.add(
            Node::new(COMPOSITE, "ImageCompositeMasked")
                .with("destination", link(INIT_FIT, 0))
                .with("source", link(DECODE, 0))
                .with("x", lit(0))
                .with("y", lit(0))
                .with("resize_source", lit(false))
                .with("mask", link(MASK_FIT, 0)),
        );
        image = COMPOSITE;
    }
    if let (Some(u), Some(model)) = (&job.upscale, &set.upscaler) {
        g.add(Node::new(UPSCALE_LOADER, "UpscaleModelLoader").with("model_name", file(model)));
        g.add(
            Node::new(UPSCALE, "ImageUpscaleWithModel")
                .with("upscale_model", link(UPSCALE_LOADER, 0))
                .with("image", link(image, 0)),
        );
        // The exact factor, as a resize folded into the upscale.
        g.add(
            Node::new(UPSCALE_SCALE, "ImageScale")
                .with("image", link(UPSCALE, 0))
                .with("upscale_method", lit("area"))
                .with("width", lit(size.0 * u.factor))
                .with("height", lit(size.1 * u.factor))
                .with("crop", lit("disabled")),
        );
        image = UPSCALE_SCALE;
    }
    if round_trip && job.count > 1 {
        g.add(
            Node::new(REPEAT_IMAGE, "RepeatImageBatch")
                .with("image", link(image, 0))
                .with("amount", lit(job.count)),
        );
        image = REPEAT_IMAGE;
    }
    g.add(
        Node::new(SAVE, "SaveImage")
            .with("images", link(image, 0))
            .with("filename_prefix", lit("semantic-image")),
    );
    g
}

/// The graph with every model file written as its file name only, so that the export is a
/// portable ComfyUI workflow.
pub fn portable(graph: &Graph) -> Graph {
    let mut g = graph.clone();
    for node in g.nodes.values_mut() {
        for key in [
            "unet_name",
            "clip_name",
            "vae_name",
            "lora_name",
            "model_name",
            "adapter_name",
            "vision_name",
        ] {
            if let Some(Input::Literal(serde_json::Value::String(s))) = node.inputs.get_mut(key) {
                *s = FileRef::Name(s.clone()).basename();
            }
        }
    }
    g
}

/// The export of a graph as JSON text.
pub fn export_json(graph: &Graph) -> String {
    serde_json::to_string_pretty(&portable(graph).to_json())
        .unwrap_or_else(|_| json!({}).to_string())
}
