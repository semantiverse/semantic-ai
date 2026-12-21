//! The supported node types (WORKFLOW_GRAPH_PLAN.md §4.2, §5): a subset of ComfyUI's, with
//! Comfy's input names, plus the native `SI*` nodes.

use serde_json::{Value, json};

/// The type of an input or output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    Model,
    Clip,
    Vae,
    Conditioning,
    Latent,
    Image,
    Mask,
    UpscaleModel,
    RefSet,
    Int,
    Float,
    Str,
    Bool,
    /// A combo (string) input with these values supported.
    Enum(&'static [&'static str]),
}

impl Ty {
    /// The ComfyUI type name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Model => "MODEL",
            Self::Clip => "CLIP",
            Self::Vae => "VAE",
            Self::Conditioning => "CONDITIONING",
            Self::Latent => "LATENT",
            Self::Image => "IMAGE",
            Self::Mask => "MASK",
            Self::UpscaleModel => "UPSCALE_MODEL",
            Self::RefSet => "SI_REFSET",
            Self::Int => "INT",
            Self::Float => "FLOAT",
            Self::Str => "STRING",
            Self::Bool => "BOOLEAN",
            Self::Enum(_) => "COMBO",
        }
    }

    /// Whether values of this type flow along links (as opposed to widgets).
    pub fn is_link(self) -> bool {
        matches!(
            self,
            Self::Model
                | Self::Clip
                | Self::Vae
                | Self::Conditioning
                | Self::Latent
                | Self::Image
                | Self::Mask
                | Self::UpscaleModel
                | Self::RefSet
        )
    }

    /// Whether a link of type `from` fits an input of this type.
    pub fn accepts(self, from: Ty) -> bool {
        match (self, from) {
            (Self::Enum(_), Self::Enum(_)) => true,
            (a, b) => a == b,
        }
    }
}

/// A default value of a widget input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Def {
    Int(i64),
    Float(f64),
    Str(&'static str),
    Bool(bool),
}

impl Def {
    pub fn to_json(self) -> Value {
        match self {
            Self::Int(v) => json!(v),
            Self::Float(v) => json!(v),
            Self::Str(v) => json!(v),
            Self::Bool(v) => json!(v),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct InputSpec {
    pub name: &'static str,
    pub ty: Ty,
    pub required: bool,
    pub default: Option<Def>,
}

const fn req(name: &'static str, ty: Ty) -> InputSpec {
    InputSpec {
        name,
        ty,
        required: true,
        default: None,
    }
}

const fn def(name: &'static str, ty: Ty, default: Def) -> InputSpec {
    InputSpec {
        name,
        ty,
        required: true,
        default: Some(default),
    }
}

const fn opt(name: &'static str, ty: Ty) -> InputSpec {
    InputSpec {
        name,
        ty,
        required: false,
        default: None,
    }
}

/// What a node does, for the node list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cat {
    Loader,
    Model,
    Conditioning,
    Latent,
    Sampling,
    Image,
    Reference,
    Output,
}

impl Cat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Loader => "loader",
            Self::Model => "model",
            Self::Conditioning => "conditioning",
            Self::Latent => "latent",
            Self::Sampling => "sampling",
            Self::Image => "image",
            Self::Reference => "reference",
            Self::Output => "output",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NodeSpec {
    pub class: &'static str,
    pub category: Cat,
    pub inputs: &'static [InputSpec],
    pub outputs: &'static [Ty],
    /// `SaveImage` / `PreviewImage`: the graph is pruned to their ancestors.
    pub output_node: bool,
    /// Whether this is one of our `SI*` nodes (not in ComfyUI).
    pub native: bool,
    pub doc: &'static str,
}

impl NodeSpec {
    pub fn input(&self, name: &str) -> Option<&'static InputSpec> {
        self.inputs.iter().find(|i| i.name == name)
    }
}

pub const SAMPLERS: &[&str] = &["er_sde", "euler"];
pub const SCHEDULERS: &[&str] = &["normal", "simple", "beta"];
pub const LATENT_UPSCALE: &[&str] = &["bicubic", "bilinear"];
pub const IMAGE_UPSCALE: &[&str] = &["nearest-exact", "bilinear", "area", "bicubic", "lanczos"];
pub const CROP: &[&str] = &["disabled", "center"];
pub const ENABLE: &[&str] = &["enable", "disable"];
pub const DISABLE: &[&str] = &["disable", "enable"];
pub const REF_METHODS: &[&str] = &["index_timestep_zero", "index"];
pub const RECIPES: &[&str] = &["reid-r32", "inpaint-edit"];

const fn node(
    class: &'static str,
    category: Cat,
    inputs: &'static [InputSpec],
    outputs: &'static [Ty],
    doc: &'static str,
) -> NodeSpec {
    NodeSpec {
        class,
        category,
        inputs,
        outputs,
        output_node: false,
        native: false,
        doc,
    }
}

const fn native(
    class: &'static str,
    category: Cat,
    inputs: &'static [InputSpec],
    outputs: &'static [Ty],
    doc: &'static str,
) -> NodeSpec {
    NodeSpec {
        native: true,
        ..node(class, category, inputs, outputs, doc)
    }
}

const fn output(class: &'static str, inputs: &'static [InputSpec], doc: &'static str) -> NodeSpec {
    NodeSpec {
        output_node: true,
        ..node(class, Cat::Output, inputs, &[], doc)
    }
}

use Ty::*;

/// The supported nodes, sorted by class name (byte order) for [`lookup`].
pub static NODES: &[NodeSpec] = &[
    node(
        "CLIPLoader",
        Cat::Loader,
        &[
            req("clip_name", Str),
            def("type", Str, Def::Str("krea2")),
            opt("device", Str),
        ],
        &[Clip],
        "The text encoder. Its family is detected from the file and must match the diffusion \
         model; `type` is not interpreted.",
    ),
    node(
        "CLIPLoaderGGUF",
        Cat::Loader,
        &[req("clip_name", Str), def("type", Str, Def::Str("krea2"))],
        &[Clip],
        "A GGUF text encoder (ComfyUI-GGUF); as CLIPLoader.",
    ),
    node(
        "CLIPTextEncode",
        Cat::Conditioning,
        &[req("clip", Clip), req("text", Str)],
        &[Conditioning],
        "A prompt. A sampler's positive and negative prompts are encoded with one text \
         encoder load.",
    ),
    node(
        "ConditioningZeroOut",
        Cat::Conditioning,
        &[req("conditioning", Conditioning)],
        &[Conditioning],
        "Only as the unused negative of a sampler at cfg 1.",
    ),
    node(
        "EmptyFlux2LatentImage",
        Cat::Latent,
        &[
            def("width", Int, Def::Int(1024)),
            def("height", Int, Def::Int(1024)),
            def("batch_size", Int, Def::Int(1)),
        ],
        &[Latent],
        "As EmptySD3LatentImage (MOSS-Image's latent; the latent shape follows the model).",
    ),
    node(
        "EmptyLatentImage",
        Cat::Latent,
        &[
            def("width", Int, Def::Int(1024)),
            def("height", Int, Def::Int(1024)),
            def("batch_size", Int, Def::Int(1)),
        ],
        &[Latent],
        "As EmptySD3LatentImage.",
    ),
    node(
        "EmptySD3LatentImage",
        Cat::Latent,
        &[
            def("width", Int, Def::Int(1024)),
            def("height", Int, Def::Int(1024)),
            def("batch_size", Int, Def::Int(1)),
        ],
        &[Latent],
        "txt2img: `batch_size` images with seeds seed, seed+1, …; sizes are multiples of 16.",
    ),
    node(
        "FluxKontextMultiReferenceLatentMethod",
        Cat::Conditioning,
        &[
            req("conditioning", Conditioning),
            def(
                "reference_latents_method",
                Enum(REF_METHODS),
                Def::Str("index_timestep_zero"),
            ),
        ],
        &[Conditioning],
        "Wraps TextEncodeKrea2OstrisEdit or ReferenceLatent; selects how reference latents \
         enter the denoiser.",
    ),
    node(
        "ImageCompositeMasked",
        Cat::Image,
        &[
            req("destination", Image),
            req("source", Image),
            def("x", Int, Def::Int(0)),
            def("y", Int, Def::Int(0)),
            def("resize_source", Bool, Def::Bool(false)),
            opt("mask", Mask),
        ],
        &[Image],
        "Inpainting: pastes the decoded image (source) into the init image (destination) \
         through the mask, after the final VAEDecode, so that the unmasked area is the init \
         image's pixels. x and y must be 0, resize_source false.",
    ),
    node(
        "ImageScale",
        Cat::Image,
        &[
            req("image", Image),
            def("upscale_method", Enum(IMAGE_UPSCALE), Def::Str("lanczos")),
            def("width", Int, Def::Int(512)),
            def("height", Int, Def::Int(512)),
            def("crop", Enum(CROP), Def::Str("disabled")),
        ],
        &[Image],
        "CPU resize, on inputs and outputs (our resize: pixels may differ slightly from \
         ComfyUI's). After an upscale model, folded into its factor.",
    ),
    node(
        "ImageScaleBy",
        Cat::Image,
        &[
            req("image", Image),
            def("upscale_method", Enum(IMAGE_UPSCALE), Def::Str("lanczos")),
            def("scale_by", Float, Def::Float(1.0)),
        ],
        &[Image],
        "CPU resize by a factor. After an upscale model, folded into its factor.",
    ),
    node(
        "ImageScaleToTotalPixels",
        Cat::Image,
        &[
            req("image", Image),
            def("upscale_method", Enum(IMAGE_UPSCALE), Def::Str("lanczos")),
            def("megapixels", Float, Def::Float(1.0)),
            def("resolution_steps", Int, Def::Int(1)),
        ],
        &[Image],
        "CPU resize to a pixel count.",
    ),
    node(
        "ImageUpscaleWithModel",
        Cat::Image,
        &[req("upscale_model", UpscaleModel), req("image", Image)],
        &[Image],
        "GAN super-resolution after the final decode.",
    ),
    node(
        "KSampler",
        Cat::Sampling,
        &[
            req("model", Model),
            def("seed", Int, Def::Int(0)),
            def("steps", Int, Def::Int(20)),
            def("cfg", Float, Def::Float(8.0)),
            req("sampler_name", Enum(SAMPLERS)),
            req("scheduler", Enum(SCHEDULERS)),
            req("positive", Conditioning),
            req("negative", Conditioning),
            req("latent_image", Latent),
            def("denoise", Float, Def::Float(1.0)),
        ],
        &[Latent],
        "txt2img from an empty latent, or img2img (denoise in (0, 1]) from VAEEncode.",
    ),
    node(
        "KSamplerAdvanced",
        Cat::Sampling,
        &[
            req("model", Model),
            def("add_noise", Enum(ENABLE), Def::Str("enable")),
            def("noise_seed", Int, Def::Int(0)),
            def("steps", Int, Def::Int(20)),
            def("cfg", Float, Def::Float(8.0)),
            req("sampler_name", Enum(SAMPLERS)),
            req("scheduler", Enum(SCHEDULERS)),
            req("positive", Conditioning),
            req("negative", Conditioning),
            req("latent_image", Latent),
            def("start_at_step", Int, Def::Int(0)),
            def("end_at_step", Int, Def::Int(10000)),
            def(
                "return_with_leftover_noise",
                Enum(DISABLE),
                Def::Str("disable"),
            ),
        ],
        &[Latent],
        "The full schedule, or a multi-resolution pair: A(end k) → LatentUpscale → B(start k).",
    ),
    node(
        "Krea2OstrisEditModelPatch",
        Cat::Model,
        &[req("model", Model), opt("kv_cache", Bool)],
        &[Model],
        "ReID oracle chain only (the reference K/V is always isolated and cached).",
    ),
    node(
        "LatentUpscale",
        Cat::Latent,
        &[
            req("samples", Latent),
            def("upscale_method", Enum(LATENT_UPSCALE), Def::Str("bicubic")),
            def("width", Int, Def::Int(1024)),
            def("height", Int, Def::Int(1024)),
            def("crop", Enum(&["disabled"]), Def::Str("disabled")),
        ],
        &[Latent],
        "Only between the two samplers of a multi-resolution pair.",
    ),
    node(
        "LatentUpscaleBy",
        Cat::Latent,
        &[
            req("samples", Latent),
            def("upscale_method", Enum(LATENT_UPSCALE), Def::Str("bicubic")),
            def("scale_by", Float, Def::Float(1.5)),
        ],
        &[Latent],
        "As LatentUpscale; the size is rounded to multiples of 16.",
    ),
    node(
        "LoadImage",
        Cat::Image,
        &[req("image", Str), opt("upload", Str)],
        &[Image, Mask],
        "An image attached to the request (or from --input-dir), by name; never a server \
         path. The mask output is not supported: use LoadImageMask.",
    ),
    node(
        "LoadImageMask",
        Cat::Image,
        &[
            req("image", Str),
            def(
                "channel",
                Enum(&["alpha", "red", "green", "blue"]),
                Def::Str("alpha"),
            ),
            opt("upload", Str),
        ],
        &[Mask],
        "A mask attached to the request, by name (1 = repaint). alpha: 1 - alpha, as ComfyUI; \
         a color channel: its value. Only into SIFitMask.",
    ),
    node(
        "LoraLoader",
        Cat::Model,
        &[
            req("model", Model),
            req("clip", Clip),
            req("lora_name", Str),
            def("strength_model", Float, Def::Float(1.0)),
            def("strength_clip", Float, Def::Float(1.0)),
        ],
        &[Model, Clip],
        "As LoraLoaderModelOnly; strength_clip must be 0.",
    ),
    node(
        "LoraLoaderModelOnly",
        Cat::Model,
        &[
            req("model", Model),
            req("lora_name", Str),
            def("strength_model", Float, Def::Float(1.0)),
        ],
        &[Model],
        "Merged into the diffusion model at load, in chain order; strength 0 is dropped. The \
         ReID adapter becomes the unmerged reference adapter.",
    ),
    node(
        "ModelSamplingAuraFlow",
        Cat::Model,
        &[
            req("model", Model),
            def("shift", Float, Def::Float(1.73)),
            opt("sampling", Str),
        ],
        &[Model],
        "The time shift of linear-shift families (Anima).",
    ),
    node(
        "ModelSamplingFlux",
        Cat::Model,
        &[
            req("model", Model),
            def("max_shift", Float, Def::Float(1.15)),
            def("base_shift", Float, Def::Float(0.5)),
            def("width", Int, Def::Int(1024)),
            def("height", Int, Def::Int(1024)),
        ],
        &[Model],
        "Krea 2: mu = (w·h/256)·m + b with m = (max−base)/3840, b = base − 256·m.",
    ),
    output(
        "PreviewImage",
        &[req("images", Image)],
        "An output; on a non-final image it is dropped with a warning.",
    ),
    node(
        "ReferenceLatent",
        Cat::Conditioning,
        &[req("conditioning", Conditioning), opt("latent", Latent)],
        &[Conditioning],
        "Joint reference latents (experimental_ref_latents).",
    ),
    node(
        "RepeatImageBatch",
        Cat::Image,
        &[req("image", Image), def("amount", Int, Def::Int(1))],
        &[Image],
        "Repeats the final image (a VAE round trip of `amount` images).",
    ),
    node(
        "RepeatLatentBatch",
        Cat::Latent,
        &[req("samples", Latent), def("amount", Int, Def::Int(1))],
        &[Latent],
        "img2img: `amount` images from one init image, with seeds seed, seed+1, …",
    ),
    native(
        "SIFitCover",
        Cat::Image,
        &[req("image", Image), req("width", Int), req("height", Int)],
        &[Image],
        "Center-crop to the aspect, box-filter by an integer factor, then bicubic (init \
         images).",
    ),
    native(
        "SIFitMask",
        Cat::Image,
        &[
            req("mask", Mask),
            req("width", Int),
            req("height", Int),
            def("blur", Int, Def::Int(0)),
        ],
        &[Mask],
        "An inpainting mask fit like SIFitCover (the same center crop), then blurred by `blur` \
         pixels (a soft edge for the composite).",
    ),
    native(
        "SIFitReference",
        Cat::Image,
        &[
            req("image", Image),
            def("max_pixels", Int, Def::Int(1024 * 1024)),
            def("count", Int, Def::Int(1)),
        ],
        &[Image],
        "A joint reference latent's image: its own size scaled down to max_pixels / count, \
         then fit-covered.",
    ),
    native(
        "SIMaskFill",
        Cat::Image,
        &[req("image", Image), req("mask", Mask)],
        &[Image],
        "The image with its masked area (mask at least 0.5) painted black: the input of the \
         Krea 2 inpaint edit LoRA. The mask (an SIFitMask) must have the image's size.",
    ),
    native(
        "SIReferenceAdapter",
        Cat::Reference,
        &[
            req("model", Model),
            req("adapter_name", Str),
            def("strength", Float, Def::Float(1.0)),
            req("vision_name", Str),
        ],
        &[Model],
        "Attaches a reference recipe's adapter unmerged and names its vision tower.",
    ),
    native(
        "SIReferenceEncode",
        Cat::Reference,
        &[
            req("clip", Clip),
            req("vae", Vae),
            req("refs", RefSet),
            req("text", Str),
        ],
        &[Conditioning],
        "A prompt grounded on the reference views, plus their isolated K/V for the sampler.",
    ),
    native(
        "SIReferenceSet",
        Cat::Reference,
        &[
            def("recipe", Enum(RECIPES), Def::Str("reid-r32")),
            req("image_1", Image),
            opt("image_2", Image),
            opt("image_3", Image),
            opt("crop_1", Str),
            opt("crop_2", Str),
            opt("crop_3", Str),
        ],
        &[RefSet],
        "The ordered reference views of one character (crop_i: \"x,y,w,h\").",
    ),
    output(
        "SaveImage",
        &[
            req("images", Image),
            def("filename_prefix", Str, Def::Str("ComfyUI")),
        ],
        "An output.",
    ),
    node(
        "SetLatentNoiseMask",
        Cat::Latent,
        &[req("samples", Latent), req("mask", Mask)],
        &[Latent],
        "Inpainting: the sampler regenerates only the masked area of the init latent \
         (VAEEncode), the rest is kept at every step.",
    ),
    node(
        "SkipLayerGuidanceDiTSimple",
        Cat::Model,
        &[
            req("model", Model),
            def("double_layers", Str, Def::Str("7, 8, 9")),
            def("single_layers", Str, Def::Str("7, 8, 9")),
            def("start_percent", Float, Def::Float(0.0)),
            def("end_percent", Float, Def::Float(1.0)),
        ],
        &[Model],
        "Skip-layer guidance on the negative branch (MOSS-Image only): the unconditional pass \
         skips the `single_layers` blocks between start and end percent of the sampling. \
         `double_layers` must be empty.",
    ),
    node(
        "TextEncodeKrea2OstrisEdit",
        Cat::Reference,
        &[
            req("clip", Clip),
            req("vae", Vae),
            req("image", Image),
            req("prompt", Str),
        ],
        &[Conditioning],
        "ReID oracle chain only (ComfyUI's tap convention; results differ slightly).",
    ),
    node(
        "UNETLoader",
        Cat::Loader,
        &[
            req("unet_name", Str),
            def("weight_dtype", Str, Def::Str("default")),
        ],
        &[Model],
        "The diffusion model (Krea 2 or Anima); weight_dtype is ignored.",
    ),
    node(
        "UnetLoaderGGUF",
        Cat::Loader,
        &[req("unet_name", Str)],
        &[Model],
        "A GGUF diffusion model (ComfyUI-GGUF).",
    ),
    node(
        "UpscaleModelLoader",
        Cat::Loader,
        &[req("model_name", Str)],
        &[UpscaleModel],
        "A Real-ESRGAN upscaler (RRDBNet or SRVGGNetCompact).",
    ),
    node(
        "VAEDecode",
        Cat::Latent,
        &[req("samples", Latent), req("vae", Vae)],
        &[Image],
        "Decodes the final latent.",
    ),
    node(
        "VAEDecodeTiled",
        Cat::Latent,
        &[
            req("samples", Latent),
            req("vae", Vae),
            def("tile_size", Int, Def::Int(512)),
            def("overlap", Int, Def::Int(64)),
            opt("temporal_size", Int),
            opt("temporal_overlap", Int),
        ],
        &[Image],
        "As VAEDecode; the tiling is the server's (--vae-tile).",
    ),
    node(
        "VAEEncode",
        Cat::Latent,
        &[req("pixels", Image), req("vae", Vae)],
        &[Latent],
        "An init image (img2img), a VAE round trip, or a ReferenceLatent input.",
    ),
    node(
        "VAELoader",
        Cat::Loader,
        &[req("vae_name", Str)],
        &[Vae],
        "The Wan 2.1 / Qwen-Image VAE.",
    ),
];

/// The spec of a class.
pub fn lookup(class: &str) -> Option<&'static NodeSpec> {
    NODES
        .binary_search_by(|n| n.class.cmp(class))
        .ok()
        .map(|i| &NODES[i])
}

/// A hint for a well-known unsupported class.
pub fn unsupported_hint(class: &str) -> Option<&'static str> {
    let c = class;
    Some(
        if c == "CheckpointLoaderSimple" || c.starts_with("CheckpointLoader") {
            "use separate loaders (UNETLoader, CLIPLoader, VAELoader)"
        } else if c.starts_with("SamplerCustom") || c == "KSamplerSelect" || c == "BasicScheduler" {
            "use KSampler"
        } else if c.contains("UpscaleModel") || c.contains("Upscaler") || c.contains("ESRGAN") {
            "use UpscaleModelLoader + ImageUpscaleWithModel after VAEDecode"
        } else if c.contains("QwenImageEdit") || c.contains("Kontext") {
            "use a reference mode"
        } else if c.contains("ControlNet") || c.contains("IPAdapter") {
            "ControlNet and IPAdapter are not supported"
        } else if c.contains("Mask") || c.contains("Inpaint") {
            "inpainting: LoadImageMask → SIFitMask → SetLatentNoiseMask on the VAEEncode latent, \
             and ImageCompositeMasked after VAEDecode"
        } else {
            return None;
        },
    )
}

/// The node list as served by `GET /v1/workflows/nodes`.
pub fn nodes_json() -> Value {
    let nodes: Vec<Value> = NODES
        .iter()
        .map(|n| {
            let inputs: Vec<Value> = n
                .inputs
                .iter()
                .map(|i| {
                    let mut v = json!({
                        "name": i.name,
                        "type": i.ty.name(),
                        "required": i.required,
                    });
                    if let Ty::Enum(values) = i.ty {
                        v["values"] = json!(values);
                    }
                    if let Some(d) = i.default {
                        v["default"] = d.to_json();
                    }
                    v
                })
                .collect();
            json!({
                "class": n.class,
                "category": n.category.name(),
                "native": n.native,
                "output_node": n.output_node,
                "inputs": inputs,
                "outputs": n.outputs.iter().map(|t| t.name()).collect::<Vec<_>>(),
                "doc": n.doc,
            })
        })
        .collect();
    json!({ "nodes": nodes })
}
