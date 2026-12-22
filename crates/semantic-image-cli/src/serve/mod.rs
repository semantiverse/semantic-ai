//! `semantic-image serve`: an OpenAI Images API compatible server (plan §14, §15).
//!
//! - `POST /v1/images/generations` (JSON): `prompt`, `model` (a preset name), `n`, `size`
//!   (`WxH` or `auto`), `quality` (`auto`, `low`/`medium`/`standard` → `fast`, `high`/`hd` →
//!   `quality`), `response_format` (`b64_json`, default, or `url`), `output_format` (`png`).
//!   Extensions: `seed`, `steps`, `cfg`, `negative_prompt`, `eval_last_step` (bool: evaluate
//!   the model at the last step like ComfyUI instead of skipping it), `cache` (step-caching
//!   threshold, e.g. 0.1; off by default), `cache_warmup`, `cache_max_consecutive`, `cfg_until`
//!   (guide only the first fraction of the steps, e.g. 0.5), `upscale` (`none`, `2x` or `4x`:
//!   a Real-ESRGAN pass after decoding; `size` stays the generated size, the image is
//!   `factor` times larger) with `upscale_model` (a catalog upscaler id, default per factor;
//!   downloaded within the first job that needs it).
//! - `POST /v1/images/edits` (multipart, as the OpenAI clients send it): `image` or repeated
//!   `image[]`, `prompt` and the fields above. With a reference mode (`krea2turbo-reference`)
//!   or `image_mode=reference` (on a model that has a reference mode) the images are
//!   reference images of a character, in order (up to the mode's maximum). Otherwise one image
//!   is the init image (img2img) with `strength` (extension, default [`DEFAULT_STRENGTH`]).
//!   With `mask` (inpainting) only the masked area is regenerated and the rest of the image is
//!   kept pixel for pixel: transparent pixels of the mask (alpha 0, as OpenAI's), or white ones
//!   of an opaque mask, are repainted; the strength then defaults to
//!   [`DEFAULT_INPAINT_STRENGTH`], and `mask_blur` (extension, pixels, default
//!   [`semantic_image_local::DEFAULT_MASK_BLUR`]) softens the seam. On a model with an
//!   inpainting mode (`krea2turbo-inpaint`: the Krea 2 inpaint edit LoRA, far better at adding
//!   or replacing objects) a masked edit runs that mode, which ignores the strength;
//!   `inpaint=mask` (extension) keeps the chosen mode's masked sampling instead. Inpainting
//!   keeps the image's own size (`size` does not apply) and pastes the result into the
//!   original; `inpaint_area=mask` (extension) generates only a region around the mask: as
//!   much of the image as the model's native resolution holds at 1:1, for context (more
//!   detail for small areas of large images).
//! - `GET /v1/models`, `GET /v1/models/{id}`: the served presets.
//! - `GET /v1/images/{file}`: images of `response_format=url`, held in memory only (random
//!   128-bit ids, no key needed; expire after a TTL, LRU-evicted beyond a size cap, then 404).
//!
//! The server writes nothing to disk: uploads are parsed and decoded in memory, results are
//! returned inline or from the in-memory store.
//!
//! One worker thread owns the pipelines and runs one job at a time from a bounded queue; a
//! full queue answers 429 before the request body is read. A request whose client disconnects is cancelled. With an API key,
//! `/v1` requests need `Authorization: Bearer <key>`.

mod eta;
pub mod registry;
pub mod store;
mod ui;
pub mod worker;
pub mod workflows;

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, Multipart, Path as UrlPath, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine;
use semantic_image_local::{
    CancelToken, Error as PipelineError, GenerateRequest, InitImage, LatentUpscale, MultiRes,
    MultiResMode, RgbImage,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::presets::Preset;
use worker::{Job, Stats};

/// Prompt characters allowed per token of the text encoder's limit: a cheap guard before
/// tokenizing (real prompts average ~4 characters per token; at the default limit this is
/// 800k characters).
pub const PROMPT_CHARS_PER_TOKEN: usize = 8;

/// The img2img strength of `/v1/images/edits` when the request gives none.
pub const DEFAULT_STRENGTH: f32 = 0.6;

/// The strength of an inpainting request (with a mask) when it gives none: the masked area
/// from pure noise.
pub const DEFAULT_INPAINT_STRENGTH: f32 = 1.0;

/// The longest side of an upscaled image.
pub const MAX_UPSCALED_SIDE: u32 = 4096;

/// A preset the server can run.
#[derive(Debug, Clone, Copy)]
#[cfg(test)]
pub struct ServedPreset {
    pub preset: &'static Preset,
    /// The index of its model files among the distinct model sets (the worker's pipelines).
    pub model_set: usize,
}

/// Server settings.
#[derive(Debug, Clone)]
pub struct ServeConfig {
    /// The served presets and their state; the first is the default.
    pub registry: Arc<registry::Registry>,
    pub api_key: Option<String>,
    /// The base of image URLs; by default `http://<Host header>`.
    pub public_url: Option<String>,
    pub max_n: u32,
    /// The largest width or height of a generated image.
    pub max_side: u32,
    /// The largest request body of `/v1/images/edits`.
    pub max_upload_bytes: usize,
    /// The largest input image, in pixels.
    pub max_input_pixels: u64,
    /// The text encoder's prompt limit in tokens (it refuses longer prompts); prompts over
    /// [`PROMPT_CHARS_PER_TOKEN`] times this many characters are refused before queueing.
    pub max_prompt_tokens: usize,
    /// The in-memory store of `response_format=url` images.
    pub url_store: store::StoreLimits,
    /// The models directory, whose `Loras/` the `lora` request field names files in; without
    /// it requests cannot add LoRAs.
    pub models_dir: Option<std::path::PathBuf>,
    /// The pipelines' reference-image cache, for `/health`.
    pub reference_cache: Option<Arc<semantic_image_local::RefCache>>,
    /// Whether user workflows run (`serve --workflows`).
    pub workflows: workflows::WorkflowsMode,
    /// The workflow presets of the models directory (`wf-*`).
    pub workflow_presets: Vec<crate::workflow::WorkflowPreset>,
}

impl ServeConfig {
    /// A server whose presets are all ready with the given model sets.
    #[cfg(test)]
    pub fn new(presets: Vec<ServedPreset>) -> Self {
        let registry = registry::Registry::new(presets.iter().map(|p| p.preset).collect());
        for (i, p) in presets.iter().enumerate() {
            registry.set_state(
                i,
                registry::PresetState::Ready {
                    model_set: p.model_set,
                    dit: p.preset.dit.local_names[0].to_string(),
                },
            );
        }
        Self::with_registry(Arc::new(registry))
    }

    pub fn with_registry(registry: Arc<registry::Registry>) -> Self {
        Self {
            registry,
            api_key: None,
            public_url: None,
            max_n: 4,
            max_side: 2048,
            max_upload_bytes: 64 << 20,
            max_input_pixels: 50 << 20,
            url_store: store::StoreLimits::default(),
            max_prompt_tokens: semantic_image_local::te::krea2::DEFAULT_MAX_PROMPT_TOKENS,
            models_dir: None,
            reference_cache: None,
            workflows: Default::default(),
            workflow_presets: Vec::new(),
        }
    }
}

struct AppState {
    cfg: ServeConfig,
    jobs: mpsc::Sender<Job>,
    queue_capacity: usize,
    stats: Arc<Stats>,
    images: store::ImageStore,
    /// The last job ticket handed out (see [`Stats::serving`]).
    next_ticket: std::sync::atomic::AtomicU64,
    /// Phase durations measured by this process, for progress estimates (memory only).
    timings: eta::Timings,
}

/// The router, with jobs going to `jobs` (see [`worker::spawn`]).
pub fn router(
    cfg: ServeConfig,
    jobs: mpsc::Sender<Job>,
    queue_capacity: usize,
    stats: Arc<Stats>,
) -> Router {
    let max_upload = cfg.max_upload_bytes;
    let url_store = cfg.url_store;
    // Room for the longest prompt allowed (4 bytes per character at worst) plus the rest.
    let json_limit = (1 << 20) + cfg.max_prompt_tokens * PROMPT_CHARS_PER_TOKEN * 4;
    let state = Arc::new(AppState {
        cfg,
        jobs,
        queue_capacity,
        stats,
        images: store::ImageStore::new(url_store),
        next_ticket: Default::default(),
        timings: Default::default(),
    });
    let api = Router::new()
        .route(
            "/v1/images/generations",
            post(generations).layer(DefaultBodyLimit::max(json_limit)),
        )
        .route(
            "/v1/images/edits",
            post(edits).layer(DefaultBodyLimit::max(max_upload)),
        )
        .route("/v1/models", get(list_models))
        .route("/v1/workflows/nodes", get(workflows::nodes))
        .route(
            "/v1/workflows/validate",
            post(workflows::validate).layer(DefaultBodyLimit::max(max_upload)),
        )
        .route(
            "/v1/workflows/run",
            post(workflows::run_workflow).layer(DefaultBodyLimit::max(max_upload)),
        )
        .route("/v1/presets/{id}/workflow", get(workflows::preset_workflow))
        .route("/v1/models/{id}", get(get_model))
        .route(
            "/v1/ui/generate",
            // An init image travels base64-encoded (4/3 of its size).
            post(ui::generate).layer(DefaultBodyLimit::max(json_limit + max_upload / 3 * 4 + 4)),
        )
        .layer(middleware::from_fn_with_state(state.clone(), auth));
    Router::new()
        .merge(api)
        .route("/v1/images/{file}", get(image_file))
        .route("/health", get(health))
        .route("/", get(ui::index))
        .route("/ui/style.css", get(ui::style))
        .route("/ui/app.js", get(ui::script))
        .route("/v1/ui/config", get(ui::config))
        .fallback(|| async { ApiError::new(StatusCode::NOT_FOUND, "unknown endpoint") })
        .layer(middleware::from_fn(no_store))
        .with_state(state)
}

/// An OpenAI-style error response.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    message: String,
    kind: &'static str,
    param: Option<&'static str>,
    code: Option<&'static str>,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        let kind = match status.as_u16() {
            429 => "requests",
            500.. => "server_error",
            _ => "invalid_request_error",
        };
        Self {
            status,
            message: message.into(),
            kind,
            param: None,
            code: None,
        }
    }

    fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            param: Some(param),
            ..Self::new(StatusCode::BAD_REQUEST, message)
        }
    }

    fn code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }});
        (self.status, axum::Json(body)).into_response()
    }
}

impl From<PipelineError> for ApiError {
    fn from(e: PipelineError) -> Self {
        match e {
            PipelineError::InvalidInput(m) => Self::new(StatusCode::BAD_REQUEST, m),
            PipelineError::Unsupported(m) => {
                Self::new(StatusCode::BAD_REQUEST, format!("unsupported: {m}")).code("unsupported")
            }
            PipelineError::Cancelled => Self::new(StatusCode::SERVICE_UNAVAILABLE, "cancelled"),
            e @ PipelineError::OutOfMemory(_) => {
                Self::new(StatusCode::SERVICE_UNAVAILABLE, e.to_string())
                    .code("insufficient_memory")
            }
            e => Self::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    }
}

/// Responses that may carry generated images or prompts must not be stored by the browser
/// (or a proxy): everything except the static UI assets.
async fn no_store(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let mut resp = next.run(req).await;
    if path != "/" && !path.starts_with("/ui/") {
        let h = resp.headers_mut();
        h.insert(
            header::CACHE_CONTROL,
            header::HeaderValue::from_static("no-store, no-transform"),
        );
        h.insert(header::PRAGMA, header::HeaderValue::from_static("no-cache"));
    }
    resp
}

async fn auth(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if let Some(key) = &state.cfg.api_key {
        let given = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .unwrap_or("");
        // Constant time in the key length.
        let equal = given.len() == key.len()
            && given
                .bytes()
                .zip(key.bytes())
                .fold(0u8, |acc, (a, b)| acc | (a ^ b))
                == 0;
        if !equal {
            return ApiError::new(StatusCode::UNAUTHORIZED, "invalid or missing API key")
                .code("invalid_api_key")
                .into_response();
        }
    }
    next.run(req).await
}

async fn list_models(State(state): State<Arc<AppState>>) -> axum::Json<Value> {
    let reg = &state.cfg.registry;
    let mut data: Vec<_> = (0..reg.len()).map(|i| reg.model_json(i)).collect();
    data.extend(workflows::models_json(&state.cfg.workflow_presets));
    axum::Json(json!({"object": "list", "data": data}))
}

async fn get_model(
    State(state): State<Arc<AppState>>,
    UrlPath(id): UrlPath<String>,
) -> Result<axum::Json<Value>, ApiError> {
    let i = select_preset(&state.cfg, Some(&id), None)?;
    Ok(axum::Json(state.cfg.registry.model_json(i)))
}

/// The request parameters shared by both endpoints.
#[derive(Debug, Default, Deserialize)]
struct Params {
    prompt: Option<String>,
    model: Option<String>,
    n: Option<u32>,
    size: Option<String>,
    quality: Option<String>,
    response_format: Option<String>,
    output_format: Option<String>,
    // Extensions.
    seed: Option<u64>,
    steps: Option<u32>,
    cfg: Option<f32>,
    negative_prompt: Option<String>,
    eval_last_step: Option<bool>,
    cache: Option<f32>,
    cfg_until: Option<f32>,
    cache_warmup: Option<usize>,
    cache_max_consecutive: Option<usize>,
    sampler: Option<String>,
    scheduler: Option<String>,
    /// The web UI's live step previews (`/v1/ui/generate` only).
    preview: Option<bool>,
    /// LoRAs merged into the preset's model (Anima): `name[:strength]`, comma-separated,
    /// file names in the models directory's `Loras/`.
    lora: Option<String>,
    // Edits only: `init` (img2img, the default for a single image) or `reference`.
    image_mode: Option<String>,
    /// Inpainting (with a mask): `edit` (the model's inpainting mode, the default when it
    /// has one) or `mask` (masked sampling with the chosen mode).
    inpaint: Option<String>,
    /// Inpainting: `image` (the whole image at its own size, the default) or `mask` (the
    /// largest region around the mask at the model's native resolution, 1:1, pasted back).
    inpaint_area: Option<String>,
    strength: Option<f32>,
    /// Inpainting: the blur of the mask's edge in pixels.
    mask_blur: Option<u32>,
    /// `none`, `2x` or `4x` (a number is accepted too).
    #[serde(default, deserialize_with = "string_or_number")]
    upscale: Option<String>,
    /// A catalog upscaler id (`realesrgan-x2plus`, ...); default per factor.
    upscale_model: Option<String>,
}

/// A string field that may also be sent as a JSON number (`"upscale": 2`).
fn string_or_number<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    Ok(match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s),
        Some(Value::Number(n)) => Some(n.to_string()),
        Some(v) => {
            return Err(serde::de::Error::custom(format!(
                "expected a string or a number, got {v}"
            )));
        }
    })
}

impl Params {
    /// Sets a field from a multipart text value.
    fn set(&mut self, name: &str, value: String) -> Result<(), ApiError> {
        fn num<T: std::str::FromStr>(name: &'static str, v: &str) -> Result<T, ApiError> {
            v.trim()
                .parse()
                .map_err(|_| ApiError::invalid(name, format!("invalid {name} {v:?}")))
        }
        match name {
            "prompt" => self.prompt = Some(value),
            "model" => self.model = Some(value),
            "n" => self.n = Some(num("n", &value)?),
            "size" => self.size = Some(value),
            "quality" => self.quality = Some(value),
            "response_format" => self.response_format = Some(value),
            "output_format" => self.output_format = Some(value),
            "seed" => self.seed = Some(num("seed", &value)?),
            "steps" => self.steps = Some(num("steps", &value)?),
            "cfg" => self.cfg = Some(num("cfg", &value)?),
            "negative_prompt" => self.negative_prompt = Some(value),
            "eval_last_step" => self.eval_last_step = Some(num("eval_last_step", &value)?),
            "cache" => self.cache = Some(num("cache", &value)?),
            "cfg_until" => self.cfg_until = Some(num("cfg_until", &value)?),
            "cache_warmup" => self.cache_warmup = Some(num("cache_warmup", &value)?),
            "sampler" => self.sampler = Some(value),
            "scheduler" => self.scheduler = Some(value),
            "cache_max_consecutive" => {
                self.cache_max_consecutive = Some(num("cache_max_consecutive", &value)?)
            }
            "image_mode" => self.image_mode = Some(value),
            "inpaint" => self.inpaint = Some(value),
            "inpaint_area" => self.inpaint_area = Some(value),
            "lora" => self.lora = Some(value),
            "strength" => self.strength = Some(num("strength", &value)?),
            "mask_blur" => self.mask_blur = Some(num("mask_blur", &value)?),
            "upscale" => self.upscale = Some(value),
            "upscale_model" => self.upscale_model = Some(value),
            // OpenAI fields without an equivalent here (user, style, background, moderation,
            // output_compression, input_fidelity, partial_images, stream, ...).
            _ => tracing::debug!("ignoring field {name}"),
        }
        Ok(())
    }
}

/// The preset for `model` or, without one, for `quality`. A model requested by ID is never
/// substituted.
fn select_preset(
    cfg: &ServeConfig,
    model: Option<&str>,
    quality: Option<&str>,
) -> Result<usize, ApiError> {
    let find = |name: &str| cfg.registry.find(name);
    if let Some(model) = model {
        return find(model).ok_or_else(|| {
            let names = cfg.registry.names();
            ApiError {
                param: Some("model"),
                ..ApiError::new(
                    StatusCode::NOT_FOUND,
                    format!(
                        "the model {model:?} does not exist here; available: {}",
                        names.join(", ")
                    ),
                )
            }
            .code("model_not_found")
        });
    }
    let wanted = match quality.unwrap_or("auto") {
        "auto" => return Ok(0),
        "low" | "medium" | "standard" => "fast",
        "high" | "hd" => "quality",
        q => {
            return Err(ApiError::invalid(
                "quality",
                format!("invalid quality {q:?}; expected auto, low, medium or high"),
            ));
        }
    };
    find(wanted).ok_or_else(|| {
        ApiError::invalid(
            "quality",
            format!(
                "quality {:?} maps to the preset {wanted:?}, which this server does not serve",
                quality.unwrap_or_default()
            ),
        )
    })
}

fn round16(v: f64) -> u32 {
    ((v / 16.0).round() as u32).max(1) * 16
}

/// `WxH`, or for `auto` (and none) the preset's size, or with an input image its aspect at
/// the preset's area.
fn parse_size(
    cfg: &ServeConfig,
    size: Option<&str>,
    preset: &Preset,
    input: Option<&RgbImage>,
) -> Result<(u32, u32), ApiError> {
    let (w, h) = match size.unwrap_or("auto") {
        "auto" => match input {
            Some(img) => {
                let area = preset.width as f64 * preset.height as f64;
                let aspect = img.width as f64 / img.height as f64;
                (
                    round16((area * aspect).sqrt()),
                    round16((area / aspect).sqrt()),
                )
            }
            None => (preset.width, preset.height),
        },
        s => {
            let parsed = s.split_once('x').and_then(|(w, h)| {
                Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))
            });
            parsed.ok_or_else(|| {
                ApiError::invalid("size", format!("invalid size {s:?}; expected WxH or auto"))
            })?
        }
    };
    if w < 16 || h < 16 || w > cfg.max_side || h > cfg.max_side || w % 16 != 0 || h % 16 != 0 {
        return Err(ApiError::invalid(
            "size",
            format!(
                "invalid size {w}x{h}: width and height must be multiples of 16 in 16..={}",
                cfg.max_side
            ),
        ));
    }
    Ok((w, h))
}

/// The generation request of a preset at `width x height`; multi-resolution presets keep
/// their low/full ratio.
fn preset_request(preset: &Preset, width: u32, height: u32) -> GenerateRequest {
    let multires = preset.multires.and_then(|(low, steps)| {
        let ratio = low as f64 / preset.width.max(preset.height) as f64;
        let (lw, lh) = (
            round16(width as f64 * ratio),
            round16(height as f64 * ratio),
        );
        (lw < width && lh < height).then_some(MultiRes {
            width: lw,
            height: lh,
            steps,
            mode: MultiResMode::Renoise,
            upscale: LatentUpscale::Bicubic,
        })
    });
    GenerateRequest {
        width,
        height,
        steps: preset.steps,
        cfg: preset.cfg,
        cfg_until: preset.cfg_until,
        uncond_skip: preset.uncond_skip.map(crate::presets::UncondSkipCap::spec),
        sampler: preset.sampler,
        scheduler: preset.scheduler,
        multires,
        ..Default::default()
    }
}

/// The parts of a request common to both endpoints.
fn build(
    cfg: &ServeConfig,
    p: &Params,
    input: Option<&RgbImage>,
) -> Result<(usize, GenerateRequest, u32, bool), ApiError> {
    let prompt = p
        .prompt
        .clone()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ApiError::invalid("prompt", "prompt is required"))?;
    // A cheap guard before tokenizing; the text encoder enforces the token limit.
    let max_chars = cfg.max_prompt_tokens.saturating_mul(PROMPT_CHARS_PER_TOKEN);
    if prompt.chars().count() > max_chars {
        return Err(ApiError::invalid(
            "prompt",
            format!("the prompt is longer than {max_chars} characters"),
        ));
    }
    let preset_index = select_preset(cfg, p.model.as_deref(), p.quality.as_deref())?;
    let preset = cfg.registry.preset(preset_index);
    let (width, height) = parse_size(cfg, p.size.as_deref(), preset, input)?;
    let n = p.n.unwrap_or(1);
    if n == 0 || n > cfg.max_n {
        return Err(ApiError::invalid(
            "n",
            format!("n must be in 1..={}", cfg.max_n),
        ));
    }
    let url = match p.response_format.as_deref().unwrap_or("b64_json") {
        "b64_json" => false,
        "url" => true,
        f => {
            return Err(ApiError::invalid(
                "response_format",
                format!("invalid response_format {f:?}; expected b64_json or url"),
            ));
        }
    };
    if let Some(f) = p.output_format.as_deref().filter(|f| *f != "png") {
        return Err(ApiError::invalid(
            "output_format",
            format!("output_format {f:?} is not supported; only png"),
        ));
    }
    let mut req = preset_request(preset, width, height);
    req.prompt = preset.prompt(&prompt);
    req.shift = preset.shift;
    req.negative = p
        .negative_prompt
        .clone()
        .or_else(|| preset.negative.map(str::to_string));
    if let Some(steps) = p.steps {
        if !(1..=150).contains(&steps) {
            return Err(ApiError::invalid("steps", "steps must be in 1..=150"));
        }
        req.steps = steps;
        if let Some(mr) = &mut req.multires {
            mr.steps = mr.steps.min(steps.saturating_sub(1));
        }
        req.multires = req.multires.filter(|m| m.steps > 0);
    }
    if let Some(cfg_scale) = p.cfg {
        if !(0.0..=30.0).contains(&cfg_scale) {
            return Err(ApiError::invalid("cfg", "cfg must be in 0..=30"));
        }
        req.cfg = cfg_scale;
    }
    if let Some(f) = p.cfg_until {
        if !(0.0..=1.0).contains(&f) {
            return Err(ApiError::invalid("cfg_until", "cfg_until must be in 0..=1"));
        }
        req.cfg_until = Some(f);
    }
    if p.eval_last_step == Some(true) {
        req.terminal = semantic_image_local::TerminalStep::Evaluate;
    }
    if let Some(threshold) = p.cache {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(ApiError::invalid("cache", "cache must be in 0..=1"));
        }
        let default = semantic_image_local::StepCache::with_threshold(threshold);
        req.cache = Some(semantic_image_local::StepCache {
            threshold,
            warmup_steps: p.cache_warmup.unwrap_or(default.warmup_steps),
            max_consecutive: p.cache_max_consecutive.unwrap_or(default.max_consecutive),
        });
    } else if p.cache_warmup.is_some() || p.cache_max_consecutive.is_some() {
        return Err(ApiError::invalid(
            "cache",
            "cache_warmup and cache_max_consecutive need cache",
        ));
    }
    if let Some(sampler) = &p.sampler {
        req.sampler = sampler
            .parse()
            .map_err(|e: semantic_image_core::Error| ApiError::invalid("sampler", e.to_string()))?;
    }
    if let Some(scheduler) = &p.scheduler {
        req.scheduler = scheduler.parse().map_err(|e: semantic_image_core::Error| {
            ApiError::invalid("scheduler", e.to_string())
        })?;
    }
    req.seed = p.seed.unwrap_or_else(crate::random_seed);
    req.upscale = upscale_request(cfg, p, req.width, req.height)?;
    Ok((preset_index, req, n, url))
}

/// The request's upscale stage: the factor, and the upscaler's file (where it will be
/// downloaded if it is missing; [`upscale_prefetch`] downloads it within the job).
fn upscale_request(
    cfg: &ServeConfig,
    p: &Params,
    width: u32,
    height: u32,
) -> Result<Option<semantic_image_local::Upscale>, ApiError> {
    let factor = match p.upscale.as_deref() {
        None => None,
        Some(s) => crate::presets::parse_upscale(s)
            .map_err(|e| ApiError::invalid("upscale", format!("{e:#}")))?,
    };
    let Some(factor) = factor else {
        return match &p.upscale_model {
            Some(_) => Err(ApiError::invalid(
                "upscale_model",
                "upscale_model needs upscale 2x or 4x",
            )),
            None => Ok(None),
        };
    };
    let entry = crate::presets::upscaler_for(factor, p.upscale_model.as_deref())
        .map_err(|e| ApiError::invalid("upscale_model", format!("{e:#}")))?;
    if width.max(height) * factor > MAX_UPSCALED_SIDE {
        return Err(ApiError::invalid(
            "upscale",
            format!(
                "{width}x{height} upscaled {factor}x is larger than {MAX_UPSCALED_SIDE} pixels \
                 per side"
            ),
        ));
    }
    let weights = match entry.file.status(cfg.models_dir.as_deref()) {
        crate::presets::Status::Local(path) | crate::presets::Status::Cached(path) => path,
        crate::presets::Status::Missing => match &cfg.models_dir {
            Some(dir) => entry.file.download_path(dir),
            None => {
                return Err(ApiError::invalid(
                    "upscale",
                    format!(
                        "the upscaler {} is not available and there is no models directory to \
                         download it into",
                        entry.id
                    ),
                ));
            }
        },
    };
    Ok(Some(semantic_image_local::Upscale { weights, factor }))
}

/// Downloads the request's upscaler within the job if its file is missing (a catalog file
/// in the models directory), reporting the transfer like a model download.
fn upscale_prefetch(cfg: &ServeConfig, req: &GenerateRequest) -> Option<worker::Prefetch> {
    let up = req.upscale.as_ref()?;
    if up.weights.is_file() {
        return None;
    }
    let dir = cfg.models_dir.clone()?;
    let entry = crate::presets::upscalers()
        .iter()
        .find(|u| u.file.download_path(&dir) == up.weights)?;
    let file = entry.file;
    // Tests never download real weights.
    if cfg!(test) {
        return Some(Box::new(move |_: &mut dyn FnMut(worker::JobEvent)| {
            Err(PipelineError::unsupported(format!(
                "no downloads in tests ({})",
                file.local_names[0]
            )))
        }));
    }
    let registry = cfg.registry.clone();
    Some(Box::new(move |send: &mut dyn FnMut(worker::JobEvent)| {
        registry
            .fetch(
                &file,
                &|f, progress| f.download_into(&dir, progress).map(|_| ()),
                &mut |t| send(worker::JobEvent::Download(t.clone())),
            )
            .map_err(|reason| PipelineError::Download {
                path: file.local_names[0].to_string(),
                reason,
            })
    }))
}

/// Cancels the job when the request future is dropped before the job finished (the client
/// disconnected).
struct CancelOnDrop(Option<CancelToken>, Option<(Arc<Stats>, u64)>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(token) = self.0.take() {
            tracing::info!("client gone, cancelling its job");
            token.cancel();
            // A queued job leaves the queue at once (the worker skips it later).
            if let Some((stats, ticket)) = self.1.take() {
                stats.dequeue(ticket);
            }
        }
    }
}

/// A place in the job queue, taken before any expensive request handling.
fn reserve(state: &AppState) -> Result<mpsc::Permit<'_, Job>, ApiError> {
    state.jobs.try_reserve().map_err(|e| match e {
        mpsc::error::TrySendError::Full(_) => ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            format!(
                "the server is busy ({} requests queued); retry later",
                state.queue_capacity
            ),
        )
        .code("rate_limit_exceeded"),
        mpsc::error::TrySendError::Closed(_) => {
            ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "the worker has stopped")
        }
    })
}

/// The LoRAs of the `lora` field: `name[:strength]`, comma-separated, each a plain file name
/// in the models directory's `Loras/` (or `loras/`).
fn request_loras(
    cfg: &ServeConfig,
    p: &Params,
) -> Result<Vec<semantic_image_local::LoraSpec>, ApiError> {
    let Some(list) = p.lora.as_deref().filter(|l| !l.trim().is_empty()) else {
        return Ok(Vec::new());
    };
    let dir = cfg.models_dir.as_ref().ok_or_else(|| {
        ApiError::invalid("lora", "this server has no models directory for LoRAs")
    })?;
    let mut loras = Vec::new();
    for item in list.split(',').map(str::trim) {
        let (name, strength) = match item.rsplit_once(':') {
            Some((n, s)) => (
                n.trim(),
                s.trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|s| s.is_finite() && s.abs() <= 4.0)
                    .ok_or_else(|| {
                        ApiError::invalid("lora", format!("invalid strength in {item:?}"))
                    })?,
            ),
            None => (item, 1.0),
        };
        if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
            return Err(ApiError::invalid(
                "lora",
                format!("invalid LoRA name {name:?}"),
            ));
        }
        let path = ["Loras", "loras"]
            .iter()
            .map(|sub| dir.join(sub).join(name))
            .find(|p| p.is_file())
            .ok_or_else(|| ApiError::invalid("lora", format!("no LoRA named {name:?}")))?;
        loras.push(semantic_image_local::LoraSpec::new(path, strength));
    }
    if loras.len() > 4 {
        return Err(ApiError::invalid("lora", "at most 4 LoRAs"));
    }
    Ok(loras)
}

/// The preset an edit request with `images` runs and whether they are references: a reference
/// mode takes them as references; `image_mode=reference` on another mode of a model selects
/// that model's reference mode.
fn edit_target(cfg: &ServeConfig, p: &Params, images: usize) -> Result<(usize, bool), ApiError> {
    let i = select_preset(cfg, p.model.as_deref(), p.quality.as_deref())?;
    let preset = cfg.registry.preset(i);
    match p.image_mode.as_deref() {
        None | Some("reference") if preset.takes_references() => {
            check_references(cfg, i, images)?;
            Ok((i, true))
        }
        Some("reference") => {
            let target = (0..cfg.registry.len()).find(|&j| {
                let q = cfg.registry.preset(j);
                q.model == preset.model && q.takes_references()
            });
            let Some(j) = target else {
                return Err(ApiError::invalid(
                    "image_mode",
                    format!(
                        "{} does not take reference images; models with a reference mode: {}",
                        preset.name,
                        reference_presets(cfg)
                    ),
                ));
            };
            check_references(cfg, j, images)?;
            Ok((j, true))
        }
        Some("init") if preset.takes_references() => Err(ApiError::invalid(
            "image_mode",
            format!(
                "{} takes reference images, not an init image; choose another mode for img2img",
                preset.name
            ),
        )),
        None | Some("init") if images > 1 => Err(ApiError::invalid(
            "image",
            format!(
                "{} takes one image (the init image); for several reference images use a \
                 reference mode ({}) or image_mode=reference",
                preset.name,
                reference_presets(cfg)
            ),
        )),
        None | Some("init") => Ok((i, false)),
        Some(mode) => Err(ApiError::invalid(
            "image_mode",
            format!("invalid image_mode {mode:?}; expected init or reference"),
        )),
    }
}

fn reference_presets(cfg: &ServeConfig) -> String {
    let names: Vec<_> = (0..cfg.registry.len())
        .map(|j| cfg.registry.preset(j))
        .filter(|q| q.takes_references())
        .map(|q| q.name)
        .collect();
    match names.is_empty() {
        true => "none on this server".into(),
        false => names.join(", "),
    }
}

/// The preset of an inpainting request (with a mask), set as `p.model`: the model's
/// inpainting mode (the edit LoRA) unless `inpaint=mask` asks for masked sampling, or the
/// model has none. Without a mask an inpainting mode is refused.
fn inpaint_target(cfg: &ServeConfig, p: &mut Params, mask: bool) -> Result<(), ApiError> {
    let i = select_preset(cfg, p.model.as_deref(), p.quality.as_deref())?;
    let preset = cfg.registry.preset(i);
    let method = p.inpaint.as_deref();
    if !matches!(method, None | Some("edit") | Some("mask")) {
        return Err(ApiError::invalid(
            "inpaint",
            format!(
                "invalid inpaint {:?}; expected edit or mask",
                method.unwrap_or_default()
            ),
        ));
    }
    if !mask {
        if preset.inpaint_mode() {
            return Err(ApiError::invalid(
                "mask",
                format!(
                    "{} repaints a masked area: give an image and a mask (/v1/images/edits)",
                    preset.name
                ),
            ));
        }
        return Ok(());
    }
    if method == Some("mask") {
        if preset.inpaint_mode() {
            return Err(ApiError::invalid(
                "inpaint",
                format!(
                    "{} inpaints with its edit LoRA; choose another mode for inpaint=mask",
                    preset.name
                ),
            ));
        }
        return Ok(());
    }
    let target = match preset.inpaint_mode() {
        true => Some(i),
        false => (0..cfg.registry.len()).find(|&j| {
            let q = cfg.registry.preset(j);
            q.model == preset.model && q.inpaint_mode()
        }),
    };
    match target {
        Some(j) => {
            let q = cfg.registry.preset(j);
            if j != i {
                // The mode's own sampling, not the other mode's.
                p.steps = None;
                p.cfg = None;
                p.sampler = None;
                p.scheduler = None;
            }
            p.model = Some(q.name.to_string());
            Ok(())
        }
        None if method == Some("edit") => Err(ApiError::invalid(
            "inpaint",
            format!(
                "{} has no inpainting mode (inpaint=edit)",
                preset.model_name
            ),
        )),
        None => Ok(()),
    }
}

/// Whether preset `i` takes `n` reference images (a reference mode needs at least one).
fn check_references(cfg: &ServeConfig, i: usize, n: usize) -> Result<(), ApiError> {
    let preset = cfg.registry.preset(i);
    let field = "reference_images";
    match preset.reference.filter(|_| preset.takes_references()) {
        None if n > 0 => Err(ApiError::invalid(
            field,
            format!(
                "{} does not take reference images; reference modes: {}",
                preset.name,
                reference_presets(cfg)
            ),
        )),
        None => Ok(()),
        Some(_) if n == 0 => Err(ApiError::invalid(
            field,
            format!(
                "{} needs reference images (/v1/images/edits with image[])",
                preset.name
            ),
        )),
        Some(r) if n > r.max_images => Err(ApiError::invalid(
            field,
            format!(
                "{} takes at most {} reference images, got {n}",
                preset.name, r.max_images
            ),
        )),
        Some(_) => Ok(()),
    }
}

/// An uploaded reference image: raw bytes (multipart) or base64 (JSON, optionally a `data:`
/// URL), with an optional crop.
pub(crate) enum RefUpload {
    Bytes(Bytes),
    Base64(String),
}

/// Decodes and prepares reference images off the runtime (base64, EXIF orientation, alpha
/// dropped, crop, the recipe's resize); only the prepared views are kept for the queue.
async fn decode_references(
    cfg: &ServeConfig,
    uploads: Vec<(RefUpload, Option<semantic_image_local::reference::CropRect>)>,
    field: &'static str,
) -> Result<Vec<semantic_image_local::reference::ReferenceImage>, ApiError> {
    // Preparation briefly holds the full-size source (f32 planes, ~12 bytes per pixel): one
    // request at a time, so concurrent uploads cannot add up.
    static PREPARING: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
    let _permit = PREPARING
        .acquire()
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let max_pixels = cfg.max_input_pixels;
    tokio::task::spawn_blocking(move || {
        uploads
            .into_iter()
            .enumerate()
            .map(|(k, (upload, crop))| {
                let err =
                    |m: String| ApiError::invalid(field, format!("reference image {}: {m}", k + 1));
                let bytes = match upload {
                    RefUpload::Bytes(b) => b.to_vec(),
                    RefUpload::Base64(data) => {
                        let b64 = data
                            .split_once(";base64,")
                            .map_or(data.as_str(), |(_, b)| b);
                        base64::engine::general_purpose::STANDARD
                            .decode(b64.trim())
                            .map_err(|e| err(format!("invalid base64: {e}")))?
                    }
                };
                crate::input::decode_reference(&bytes, max_pixels, crop)
                    .map_err(|e| err(format!("{e:#}")))
            })
            .collect()
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
}

/// Queues a job in the reserved place and waits for its images. `loras` are merged into the
/// preset's model (a separate model set, loaded like another preset's).
async fn run_job(
    state: &AppState,
    permit: mpsc::Permit<'_, Job>,
    preset: usize,
    req: GenerateRequest,
    n: u32,
    loras: Vec<semantic_image_local::LoraSpec>,
) -> Result<Vec<RgbImage>, ApiError> {
    // A failed preset is a 503; one not downloaded yet downloads within the job (the request
    // then takes longer). Request LoRAs make the worker set up a separate model set.
    let model_set = state.cfg.registry.job_target(preset)?;
    if !loras.is_empty()
        && state.cfg.registry.preset(preset).family
            == semantic_image_core::gguf_meta::ModelFamily::Krea2
    {
        return Err(ApiError::invalid(
            "lora",
            "LoRAs are supported with Anima and MOSS-Image models only",
        ));
    }
    let cancel = CancelToken::new();
    let (reply, rx) = oneshot::channel();
    let ticket = state
        .next_ticket
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        + 1;
    state.stats.enqueue(ticket, 0.0);
    permit.send(Job {
        model_set: model_set.filter(|_| loras.is_empty()),
        preset,
        loras,
        prefetch: upscale_prefetch(&state.cfg, &req),
        req,
        n,
        cancel: cancel.clone(),
        reply,
        ticket,
        events: None,
        preview: false,
        workflow: None,
    });
    let mut guard = CancelOnDrop(Some(cancel), Some((state.stats.clone(), ticket)));
    let result = rx.await;
    guard.0 = None;
    match result {
        Ok(result) => Ok(result?),
        Err(_) => Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the worker dropped the job",
        )),
    }
}

/// The OpenAI images response.
async fn respond(
    state: &AppState,
    headers: &HeaderMap,
    images: Vec<RgbImage>,
    url: bool,
    preset: usize,
) -> Result<axum::Json<Value>, ApiError> {
    fn internal(e: String) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e)
    }
    let base = match &state.cfg.public_url {
        Some(base) => base.trim_end_matches('/').to_string(),
        None => {
            let host = headers
                .get(header::HOST)
                .and_then(|h| h.to_str().ok())
                .unwrap_or("localhost");
            format!("http://{host}")
        }
    };
    let (width, height) = images
        .first()
        .map(|i| (i.width, i.height))
        .unwrap_or_default();
    // PNG and base64 encoding are CPU work: off the runtime. Nothing goes to disk; url images
    // live in the in-memory store.
    let encoded = tokio::task::spawn_blocking(move || -> Result<Vec<Bytes>, ApiError> {
        images
            .iter()
            .map(|image| {
                Ok(Bytes::from(
                    image.to_png().map_err(|e| internal(e.to_string()))?,
                ))
            })
            .collect()
    })
    .await
    .map_err(|e| internal(e.to_string()))??;
    let data: Vec<Value> = match url {
        true => encoded
            .into_iter()
            .map(|png| {
                let id = state.images.insert(png);
                json!({"url": format!("{base}/v1/images/img-{id}.png")})
            })
            .collect(),
        false => tokio::task::spawn_blocking(move || {
            encoded
                .iter()
                .map(|png| json!({"b64_json": base64::engine::general_purpose::STANDARD.encode(png)}))
                .collect()
        })
        .await
        .map_err(|e| internal(e.to_string()))?,
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Ok(axum::Json(json!({
        "created": created,
        "data": data,
        "output_format": "png",
        "size": format!("{width}x{height}"),
        "model": state.cfg.registry.preset(preset).name,
    })))
}

fn body_error(status: StatusCode, message: String) -> ApiError {
    match status {
        StatusCode::PAYLOAD_TOO_LARGE => ApiError::new(status, "the request body is too large"),
        _ => ApiError::new(StatusCode::BAD_REQUEST, message),
    }
}

async fn generations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let permit = reserve(&state)?;
    let body = body.map_err(|e| body_error(e.status(), e.body_text()))?;
    let params: Params = serde_json::from_slice(&body)
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")))?;
    // A workflow preset (`wf-*`): the parameters are bound to its graph.
    if let Some(w) = params
        .model
        .as_deref()
        .and_then(|m| state.cfg.workflow_presets.iter().find(|w| w.id == m))
    {
        let w = w.clone();
        return Ok(workflows::generate_preset(&state, permit, &headers, &w, &params, false).await);
    }
    let mut params = params;
    inpaint_target(&state.cfg, &mut params, false)?;
    let (preset, req, n, url) = build(&state.cfg, &params, None)?;
    check_references(&state.cfg, preset, 0)?;
    let loras = request_loras(&state.cfg, &params)?;
    let images = run_job(&state, permit, preset, req, n, loras).await?;
    respond(&state, &headers, images, url, preset)
        .await
        .map(IntoResponse::into_response)
}

async fn edits(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
) -> Result<axum::Json<Value>, ApiError> {
    // The queue place first: a busy server must not buffer and decode uploads it then refuses.
    let permit = reserve(&state)?;
    let mut multipart =
        multipart.map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.body_text()))?;
    let mut params = Params::default();
    let mut uploads: Vec<Bytes> = vec![];
    let mut crops: Vec<Option<semantic_image_local::reference::CropRect>> = vec![];
    let mut mask: Option<Bytes> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| body_error(e.status(), e.body_text()))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "image" | "image[]" => {
                // Never more than any mode takes (extra images are refused, not dropped).
                if uploads.len() == semantic_image_local::reference::MAX_REFERENCES {
                    return Err(ApiError::invalid(
                        "image",
                        format!(
                            "at most {} images",
                            semantic_image_local::reference::MAX_REFERENCES
                        ),
                    ));
                }
                uploads.push(
                    field
                        .bytes()
                        .await
                        .map_err(|e| body_error(e.status(), e.body_text()))?,
                );
            }
            // Reference images: `x,y,width,height` per image in order (empty for none).
            "crop" | "crop[]" => {
                let value = field
                    .text()
                    .await
                    .map_err(|e| body_error(e.status(), e.body_text()))?;
                let crop = match value.trim() {
                    "" => None,
                    v => Some(
                        crate::input::parse_crop(v)
                            .map_err(|e| ApiError::invalid("crop", e.to_string()))?,
                    ),
                };
                crops.push(crop);
            }
            "mask" => {
                if mask.is_some() {
                    return Err(ApiError::invalid("mask", "one mask per request"));
                }
                mask = Some(
                    field
                        .bytes()
                        .await
                        .map_err(|e| body_error(e.status(), e.body_text()))?,
                );
            }
            _ => {
                let value = field
                    .text()
                    .await
                    .map_err(|e| body_error(e.status(), e.body_text()))?;
                params.set(&name, value)?;
            }
        }
    }
    if uploads.is_empty() {
        return Err(ApiError::invalid("image", "image is required"));
    }
    inpaint_target(&state.cfg, &mut params, mask.is_some())?;
    let (target, references) = edit_target(&state.cfg, &params, uploads.len())?;
    if references && mask.is_some() {
        return Err(ApiError::invalid(
            "mask",
            "a mask applies to an init image (inpainting), not to reference images",
        ));
    }
    if references {
        if params.strength.is_some() {
            return Err(ApiError::invalid(
                "strength",
                "strength applies to an init image, not to reference images",
            ));
        }
        params.model = Some(state.cfg.registry.preset(target).name.to_string());
        if crops.len() > uploads.len() {
            return Err(ApiError::invalid("crop", "more crops than images"));
        }
        let uploads = uploads
            .into_iter()
            .enumerate()
            .map(|(k, b)| (RefUpload::Bytes(b), crops.get(k).copied().flatten()))
            .collect();
        let images = decode_references(&state.cfg, uploads, "image").await?;
        // The mode's own size by default (not the references' aspect).
        let (preset, mut req, n, url) = build(&state.cfg, &params, None)?;
        req.references = images;
        let loras = request_loras(&state.cfg, &params)?;
        let images = run_job(&state, permit, preset, req, n, loras).await?;
        return respond(&state, &headers, images, url, preset).await;
    }
    let max_pixels = state.cfg.max_input_pixels;
    let max_side = state.cfg.max_side;
    let image = tokio::task::spawn_blocking(move || {
        // Downscaled on decode to what an output can use (with a proper filter).
        let keep = max_side as u64 * max_side as u64;
        crate::input::decode_image(&uploads[0], max_pixels, keep)
            .map_err(|e| ApiError::invalid("image", format!("{e:#}")))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;

    let (preset, mut req, n, url) = build(&state.cfg, &params, Some(&image))?;
    let mask = match mask {
        Some(bytes) => Some(decode_mask(&state.cfg, bytes, &image, &params, "mask").await?),
        None => None,
    };
    set_init(&state.cfg, preset, &mut req, image, mask, &params)?;
    let loras = request_loras(&state.cfg, &params)?;
    let images = run_job(&state, permit, preset, req, n, loras).await?;
    respond(&state, &headers, images, url, preset).await
}

/// Decodes an inpainting mask for `image` (see [`crate::input::decode_mask`]).
async fn decode_mask(
    cfg: &ServeConfig,
    bytes: Bytes,
    image: &RgbImage,
    params: &Params,
    field: &'static str,
) -> Result<semantic_image_local::InpaintMask, ApiError> {
    let (w, h) = (image.width, image.height);
    let max_pixels = cfg.max_input_pixels;
    let mask = tokio::task::spawn_blocking(move || {
        crate::input::decode_mask(&bytes, max_pixels, w, h)
            .map_err(|e| ApiError::invalid(field, format!("{e:#}")))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    if mask.data.iter().all(|&v| v < 128) {
        return Err(ApiError::invalid(
            field,
            "the mask selects nothing to repaint (transparent or white pixels are repainted)",
        ));
    }
    let blur = params
        .mask_blur
        .unwrap_or(semantic_image_local::DEFAULT_MASK_BLUR);
    if blur > 256 {
        return Err(ApiError::invalid(
            "mask_blur",
            "mask_blur must be at most 256",
        ));
    }
    Ok(semantic_image_local::InpaintMask { image: mask, blur })
}

/// Sets the init image (img2img) and the optional inpainting mask of a request.
fn set_init(
    cfg: &ServeConfig,
    preset: usize,
    req: &mut GenerateRequest,
    image: RgbImage,
    mask: Option<semantic_image_local::InpaintMask>,
    params: &Params,
) -> Result<(), ApiError> {
    use semantic_image_local::inpaint::{self, InpaintArea};
    let area = match params.inpaint_area.as_deref() {
        None => InpaintArea::Image,
        Some(s) => InpaintArea::parse(s).ok_or_else(|| {
            ApiError::invalid(
                "inpaint_area",
                format!("invalid inpaint_area {s:?}; expected image or mask"),
            )
        })?,
    };
    if mask.is_none() && params.inpaint_area.is_some() {
        return Err(ApiError::invalid(
            "inpaint_area",
            "inpaint_area needs a mask",
        ));
    }
    if area == InpaintArea::Mask && req.upscale.is_some() {
        return Err(ApiError::invalid(
            "inpaint_area",
            "inpaint_area=mask cannot be combined with upscale",
        ));
    }
    let strength = params.strength.unwrap_or(match mask {
        Some(_) => DEFAULT_INPAINT_STRENGTH,
        None => DEFAULT_STRENGTH,
    });
    if !(0.0..=1.0).contains(&strength) {
        return Err(ApiError::invalid("strength", "strength must be in 0..=1"));
    }
    if mask.is_some() && strength <= 0.0 {
        return Err(ApiError::invalid(
            "strength",
            "inpainting needs a strength above 0",
        ));
    }
    if mask.is_some() && req.multires.is_some() {
        // The preset's multi-resolution sampling does not combine with a mask: one pass.
        req.multires = None;
    }
    match mask {
        // Inpainting keeps the image's own size (or works around the mask at the model's
        // resolution) and pastes the result into the original; `size` does not apply. With
        // upscaling the result stays at the requested size.
        Some(m) if req.upscale.is_none() => {
            let p = cfg.registry.preset(preset);
            let prepared = inpaint::prepare(
                &image,
                &m.image,
                m.blur,
                area,
                p.width as u64 * p.height as u64,
                cfg.max_side,
            )
            .map_err(|e| ApiError::invalid("mask", e.to_string()))?;
            req.width = prepared.width;
            req.height = prepared.height;
            req.init_image = Some(InitImage {
                image: prepared.init,
                strength,
            });
            req.mask = Some(semantic_image_local::InpaintMask {
                image: prepared.mask,
                blur: prepared.blur,
            });
            req.stitch = Some(prepared.stitch);
        }
        mask => {
            req.init_image = Some(InitImage { image, strength });
            req.mask = mask;
        }
    }
    Ok(())
}

/// Liveness and job counters (no key needed).
/// Liveness: 200 while the worker runs (`"degraded"` after a job panicked), 503 once it has
/// stopped.
async fn health(State(state): State<Arc<AppState>>) -> Response {
    use std::sync::atomic::Ordering::Relaxed;
    let s = &state.stats;
    let stopped = s.stopped.load(Relaxed) || state.jobs.is_closed();
    let status = match (stopped, s.panicked.load(Relaxed) > 0) {
        (true, _) => "stopped",
        (false, true) => "degraded",
        (false, false) => "ok",
    };
    let code = match stopped {
        true => StatusCode::SERVICE_UNAVAILABLE,
        false => StatusCode::OK,
    };
    let m = semantic_image_local::memory::MemoryStatus::now(&semantic_image_local::Device::Cpu);
    let gb = |b: Option<u64>| b.map(|b| (b as f64 / 1e7).round() / 100.0);
    let memory = json!({
        "available_gb": gb(m.available),
        "total_gb": gb(m.total),
        "footprint_gb": gb(m.footprint),
        "pressure": m.pressure_name(),
    });
    let body = json!({
        "status": status,
        "worker": {
            "busy": s.busy.load(Relaxed),
            "queued": state.queue_capacity - state.jobs.capacity(),
        },
        "jobs": {
            "started": s.started.load(Relaxed),
            "completed": s.completed.load(Relaxed),
            "cancelled": s.cancelled.load(Relaxed),
            "failed": s.failed.load(Relaxed),
            "panicked": s.panicked.load(Relaxed),
        },
        "queue_capacity": state.queue_capacity,
        "presets": (0..state.cfg.registry.len())
            .map(|i| {
                let m = state.cfg.registry.model_json(i);
                json!({"id": m["id"], "status": m["status"], "dit": m["dit"]})
            })
            .collect::<Vec<_>>(),
        "downloads": state.cfg.registry.downloads_json(),
        "url_store": {
            "images": state.images.usage().0,
            "bytes": state.images.usage().1,
        },
        "memory": memory,
        "reference_cache": state.cfg.reference_cache.as_ref().map(|c| {
            let s = c.stats();
            json!({"entries": s.entries, "bytes": s.bytes, "budget": s.budget, "hits": s.hits, "misses": s.misses})
        }),
    });
    (code, axum::Json(body)).into_response()
}

async fn image_file(
    State(state): State<Arc<AppState>>,
    UrlPath(file): UrlPath<String>,
) -> Result<Response, ApiError> {
    let valid = file.len() == 40
        && file.starts_with("img-")
        && file.ends_with(".png")
        && file[4..36].bytes().all(|b| b.is_ascii_hexdigit());
    let not_found = || ApiError::new(StatusCode::NOT_FOUND, "no such image");
    if !valid {
        return Err(not_found());
    }
    let png = state.images.get(&file[4..36]).ok_or_else(not_found)?;
    Ok(([(header::CONTENT_TYPE, "image/png")], png).into_response())
}

/// Runs the server until Ctrl-C.
pub fn run(
    cfg: ServeConfig,
    listen: &str,
    factory: worker::PipelineFactory,
    ensure: worker::EnsureFn,
    queue: usize,
    gpu_lock: Option<std::path::PathBuf>,
) -> anyhow::Result<()> {
    let stats = Arc::new(Stats::default());
    let (jobs, worker) = worker::spawn_with_lock(
        factory,
        ensure,
        0,
        queue,
        stats.clone(),
        gpu_lock.map(worker::GpuLock::new),
    );
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(listen).await?;
        eprintln!("listening on http://{}", listener.local_addr()?);
        let app = router(cfg, jobs, queue, stats);
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        anyhow::Ok(())
    })?;
    drop(runtime);
    let _ = worker.join();
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod lora_param_tests {
    use super::*;

    #[test]
    fn request_loras_resolve_in_the_models_dir() {
        let dir = std::env::temp_dir().join(format!("si-lora-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("Loras")).unwrap();
        std::fs::write(dir.join("Loras/turbo.safetensors"), b"x").unwrap();
        let mut cfg = ServeConfig::with_registry(Arc::new(registry::Registry::new(vec![])));
        let p = |l: &str| Params {
            lora: Some(l.into()),
            ..Default::default()
        };
        // No models directory: refused.
        assert!(request_loras(&cfg, &p("turbo.safetensors")).is_err());
        cfg.models_dir = Some(dir.clone());
        let l = request_loras(&cfg, &p("turbo.safetensors:0.8")).unwrap();
        assert_eq!(
            l,
            [semantic_image_local::LoraSpec::new(
                dir.join("Loras/turbo.safetensors"),
                0.8
            )]
        );
        assert_eq!(
            request_loras(&cfg, &p(" turbo.safetensors ")).unwrap()[0].strength,
            1.0
        );
        for bad in [
            "../x",
            "Loras/turbo.safetensors",
            "missing.safetensors",
            "turbo.safetensors:nan",
            ".hidden",
        ] {
            assert!(request_loras(&cfg, &p(bad)).is_err(), "{bad}");
        }
        assert!(request_loras(&cfg, &Params::default()).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
