//! The web UI at `/`: three embedded static files, its configuration endpoint and a streaming
//! generation endpoint.
//!
//! `POST /v1/ui/generate` takes the JSON of `/v1/images/generations` (plus the extensions,
//! `sampler`, `scheduler`, and for img2img `init_image` as a base64 or data-URL image with
//! `strength`; for inpainting also `mask_image`, as `mask` of `/v1/images/edits`, with
//! `mask_blur`) and answers with a `text/event-stream` of JSON events:
//!
//! - `{"type":"queued","ahead":n}` while waiting (repeated each second),
//! - `{"type":"started"}`,
//! - `{"type":"phase","phase":..,"elapsed":s}` for loading, encoding, preparing, upscaling and
//!   decoding,
//! - `{"type":"step","image":i,"images":n,"step":k,"steps":N,"sigma":..,"elapsed":s,
//!   "step_time":s}` (`step` 1-based; `step_time` is the previous step's duration),
//! - with `"preview": true`, `{"type":"preview","image":i,"step":k,"width":..,"height":..,
//!   "jpeg":base64}` after each step: the step's denoised prediction projected to RGB (≤ 384 px),
//! - `{"type":"image","index":i,"seed":..,"width":..,"height":..,"png":base64}` per image,
//! - `{"type":"progress"}` each second while running,
//! - `{"type":"done","elapsed":s}` or `{"type":"error","status":..,"error":{..}}`.
//!
//! Events of a running job also carry `progress` (0-1 over the whole job: loads, encoding,
//! steps, decoding, PNG) and `eta_s`, estimated per phase from this process's earlier jobs of
//! the same model and size (see [`super::eta`]).
//!
//! Closing the stream (the UI's cancel button aborts the request) cancels the job through its
//! cancel token. Nothing is stored on the server: the images only travel in the stream.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use semantic_image_local::{CancelToken, Progress, Stage};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use super::eta::{JobEta, JobShape, Phase};
use super::worker::{Job, JobEvent};
use super::{ApiError, AppState, DEFAULT_STRENGTH, Params, body_error, build, reserve};

const INDEX_HTML: &str = include_str!("../../ui/index.html");
const STYLE_CSS: &str = include_str!("../../ui/style.css");
const APP_JS: &str = include_str!("../../ui/app.js");

fn asset(content_type: &'static str, body: &'static str) -> Response {
    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

pub async fn index() -> Response {
    asset("text/html; charset=utf-8", INDEX_HTML)
}

pub async fn style() -> Response {
    asset("text/css; charset=utf-8", STYLE_CSS)
}

pub async fn script() -> Response {
    asset("text/javascript; charset=utf-8", APP_JS)
}

/// What the UI needs before it can call the API (public: it holds no secrets).
pub(super) async fn config(State(state): State<Arc<AppState>>) -> axum::Json<Value> {
    let cfg = &state.cfg;
    axum::Json(json!({
        "auth_required": cfg.api_key.is_some(),
        "max_n": cfg.max_n,
        "max_side": cfg.max_side,
        "samplers": ["er_sde", "euler"],
        "schedulers": ["normal", "simple", "beta"],
        "default_strength": DEFAULT_STRENGTH,
        "max_upload_bytes": cfg.max_upload_bytes,
        "loras": list_loras(cfg.models_dir.as_deref()),
        "upscale_factors": crate::presets::UPSCALE_FACTORS,
        "max_upscaled_side": super::MAX_UPSCALED_SIDE,
        "upscalers": crate::presets::upscalers()
            .iter()
            .map(|u| json!({
                "id": u.id,
                "name": u.name,
                "description": u.description,
                "scale": u.scale,
                "default_for": crate::presets::UPSCALE_FACTORS
                    .iter()
                    .filter(|&&f| crate::presets::default_upscaler(f).map(|d| d.id) == Some(u.id))
                    .collect::<Vec<_>>(),
                "downloaded": !matches!(
                    u.file.status(cfg.models_dir.as_deref()),
                    crate::presets::Status::Missing
                ),
            }))
            .collect::<Vec<_>>(),
    }))
}

/// The LoRA files in the models directory's `Loras/` (or `loras/`), for the form.
fn list_loras(models_dir: Option<&std::path::Path>) -> Vec<String> {
    let Some(dir) = models_dir else {
        return vec![];
    };
    let mut names: Vec<String> = ["Loras", "loras"]
        .iter()
        .filter_map(|sub| std::fs::read_dir(dir.join(sub)).ok())
        .flatten()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".safetensors") && !n.starts_with('.'))
        .collect();
    names.sort();
    names.dedup();
    names
}

#[derive(Deserialize)]
struct UiParams {
    #[serde(flatten)]
    params: Params,
    /// img2img: the init image, base64 (optionally a `data:` URL).
    init_image: Option<String>,
    /// Inpainting: the mask of the init image, base64 (optionally a `data:` URL).
    mask_image: Option<String>,
    /// Reference images of one character for a reference mode, in order: base64 (optionally
    /// `data:` URLs), or `{"image": base64, "crop": {"x", "y", "width", "height"}}`.
    #[serde(default)]
    reference_images: Vec<UiReference>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum UiReference {
    Image(String),
    Cropped { image: String, crop: Option<UiCrop> },
}

#[derive(Deserialize)]
struct UiCrop {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

/// One server-sent event.
fn event(value: &Value) -> Bytes {
    Bytes::from(format!("data: {value}\n\n"))
}

fn error_event(e: &ApiError) -> Value {
    json!({
        "type": "error",
        "status": e.status.as_u16(),
        "error": {"message": e.message, "type": e.kind, "code": e.code},
    })
}

fn phase(progress: &Progress) -> Option<String> {
    Some(match progress {
        Progress::Loading { stage } => match stage {
            Stage::TextEncoder => "loading the text encoder".into(),
            Stage::ImageEncoder => "loading the VAE encoder".into(),
            Stage::VisionEncoder => "loading the vision encoder".into(),
            Stage::Denoiser => "loading the diffusion model".into(),
            Stage::Decoder => "loading the VAE decoder".into(),
            Stage::Upscaler => "loading the upscaler".into(),
        },
        Progress::Encoding => "encoding the prompt".into(),
        Progress::EncodingImages { images } => match images {
            1 => "encoding the input image".into(),
            n => format!("encoding {n} input images"),
        },
        Progress::EncodingReferences { images } => match images {
            1 => "reading the reference image".into(),
            n => format!("reading {n} reference images"),
        },
        Progress::PrefillingReferences { .. } => "preparing the references".into(),
        Progress::WaitingForMemory { need, available } => format!(
            "waiting for memory ({:.1} GB free, {:.1} GB needed)",
            *available as f64 / 1e9,
            *need as f64 / 1e9
        ),
        Progress::Preparing => "preparing".into(),
        Progress::Upscaling { width, height } => format!("continuing at {width}×{height}"),
        Progress::Finishing => "finishing the last step".into(),
        Progress::Decoding => "decoding".into(),
        Progress::DecodingTile { i, n } => format!("decoding (tile {} of {n})", i + 1),
        Progress::UpscalingImage { factor } => format!("upscaling {factor}×"),
        Progress::UpscalingTile { i, n } => format!("upscaling (tile {} of {n})", i + 1),
        Progress::Image { .. } | Progress::Step { .. } | Progress::Done => return None,
    })
}

/// `POST /v1/ui/generate`: a generation with a progress stream.
pub(super) async fn generate(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let permit = reserve(&state)?;
    let body = body.map_err(|e| body_error(e.status(), e.body_text()))?;
    let mut ui: UiParams = serde_json::from_slice(&body)
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")))?;
    drop(body);
    // A workflow preset (`wf-*`) streams through the workflow runner.
    if let Some(w) = ui.params.model.as_deref().and_then(|m| {
        state
            .cfg
            .workflow_presets
            .iter()
            .find(|w| w.id == m)
            .cloned()
    }) {
        let headers = axum::http::HeaderMap::new();
        return Ok(super::workflows::generate_preset(
            &state, permit, &headers, &w, &ui.params, true,
        )
        .await);
    }
    let init = match &ui.init_image {
        None => None,
        Some(data) => {
            let data = data
                .split_once(";base64,")
                .map_or(data.as_str(), |(_, b64)| b64)
                .to_string();
            let max_pixels = state.cfg.max_input_pixels;
            let keep = state.cfg.max_side as u64 * state.cfg.max_side as u64;
            let image = tokio::task::spawn_blocking(move || {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(data.trim())
                    .map_err(|e| ApiError::invalid("init_image", format!("invalid base64: {e}")))?;
                crate::input::decode_image(&bytes, max_pixels, keep)
                    .map_err(|e| ApiError::invalid("init_image", format!("{e:#}")))
            })
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
            Some(image)
        }
    };
    super::inpaint_target(&state.cfg, &mut ui.params, ui.mask_image.is_some())?;
    let (preset, mut req, n, _) = build(&state.cfg, &ui.params, init.as_ref())?;
    super::check_references(&state.cfg, preset, ui.reference_images.len())?;
    if !ui.reference_images.is_empty() {
        if init.is_some() {
            return Err(ApiError::invalid(
                "reference_images",
                "reference images cannot be combined with an init image",
            ));
        }
        let uploads = std::mem::take(&mut ui.reference_images)
            .into_iter()
            .map(|r| match r {
                UiReference::Image(data) => (super::RefUpload::Base64(data), None),
                UiReference::Cropped { image, crop } => (
                    super::RefUpload::Base64(image),
                    crop.map(|c| semantic_image_local::reference::CropRect {
                        x: c.x,
                        y: c.y,
                        width: c.width,
                        height: c.height,
                    }),
                ),
            })
            .collect();
        req.references = super::decode_references(&state.cfg, uploads, "reference_images").await?;
    }
    if ui.mask_image.is_some() && init.is_none() {
        return Err(ApiError::invalid(
            "mask_image",
            "a mask needs an init image (init_image)",
        ));
    }
    if let Some(image) = init {
        let mask = match ui.mask_image.take() {
            Some(data) => {
                let b64 = data
                    .split_once(";base64,")
                    .map_or(data.as_str(), |(_, b64)| b64);
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64.trim())
                    .map_err(|e| ApiError::invalid("mask_image", format!("invalid base64: {e}")))?;
                Some(
                    super::decode_mask(&state.cfg, bytes.into(), &image, &ui.params, "mask_image")
                        .await?,
                )
            }
            None => None,
        };
        super::set_init(&state.cfg, preset, &mut req, image, mask, &ui.params)?;
    }
    let model_set = state.cfg.registry.job_target(preset)?;
    let loras = super::request_loras(&state.cfg, &ui.params)?;
    if !loras.is_empty()
        && state.cfg.registry.preset(preset).family
            == semantic_image_core::gguf_meta::ModelFamily::Krea2
    {
        return Err(ApiError::invalid(
            "lora",
            "LoRAs are supported with Anima and MOSS-Image models only",
        ));
    }
    let seed = req.seed;
    let steps = req.steps;
    let p = state.cfg.registry.preset(preset);
    let mp = |w: u32, h: u32| w as f64 * h as f64 / (1u64 << 20) as f64;
    let shape = JobShape {
        // Reference modes are timed on their own (more tokens per step).
        model: match p.reference {
            // Reference and inpainting modes.
            Some(_) => p.name.to_string(),
            None => p.model.to_string(),
        },
        family: p.family,
        images: n,
        steps: req.steps,
        evals: if req.unguided() { 1 } else { 2 },
        megapixels: mp(req.width, req.height),
        low_steps: req.multires.map_or(0, |m| m.steps),
        low_megapixels: req.multires.map_or(0.0, |m| mp(m.width, m.height)),
        init_image: req.denoise().is_some() || req.inpainting(),
        references: req.references.len() as u32,
        upscale: req.upscale.as_ref().map_or(0, |u| u.factor),
        // The phases from the request's workflow plan (WORKFLOW_GRAPH_PLAN.md §9).
        outline: crate::workflow::request_outline(&req, n, p),
        download_bytes: match state.cfg.registry.state(preset) {
            super::registry::PresetState::Missing { download_gb } => {
                (download_gb as f64 * 1e9) as u64
            }
            _ => 0,
        },
    };
    let ticket = state
        .next_ticket
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        + 1;
    // Its place in the queue, with its estimated duration for the jobs behind it.
    let estimate = JobEta::new(shape.clone(), &state.timings).status().1;
    state.stats.enqueue(ticket, estimate);
    let cancel = CancelToken::new();
    let (reply, reply_rx) = oneshot::channel();
    let (events, events_rx) = mpsc::unbounded_channel();
    permit.send(Job {
        model_set: model_set.filter(|_| loras.is_empty()),
        preset,
        loras,
        prefetch: super::upscale_prefetch(&state.cfg, &req),
        req,
        n,
        cancel: cancel.clone(),
        reply,
        ticket,
        events: Some(events),
        preview: ui.params.preview.unwrap_or(false),
        workflow: None,
    });

    let (out, out_rx) = mpsc::channel::<Bytes>(16);
    // A 2 KB comment first: some browsers (Safari) and proxies hold back the start of a
    // streamed response until they have seen enough bytes.
    let _ = out.try_send(Bytes::from(format!(": {}\n\n", " ".repeat(2048))));
    let state2 = state.clone();
    tokio::spawn(async move {
        let ok = stream_job(
            &state2, ticket, seed, steps, shape, events_rx, reply_rx, &out,
        )
        .await;
        if state2
            .stats
            .serving
            .load(std::sync::atomic::Ordering::SeqCst)
            == ticket
        {
            state2.stats.set_running_eta(None);
        }
        if !ok {
            // The client went away (or cancelled): a queued job leaves the queue at once (and
            // is skipped, never started), a running one stops at its next step.
            tracing::info!("progress stream closed, cancelling its job");
            cancel.cancel();
            state2.stats.dequeue(ticket);
        }
    });
    let stream = futures_util::stream::unfold(out_rx, |mut rx| async move {
        rx.recv().await.map(|b| (Ok::<_, Infallible>(b), rx))
    });
    Ok((
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache, no-transform"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::HeaderName::from_static("x-accel-buffering"), "no"),
        ],
        Body::from_stream(stream),
    )
        .into_response())
}

/// The longest side of a preview, in pixels.
const PREVIEW_SIDE: u32 = 384;

/// A step preview scaled up to at most [`PREVIEW_SIDE`] and JPEG encoded, base64.
fn preview_jpeg(rgb: &semantic_image_local::RgbImage) -> Option<(u32, u32, String)> {
    let image = image::RgbImage::from_raw(rgb.width, rgb.height, rgb.data.clone())?;
    let scale = PREVIEW_SIDE as f64 / rgb.width.max(rgb.height) as f64;
    let (w, h) = (
        ((rgb.width as f64 * scale).round() as u32).max(1),
        ((rgb.height as f64 * scale).round() as u32).max(1),
    );
    let image = image::imageops::resize(&image, w, h, image::imageops::FilterType::Triangle);
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80)
        .encode_image(&image)
        .ok()?;
    Some((w, h, base64::engine::general_purpose::STANDARD.encode(jpeg)))
}

/// The plan phase a progress report starts, if any.
fn eta_phase(progress: &Progress) -> Option<Phase> {
    Some(match progress {
        Progress::Loading { stage } => match stage {
            Stage::TextEncoder => Phase::TeLoad,
            Stage::ImageEncoder => Phase::EncoderLoad,
            Stage::VisionEncoder => Phase::VisionLoad,
            Stage::Denoiser => Phase::DitLoad,
            Stage::Decoder => Phase::VaeLoad,
            Stage::Upscaler => Phase::UpscaleLoad,
        },
        Progress::Encoding => Phase::Encode,
        Progress::EncodingImages { .. } => Phase::ImageEncode,
        Progress::EncodingReferences { .. } => Phase::VisionEncode,
        Progress::PrefillingReferences { .. } => Phase::RefPrefill,
        Progress::Preparing => Phase::Prepare,
        Progress::Step { .. } => Phase::Step,
        Progress::Finishing => Phase::Finishing,
        Progress::Decoding => Phase::Decode,
        Progress::UpscalingImage { .. } => Phase::Upscale,
        _ => return None,
    })
}

/// Adds the whole-job `progress` (0-1) and `eta_s` to an event.
fn with_eta(mut v: Value, eta: &JobEta) -> Value {
    let (progress, remaining) = eta.status();
    v["eta_raw"] = json!(remaining);
    v["progress"] = json!((progress * 1000.0).round() / 1000.0);
    v["eta_s"] = json!((remaining * 10.0).round() / 10.0);
    v
}

fn strip_raw(mut v: Value) -> Value {
    if let Some(o) = v.as_object_mut() {
        o.remove("eta_raw");
    }
    v
}

/// Forwards a job's events to the stream; false once the client is gone.
#[allow(clippy::too_many_arguments)]
pub(super) async fn stream_job(
    state: &AppState,
    ticket: u64,
    seed: u64,
    steps: u32,
    shape: JobShape,
    mut events: mpsc::UnboundedReceiver<JobEvent>,
    mut reply: oneshot::Receiver<
        Result<Vec<semantic_image_local::RgbImage>, semantic_image_local::Error>,
    >,
    out: &mpsc::Sender<Bytes>,
) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    let send = |v: Value| async move { out.send(event(&v)).await.is_ok() };
    let mut started = false;
    let mut last_step: Option<f64> = None;
    let mut image_i = 0u32;
    let mut images_n = 1u32;
    let begun = Instant::now();
    let mut eta = JobEta::new(shape, &state.timings);
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            ev = events.recv() => {
                let Some(ev) = ev else { break };
                let v = match ev {
                    JobEvent::Started => {
                        started = true;
                        json!({"type": "started"})
                    }
                    JobEvent::Progress { progress, elapsed } => {
                        if let Some(phase) = eta_phase(&progress) {
                            eta.begin(phase, &state.timings);
                        }
                        match progress {
                        Progress::Image { i, n } => {
                            image_i = i;
                            images_n = n;
                            last_step = None;
                            continue;
                        }
                        Progress::Step { i, n, sigma } => {
                            let step_time = last_step.map(|t| elapsed - t);
                            last_step = Some(elapsed);
                            json!({
                                "type": "step",
                                "image": image_i,
                                "images": images_n,
                                "step": i + 1,
                                "steps": n,
                                "sigma": sigma,
                                "elapsed": elapsed,
                                "step_time": step_time,
                            })
                        }
                        p => match phase(&p) {
                            Some(phase) => {
                                json!({"type": "phase", "phase": phase, "elapsed": elapsed})
                            }
                            None => continue,
                        },
                    }},
                    JobEvent::WaitingForGpu => json!({
                        "type": "phase",
                        "phase": "waiting for the GPU (another job is running)",
                    }),
                    JobEvent::Preview(p) => {
                        let encoded = tokio::task::spawn_blocking(move || preview_jpeg(&p.rgb)).await;
                        match encoded {
                            Ok(Some((width, height, jpeg))) => json!({
                                "type": "preview",
                                "image": p.image,
                                "step": p.step + 1,
                                "width": width,
                                "height": height,
                                "jpeg": jpeg,
                            }),
                            _ => continue,
                        }
                    }
                    JobEvent::Download(t) => {
                        eta.begin(Phase::Download, &state.timings);
                        if let Some(rest) = t.eta() {
                            eta.set_current_remaining(rest);
                        }
                        json!({
                            "type": "phase",
                            "phase": match t.verifying {
                                true => format!("verifying {}", t.file),
                                false => format!("downloading {}", t.file),
                            },
                            "download": t.json(),
                        })
                    }
                    JobEvent::Image { index, image } => {
                        eta.begin(Phase::Png, &state.timings);
                        let encoding = with_eta(json!({
                            "type": "phase",
                            "phase": "encoding the image",
                            "elapsed": begun.elapsed().as_secs_f64(),
                        }), &eta);
                        if !send(strip_raw(encoding)).await {
                            return false;
                        }
                        let encoded = tokio::task::spawn_blocking(move || {
                            image.to_png().map(|png| {
                                (
                                    image.width,
                                    image.height,
                                    base64::engine::general_purpose::STANDARD.encode(png),
                                )
                            })
                        })
                        .await;
                        match encoded {
                            Ok(Ok((width, height, png))) => json!({
                                "type": "image",
                                "index": index,
                                "seed": seed.wrapping_add(index as u64),
                                "width": width,
                                "height": height,
                                "png": png,
                            }),
                            _ => continue,
                        }
                    }
                };
                let v = with_eta(v, &eta);
                if started {
                    state.stats.set_running_eta(v["eta_raw"].as_f64());
                }
                if !send(strip_raw(v)).await {
                    return false;
                }
            }
            _ = tick.tick() => {
                let v = match started {
                    true => {
                        let v = with_eta(json!({"type": "progress"}), &eta);
                        state.stats.set_running_eta(v["eta_raw"].as_f64());
                        strip_raw(v)
                    }
                    false => {
                        // The jobs still waiting before this one (cancelled ones leave at
                        // once) plus the running one, and when this one should start.
                        let (waiting, wait_s) = state.stats.ahead_of(ticket);
                        let busy = state.stats.busy.load(SeqCst);
                        let start_in = wait_s + if busy { state.stats.running_left() } else { 0.0 };
                        let (_, duration) = eta.status();
                        json!({
                            "type": "queued",
                            "ahead": waiting + busy as u64,
                            "steps": steps,
                            "start_in_s": (start_in * 10.0).round() / 10.0,
                            "duration_s": (duration * 10.0).round() / 10.0,
                        })
                    }
                };
                if !send(v).await {
                    return false;
                }
            }
            // The client went away (the UI's cancel aborts the request).
            _ = out.closed() => return false,
            _ = tokio::time::sleep(Duration::from_secs(15)), if started => {
                // A comment keeps the connection alive and notices a gone client.
                if out.send(Bytes::from_static(b": keep-alive\n\n")).await.is_err() {
                    return false;
                }
            }
        }
    }
    // The worker dropped the events sender: the reply is there (or comes right away).
    let result = (&mut reply).await;
    eta.finish(&state.timings);
    let last = match result {
        Ok(Ok(_)) => json!({
            "type": "done",
            "elapsed": begun.elapsed().as_secs_f64(),
            "progress": 1.0,
            "eta_s": 0.0,
        }),
        Ok(Err(e)) => error_event(&ApiError::from(e)),
        Err(_) => error_event(&ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the worker dropped the job",
        )),
    };
    send(last).await
}
