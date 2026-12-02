//! Workflow endpoints (WORKFLOW_GRAPH_PLAN.md §9): the node list, validation, running a
//! ComfyUI workflow with its images, preset exports, and `wf-*` workflow presets through the
//! images API. Like every endpoint, nothing is written to disk.

// Handlers return ready responses as errors (axum's usual style).
#![allow(clippy::result_large_err)]

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Multipart, Path as UrlPath, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use semantic_image_core::workflow::{self, Code, Diagnostics, Graph, OpGraph, bind};
use semantic_image_local::exec::{InputImage, Inputs};
use semantic_image_local::{CancelToken, GenerateRequest};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use super::worker::{Job, WorkflowJob};
use super::{ApiError, AppState, CancelOnDrop, Params};
use crate::workflow::{WorkflowPreset, compile_resolved, model_paths};

/// `--workflows`: whether user workflows run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkflowsMode {
    #[default]
    On,
    Off,
    /// `/v1/workflows/validate` only.
    ValidateOnly,
}

impl std::str::FromStr for WorkflowsMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            "validate-only" => Ok(Self::ValidateOnly),
            _ => Err(format!("expected on, off or validate-only, got {s:?}")),
        }
    }
}

fn disabled() -> ApiError {
    ApiError::new(
        StatusCode::FORBIDDEN,
        "workflows are disabled on this server (serve --workflows)",
    )
    .code("workflows_disabled")
}

/// A 422 with the diagnostics.
fn unprocessable(d: &Diagnostics) -> Response {
    let code = match d.has(Code::MissingFile) {
        true => "MissingFile",
        false => "invalid_workflow",
    };
    let message = d
        .errors()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join("; ");
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        axum::Json(json!({
            "error": {"message": message, "type": "invalid_request_error", "code": code},
            "errors": d.to_json(),
        })),
    )
        .into_response()
}

fn graph_error(d: Diagnostics) -> Response {
    unprocessable(&d)
}

/// The workflow and the other parts of a request: a JSON body (the graph, bare or in a
/// `{"prompt", "extra_data"}` / `{"workflow": …}` wrapper) or multipart (`workflow`, images,
/// fields).
struct WorkflowRequest {
    graph: Graph,
    images: BTreeMap<String, Bytes>,
    fields: Params,
    stream: bool,
}

async fn read_request(state: &AppState, req: Request) -> Result<WorkflowRequest, Response> {
    let multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("multipart/form-data"));
    let bad = |m: String| ApiError::new(StatusCode::BAD_REQUEST, m).into_response();
    if !multipart {
        let limit = state.cfg.max_upload_bytes;
        let body = axum::body::to_bytes(req.into_body(), limit)
            .await
            .map_err(|e| bad(format!("reading the body: {e}")))?;
        let v: Value = serde_json::from_slice(&body).map_err(|e| {
            graph_error(Diagnostics::one(workflow::Diag::new(
                Code::Parse,
                format!("not valid JSON: {e}"),
            )))
        })?;
        let v = match v.get("workflow") {
            Some(w) => w.clone(),
            None => v,
        };
        let graph = Graph::from_value(&v).map_err(graph_error)?;
        return Ok(WorkflowRequest {
            graph,
            images: BTreeMap::new(),
            fields: Params::default(),
            stream: false,
        });
    }
    let mut mp = Multipart::from_request(req, &())
        .await
        .map_err(|e| bad(e.body_text()))?;
    let mut graph = None;
    let mut images = BTreeMap::new();
    let mut fields = Params::default();
    let mut stream = false;
    while let Some(field) = mp
        .next_field()
        .await
        .map_err(|e| bad(format!("reading the form: {e}")))?
    {
        let name = field.name().unwrap_or_default().to_string();
        let is_file = field.file_name().is_some();
        let bytes = field
            .bytes()
            .await
            .map_err(|e| bad(format!("reading {name}: {e}")))?;
        match name.as_str() {
            "workflow" => graph = Some(Graph::from_bytes(&bytes).map_err(graph_error)?),
            "stream" => stream = matches!(String::from_utf8_lossy(&bytes).trim(), "true" | "1"),
            _ if is_file => {
                images.insert(name, bytes);
            }
            _ => fields
                .set(&name, String::from_utf8_lossy(&bytes).into_owned())
                .map_err(IntoResponse::into_response)?,
        }
    }
    let graph = graph.ok_or_else(|| {
        ApiError::invalid("workflow", "the form has no workflow part").into_response()
    })?;
    Ok(WorkflowRequest {
        graph,
        images,
        fields,
        stream,
    })
}

/// The binding of the request's fields.
fn bind_params(p: &Params) -> Result<bind::BindParams, ApiError> {
    let size = match p.size.as_deref() {
        None | Some("auto") => None,
        Some(s) => {
            let (w, h) = s
                .split_once('x')
                .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
                .ok_or_else(|| ApiError::invalid("size", format!("invalid size {s:?}")))?;
            Some((w, h))
        }
    };
    let loras = match p.lora.as_deref().filter(|l| !l.trim().is_empty()) {
        None => vec![],
        Some(list) => list
            .split(',')
            .map(|item| {
                let item = item.trim();
                let (name, strength) = match item.rsplit_once(':') {
                    Some((n, s)) if s.parse::<f32>().is_ok() => (n, s.parse().unwrap_or(1.0)),
                    _ => (item, 1.0),
                };
                crate::workflow::safe_name(name)
                    .map(|n| (n.to_string(), strength))
                    .map_err(|e| ApiError::invalid("lora", e))
            })
            .collect::<Result<_, _>>()?,
    };
    Ok(bind::BindParams {
        prompt: p.prompt.clone().filter(|s| !s.trim().is_empty()),
        negative_prompt: p.negative_prompt.clone(),
        size,
        seed: p.seed,
        steps: p.steps,
        cfg: p.cfg,
        sampler: p.sampler.clone(),
        scheduler: p.scheduler.clone(),
        n: p.n,
        strength: p.strength,
        loras,
        upscale: None,
        cache: p.cache,
        eval_last_step: p.eval_last_step,
        cfg_until: p.cfg_until,
        preview: p.preview,
    })
}

pub async fn nodes() -> axum::Json<Value> {
    axum::Json(workflow::registry::nodes_json())
}

/// `POST /v1/workflows/validate`: never loads models.
pub(super) async fn validate(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if state.cfg.workflows == WorkflowsMode::Off {
        return disabled().into_response();
    }
    let r = match read_request(&state, req).await {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let models_dir = state.cfg.models_dir.clone();
    let graph = r.graph;
    let result = tokio::task::spawn_blocking(move || {
        let resolver = crate::workflow::ModelsResolver {
            models_dir: models_dir.as_deref(),
        };
        let (mut ops, warnings) = workflow::compile(&graph, &resolver)?;
        let missing = workflow::resolve_files(&mut ops, &resolver);
        Ok::<_, Diagnostics>((ops, warnings, missing))
    })
    .await;
    match result {
        Ok(Ok((ops, warnings, missing))) => {
            let outline = semantic_image_local::exec::plan::static_outline(&ops);
            axum::Json(json!({
                "ok": !missing.has_errors(),
                "summary": ops.summary(),
                "images": ops.input_names(),
                "plan_outline": outline.phases.iter().map(|p| format!("{p:?}")).collect::<Vec<_>>(),
                "warnings": warnings.to_json(),
                "missing_files": missing.errors().map(|d| d.message.clone()).collect::<Vec<_>>(),
            }))
            .into_response()
        }
        Ok(Err(d)) => unprocessable(&d),
        Err(e) => ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

/// Compiles a bound workflow, resolves its files and decodes its images, on a blocking thread.
async fn prepare(
    state: &AppState,
    graph: Graph,
    images: BTreeMap<String, Bytes>,
) -> Result<(OpGraph, Inputs, usize), Response> {
    let models_dir = state.cfg.models_dir.clone();
    let max_pixels = state.cfg.max_input_pixels;
    let registry = state.cfg.registry.clone();
    tokio::task::spawn_blocking(move || {
        let (ops, warnings) = compile_resolved(&graph, models_dir.as_deref()).map_err(|d| unprocessable(&d))?;
        for w in warnings.warnings() {
            tracing::debug!("workflow: {w}");
        }
        let mut inputs = Inputs::new();
        for name in ops.input_names() {
            let Some(bytes) = images.get(name) else {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    format!("MissingImage: the workflow loads {name:?}; attach it as a form part of that name"),
                )
                .code("MissingImage")
                .into_response());
            };
            let limits = semantic_image_core::reference::RefLimits {
                max_pixels,
                ..Default::default()
            };
            let source = semantic_image_core::reference::SourceImage::decode(
                bytes,
                &limits,
                semantic_image_core::reference::AlphaMode::Drop,
            )
            .map_err(|e| ApiError::invalid("image", format!("{name}: {e}")).into_response())?;
            inputs.insert(name.to_string(), InputImage::Source(source));
        }
        let paths = model_paths(&ops, models_dir.as_deref(), true).map_err(|e| {
            unprocessable(&Diagnostics::one(workflow::Diag::new(Code::MissingFile, format!("{e:#}"))))
        })?;
        // One pipeline per distinct model set; presets with the same files share it.
        let set = registry.intern(paths);
        Ok((ops, inputs, set))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response())?
}

/// Runs a compiled workflow: the images response, or the progress stream.
#[allow(clippy::too_many_arguments)]
async fn run(
    state: &Arc<AppState>,
    permit: mpsc::Permit<'_, Job>,
    headers: &HeaderMap,
    ops: OpGraph,
    inputs: Inputs,
    model_set: usize,
    url: bool,
    stream: bool,
    model_name: String,
) -> Response {
    let n = ops.image_count();
    let seed = ops.sample_spec().map_or(0, |s| s.seed);
    let preview = ops.options.preview;
    let cancel = CancelToken::new();
    let (reply, rx) = oneshot::channel();
    let ticket = state
        .next_ticket
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        + 1;
    let outline = semantic_image_local::exec::plan::static_outline(&ops);
    let shape = super::eta::JobShape {
        model: model_name.clone(),
        family: semantic_image_core::gguf_meta::ModelFamily::Krea2,
        images: n,
        steps: ops.sample_spec().map_or(0, |s| s.steps),
        evals: 1,
        megapixels: 1.0,
        low_steps: 0,
        low_megapixels: 0.0,
        init_image: false,
        references: 0,
        download_bytes: 0,
        upscale: 0,
        outline: Some(outline),
    };
    let estimate = super::eta::JobEta::new(shape.clone(), &state.timings)
        .status()
        .1;
    state.stats.enqueue(ticket, estimate);
    let (events, events_rx) = match stream {
        true => {
            let (tx, rx) = mpsc::unbounded_channel();
            (Some(tx), Some(rx))
        }
        false => (None, None),
    };
    let steps = shape.steps;
    permit.send(Job {
        model_set: Some(model_set),
        preset: 0,
        loras: vec![],
        prefetch: None,
        req: GenerateRequest::default(),
        n,
        cancel: cancel.clone(),
        reply,
        ticket,
        events,
        preview,
        workflow: Some(Box::new(WorkflowJob { ops, inputs })),
    });
    if let Some(events_rx) = events_rx {
        let (out, out_rx) = mpsc::channel::<Bytes>(16);
        let _ = out.try_send(Bytes::from(format!(": {}\n\n", " ".repeat(2048))));
        let state2 = state.clone();
        tokio::spawn(async move {
            let ok =
                super::ui::stream_job(&state2, ticket, seed, steps, shape, events_rx, rx, &out)
                    .await;
            if !ok {
                cancel.cancel();
                state2.stats.dequeue(ticket);
            }
        });
        let stream = futures_util::stream::unfold(out_rx, |mut rx| async move {
            rx.recv().await.map(|b| (Ok::<_, Infallible>(b), rx))
        });
        return (
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (header::CACHE_CONTROL, "no-cache, no-transform"),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                (header::HeaderName::from_static("x-accel-buffering"), "no"),
            ],
            Body::from_stream(stream),
        )
            .into_response();
    }
    let mut guard = CancelOnDrop(Some(cancel), Some((state.stats.clone(), ticket)));
    let result = rx.await;
    guard.0 = None;
    let images = match result {
        Ok(Ok(images)) => images,
        Ok(Err(e)) => return ApiError::from(e).into_response(),
        Err(_) => {
            return ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the worker dropped the job",
            )
            .into_response();
        }
    };
    match super::respond(state, headers, images, url, 0).await {
        Ok(mut v) => {
            v.0["model"] = json!(model_name);
            v.into_response()
        }
        Err(e) => e.into_response(),
    }
}

fn response_url(p: &Params) -> Result<bool, ApiError> {
    match p.response_format.as_deref().unwrap_or("b64_json") {
        "b64_json" => Ok(false),
        "url" => Ok(true),
        f => Err(ApiError::invalid(
            "response_format",
            format!("invalid response_format {f:?}; expected b64_json or url"),
        )),
    }
}

/// `POST /v1/workflows/run` (multipart: `workflow`, images named by their `LoadImage.image`,
/// optional fields).
pub(super) async fn run_workflow(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    req: Request,
) -> Response {
    if state.cfg.workflows != WorkflowsMode::On {
        return disabled().into_response();
    }
    // The queue place first, before reading uploads.
    let permit = match super::reserve(&state) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let r = match read_request(&state, req).await {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let mut graph = r.graph;
    let (params, url) = match bind_params(&r.fields).and_then(|b| Ok((b, response_url(&r.fields)?)))
    {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    if let Some(n) = params.n
        && (n == 0 || n > state.cfg.max_n)
    {
        return ApiError::invalid("n", format!("n must be in 1..={}", state.cfg.max_n))
            .into_response();
    }
    if let Err(d) = bind::bind(&mut graph, &params, &BTreeMap::new()) {
        return unprocessable(&d);
    }
    let (ops, inputs, set) = match prepare(&state, graph, r.images).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if let Err(e) = check_limits(&state, &ops) {
        return e.into_response();
    }
    run(
        &state,
        permit,
        &headers,
        ops,
        inputs,
        set,
        url,
        r.stream,
        "workflow".into(),
    )
    .await
}

fn check_limits(state: &AppState, ops: &OpGraph) -> Result<(), ApiError> {
    if ops.image_count() > state.cfg.max_n {
        return Err(ApiError::invalid(
            "n",
            format!("at most {} images per request", state.cfg.max_n),
        ));
    }
    if let Some(s) = ops.sample_spec()
        && s.width.max(s.height) > state.cfg.max_side
    {
        return Err(ApiError::invalid(
            "size",
            format!("the largest side is {}", state.cfg.max_side),
        ));
    }
    Ok(())
}

/// A `wf-*` workflow preset through `/v1/images/generations` (JSON parameters bound to it).
pub(super) async fn generate_preset(
    state: &Arc<AppState>,
    permit: mpsc::Permit<'_, Job>,
    headers: &HeaderMap,
    preset: &WorkflowPreset,
    params: &Params,
    stream: bool,
) -> Response {
    if state.cfg.workflows != WorkflowsMode::On {
        return disabled().into_response();
    }
    let mut graph = preset.graph.clone();
    let bound = match bind_params(params).and_then(|b| Ok((b, response_url(params)?))) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let (mut p, url) = bound;
    if p.seed.is_none() {
        p.seed = Some(crate::random_seed());
    }
    if let Err(d) = bind::bind(&mut graph, &p, &preset.bind) {
        return unprocessable(&d);
    }
    let (ops, inputs, set) = match prepare(state, graph, BTreeMap::new()).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if let Err(e) = check_limits(state, &ops) {
        return e.into_response();
    }
    run(
        state,
        permit,
        headers,
        ops,
        inputs,
        set,
        url,
        stream,
        preset.id.clone(),
    )
    .await
}

/// `GET /v1/presets/{id}/workflow`: the preset as a portable ComfyUI workflow.
pub(super) async fn preset_workflow(
    State(state): State<Arc<AppState>>,
    UrlPath(id): UrlPath<String>,
) -> Result<axum::Json<Value>, ApiError> {
    if let Some(w) = state.cfg.workflow_presets.iter().find(|w| w.id == id) {
        return Ok(axum::Json(workflow::build::portable(&w.graph).to_json()));
    }
    let i = super::select_preset(&state.cfg, Some(&id), None)?;
    let preset = state.cfg.registry.preset(i);
    Ok(axum::Json(crate::workflow::preset_graph(preset).to_json()))
}

/// The `/v1/models` entries of the workflow presets.
pub fn models_json(presets: &[WorkflowPreset]) -> Vec<Value> {
    presets
        .iter()
        .map(|w| {
            json!({
                "id": w.id,
                "object": "model",
                "created": 0,
                "owned_by": "workflow",
                "name": w.name,
                "description": w.description,
                // The UI's "Workflow" model group, one mode per workflow.
                "model": "workflow",
                "model_name": "Workflow",
                "mode": w.name,
                "workflow": true,
                "status": "ready",
                "defaults": { "prompt": w.example_prompt },
            })
        })
        .collect()
}
