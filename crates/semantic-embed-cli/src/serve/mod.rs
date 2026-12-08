use std::{num::NonZeroUsize, path::Path, sync::Arc};

use anyhow::Context;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path as UrlPath, Request, State, rejection::PathRejection},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::Response,
    routing::{get, post},
};
use clap::Args as ClapArgs;
use semantic_embed_local::{
    DEFAULT_EMBEDDER, DEFAULT_RERANKER, DeviceKind, LoadOptions, Metric, ModelKind, ModelSpec,
    MrlDims, device, find,
};
use serde::Serialize;
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;

use self::{
    api::ApiError,
    models::Target,
    worker::{Loaded, Queue},
};
use crate::kind_name;

mod api;
mod models;
mod worker;

const BLOCKING_THREADS: usize = 4;

#[derive(ClapArgs)]
pub(crate) struct Args {
    #[arg(long, env = "SEMANTIC_EMBED_BIND", default_value = "127.0.0.1:8095")]
    bind: String,
    /// Served embedder IDs, in default-model order.
    #[arg(long, num_args = 1.., value_delimiter = ',')]
    embedder: Vec<String>,
    /// Served reranker IDs, in default-model order.
    #[arg(long, num_args = 1.., value_delimiter = ',')]
    reranker: Vec<String>,
    /// Load all configured models before accepting requests.
    #[arg(long)]
    preload: bool,
    #[arg(long, env = "SEMANTIC_EMBED_QUEUE", default_value = "64")]
    queue: NonZeroUsize,
    #[arg(long, env = "SEMANTIC_EMBED_MAX_INPUTS", default_value = "512")]
    max_inputs: NonZeroUsize,
    #[arg(
        long,
        env = "SEMANTIC_EMBED_MAX_REQUEST_CHARS",
        default_value = "4194304"
    )]
    max_request_chars: NonZeroUsize,
    #[arg(long, env = "SEMANTIC_EMBED_API_KEY", hide_env_values = true, value_parser = clap::builder::NonEmptyStringValueParser::new())]
    api_key: Option<String>,
}

struct App {
    targets: Vec<Arc<Target>>,
    loaded: Loaded,
    queue: Arc<Queue>,
    max_inputs: usize,
    max_request_chars: usize,
}

impl App {
    fn target(&self, id: Option<&str>, kind: ModelKind) -> Result<Arc<Target>, ApiError> {
        self.targets
            .iter()
            .find(|target| target.spec.kind == kind && id.is_none_or(|id| id == target.spec.id))
            .cloned()
            .ok_or_else(|| ApiError::model_not_found(id))
    }
}

fn router(app: App, api_key: Option<String>) -> Router {
    // An escaped astral scalar takes 12 JSON bytes. Include room for framing.
    let max_body = app
        .max_request_chars
        .saturating_mul(12)
        .saturating_add(app.max_inputs.saturating_mul(32))
        .saturating_add(64 * 1024);
    let app = Arc::new(app);
    let admission = api::AdmissionState::new(app.queue.clone(), BLOCKING_THREADS);
    let inference = Router::new()
        .route("/embeddings", post(api::embed))
        .route("/rerank", post(api::rerank))
        .route_layer(middleware::from_fn_with_state(admission, api::admit))
        .layer(DefaultBodyLimit::max(max_body));
    let mut v1 = inference
        .route("/models", get(list_models))
        .route("/models/{id}", get(get_model))
        .fallback(|| async { ApiError::new(StatusCode::NOT_FOUND, "Unknown endpoint") })
        .method_not_allowed_fallback(|| async {
            ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "Method not allowed")
        })
        .layer(DefaultBodyLimit::max(max_body));
    if let Some(key) = api_key {
        v1 = v1.layer(middleware::from_fn_with_state(Arc::new(key), authorize));
    }
    Router::new()
        .route("/health", get(health))
        .nest("/v1", v1)
        .with_state(app)
}

async fn authorize(
    State(key): State<Arc<String>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let candidate = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, token)| token);
    if candidate.is_some_and(|token| bool::from(token.as_bytes().ct_eq(key.as_bytes()))) {
        Ok(next.run(request).await)
    } else {
        Err(ApiError::new(StatusCode::UNAUTHORIZED, "Invalid API key").code("invalid_api_key"))
    }
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelDescriptor>,
}

#[derive(Serialize)]
struct ModelDescriptor {
    id: &'static str,
    object: &'static str,
    created: u32,
    owned_by: &'static str,
    kind: &'static str,
    dims: u32,
    mrl_dims: ModelDimensions,
    max_tokens: usize,
    query_prefix: Option<&'static str>,
    document_prefix: Option<&'static str>,
    normalized: bool,
    metric: &'static str,
    repo: &'static str,
    revision: &'static str,
    license: &'static str,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ModelDimensions {
    List(&'static [u32]),
    Range { min: u32, max: u32 },
}

async fn list_models(State(app): State<Arc<App>>) -> Json<ModelList> {
    Json(ModelList {
        object: "list",
        data: app
            .targets
            .iter()
            .map(|target| describe(target.spec))
            .collect(),
    })
}

async fn get_model(
    State(app): State<Arc<App>>,
    path: Result<UrlPath<String>, PathRejection>,
) -> Result<Json<ModelDescriptor>, ApiError> {
    let UrlPath(id) =
        path.map_err(|error| ApiError::new(StatusCode::BAD_REQUEST, error.body_text()))?;
    let target = app
        .targets
        .iter()
        .find(|target| target.spec.id == id)
        .ok_or_else(|| ApiError::model_not_found(Some(&id)))?;
    Ok(Json(describe(target.spec)))
}

fn describe(spec: &ModelSpec) -> ModelDescriptor {
    ModelDescriptor {
        id: spec.id,
        object: "model",
        created: 0,
        owned_by: "semantic-ai",
        kind: kind_name(spec.kind),
        dims: spec.dims,
        mrl_dims: match spec.mrl_dims {
            MrlDims::Fixed => ModelDimensions::List(&[]),
            MrlDims::List(dims) => ModelDimensions::List(dims),
            MrlDims::Range { min, max } => ModelDimensions::Range { min, max },
        },
        max_tokens: spec.max_tokens,
        query_prefix: spec.prompts.query,
        document_prefix: spec.prompts.document,
        normalized: spec.normalized,
        metric: match spec.metric {
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
        },
        repo: spec.repo,
        revision: spec.revision,
        license: spec.license,
    }
}

#[derive(Serialize)]
struct Health {
    status: &'static str,
    loaded: Vec<&'static str>,
}

async fn health(State(app): State<Arc<App>>) -> (StatusCode, Json<Health>) {
    if app.queue.is_closed() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(Health {
                status: "unavailable",
                loaded: Vec::new(),
            }),
        );
    }
    let loaded = app.loaded.lock().unwrap();
    let ids = app
        .targets
        .iter()
        .map(|target| target.spec.id)
        .filter(|id| loaded.contains(id))
        .collect();
    (
        StatusCode::OK,
        Json(Health {
            status: "ok",
            loaded: ids,
        }),
    )
}

fn selected_models(
    mut embedders: Vec<String>,
    mut rerankers: Vec<String>,
) -> Result<Vec<&'static ModelSpec>, anyhow::Error> {
    if embedders.is_empty() && rerankers.is_empty() {
        embedders.push(DEFAULT_EMBEDDER.into());
        rerankers.push(DEFAULT_RERANKER.into());
    }
    let mut specs = Vec::new();
    for (ids, kind) in [
        (embedders, ModelKind::Embedder),
        (rerankers, ModelKind::Reranker),
    ] {
        for id in ids {
            let spec = find(&id)?;
            anyhow::ensure!(spec.kind == kind, "{id} is not a {}", kind_name(kind));
            if !specs
                .iter()
                .any(|existing: &&ModelSpec| existing.id == spec.id)
            {
                specs.push(spec);
            }
        }
    }
    Ok(specs)
}

pub(crate) fn run(args: Args, dir: Option<&Path>, kind: DeviceKind) -> Result<(), anyhow::Error> {
    anyhow::ensure!(
        args.queue.get() <= Semaphore::MAX_PERMITS - BLOCKING_THREADS,
        "queue capacity is too large"
    );
    let specs = selected_models(args.embedder, args.reranker)?;
    let options = LoadOptions {
        device: device(kind)?,
        ..LoadOptions::default()
    };
    let targets = specs
        .into_iter()
        .map(|spec| {
            Target::prepare(spec, dir, &options)
                .map(Arc::new)
                .with_context(|| format!("could not prepare served model {:?}", spec.id))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let preload = if args.preload {
        targets.clone()
    } else {
        Vec::new()
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(BLOCKING_THREADS)
        .enable_all()
        .build()?;
    let (result, worker) = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(&args.bind).await?;
        let loaded = Loaded::default();
        let worker::Worker {
            queue,
            startup,
            thread,
        } = worker::spawn(args.queue.get(), preload, loaded.clone())?;
        let result = async {
            startup.await?.context("could not preload served models")?;
            let queue = Arc::new(queue);
            eprintln!("listening on http://{}", listener.local_addr()?);
            axum::serve(
                listener,
                router(
                    App {
                        targets,
                        loaded,
                        queue: queue.clone(),
                        max_inputs: args.max_inputs.get(),
                        max_request_chars: args.max_request_chars.get(),
                    },
                    args.api_key,
                ),
            )
            .with_graceful_shutdown(async move {
                let _ = tokio::signal::ctrl_c().await;
                queue.close();
            })
            .await?;
            Ok::<(), anyhow::Error>(())
        }
        .await;
        Ok::<_, anyhow::Error>((result, thread))
    })?;
    drop(runtime);
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("inference worker panicked"))?;
    result
}

#[cfg(test)]
mod tests;
