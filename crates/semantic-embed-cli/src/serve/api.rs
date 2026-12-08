use std::{sync::Arc, time::Duration};

use axum::{
    Extension, Json,
    body::Bytes,
    extract::{FromRequest, Request, State},
    http::{StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use semantic_embed_local::{
    EmbedError, Encoded, InputType, ModelKind, TruncationPolicy, encode_base64_f32,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::{
    App,
    models::Target,
    worker::{Failure, Job, Operation, Output, Queue, Reply, SubmitError},
};

#[derive(Debug)]
pub(super) struct ApiError {
    status: StatusCode,
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    #[serde(rename = "type")]
    kind: &'static str,
    message: String,
    param: Option<&'static str>,
    code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        let kind = match status.as_u16() {
            429 => "requests",
            500.. => "server_error",
            _ => "invalid_request_error",
        };
        Self {
            status,
            error: ErrorBody {
                kind,
                message: message.into(),
                param: None,
                code: None,
            },
        }
    }

    fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        let mut error = Self::new(StatusCode::BAD_REQUEST, message);
        error.error.param = Some(param);
        error
    }

    pub fn code(mut self, code: &'static str) -> Self {
        self.error.code = Some(code);
        self
    }

    pub fn model_not_found(id: Option<&str>) -> Self {
        let message = match id {
            Some(id) => format!("Model {id:?} is unavailable for this endpoint"),
            None => "No model is configured for this endpoint".into(),
        };
        let mut error = Self::new(StatusCode::NOT_FOUND, message).code("model_not_found");
        error.error.param = Some("model");
        error
    }

    fn internal(error: impl std::fmt::Display) -> Self {
        tracing::error!(%error, "embedding API request failed");
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "Model service failed")
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        #[derive(Serialize)]
        struct Envelope {
            error: ErrorBody,
        }
        let mut response = (self.status, Json(Envelope { error: self.error })).into_response();
        if self.status == StatusCode::TOO_MANY_REQUESTS {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, "1".parse().unwrap());
        }
        response
    }
}

impl From<SubmitError> for ApiError {
    fn from(error: SubmitError) -> Self {
        match error {
            SubmitError::Full => {
                Self::new(StatusCode::TOO_MANY_REQUESTS, "Inference queue is full")
                    .code("rate_limit_exceeded")
            }
            SubmitError::Closed => {
                Self::new(StatusCode::SERVICE_UNAVAILABLE, "Inference worker stopped")
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct AdmissionState {
    queue: Arc<Queue>,
    permits: Arc<Semaphore>,
}

impl AdmissionState {
    pub fn new(queue: Arc<Queue>, blocking_threads: usize) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(queue.capacity() + blocking_threads)),
            queue,
        }
    }
}

#[derive(Clone)]
pub(super) struct Admission(Arc<OwnedSemaphorePermit>);

pub(super) async fn admit(
    State(state): State<AdmissionState>,
    mut request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    state.queue.check_available()?;
    let permit = state
        .permits
        .try_acquire_owned()
        .map_err(SubmitError::from)?;
    let admission = Admission(Arc::new(permit));
    request.extensions_mut().insert(admission.clone());
    let response = next.run(request).await;
    drop(admission);
    Ok(response)
}

const BODY_READ_TIMEOUT: Duration = Duration::from_secs(10);

async fn body(request: Request) -> Result<Bytes, ApiError> {
    let is_json = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<mime::Mime>().ok())
        .is_some_and(|mime| {
            mime.type_() == mime::APPLICATION
                && (mime.subtype() == mime::JSON || mime.suffix() == Some(mime::JSON))
        });
    if !is_json {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "Expected a JSON request body",
        ));
    }
    tokio::time::timeout(BODY_READ_TIMEOUT, Bytes::from_request(request, &()))
        .await
        .map_err(|_| {
            ApiError::new(
                StatusCode::REQUEST_TIMEOUT,
                "Timed out reading request body",
            )
        })?
        .map_err(|error| {
            let status = match error.status() {
                StatusCode::PAYLOAD_TOO_LARGE => StatusCode::PAYLOAD_TOO_LARGE,
                _ => StatusCode::BAD_REQUEST,
            };
            ApiError::new(status, error.body_text())
        })
}

fn parse<T: DeserializeOwned>(body: &Bytes) -> Result<T, ApiError> {
    Json::from_bytes(body)
        .map(|Json(request)| request)
        .map_err(|error| ApiError::new(StatusCode::BAD_REQUEST, error.body_text()))
}

async fn blocking<T: Send + 'static>(
    admission: &Admission,
    task: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    let admission = admission.clone();
    tokio::task::spawn_blocking(move || {
        // A dropped request may leave a running blocking task holding body or output memory.
        let result = task();
        drop(admission.0);
        result
    })
    .await
    .map_err(ApiError::internal)?
}

#[derive(Deserialize)]
pub(super) struct EmbedRequest {
    model: Option<String>,
    input: Value,
    dimensions: Option<Value>,
    encoding_format: Option<EncodingFormat>,
    input_type: Option<Role>,
    truncate: Option<bool>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Role {
    Raw,
    Query,
    Document,
}

#[derive(Deserialize)]
pub(super) struct RerankRequest {
    model: Option<String>,
    query: String,
    documents: Vec<Document>,
    top_n: Option<usize>,
    return_documents: Option<bool>,
    truncate: Option<bool>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Document {
    Text(String),
    Object { text: String },
}

impl Document {
    fn into_text(self) -> String {
        match self {
            Self::Text(text) | Self::Object { text } => text,
        }
    }
}

fn truncation(enabled: Option<bool>) -> TruncationPolicy {
    if enabled.unwrap_or(true) {
        TruncationPolicy::Truncate
    } else {
        TruncationPolicy::Error
    }
}

fn embedding_inputs(input: Value, max_inputs: usize) -> Result<Vec<String>, ApiError> {
    match input {
        Value::String(text) => Ok(vec![text]),
        Value::Array(values) if !values.is_empty() => {
            let token_id = |value: &Value| value.is_i64() || value.is_u64();
            if values.iter().all(token_id)
                || values
                    .iter()
                    .all(|value| value.as_array().is_some_and(|ids| ids.iter().all(token_id)))
            {
                return Err(
                    ApiError::invalid("input", "Token ID inputs are unsupported")
                        .code("unsupported"),
                );
            }
            if values.len() > max_inputs {
                return Err(ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Too many inputs",
                ));
            }
            values
                .into_iter()
                .map(|value| match value {
                    Value::String(text) => Ok(text),
                    _ => Err(ApiError::invalid(
                        "input",
                        "Expected a string or an array of strings",
                    )),
                })
                .collect()
        }
        _ => Err(ApiError::invalid(
            "input",
            "Expected a string or a nonempty array of strings",
        )),
    }
}

fn validate_limits(
    app: &App,
    texts: &[String],
    query: &str,
    param: &'static str,
) -> Result<(), ApiError> {
    if texts.is_empty() {
        return Err(ApiError::invalid(param, "At least one input is required"));
    }
    if texts.len() > app.max_inputs {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Too many inputs",
        ));
    }
    let chars = std::iter::once(query)
        .chain(texts.iter().map(String::as_str))
        .flat_map(str::chars)
        .take(app.max_request_chars.saturating_add(1))
        .count();
    if chars > app.max_request_chars {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Too many input characters",
        ));
    }
    Ok(())
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}

impl Usage {
    fn from_encoded(inputs: &[Encoded]) -> Self {
        let tokens = inputs.iter().map(|input| input.ids.len()).sum();
        Self {
            prompt_tokens: tokens,
            total_tokens: tokens,
        }
    }
}

fn tokenization_error(param: &'static str, error: EmbedError) -> ApiError {
    match error {
        EmbedError::InvalidInput(_) | EmbedError::Tokenizer(_) => {
            ApiError::invalid(param, error.to_string())
        }
        _ => ApiError::internal(error),
    }
}

async fn submit(
    app: &App,
    target: Arc<Target>,
    operation: Operation,
    inputs: Vec<Encoded>,
    param: &'static str,
) -> Result<Vec<Output>, ApiError> {
    let (job, response) = Job::new(target, operation, inputs);
    app.queue.try_submit(job)?;
    match response.await {
        Ok(Reply::Complete(outputs)) => Ok(outputs),
        Ok(Reply::Failed(Failure::Input(message))) => Err(ApiError::invalid(param, message)),
        Ok(Reply::Failed(Failure::Internal)) => Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Model service failed",
        )),
        Err(_) if app.queue.is_closed() => Err(SubmitError::Closed.into()),
        Err(_) => Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Inference worker dropped the reply",
        )),
    }
}

#[derive(Serialize)]
struct Embeddings {
    object: &'static str,
    model: &'static str,
    data: Vec<Embedding>,
    usage: Usage,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    truncated: Vec<usize>,
}

#[derive(Serialize)]
struct Embedding {
    object: &'static str,
    index: usize,
    embedding: Vector,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Vector {
    Float(Vec<f32>),
    Base64(String),
}

pub(super) async fn embed(
    State(app): State<Arc<App>>,
    Extension(admission): Extension<Admission>,
    request: Request,
) -> Result<Response, ApiError> {
    let bytes = body(request).await?;
    let (target, operation, inputs, format) = blocking(&admission, {
        let app = app.clone();
        move || {
            let request: EmbedRequest = parse(&bytes)?;
            let texts = embedding_inputs(request.input, app.max_inputs)?;
            validate_limits(&app, &texts, "", "input")?;
            let target = app.target(request.model.as_deref(), ModelKind::Embedder)?;
            let dims = request
                .dimensions
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(|dims| u32::try_from(dims).ok())
                        .ok_or_else(|| {
                            ApiError::invalid("dimensions", "Expected a positive integer")
                        })
                })
                .transpose()?;
            let dims = target
                .spec
                .validate_dims(dims)
                .map_err(|error| ApiError::invalid("dimensions", error.to_string()))?;
            let role = match request.input_type {
                None | Some(Role::Raw) => InputType::Raw,
                Some(Role::Query) => InputType::Query,
                Some(Role::Document) => InputType::Document,
            };
            app.queue.check_available()?;
            let refs: Vec<_> = texts.iter().map(String::as_str).collect();
            let inputs = target
                .tokenizer
                .encode(&refs, role, truncation(request.truncate))
                .map_err(|error| tokenization_error("input", error))?;
            Ok((
                target,
                Operation::Embed { role, dims },
                inputs,
                request.encoding_format.unwrap_or_default(),
            ))
        }
    })
    .await?;
    let usage = Usage::from_encoded(&inputs);
    let truncated = inputs
        .iter()
        .enumerate()
        .filter_map(|(index, input)| input.truncated.then_some(index))
        .collect();
    let model = target.spec.id;
    let outputs = submit(&app, target, operation, inputs, "input").await?;
    blocking(&admission, move || {
        let data = outputs
            .into_iter()
            .enumerate()
            .map(|(index, output)| {
                let Output::Vector(vector) = output else {
                    unreachable!("embedding jobs return vectors");
                };
                let embedding = match format {
                    EncodingFormat::Float => Vector::Float(vector),
                    EncodingFormat::Base64 => Vector::Base64(encode_base64_f32(&vector)),
                };
                Embedding {
                    object: "embedding",
                    index,
                    embedding,
                }
            })
            .collect();
        Ok(Json(Embeddings {
            object: "list",
            model,
            data,
            usage,
            truncated,
        })
        .into_response())
    })
    .await
}

#[derive(Serialize)]
struct Reranking<'a> {
    model: &'static str,
    results: Vec<RankedDocument<'a>>,
    usage: Usage,
}

#[derive(Serialize)]
struct RankedDocument<'a> {
    index: usize,
    relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    document: Option<DocumentText<'a>>,
}

#[derive(Serialize)]
struct DocumentText<'a> {
    text: &'a str,
}

pub(super) async fn rerank(
    State(app): State<Arc<App>>,
    Extension(admission): Extension<Admission>,
    request: Request,
) -> Result<Response, ApiError> {
    let bytes = body(request).await?;
    let (target, inputs, top_n, documents) = blocking(&admission, {
        let app = app.clone();
        move || {
            let request: RerankRequest = parse(&bytes)?;
            let documents: Vec<_> = request
                .documents
                .into_iter()
                .map(Document::into_text)
                .collect();
            validate_limits(&app, &documents, &request.query, "documents")?;
            let target = app.target(request.model.as_deref(), ModelKind::Reranker)?;
            app.queue.check_available()?;
            let refs: Vec<_> = documents.iter().map(String::as_str).collect();
            let inputs = target
                .tokenizer
                .encode_pairs(&request.query, &refs, truncation(request.truncate))
                .map_err(|error| tokenization_error("documents", error))?;
            let documents = request
                .return_documents
                .unwrap_or_default()
                .then_some(documents);
            Ok((
                target,
                inputs,
                request.top_n.unwrap_or(usize::MAX),
                documents,
            ))
        }
    })
    .await?;
    let usage = Usage::from_encoded(&inputs);
    let model = target.spec.id;
    let outputs = submit(&app, target, Operation::Rerank, inputs, "documents").await?;
    blocking(&admission, move || {
        let mut scored: Vec<_> = outputs
            .into_iter()
            .enumerate()
            .map(|(index, output)| {
                let Output::Score(score) = output else {
                    unreachable!("rerank jobs return scores");
                };
                (index, score)
            })
            .collect();
        scored.sort_unstable_by(|(a_index, a_score), (b_index, b_score)| {
            b_score
                .total_cmp(a_score)
                .then_with(|| a_index.cmp(b_index))
        });
        let results = scored
            .into_iter()
            .take(top_n)
            .map(|(index, relevance_score)| {
                let document = documents.as_ref().map(|documents| DocumentText {
                    text: &documents[index],
                });
                RankedDocument {
                    index,
                    relevance_score,
                    document,
                }
            })
            .collect();
        Ok(Json(Reranking {
            model,
            results,
            usage,
        })
        .into_response())
    })
    .await
}
