use std::sync::Arc;

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use semantic_embed_local::{
    EmbedError, Encoded, InputType, ModelKind, TruncationPolicy, encode_base64_f32,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    App,
    models::Target,
    worker::{Job, Operation, Output, Reply, SubmitError},
};

#[derive(Debug)]
pub(super) struct ApiError {
    status: StatusCode,
    message: String,
    param: Option<&'static str>,
    code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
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

    pub fn code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub fn model_not_found(id: Option<&str>) -> Self {
        let message = match id {
            Some(id) => format!("Model {id:?} is unavailable for this endpoint"),
            None => "No model is configured for this endpoint".into(),
        };
        Self {
            param: Some("model"),
            ..Self::new(StatusCode::NOT_FOUND, message).code("model_not_found")
        }
    }

    fn internal(error: impl std::fmt::Display) -> Self {
        tracing::error!(%error, "embedding API request failed");
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "Model service failed")
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = match self.status.as_u16() {
            429 => "requests",
            500.. => "server_error",
            _ => "invalid_request_error",
        };
        let body = json!({"error": {
            "message": self.message,
            "type": kind,
            "param": self.param,
            "code": self.code,
        }});
        let mut response = (self.status, Json(body)).into_response();
        if self.status == StatusCode::TOO_MANY_REQUESTS {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, "1".parse().unwrap());
        }
        response
    }
}

fn body<T>(value: Result<Json<T>, JsonRejection>) -> Result<T, ApiError> {
    value.map(|Json(request)| request).map_err(|error| {
        let status = match error.status() {
            StatusCode::PAYLOAD_TOO_LARGE => StatusCode::PAYLOAD_TOO_LARGE,
            _ => StatusCode::BAD_REQUEST,
        };
        ApiError::new(status, error.body_text())
    })
}

#[derive(Deserialize)]
pub(super) struct EmbedRequest {
    model: Option<String>,
    input: Value,
    dimensions: Option<Value>,
    #[serde(default)]
    encoding_format: EncodingFormat,
    input_type: Option<Role>,
    #[serde(default = "yes")]
    truncate: bool,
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
    Query,
    Document,
}

#[derive(Deserialize)]
pub(super) struct RerankRequest {
    model: Option<String>,
    query: String,
    documents: Vec<Document>,
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: bool,
    #[serde(default = "yes")]
    truncate: bool,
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

fn yes() -> bool {
    true
}

fn truncation(enabled: bool) -> TruncationPolicy {
    if enabled {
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

/// Run CPU-side tokenization off the async executor. No inference slot is held
/// while validating the request.
async fn tokenize(
    target: &Arc<Target>,
    param: &'static str,
    encode: impl FnOnce(&semantic_embed_local::TextTokenizer) -> Result<Vec<Encoded>, EmbedError>
    + Send
    + 'static,
) -> Result<Vec<Encoded>, ApiError> {
    target.prepare().await.map_err(ApiError::internal)?;
    let target = target.clone();
    tokio::task::spawn_blocking(move || encode(target.tokenizer()))
        .await
        .map_err(ApiError::internal)?
        .map_err(|error| match error {
            EmbedError::InvalidInput(_) | EmbedError::Tokenizer(_) => {
                ApiError::invalid(param, error.to_string())
            }
            _ => ApiError::internal(error),
        })
}

async fn submit(
    app: &App,
    target: Arc<Target>,
    operation: Operation,
    inputs: Vec<Encoded>,
) -> Result<Vec<Output>, ApiError> {
    let (job, response) = Job::new(target, operation, inputs);
    app.queue.try_submit(job).map_err(|error| match error {
        SubmitError::Full => {
            ApiError::new(StatusCode::TOO_MANY_REQUESTS, "Inference queue is full")
                .code("rate_limit_exceeded")
        }
        SubmitError::Closed => ApiError::internal("inference worker stopped"),
    })?;
    match response.await.map_err(ApiError::internal)? {
        Reply::Complete(outputs) => Ok(outputs),
        Reply::Failed => Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Model service failed",
        )),
    }
}

pub(super) async fn embed(
    State(app): State<Arc<App>>,
    request: Result<Json<EmbedRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let request = body(request)?;
    let texts = embedding_inputs(request.input, app.max_inputs)?;
    validate_limits(&app, &texts, "", "input")?;
    let target = app.target(request.model.as_deref(), ModelKind::Embedder)?;
    let dims = request
        .dimensions
        .map(|value| {
            value
                .as_u64()
                .and_then(|dims| u32::try_from(dims).ok())
                .ok_or_else(|| ApiError::invalid("dimensions", "Expected a positive integer"))
        })
        .transpose()?;
    let dims = target
        .spec
        .validate_dims(dims)
        .map_err(|error| ApiError::invalid("dimensions", error.to_string()))?;
    let role = match request.input_type {
        None => InputType::Raw,
        Some(Role::Query) => InputType::Query,
        Some(Role::Document) => InputType::Document,
    };
    let inputs = tokenize(&target, "input", move |tokenizer| {
        let refs: Vec<_> = texts.iter().map(String::as_str).collect();
        tokenizer.encode(&refs, role, truncation(request.truncate))
    })
    .await?;
    let usage = Usage::from_encoded(&inputs);
    let truncated: Vec<_> = inputs
        .iter()
        .enumerate()
        .filter_map(|(index, input)| input.truncated.then_some(index))
        .collect();
    let id = target.spec.id;
    let outputs = submit(&app, target, Operation::Embed { role, dims }, inputs).await?;
    let data: Vec<_> = outputs
        .into_iter()
        .enumerate()
        .map(|(index, output)| {
            let Output::Vector(vector) = output else {
                unreachable!("embedding jobs return vectors");
            };
            let embedding = match request.encoding_format {
                EncodingFormat::Float => json!(vector),
                EncodingFormat::Base64 => json!(encode_base64_f32(&vector)),
            };
            json!({"object": "embedding", "index": index, "embedding": embedding})
        })
        .collect();
    let mut response = json!({"object": "list", "model": id, "data": data, "usage": usage});
    if !truncated.is_empty() {
        response["truncated"] = json!(truncated);
    }
    Ok(Json(response))
}

pub(super) async fn rerank(
    State(app): State<Arc<App>>,
    request: Result<Json<RerankRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let request = body(request)?;
    let documents: Arc<Vec<_>> = Arc::new(
        request
            .documents
            .into_iter()
            .map(Document::into_text)
            .collect(),
    );
    validate_limits(&app, &documents, &request.query, "documents")?;
    let target = app.target(request.model.as_deref(), ModelKind::Reranker)?;
    let inputs = tokenize(&target, "documents", {
        let documents = documents.clone();
        move |tokenizer| {
            let refs: Vec<_> = documents.iter().map(String::as_str).collect();
            tokenizer.encode_pairs(&request.query, &refs, truncation(request.truncate))
        }
    })
    .await?;
    let documents = request.return_documents.then_some(documents);
    let usage = Usage::from_encoded(&inputs);
    let id = target.spec.id;
    let outputs = submit(&app, target, Operation::Rerank, inputs).await?;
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
    let results: Vec<_> = scored
        .into_iter()
        .take(request.top_n.unwrap_or(usize::MAX))
        .map(|(index, score)| {
            let mut item = json!({"index": index, "relevance_score": score});
            if let Some(documents) = &documents {
                item["document"] = json!({"text": documents[index]});
            }
            item
        })
        .collect();
    Ok(Json(
        json!({"model": id, "results": results, "usage": usage}),
    ))
}
