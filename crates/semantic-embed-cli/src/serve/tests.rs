use std::{sync::Arc, thread, time::Duration};

use axum::{
    body::{Body, to_bytes},
    http::{HeaderMap, Request},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use semantic_embed_local::{
    Encoded, InputType, Prompts, TruncationPolicy,
    testing::{TinyGte, TinyHead},
};
use tower::ServiceExt;

use super::*;

const TIMEOUT: Duration = Duration::from_secs(10);

static EMBED: ModelSpec = ModelSpec {
    id: "tiny-embed",
    kind: ModelKind::Embedder,
    architecture: semantic_embed_local::Architecture::Gte,
    repo: "offline/embed",
    revision: "fixture",
    license: "Apache-2.0",
    gated: false,
    dims: 32,
    mrl_dims: MrlDims::List(&[8]),
    max_tokens: 32,
    default_max_tokens: 16,
    pooling: semantic_embed_local::Pooling::Cls,
    normalized: true,
    metric: Metric::Cosine,
    prompts: Prompts {
        query: Some("query: "),
        document: None,
    },
    multilingual: false,
};

static RERANK: ModelSpec = ModelSpec {
    id: "tiny-rerank",
    kind: ModelKind::Reranker,
    dims: 0,
    mrl_dims: MrlDims::Fixed,
    prompts: Prompts {
        query: None,
        document: None,
    },
    normalized: false,
    metric: Metric::Dot,
    ..EMBED
};

fn checkpoints() -> (tempfile::TempDir, Vec<Arc<Target>>) {
    let dir = tempfile::tempdir().unwrap();
    let targets = [(&EMBED, TinyHead::Embed), (&RERANK, TinyHead::Classify)]
        .into_iter()
        .map(|(spec, head)| {
            semantic_embed_local::testing::write_tiny_gte(
                &dir.path().join(spec.id),
                TinyGte {
                    head,
                    ..TinyGte::default()
                },
            )
            .unwrap();
            Arc::new(Target::new(spec, Some(dir.path()), &LoadOptions::default()))
        })
        .collect();
    (dir, targets)
}

fn app(targets: Vec<Arc<Target>>, loaded: Loaded, queue: Queue, key: Option<&str>) -> Router {
    router(
        App {
            targets,
            loaded,
            queue,
            max_inputs: 16,
            max_request_chars: 256,
        },
        key.map(str::to_owned),
    )
}

struct Fixture {
    router: Option<Router>,
    worker: Option<thread::JoinHandle<()>>,
    targets: Vec<Arc<Target>>,
    _dir: tempfile::TempDir,
}

impl Fixture {
    async fn new(key: Option<&str>, preload: bool) -> Self {
        let (dir, targets) = checkpoints();
        let preload = if preload {
            for target in &targets {
                target.prepare().await.unwrap();
            }
            targets.clone()
        } else {
            Vec::new()
        };
        let loaded = Loaded::default();
        let worker::Worker {
            queue,
            startup,
            thread,
        } = worker::spawn(4, preload, loaded.clone()).unwrap();
        tokio::time::timeout(TIMEOUT, startup)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        Self {
            router: Some(app(targets.clone(), loaded, queue, key)),
            worker: Some(thread),
            targets,
            _dir: dir,
        }
    }

    fn router(&self) -> &Router {
        self.router.as_ref().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        drop(self.router.take());
        self.worker.take().unwrap().join().unwrap();
    }
}

async fn send(
    router: &Router,
    path: &str,
    body: Option<Value>,
    api_key: Option<&str>,
) -> (StatusCode, HeaderMap, Value) {
    let mut request = Request::builder().uri(path);
    if let Some(key) = api_key {
        request = request.header(header::AUTHORIZATION, key);
    }
    let request = match body {
        Some(body) => request
            .method("POST")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string())),
        None => request.body(Body::empty()),
    }
    .unwrap();
    let response = tokio::time::timeout(TIMEOUT, router.clone().oneshot(request))
        .await
        .unwrap()
        .unwrap();
    let (parts, body) = response.into_parts();
    let value = serde_json::from_slice(&to_bytes(body, 1024 * 1024).await.unwrap()).unwrap();
    (parts.status, parts.headers, value)
}

async fn post(router: &Router, path: &str, body: Value) -> Value {
    let (status, _, value) = send(router, path, Some(body), None).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    value
}

fn assert_usage(response: &Value, encoded: &[Encoded]) {
    let tokens: usize = encoded.iter().map(|item| item.ids.len()).sum();
    assert_eq!(
        response["usage"],
        json!({"prompt_tokens": tokens, "total_tokens": tokens})
    );
}

#[tokio::test]
async fn embeddings_keep_order_and_agree_across_encodings_and_prompt_modes() {
    let fixture = Fixture::new(None, false).await;
    let router = fixture.router();
    let route = "/v1/embeddings";
    let inputs = ["a", "a b c d", "c b"];
    let (_, _, before) = send(router, "/health", None, None).await;
    assert_eq!(before["loaded"], json!([]));
    let float = post(router, route, json!({"input": inputs, "dimensions": 8})).await;
    let base64 = post(
        router,
        route,
        json!({"input": inputs, "dimensions": 8, "encoding_format": "base64"}),
    )
    .await;
    let encoded = fixture.targets[0]
        .tokenizer()
        .encode(&inputs, InputType::Raw, TruncationPolicy::Error)
        .unwrap();
    assert_usage(&float, &encoded);
    assert_usage(&base64, &encoded);
    for (index, input) in inputs.iter().enumerate() {
        let item = &float["data"][index];
        let packed = &base64["data"][index];
        assert_eq!(item["index"], index);
        assert_eq!(packed["index"], index);
        let float_vec: Vec<f32> = serde_json::from_value(item["embedding"].clone()).unwrap();
        let bytes = STANDARD
            .decode(packed["embedding"].as_str().unwrap())
            .unwrap();
        let (words, leftover) = bytes.as_chunks::<4>();
        assert!(leftover.is_empty());
        let decoded: Vec<_> = words.iter().copied().map(f32::from_le_bytes).collect();
        assert_eq!(float_vec.len(), 8);
        assert_eq!(float_vec, decoded);

        let single = post(
            router,
            route,
            json!({"input": input, "dimensions": 8, "input_type": null}),
        )
        .await;
        let single_vec: Vec<f32> =
            serde_json::from_value(single["data"][0]["embedding"].clone()).unwrap();
        for (a, b) in float_vec.iter().zip(single_vec) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    let prompted = post(
        router,
        route,
        json!({"input": inputs[0], "input_type": "query"}),
    )
    .await;
    let manual = post(
        router,
        route,
        json!({"input": "query: a", "user": "ignored"}),
    )
    .await;
    let raw = post(router, route, json!({"input": inputs[0]})).await;
    assert_eq!(manual, prompted);
    assert_ne!(raw["data"], prompted["data"]);

    let long = "a ".repeat(20);
    let truncated = post(router, route, json!({"input": ["a", &long]})).await;
    let encoded = fixture.targets[0]
        .tokenizer()
        .encode(&["a", &long], InputType::Raw, TruncationPolicy::Truncate)
        .unwrap();
    assert_eq!(truncated["truncated"], json!([1]));
    assert_usage(&truncated, &encoded);
    assert!(raw.get("truncated").is_none());
    let (_, _, after) = send(router, "/health", None, None).await;
    assert_eq!(after["loaded"], json!([EMBED.id]));
}

#[tokio::test]
async fn rerank_sorts_all_scores_and_top_n_keeps_usage_and_original_documents() {
    let fixture = Fixture::new(None, true).await;
    let router = fixture.router();
    let query = "a b";
    let documents = ["c b a", "b", "c b a", "a d c e"];
    let input = json!([documents[0], {"text": documents[1]}, documents[2], documents[3]]);
    let full = post(
        router,
        "/v1/rerank",
        json!({"query": query, "documents": input}),
    )
    .await;
    let top = post(
        router,
        "/v1/rerank",
        json!({
            "query": query, "documents": input, "top_n": 2, "return_documents": true,
        }),
    )
    .await;
    let encoded = fixture.targets[1]
        .tokenizer()
        .encode_pairs(query, &documents, TruncationPolicy::Error)
        .unwrap();
    assert_usage(&full, &encoded);
    assert_usage(&top, &encoded);
    let all = full["results"].as_array().unwrap();
    let top_two = top["results"].as_array().unwrap();
    assert_eq!(all.len(), documents.len());
    assert_eq!(top_two.len(), 2);
    for pair in all.windows(2) {
        let score = |item: &Value| item["relevance_score"].as_f64().unwrap();
        assert!(score(&pair[0]) >= score(&pair[1]));
        if score(&pair[0]) == score(&pair[1]) {
            assert!(pair[0]["index"].as_u64() < pair[1]["index"].as_u64());
        }
    }
    for (actual, expected) in top_two.iter().zip(all) {
        let index = expected["index"].as_u64().unwrap() as usize;
        assert!(expected.get("document").is_none());
        assert_eq!(actual["index"], index);
        assert_eq!(actual["relevance_score"], expected["relevance_score"]);
        assert_eq!(actual["document"], json!({"text": documents[index]}));
    }
}

#[tokio::test]
async fn invalid_requests_have_openai_error_bodies() {
    let fixture = Fixture::new(None, false).await;
    let router = fixture.router();
    let emb = "/v1/embeddings";
    let rerank = "/v1/rerank";
    let bad = StatusCode::BAD_REQUEST;
    let large = StatusCode::PAYLOAD_TOO_LARGE;
    for (route, body, expected, param, code) in [
        (emb, json!({"input": []}), bad, Some("input"), None),
        (
            emb,
            json!({"input": [1, 2]}),
            bad,
            Some("input"),
            Some("unsupported"),
        ),
        (
            emb,
            json!({"input": [[1], [2]]}),
            bad,
            Some("input"),
            Some("unsupported"),
        ),
        (emb, json!({"input": ["a", 1]}), bad, Some("input"), None),
        (
            emb,
            json!({"input": "a", "dimensions": 7}),
            bad,
            Some("dimensions"),
            None,
        ),
        (
            emb,
            json!({"input": "a", "dimensions": -1}),
            bad,
            Some("dimensions"),
            None,
        ),
        (
            emb,
            json!({"input": "a", "encoding_format": "binary"}),
            bad,
            None,
            None,
        ),
        (
            emb,
            json!({"input": "a", "input_type": "raw"}),
            bad,
            None,
            None,
        ),
        (
            emb,
            json!({"input": "a ".repeat(20), "truncate": false}),
            bad,
            Some("input"),
            None,
        ),
        (
            emb,
            json!({"input": "a", "model": "missing"}),
            StatusCode::NOT_FOUND,
            Some("model"),
            Some("model_not_found"),
        ),
        (emb, json!({"input": vec!["a"; 17]}), large, None, None),
        (emb, json!({"input": "é".repeat(257)}), large, None, None),
        (
            rerank,
            json!({"query": "a", "documents": []}),
            bad,
            Some("documents"),
            None,
        ),
        (
            rerank,
            json!({"query": "a", "documents": [{"title": "a"}]}),
            bad,
            None,
            None,
        ),
        (
            rerank,
            json!({"query": "a", "documents": ["a ".repeat(20)], "truncate": false}),
            bad,
            Some("documents"),
            None,
        ),
        (
            rerank,
            json!({"query": "a".repeat(256), "documents": ["b"]}),
            large,
            None,
            None,
        ),
    ] {
        let (status, _, response) = send(router, route, Some(body), None).await;
        assert_eq!(status, expected, "{response}");
        let error = &response["error"];
        assert_eq!(error["type"], "invalid_request_error");
        assert!(error["message"].is_string());
        assert_eq!(error["param"], json!(param));
        assert_eq!(error["code"], json!(code));
    }
    let (_, _, health) = send(router, "/health", None, None).await;
    assert_eq!(health["loaded"], json!([]));
}

#[tokio::test]
async fn model_discovery_checks_auth_and_describes_served_models() {
    let fixture = Fixture::new(Some("secret"), false).await;
    let router = fixture.router();
    let (status, _, response) = send(router, "/v1/models", None, Some("Bearer wrong")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(response["error"]["code"], "invalid_api_key");
    let (status, _, _) = send(router, "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let auth = Some("Bearer secret");
    let (status, _, response) = send(router, "/v1/models", None, auth).await;
    assert_eq!(status, StatusCode::OK);
    let data = response["data"].as_array().unwrap();
    let embed = data.iter().find(|item| item["id"] == EMBED.id).unwrap();
    assert_eq!(embed["query_prefix"], EMBED.prompts.query.unwrap());
    assert_eq!(embed["mrl_dims"], json!([8]));
    let (status, _, member) = send(router, "/v1/models/tiny-embed", None, auth).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(member["data"], json!([embed]));
    let (status, _, _) = send(router, "/v1/models/missing", None, auth).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn full_queue_replies_with_retry_after() {
    let (_dir, targets) = checkpoints();
    let loaded = Loaded::default();
    let (queue, release, worker) = worker::gated(1, loaded.clone());
    let target = &targets[0];
    let inputs = target
        .prepare()
        .await
        .unwrap()
        .encode(&["a"; 9], InputType::Raw, TruncationPolicy::Error)
        .unwrap();
    let (first, response) = worker::Job::new(
        target.clone(),
        worker::Operation::Embed {
            role: InputType::Raw,
            dims: 8,
        },
        inputs,
    );
    queue.try_submit(first).unwrap();
    let router = app(targets, loaded, queue, None);

    let (status, headers, error) =
        send(&router, "/v1/embeddings", Some(json!({"input": "b"})), None).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(headers[header::RETRY_AFTER], "1");
    assert_eq!(error["error"]["type"], "requests");

    release.send(()).unwrap();
    assert!(matches!(
        tokio::time::timeout(TIMEOUT, response)
            .await
            .unwrap()
            .unwrap(),
        worker::Reply::Complete(_)
    ));
    post(&router, "/v1/embeddings", json!({"input": "b"})).await;
    drop(router);
    worker.join().unwrap();
}
