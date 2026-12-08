use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::Duration,
};

use axum::{
    body::{Body, to_bytes},
    http::{HeaderMap, Request},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use semantic_embed_local::{
    EmbedError, Encoded, InputType, Prompts, TruncationPolicy,
    testing::{TinyGte, TinyHead},
};
use tokio::sync::oneshot;
use tower::ServiceExt;
use worker::{Backend, Operation, Output};

use super::{models::Model, *};
use serde_json::{Value, json};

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

pub(super) fn checkpoints() -> (tempfile::TempDir, Vec<Arc<Target>>) {
    let dir = tempfile::tempdir().unwrap();
    let targets = [(&EMBED, TinyHead::Embed), (&RERANK, TinyHead::Classify)]
        .into_iter()
        .map(|(spec, head)| {
            semantic_embed_local::testing::write_tiny_gte(
                &dir.path().join(spec.id),
                TinyGte {
                    head,
                    classifier_bias_offset: 24.0,
                    ..TinyGte::default()
                },
            )
            .unwrap();
            Arc::new(Target::prepare(spec, Some(dir.path()), &LoadOptions::default()).unwrap())
        })
        .collect();
    (dir, targets)
}

fn app(targets: Vec<Arc<Target>>, loaded: Loaded, queue: Arc<Queue>, key: Option<&str>) -> Router {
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
        let preload = if preload { targets.clone() } else { Vec::new() };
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
            router: Some(app(targets.clone(), loaded, Arc::new(queue), key)),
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
        .tokenizer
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
    for input_type in [json!("raw"), Value::Null] {
        let explicit = post(
            router,
            route,
            json!({"input": inputs[0], "input_type": input_type, "encoding_format": null,
                   "dimensions": null, "truncate": null}),
        )
        .await;
        assert_eq!(explicit, raw);
    }
    assert_eq!(manual, prompted);
    assert_ne!(raw["data"], prompted["data"]);

    let long = "a ".repeat(20);
    let truncated = post(router, route, json!({"input": ["a", &long]})).await;
    let encoded = fixture.targets[0]
        .tokenizer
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
        json!({"query": query, "documents": input, "return_documents": null, "truncate": null, "top_n": null}),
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
    let strings = post(
        router,
        "/v1/rerank",
        json!({"query": query, "documents": documents}),
    )
    .await;
    assert_eq!(full, strings);
    let encoded = fixture.targets[1]
        .tokenizer
        .encode_pairs(query, &documents, TruncationPolicy::Error)
        .unwrap();
    assert_usage(&full, &encoded);
    assert_usage(&top, &encoded);
    let all = full["results"].as_array().unwrap();
    let top_two = top["results"].as_array().unwrap();
    assert_eq!(all.len(), documents.len());
    assert_eq!(top_two.len(), 2);
    let Model::Reranker(model) = fixture.targets[1].load().unwrap() else {
        panic!("expected reranker");
    };
    let logits = model.logits_encoded(&encoded).unwrap();
    let mut order: Vec<_> = (0..documents.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    // Large logits round to the same exposed score, but still order the documents.
    assert_ne!(order, (0..documents.len()).collect::<Vec<_>>());
    for (item, index) in all.iter().zip(order) {
        assert_eq!(item["relevance_score"], 1.0);
        assert_eq!(item["index"], index);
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
            emb,
            json!({"input": "a", "user": "a".repeat(70 * 1024)}),
            large,
            None,
            None,
        ),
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
    for (description, target) in response["data"]
        .as_array()
        .unwrap()
        .iter()
        .zip(&fixture.targets)
    {
        assert_eq!(description["max_tokens"], target.tokenizer.max_tokens());
    }

    let (status, _, member) = send(router, "/v1/models/tiny-embed", None, auth).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(&member, embed);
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
        .tokenizer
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
    let queue = Arc::new(queue);
    let router = app(targets, loaded, queue.clone(), None);

    let (status, headers, error) = send(
        &router,
        "/v1/embeddings",
        Some(json!({"input": "a ".repeat(20), "truncate": false})),
        None,
    )
    .await;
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
    queue.close();
    let (status, _, _) = send(&router, "/health", None, None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    drop(router);
    worker.join().unwrap();
}

enum Action {
    Success,
    Error(EmbedError),
    Panic,
    Gate {
        started: oneshot::Sender<()>,
        release: mpsc::Receiver<()>,
    },
}

#[derive(Default)]
struct TestBackend {
    actions: VecDeque<Action>,
    forwards: Arc<Mutex<Vec<usize>>>,
    invalid_input: Option<Vec<u32>>,
}

impl Backend for TestBackend {
    fn limits(&mut self, _: &Target) -> Result<(usize, usize), EmbedError> {
        Ok((16, 512))
    }

    fn forward(
        &mut self,
        _: &Target,
        operation: Operation,
        inputs: &[Encoded],
    ) -> Result<Vec<Output>, EmbedError> {
        self.forwards.lock().unwrap().push(inputs.len());
        match self.actions.pop_front() {
            Some(Action::Error(error)) => return Err(error),
            Some(Action::Panic) => panic!("test forward panicked"),
            Some(Action::Gate { started, release }) => {
                started.send(()).unwrap();
                release.recv_timeout(TIMEOUT).unwrap();
            }
            Some(Action::Success) | None => {}
        }
        if inputs
            .iter()
            .any(|input| self.invalid_input.as_ref() == Some(&input.ids))
        {
            return Err(EmbedError::InvalidInput("bad encoded input".into()));
        }
        let Operation::Embed { dims, .. } = operation else {
            panic!("test backend expects embeddings");
        };
        Ok(inputs
            .iter()
            .map(|_| Output::Vector(vec![0.0; dims as usize]))
            .collect())
    }
}

#[tokio::test]
async fn forward_errors_and_panics_return_http_errors_and_worker_recovers() {
    let (_dir, targets) = checkpoints();
    let backend = TestBackend {
        actions: [
            Action::Error(EmbedError::Inference("test error".into())),
            Action::Success,
            Action::Panic,
            Action::Success,
            Action::Error(EmbedError::InvalidInput("bad encoded input".into())),
        ]
        .into(),
        ..Default::default()
    };
    let (queue, worker) = worker::spawn_test(1, backend);
    let router = app(targets, Loaded::default(), queue.clone(), None);
    for expected in [
        StatusCode::INTERNAL_SERVER_ERROR,
        StatusCode::INTERNAL_SERVER_ERROR,
        StatusCode::BAD_REQUEST,
    ] {
        let (status, _, response) =
            send(&router, "/v1/embeddings", Some(json!({"input": "a"})), None).await;
        assert_eq!(status, expected, "{response}");
        post(&router, "/v1/embeddings", json!({"input": "a"})).await;
    }
    queue.close();
    worker.join().unwrap();
}

#[tokio::test]
async fn lazy_load_failure_returns_without_hanging_the_worker() {
    let (dir, targets) = checkpoints();
    std::fs::write(
        dir.path().join(EMBED.id).join("model.safetensors"),
        "broken checkpoint",
    )
    .unwrap();
    let loaded = Loaded::default();
    let worker::Worker {
        queue,
        startup,
        thread,
    } = worker::spawn(2, Vec::new(), loaded.clone()).unwrap();
    tokio::time::timeout(TIMEOUT, startup)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let queue = Arc::new(queue);
    let router = app(targets, loaded, queue.clone(), None);
    let (status, _, _) = send(&router, "/v1/embeddings", Some(json!({"input": "a"})), None).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    post(
        &router,
        "/v1/rerank",
        json!({"query": "a", "documents": ["b"]}),
    )
    .await;
    queue.close();
    thread.join().unwrap();
}

#[tokio::test]
async fn dropping_a_router_future_skips_its_queued_inference() {
    let (_dir, targets) = checkpoints();
    let (started, forwarding) = oneshot::channel();
    let (release, gate) = mpsc::channel();
    let backend = TestBackend {
        actions: [Action::Gate {
            started,
            release: gate,
        }]
        .into(),
        ..Default::default()
    };
    let forwards = backend.forwards.clone();
    let (queue, worker) = worker::spawn_test(2, backend);
    let router = app(targets, Loaded::default(), queue.clone(), None);
    let first = tokio::spawn({
        let router = router.clone();
        async move { post(&router, "/v1/embeddings", json!({"input": "a"})).await }
    });
    tokio::time::timeout(TIMEOUT, forwarding)
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(TIMEOUT, queue.submitted())
        .await
        .unwrap();

    let cancelled = tokio::spawn({
        let router = router.clone();
        async move { post(&router, "/v1/embeddings", json!({"input": ["a", "b", "c"]})).await }
    });
    tokio::time::timeout(TIMEOUT, queue.submitted())
        .await
        .unwrap();
    cancelled.abort();
    assert!(cancelled.await.unwrap_err().is_cancelled());

    release.send(()).unwrap();
    first.await.unwrap();
    post(&router, "/v1/embeddings", json!({"input": ["a", "b"]})).await;
    assert_eq!(*forwards.lock().unwrap(), [1, 2]);
    queue.close();
    worker.join().unwrap();
}

#[tokio::test]
async fn admission_rejects_excess_requests_before_the_inference_queue_fills() {
    let (queue, worker) = worker::spawn_test(1, TestBackend::default());
    let entered = Arc::new(tokio::sync::Barrier::new(3));
    let resume = Arc::new(Semaphore::new(0));
    let hold = {
        let entered = entered.clone();
        let resume = resume.clone();
        move || {
            let entered = entered.clone();
            let resume = resume.clone();
            async move {
                entered.wait().await;
                let _permit = resume.acquire().await.unwrap();
                StatusCode::NO_CONTENT
            }
        }
    };
    let router = Router::new()
        .route("/hold", axum::routing::post(hold))
        .route_layer(middleware::from_fn_with_state(
            api::AdmissionState::new(queue.clone(), 1),
            api::admit,
        ));
    let request = || Request::post("/hold").body(Body::empty()).unwrap();
    let first = tokio::spawn(router.clone().oneshot(request()));
    let second = tokio::spawn(router.clone().oneshot(request()));
    tokio::time::timeout(TIMEOUT, entered.wait()).await.unwrap();

    assert!(queue.check_available().is_ok());
    let response = tokio::time::timeout(TIMEOUT, router.oneshot(request()))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");

    resume.add_permits(2);
    for pending in [first, second] {
        let response = tokio::time::timeout(TIMEOUT, pending)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
    }
    queue.close();
    worker.join().unwrap();
}

#[tokio::test]
async fn shared_forward_errors_are_scoped_to_affected_jobs() {
    for input_error in [false, true] {
        let (_dir, targets) = checkpoints();
        let invalid = targets[0]
            .tokenizer
            .encode(&["b"], InputType::Raw, TruncationPolicy::Error)
            .unwrap()
            .remove(0)
            .ids;
        let (started, running) = oneshot::channel();
        let (release, resume) = mpsc::channel();
        let forwards = Arc::new(Mutex::new(Vec::new()));
        let mut backend = TestBackend {
            actions: [Action::Gate {
                started,
                release: resume,
            }]
            .into(),
            forwards: forwards.clone(),
            invalid_input: input_error.then_some(invalid),
        };
        if !input_error {
            backend
                .actions
                .push_back(Action::Error(EmbedError::Inference(
                    "shared forward failed".into(),
                )));
        }
        let (queue, worker) = worker::spawn_test(3, backend);
        let router = app(targets, Loaded::default(), queue.clone(), None);
        let send_inputs = |input: Value| {
            let router = router.clone();
            tokio::spawn(async move {
                send(
                    &router,
                    "/v1/embeddings",
                    Some(json!({"input": input})),
                    None,
                )
                .await
                .0
            })
        };
        let gate = send_inputs(json!("a"));
        tokio::time::timeout(TIMEOUT, running)
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(TIMEOUT, queue.submitted())
            .await
            .unwrap();
        // Wait for each enqueue before releasing the worker so both bulk jobs coalesce.
        let first = send_inputs(json!(vec!["a"; 9]));
        tokio::time::timeout(TIMEOUT, queue.submitted())
            .await
            .unwrap();
        let second = send_inputs(json!(vec!["b"; 9]));
        tokio::time::timeout(TIMEOUT, queue.submitted())
            .await
            .unwrap();
        release.send(()).unwrap();
        assert_eq!(
            tokio::time::timeout(TIMEOUT, gate).await.unwrap().unwrap(),
            StatusCode::OK
        );
        let first = tokio::time::timeout(TIMEOUT, first).await.unwrap().unwrap();
        let second = tokio::time::timeout(TIMEOUT, second)
            .await
            .unwrap()
            .unwrap();
        if input_error {
            assert_eq!(first, StatusCode::OK);
            assert_eq!(second, StatusCode::BAD_REQUEST);
        } else {
            assert_eq!(first, StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(second, StatusCode::INTERNAL_SERVER_ERROR);
        }
        assert!(
            forwards.lock().unwrap()[1] > 9,
            "the failed forward must contain both requests"
        );
        post(&router, "/v1/embeddings", json!({"input": "a"})).await;
        queue.close();
        worker.join().unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn slow_uploads_release_admission_after_timeout() {
    use axum::body::Bytes;
    use std::convert::Infallible;

    let (_dir, targets) = checkpoints();
    let (queue, worker) = worker::spawn_test(1, TestBackend::default());
    let router = app(targets, Loaded::default(), queue.clone(), None);
    for _ in 0..=BLOCKING_THREADS + 1 {
        let request = Request::post("/v1/embeddings")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from_stream(futures_util::stream::pending::<
                Result<Bytes, Infallible>,
            >()))
            .unwrap();
        let response =
            tokio::time::timeout(Duration::from_secs(11), router.clone().oneshot(request))
                .await
                .unwrap()
                .unwrap();
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    }
    queue.close();
    worker.join().unwrap();
}

#[tokio::test]
async fn escaped_astral_scalars_use_the_character_limit() {
    let (_dir, targets) = checkpoints();
    let (queue, worker) = worker::spawn_test(1, TestBackend::default());
    let max_request_chars = 16_384;
    let router = router(
        App {
            targets,
            loaded: Loaded::default(),
            queue: queue.clone(),
            max_inputs: 1,
            max_request_chars,
        },
        None,
    );
    for (count, expected) in [
        (max_request_chars, StatusCode::OK),
        (max_request_chars + 1, StatusCode::PAYLOAD_TOO_LARGE),
    ] {
        let body = format!(r#"{{"input":"{}"}}"#, r"\uD83D\uDE00".repeat(count));
        let request = Request::post("/v1/embeddings")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .unwrap();
        let response = tokio::time::timeout(TIMEOUT, router.clone().oneshot(request))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), expected);
    }
    queue.close();
    worker.join().unwrap();
}
