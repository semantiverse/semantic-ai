use std::time::Instant;

use semantic_embed_local::{
    CrossEncoder, DEFAULT_EMBEDDER, DEFAULT_RERANKER, EmbedOptions, InputType, LoadOptions,
    RerankOptions, TextEmbedder,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct EmbedFixture {
    embeddings: Vec<Reference>,
}

#[derive(Deserialize)]
struct Reference {
    text: String,
    role: String,
    vector: Vec<f32>,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0;
    let mut a_sq = 0.0;
    let mut b_sq = 0.0;
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        a_sq += a * a;
        b_sq += b * b;
    }
    dot / (a_sq * b_sq).sqrt()
}

fn verify_embeddings(model: &TextEmbedder, fixture: &str) {
    let expected: EmbedFixture = serde_json::from_str(fixture).unwrap();
    let mut minimum = 1.0f64;
    for (i, reference) in expected.embeddings.iter().enumerate() {
        let input_type = match reference.role.as_str() {
            "query" => InputType::Query,
            "document" => InputType::Document,
            role => panic!("unknown fixture role {role}"),
        };
        let actual = model
            .embed(
                &[&reference.text],
                &EmbedOptions {
                    input_type,
                    ..EmbedOptions::default()
                },
            )
            .unwrap();
        let similarity = cosine(&actual.vectors[0], &reference.vector);
        assert!(
            similarity >= 0.9995,
            "input {i} ({input_type:?}): cosine {similarity}"
        );
        minimum = minimum.min(similarity);
    }
    println!("{} minimum cosine: {minimum:.8}", model.info().spec.id);
}

#[test]
#[ignore = "downloads the pinned Arctic model"]
fn parity_arctic() {
    let model = TextEmbedder::load(DEFAULT_EMBEDDER, &LoadOptions::default()).unwrap();
    verify_embeddings(
        &model,
        include_str!("../data/parity/arctic-embed-m-v2.0.json"),
    );

    let doc = " solar".repeat(254);
    let docs = [doc.as_str(); 8];
    let start = Instant::now();
    let batch = model
        .embed(
            &docs,
            &EmbedOptions {
                input_type: InputType::Document,
                ..EmbedOptions::default()
            },
        )
        .unwrap();
    let rate = docs.len() as f64 / start.elapsed().as_secs_f64();
    let start = Instant::now();
    model
        .embed(
            &["How do solar panels generate electricity?"],
            &EmbedOptions {
                input_type: InputType::Query,
                ..EmbedOptions::default()
            },
        )
        .unwrap();
    println!(
        "Arctic CPU: {rate:.2} docs/s (batch of {} × {} tokens), {:.2} ms query",
        docs.len(),
        batch.tokens[0],
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
#[ignore = "downloads the pinned gte-multilingual-base model"]
fn parity_gte() {
    let model = TextEmbedder::load("gte-multilingual-base", &LoadOptions::default()).unwrap();
    verify_embeddings(
        &model,
        include_str!("../data/parity/gte-multilingual-base.json"),
    );
}

#[derive(Deserialize)]
struct RerankFixture {
    query: String,
    documents: Vec<String>,
    logits: Vec<f32>,
    scores: Vec<f32>,
}

#[test]
#[ignore = "downloads the pinned gte-multilingual-reranker-base model"]
fn parity_reranker() {
    let expected: RerankFixture = serde_json::from_str(include_str!(
        "../data/parity/gte-multilingual-reranker-base.json"
    ))
    .unwrap();
    let model = CrossEncoder::load(DEFAULT_RERANKER, &LoadOptions::default()).unwrap();
    let docs: Vec<_> = expected.documents.iter().map(String::as_str).collect();
    let actual = model
        .rerank(&expected.query, &docs, &RerankOptions::default())
        .unwrap();
    let mut order: Vec<_> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| expected.scores[b].total_cmp(&expected.scores[a]));
    assert_eq!(
        actual.results.iter().map(|r| r.index).collect::<Vec<_>>(),
        order
    );
    let mut max_score_delta = 0.0f32;
    let mut max_logit_delta = 0.0f32;
    for result in actual.results {
        max_score_delta = max_score_delta.max((result.score - expected.scores[result.index]).abs());
        max_logit_delta = max_logit_delta.max((result.logit - expected.logits[result.index]).abs());
    }
    assert!(
        max_score_delta <= 1e-3,
        "max score delta: {max_score_delta}"
    );
    assert!(
        max_logit_delta <= 1e-2,
        "max logit delta: {max_logit_delta}"
    );
    println!(
        "Reranker order {order:?}, max score delta {max_score_delta:.8}, max logit delta {max_logit_delta:.8}"
    );
}
