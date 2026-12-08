use semantic_embed_local::{Architecture, Metric, ModelKind, ModelSpec, MrlDims, Pooling, Prompts};

pub(super) static EMBED: ModelSpec = ModelSpec {
    id: "tiny-embed",
    kind: ModelKind::Embedder,
    architecture: Architecture::Gte,
    repo: "",
    revision: "",
    license: "Apache-2.0",
    gated: false,
    dims: 32,
    mrl_dims: MrlDims::List(&[8]),
    max_tokens: 64,
    default_max_tokens: 12,
    pooling: Pooling::Cls,
    normalized: true,
    metric: Metric::Cosine,
    prompts: Prompts {
        query: Some("query: "),
        document: None,
    },
    multilingual: false,
};

pub(super) static RERANK: ModelSpec = ModelSpec {
    id: "tiny-rerank",
    kind: ModelKind::Reranker,
    dims: 0,
    mrl_dims: MrlDims::Fixed,
    prompts: Prompts {
        query: None,
        document: None,
    },
    ..EMBED
};

pub(super) fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-5, "{actual} vs {expected}");
    }
}

pub(super) static BERT_EMBED: ModelSpec = ModelSpec {
    id: "tiny-bert",
    architecture: Architecture::Bert,
    pooling: Pooling::Mean,
    mrl_dims: MrlDims::Fixed,
    ..EMBED
};

pub(super) static XLM_R_RERANK: ModelSpec = ModelSpec {
    id: "tiny-xlm-r",
    architecture: Architecture::Bert,
    default_max_tokens: 64,
    ..RERANK
};
