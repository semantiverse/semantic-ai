//! Immutable descriptors for the pinned Hugging Face models.

use crate::EmbedError;

pub const DEFAULT_EMBEDDER: &str = "arctic-embed-m-v2.0";
pub const DEFAULT_RERANKER: &str = "mmarco-mMiniLMv2-L12-H384";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    Embedder,
    Reranker,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Bert,
    Gte,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    Cls,
    LastToken,
    Mean,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Cosine,
    Dot,
}

#[derive(Clone, Copy, Debug)]
pub struct Prompts {
    pub query: Option<&'static str>,
    pub document: Option<&'static str>,
}

/// Dimension choices supplied by a model's Matryoshka representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MrlDims {
    /// The model only supports its native dimensions.
    Fixed,
    List(&'static [u32]),
    /// Both bounds are inclusive.
    Range {
        min: u32,
        max: u32,
    },
}

/// Static, versioned description of a registry model. Its semantics are immutable per ID.
#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub id: &'static str,
    pub kind: ModelKind,
    pub architecture: Architecture,
    pub repo: &'static str,
    /// Full Hugging Face commit SHA.
    pub revision: &'static str,
    /// SPDX license identifier.
    pub license: &'static str,
    pub gated: bool,
    /// Native embedding dimensions. Rerankers use zero.
    pub dims: u32,
    /// Dimension choices in addition to the native size.
    pub mrl_dims: MrlDims,
    /// Model context limit, including special tokens.
    pub max_tokens: usize,
    /// Default runtime context limit.
    pub default_max_tokens: usize,
    pub pooling: Pooling,
    pub normalized: bool,
    pub metric: Metric,
    pub prompts: Prompts,
    pub multilingual: bool,
}

impl ModelSpec {
    /// Whether this embedder can produce vectors of the requested size.
    pub fn supports_dims(&self, dims: u32) -> bool {
        self.kind == ModelKind::Embedder
            && dims > 0
            && (dims == self.dims
                || match self.mrl_dims {
                    MrlDims::Fixed => false,
                    MrlDims::List(allowed) => allowed.contains(&dims),
                    MrlDims::Range { min, max } => (min..=max).contains(&dims),
                })
    }

    /// Resolves an optional embedding dimension override, defaulting to native size.
    pub fn validate_dims(&self, dims: Option<u32>) -> Result<u32, EmbedError> {
        let dims = dims.unwrap_or(self.dims);
        if self.supports_dims(dims) {
            Ok(dims)
        } else {
            Err(EmbedError::InvalidInput(format!(
                "model {:?} does not support embedding dimensions {dims}",
                self.id
            )))
        }
    }
}

const NO_PROMPTS: Prompts = Prompts {
    query: None,
    document: None,
};

const GTE_NATIVE_DIMS: u32 = 768;

static MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: DEFAULT_EMBEDDER,
        kind: ModelKind::Embedder,
        architecture: Architecture::Gte,
        repo: "Snowflake/snowflake-arctic-embed-m-v2.0",
        revision: "95c2741480856aa9666782eb4afe11959938017f",
        license: "Apache-2.0",
        gated: false,
        dims: 768,
        mrl_dims: MrlDims::List(&[256]),
        max_tokens: 8192,
        default_max_tokens: 2048,
        pooling: Pooling::Cls,
        normalized: true,
        metric: Metric::Cosine,
        prompts: Prompts {
            query: Some("query: "),
            document: None,
        },
        multilingual: true,
    },
    ModelSpec {
        id: "gte-multilingual-base",
        kind: ModelKind::Embedder,
        architecture: Architecture::Gte,
        repo: "Alibaba-NLP/gte-multilingual-base",
        revision: "6dde5e2ebcac02a5459a3cf310346901fa1dc8ff",
        license: "Apache-2.0",
        gated: false,
        dims: GTE_NATIVE_DIMS,
        mrl_dims: MrlDims::Range {
            min: 128,
            max: GTE_NATIVE_DIMS,
        },
        max_tokens: 8192,
        default_max_tokens: 2048,
        pooling: Pooling::Cls,
        normalized: true,
        metric: Metric::Cosine,
        prompts: NO_PROMPTS,
        multilingual: true,
    },
    ModelSpec {
        id: "gte-multilingual-reranker-base",
        kind: ModelKind::Reranker,
        architecture: Architecture::Gte,
        repo: "Alibaba-NLP/gte-multilingual-reranker-base",
        revision: "9ba3cad4568fc0c9299265c963d1eb11df23840d",
        license: "Apache-2.0",
        gated: false,
        dims: 0,
        mrl_dims: MrlDims::Fixed,
        max_tokens: 8192,
        default_max_tokens: 512,
        pooling: Pooling::Cls,
        normalized: false,
        metric: Metric::Dot,
        prompts: NO_PROMPTS,
        multilingual: true,
    },
    ModelSpec {
        id: "multilingual-e5-small",
        kind: ModelKind::Embedder,
        architecture: Architecture::Bert,
        repo: "intfloat/multilingual-e5-small",
        revision: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        license: "MIT",
        gated: false,
        dims: 384,
        mrl_dims: MrlDims::Fixed,
        max_tokens: 512,
        default_max_tokens: 512,
        pooling: Pooling::Mean,
        normalized: true,
        metric: Metric::Cosine,
        prompts: Prompts {
            query: Some("query: "),
            document: Some("passage: "),
        },
        multilingual: true,
    },
    ModelSpec {
        id: DEFAULT_RERANKER,
        kind: ModelKind::Reranker,
        architecture: Architecture::Bert,
        repo: "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        revision: "1427fd652930e4ba29e8149678df786c240d8825",
        license: "Apache-2.0",
        gated: false,
        dims: 0,
        mrl_dims: MrlDims::Fixed,
        max_tokens: 512,
        default_max_tokens: 512,
        pooling: Pooling::Cls,
        normalized: false,
        metric: Metric::Dot,
        prompts: NO_PROMPTS,
        multilingual: true,
    },
];

/// The supported models and their pinned artifacts.
pub fn registry() -> &'static [ModelSpec] {
    MODELS
}

/// Looks up a model by its exact registry ID.
pub fn find(id: &str) -> Result<&'static ModelSpec, EmbedError> {
    registry()
        .iter()
        .find(|spec| spec.id == id)
        .ok_or_else(|| EmbedError::UnknownModel(id.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_native_and_matryoshka_dimensions() {
        for (id, dims, accepted) in [
            (DEFAULT_EMBEDDER, None, Some(768)),
            (DEFAULT_EMBEDDER, Some(256), Some(256)),
            (DEFAULT_EMBEDDER, Some(257), None),
            ("gte-multilingual-base", Some(127), None),
            ("gte-multilingual-base", Some(128), Some(128)),
            ("gte-multilingual-base", Some(257), Some(257)),
            ("gte-multilingual-base", Some(768), Some(768)),
            ("gte-multilingual-base", Some(769), None),
            ("gte-multilingual-reranker-base", None, None),
            ("multilingual-e5-small", None, Some(384)),
            ("multilingual-e5-small", Some(256), None),
            (DEFAULT_RERANKER, None, None),
        ] {
            let model = find(id).unwrap();
            assert_eq!(
                model.supports_dims(dims.unwrap_or(model.dims)),
                accepted.is_some()
            );
            match accepted {
                Some(accepted) => assert_eq!(model.validate_dims(dims).unwrap(), accepted),
                None => assert!(matches!(
                    model.validate_dims(dims),
                    Err(EmbedError::InvalidInput(_))
                )),
            }
        }
    }
}
