//! Model architecture configurations.

pub mod bert;
pub mod gte;

use std::path::Path;

use crate::{Architecture, EmbedError, ModelSpec};

/// The model configuration used to set up tokenization and inference.
pub enum EncoderConfig {
    Gte(gte::GteConfig),
    Bert(bert::BertConfig),
}

impl EncoderConfig {
    pub fn from_file(architecture: Architecture, path: &Path) -> Result<Self, EmbedError> {
        match architecture {
            Architecture::Gte => gte::GteConfig::from_file(path).map(Self::Gte),
            Architecture::Bert => bert::BertConfig::from_file(path).map(Self::Bert),
        }
    }

    /// The effective runtime context, including special tokens.
    pub fn context_limit(&self, spec: &ModelSpec, requested: Option<usize>) -> usize {
        let checkpoint_limit = match self {
            Self::Gte(config) => config.max_position_embeddings,
            Self::Bert(config) => config.max_tokens(),
        };
        requested
            .unwrap_or(spec.default_max_tokens)
            .min(spec.max_tokens)
            .min(checkpoint_limit)
    }
}
