use std::path::Path;

use semantic_embed_local::{
    CrossEncoder, EmbedError, LoadOptions, ModelFiles, ModelKind, ModelSpec, TextEmbedder,
    TextTokenizer, config::gte::GteConfig,
};

use crate::source;

/// The registry entry and the CPU-side resources shared by request handlers.
pub(super) struct Target {
    pub spec: &'static ModelSpec,
    options: LoadOptions,
    files: ModelFiles,
    pub tokenizer: TextTokenizer,
}

impl Target {
    pub fn prepare(
        spec: &'static ModelSpec,
        dir: Option<&Path>,
        options: &LoadOptions,
    ) -> Result<Self, EmbedError> {
        let options = LoadOptions {
            source: source(dir, spec.id),
            ..options.clone()
        };
        let files = ModelFiles::resolve(spec, &options.source)?;
        let config = GteConfig::from_file(&files.config)?;
        // Use the same context cap as the local runtime so pre-encoded inputs fit both.
        let max_tokens = options
            .max_tokens
            .unwrap_or(spec.default_max_tokens)
            .min(spec.max_tokens)
            .min(config.max_position_embeddings);
        let tokenizer = TextTokenizer::from_file(&files.tokenizer, spec, max_tokens)?;
        Ok(Self {
            spec,
            options,
            files,
            tokenizer,
        })
    }

    pub fn load(&self) -> Result<Model, EmbedError> {
        match self.spec.kind {
            ModelKind::Embedder => {
                TextEmbedder::from_files(self.spec, &self.files, &self.options).map(Model::Embedder)
            }
            ModelKind::Reranker => {
                CrossEncoder::from_files(self.spec, &self.files, &self.options).map(Model::Reranker)
            }
        }
    }
}

pub(super) enum Model {
    Embedder(TextEmbedder),
    Reranker(CrossEncoder),
}
