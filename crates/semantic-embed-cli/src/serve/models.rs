use std::path::Path;

use semantic_embed_local::{
    CrossEncoder, EmbedError, LoadOptions, ModelFiles, ModelKind, ModelSpec, TextEmbedder,
    TextTokenizer, config::EncoderConfig,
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
        let config = EncoderConfig::from_file(spec.architecture, &files.config)?;
        let max_tokens = config.context_limit(spec, options.max_tokens);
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
