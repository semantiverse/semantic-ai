use std::{path::Path, sync::Arc};

use semantic_embed_local::{
    CrossEncoder, EmbedError, LoadOptions, ModelFiles, ModelKind, ModelSpec, TextEmbedder,
    TextTokenizer, config::gte::GteConfig,
};
use tokio::sync::OnceCell;

use crate::source;

/// The registry entry and the CPU-side resources shared by request handlers.
pub(super) struct Target {
    pub spec: &'static ModelSpec,
    options: LoadOptions,
    prepared: OnceCell<Prepared>,
}

struct Prepared {
    files: ModelFiles,
    tokenizer: TextTokenizer,
}

impl Target {
    pub fn new(spec: &'static ModelSpec, dir: Option<&Path>, options: &LoadOptions) -> Self {
        Self {
            spec,
            options: LoadOptions {
                source: source(dir, spec.id),
                ..options.clone()
            },
            prepared: OnceCell::new(),
        }
    }

    pub async fn prepare(self: &Arc<Self>) -> Result<&TextTokenizer, EmbedError> {
        let prepared = self
            .prepared
            .get_or_try_init(|| async {
                let target = self.clone();
                tokio::task::spawn_blocking(move || target.prepare_files())
                    .await
                    .map_err(|error| EmbedError::Config(error.to_string()))?
            })
            .await?;
        Ok(&prepared.tokenizer)
    }

    pub fn tokenizer(&self) -> &TextTokenizer {
        &self.prepared.get().expect("target was prepared").tokenizer
    }

    fn prepare_files(&self) -> Result<Prepared, EmbedError> {
        let files = ModelFiles::resolve(self.spec, &self.options.source)?;
        let config = GteConfig::from_file(&files.config)?;
        // Use the same context cap as the local runtime so pre-encoded inputs fit both.
        let max_tokens = self
            .options
            .max_tokens
            .unwrap_or(self.spec.default_max_tokens)
            .min(self.spec.max_tokens)
            .min(config.max_position_embeddings);
        let tokenizer = TextTokenizer::from_file(&files.tokenizer, self.spec, max_tokens)?;
        Ok(Prepared { files, tokenizer })
    }

    pub fn load(&self) -> Result<Model, EmbedError> {
        let files = &self.prepared.get().expect("target was prepared").files;
        match self.spec.kind {
            ModelKind::Embedder => {
                TextEmbedder::from_files(self.spec, files, &self.options).map(Model::Embedder)
            }
            ModelKind::Reranker => {
                CrossEncoder::from_files(self.spec, files, &self.options).map(Model::Reranker)
            }
        }
    }
}

pub(super) enum Model {
    Embedder(TextEmbedder),
    Reranker(CrossEncoder),
}
