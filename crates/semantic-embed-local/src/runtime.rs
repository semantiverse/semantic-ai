use std::borrow::Borrow;

use candle_core::Tensor;
use semantic_embed_core::config::gte::GteConfig;

use crate::{
    EmbedError, Encoded, LoadOptions, ModelFiles, ModelKind, ModelSpec, Pooling, TextTokenizer,
    config_error, find, inference_error, nn::gte::GteEncoder,
};

pub(crate) struct Runtime {
    model: GteEncoder,
    pub(crate) tokenizer: TextTokenizer,
    options: LoadOptions,
    pub(crate) attention_score_budget: usize,
}

impl Runtime {
    pub(crate) fn resolve(
        id: &str,
        options: &LoadOptions,
        kind: ModelKind,
    ) -> Result<(&'static ModelSpec, ModelFiles), EmbedError> {
        let spec = find(id)?;
        check_kind(spec, kind)?;
        Ok((spec, ModelFiles::resolve(spec, &options.source)?))
    }

    pub(crate) fn load(
        spec: &ModelSpec,
        files: &ModelFiles,
        options: &LoadOptions,
        kind: ModelKind,
    ) -> Result<Self, EmbedError> {
        check_kind(spec, kind)?;
        if options.max_batch_items == 0 || options.max_batch_tokens == 0 {
            return Err(EmbedError::InvalidInput(
                "batch limits must be positive".into(),
            ));
        }
        let config = GteConfig::from_file(&files.config)?;
        let rope = config.rope_spec()?;
        if kind == ModelKind::Embedder
            && (spec.pooling != Pooling::Cls || spec.dims as usize != config.hidden_size)
        {
            return Err(EmbedError::Config(
                "mGTE embeddings require CLS pooling and dimensions matching the hidden size"
                    .into(),
            ));
        }
        let max_tokens = options
            .max_tokens
            .unwrap_or(spec.default_max_tokens)
            .min(spec.max_tokens)
            .min(config.max_position_embeddings);
        let tokenizer = TextTokenizer::from_file(&files.tokenizer, spec, max_tokens)?;
        if tokenizer.pad_id() != config.pad_token_id {
            return Err(EmbedError::Config(
                "tokenizer and model config disagree on the padding ID".into(),
            ));
        }
        let model = GteEncoder::load(
            &config,
            rope,
            max_tokens,
            &files.weights,
            &options.device,
            kind == ModelKind::Reranker,
        )
        .map_err(config_error)?;
        Ok(Self {
            model,
            tokenizer,
            options: options.clone(),
            attention_score_budget: 16 * 1024 * 1024,
        })
    }

    pub(crate) fn batch_limits(&self) -> (usize, usize) {
        (self.options.max_batch_items, self.options.max_batch_tokens)
    }

    /// The caller handles an empty batch before invoking the model.
    pub(crate) fn predict(&self, batch: &[impl Borrow<Encoded>]) -> Result<Tensor, EmbedError> {
        let size = batch.len();
        let mut shortest = usize::MAX;
        let mut width = 0;
        for item in batch {
            let len = item.borrow().ids.len();
            shortest = shortest.min(len);
            width = width.max(len);
        }
        let max_tokens = self.tokenizer.max_tokens();
        if shortest == 0 || width > max_tokens {
            return Err(EmbedError::InvalidInput(format!(
                "encoded sequences must contain 1..={max_tokens} tokens"
            )));
        }
        let padded = size
            .checked_mul(width)
            .ok_or_else(|| EmbedError::InvalidInput("encoded batch size overflow".into()))?;
        let (max_items, max_batch_tokens) = self.batch_limits();
        if size > max_items || (size > 1 && padded > max_batch_tokens) {
            return Err(EmbedError::InvalidInput(
                "encoded batch exceeds batch limits".into(),
            ));
        }

        let device = &self.options.device;
        let mut ids = Vec::with_capacity(padded);
        for (row, item) in batch.iter().enumerate() {
            ids.extend_from_slice(&item.borrow().ids);
            ids.resize((row + 1) * width, self.tokenizer.pad_id());
        }
        let ids = Tensor::from_vec(ids, (size, width), device).map_err(inference_error)?;

        // Mask padded positions by length so any pad ID in the input stays visible.
        let mask = if shortest < width {
            let mut mask = Vec::with_capacity(padded);
            for (row, item) in batch.iter().enumerate() {
                mask.resize(row * width + item.borrow().ids.len(), 0f32);
                mask.resize((row + 1) * width, f32::NEG_INFINITY);
            }
            Some(Tensor::from_vec(mask, (size, 1, 1, width), device).map_err(inference_error)?)
        } else {
            None
        };
        self.model
            .predict(&ids, mask.as_ref(), self.attention_score_budget)
            .map_err(inference_error)
    }
}

fn check_kind(spec: &ModelSpec, kind: ModelKind) -> Result<(), EmbedError> {
    if spec.kind != kind {
        return Err(EmbedError::Config(format!(
            "model {:?} has kind {:?}, expected {kind:?}",
            spec.id, spec.kind
        )));
    }
    Ok(())
}

pub(crate) fn truncated_indices(encoded: &[Encoded]) -> Vec<usize> {
    encoded
        .iter()
        .enumerate()
        .filter_map(|(index, item)| item.truncated.then_some(index))
        .collect()
}
