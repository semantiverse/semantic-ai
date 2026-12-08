use candle_core::Tensor;
use semantic_embed_core::config::gte::GteConfig;

use crate::{
    EmbedError, Encoded, LoadOptions, ModelFiles, ModelKind, ModelSpec, Pooling, TextTokenizer,
    config_error, find, inference_error, nn::gte::GteEncoder, plan_batches,
};

pub(crate) struct Runtime {
    model: GteEncoder,
    pub(crate) tokenizer: TextTokenizer,
    options: LoadOptions,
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
        })
    }

    pub(crate) fn predict(
        &self,
        encoded: &[Encoded],
        lengths: &[usize],
        mut collect: impl FnMut(&[usize], Tensor) -> Result<(), EmbedError>,
    ) -> Result<(), EmbedError> {
        if lengths.contains(&0) {
            return Err(EmbedError::InvalidInput(
                "tokenizer produced an empty sequence".into(),
            ));
        }

        for batch in plan_batches(
            lengths,
            self.options.max_batch_items,
            self.options.max_batch_tokens,
        ) {
            let width = lengths[batch[0]];
            let device = &self.options.device;
            let mut ids = Vec::with_capacity(batch.len() * width);
            for (row, &index) in batch.iter().enumerate() {
                ids.extend_from_slice(&encoded[index].ids);
                ids.resize((row + 1) * width, self.tokenizer.pad_id());
            }
            let ids =
                Tensor::from_vec(ids, (batch.len(), width), device).map_err(inference_error)?;

            // Only mask padded positions. A pad ID occurring in text is still a valid token.
            let mask = if lengths[*batch.last().unwrap()] < width {
                let mut mask = Vec::with_capacity(batch.len() * width);
                for (row, &index) in batch.iter().enumerate() {
                    mask.resize(row * width + lengths[index], 0f32);
                    mask.resize((row + 1) * width, f32::NEG_INFINITY);
                }
                Some(
                    Tensor::from_vec(mask, (batch.len(), 1, 1, width), device)
                        .map_err(inference_error)?,
                )
            } else {
                None
            };
            let output = self
                .model
                .predict(&ids, mask.as_ref())
                .map_err(inference_error)?;
            collect(&batch, output)?;
        }
        Ok(())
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
