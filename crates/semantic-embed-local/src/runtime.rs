use std::borrow::Borrow;

use candle_core::Tensor;
use semantic_embed_core::config::{EncoderConfig, bert::PositionIds};

use crate::{
    EmbedError, Encoded, LoadOptions, ModelFiles, ModelKind, ModelSpec, Pooling, TextTokenizer,
    config_error, find, inference_error,
    nn::{bert::BertEncoder, gte::GteEncoder},
};

enum Encoder {
    Gte(GteEncoder),
    Bert(BertEncoder),
}

pub(crate) struct Runtime {
    model: Encoder,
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
        let config = EncoderConfig::from_file(spec.architecture, &files.config)?;
        let max_tokens = config.context_limit(spec, options.max_tokens);
        let tokenizer = |pad_id: Option<u32>| {
            let tokenizer = TextTokenizer::from_file(&files.tokenizer, spec, max_tokens)?;
            if pad_id.is_some_and(|id| id != tokenizer.pad_id()) {
                return Err(EmbedError::Config(
                    "tokenizer and model config disagree on the padding ID".into(),
                ));
            }
            Ok(tokenizer)
        };
        let classify = kind == ModelKind::Reranker;
        let (model, tokenizer) = match config {
            EncoderConfig::Gte(config) => {
                let rope = config.rope_spec()?;
                if !classify
                    && (spec.pooling != Pooling::Cls || spec.dims as usize != config.hidden_size)
                {
                    return Err(EmbedError::Config(
                        "mGTE embeddings require CLS pooling and dimensions matching the hidden size"
                            .into(),
                    ));
                }
                let tokenizer = tokenizer(Some(config.pad_token_id))?;
                let model = GteEncoder::load(
                    &config,
                    rope,
                    tokenizer.max_tokens(),
                    &files.weights,
                    &options.device,
                    classify,
                )
                .map_err(config_error)?;
                (Encoder::Gte(model), tokenizer)
            }
            EncoderConfig::Bert(config) => {
                if classify {
                    if config.position_ids != PositionIds::PaddingOffset
                        || config.type_vocab_size != 1
                    {
                        return Err(EmbedError::Config(
                            "BERT-family reranking requires an XLM-R classification checkpoint with one token type".into(),
                        ));
                    }
                } else if spec.pooling != Pooling::Mean || spec.dims as usize != config.hidden_size
                {
                    return Err(EmbedError::Config(
                        "BERT embeddings require mean pooling and dimensions matching the hidden size".into(),
                    ));
                }
                // BERT positions are independent of padding IDs. E5 pads with the
                // tokenizer's ID even though its config lists a different one.
                let pad_id = (config.position_ids == PositionIds::PaddingOffset)
                    .then_some(config.pad_token_id);
                let tokenizer = tokenizer(pad_id)?;
                let model = BertEncoder::load(
                    &config,
                    tokenizer.max_tokens(),
                    &files.weights,
                    &options.device,
                    classify,
                )
                .map_err(config_error)?;
                (Encoder::Bert(model), tokenizer)
            }
        };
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
        let mask = mask.as_ref();
        let budget = self.attention_score_budget;
        match &self.model {
            Encoder::Gte(model) => model.predict(&ids, mask, budget),
            Encoder::Bert(model) => model.predict(&ids, mask, budget),
        }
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
