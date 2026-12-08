use std::borrow::Borrow;

use crate::{
    EmbedError, Encoded, InputType, LoadOptions, ModelFiles, ModelKind, ModelSpec, TextTokenizer,
    TruncationPolicy, inference_error, plan_batches,
    runtime::{Runtime, truncated_indices},
    truncate_dims,
};

/// Runtime view of the embedding model and its effective limits.
#[derive(Clone, Debug)]
pub struct EmbedderInfo {
    pub spec: &'static ModelSpec,
    pub max_tokens: usize,
    pub max_batch_items: usize,
    pub max_batch_tokens: usize,
    /// Advisory character limit per input. Actual truncation is reported per input.
    pub max_input_chars: usize,
}

#[derive(Clone, Debug)]
pub struct EmbedOptions {
    pub input_type: InputType,
    pub dims: Option<u32>,
    pub truncation: TruncationPolicy,
}

impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            input_type: InputType::Raw,
            dims: None,
            truncation: TruncationPolicy::Truncate,
        }
    }
}

#[derive(Debug)]
pub struct Embeddings {
    /// Vectors in input order, L2-normalized if specified by the model.
    pub vectors: Vec<Vec<f32>>,
    /// Token counts in input order after truncation, including special tokens.
    pub tokens: Vec<usize>,
    /// Indices of inputs that were truncated.
    pub truncated: Vec<usize>,
}

/// A local embedding model. Call inference on a blocking thread in async applications.
pub struct TextEmbedder {
    pub(crate) runtime: Runtime,
    info: EmbedderInfo,
}

impl TextEmbedder {
    pub fn load(id: &str, options: &LoadOptions) -> Result<Self, EmbedError> {
        let (spec, files) = Runtime::resolve(id, options, ModelKind::Embedder)?;
        Self::from_files(spec, &files, options)
    }

    pub fn from_files(
        spec: &'static ModelSpec,
        files: &ModelFiles,
        options: &LoadOptions,
    ) -> Result<Self, EmbedError> {
        let runtime = Runtime::load(spec, files, options, ModelKind::Embedder)?;
        let max_tokens = runtime.tokenizer.max_tokens();
        Ok(Self {
            runtime,
            info: EmbedderInfo {
                spec,
                max_tokens,
                max_batch_items: options.max_batch_items,
                max_batch_tokens: options.max_batch_tokens,
                max_input_chars: max_tokens.saturating_mul(4),
            },
        })
    }

    pub fn info(&self) -> &EmbedderInfo {
        &self.info
    }

    pub fn tokenizer(&self) -> &TextTokenizer {
        &self.runtime.tokenizer
    }

    pub fn embed(&self, texts: &[&str], options: &EmbedOptions) -> Result<Embeddings, EmbedError> {
        let dims = self.validate_dims(options.dims)?;
        let encoded = self
            .tokenizer()
            .encode(texts, options.input_type, options.truncation)?;
        let tokens: Vec<_> = encoded.iter().map(|item| item.ids.len()).collect();
        let mut vectors = vec![Vec::new(); texts.len()];

        for indices in plan_batches(
            &tokens,
            self.info.max_batch_items,
            self.info.max_batch_tokens,
        ) {
            let batch: Vec<_> = indices.iter().map(|&index| &encoded[index]).collect();
            for (index, vector) in indices.into_iter().zip(self.embed_batch(&batch, dims)?) {
                vectors[index] = vector;
            }
        }
        Ok(Embeddings {
            vectors,
            tokens,
            truncated: truncated_indices(&encoded),
        })
    }

    /// Runs one caller-planned batch, returning vectors in the supplied order.
    /// Use this model's tokenizer and the limits from `info()`. Empty batches return empty.
    pub fn embed_encoded(
        &self,
        batch: &[Encoded],
        dims: Option<u32>,
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        self.embed_batch(batch, self.validate_dims(dims)?)
    }

    fn validate_dims(&self, dims: Option<u32>) -> Result<u32, EmbedError> {
        let spec = self.info.spec;
        let dims = spec.validate_dims(dims)?;
        if dims > spec.dims {
            return Err(EmbedError::Config(
                "MRL dimensions exceed the model's hidden size".into(),
            ));
        }
        Ok(dims)
    }

    fn embed_batch(
        &self,
        batch: &[impl Borrow<Encoded>],
        dims: u32,
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut vectors = self
            .runtime
            .predict(batch)?
            .to_vec2::<f32>()
            .map_err(inference_error)?;
        for vector in &mut vectors {
            truncate_dims(vector, dims, self.info.spec.normalized);
        }
        Ok(vectors)
    }
}
