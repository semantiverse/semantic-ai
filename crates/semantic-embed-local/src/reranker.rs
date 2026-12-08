use std::{borrow::Borrow, cmp::Ordering};

use crate::{
    EmbedError, Encoded, LoadOptions, ModelFiles, ModelKind, ModelSpec, TextTokenizer,
    TruncationPolicy, inference_error, plan_batches,
    runtime::{Runtime, truncated_indices},
};

#[derive(Clone, Debug)]
pub struct RerankOptions {
    /// Maximum number of results to return. Every pair still contributes to usage.
    pub top_n: Option<usize>,
    pub truncation: TruncationPolicy,
}

impl Default for RerankOptions {
    fn default() -> Self {
        Self {
            top_n: None,
            truncation: TruncationPolicy::Truncate,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Ranked {
    pub index: usize,
    /// Model-specific sigmoid of the classifier logit.
    pub score: f32,
    pub logit: f32,
}

impl Ranked {
    /// Converts a classifier logit to a ranked result with its sigmoid score.
    pub fn from_logit(index: usize, logit: f32) -> Self {
        Self {
            index,
            score: sigmoid(logit),
            logit,
        }
    }

    /// Orders results by descending logit, then by ascending input index.
    pub fn cmp_rank(&self, other: &Self) -> Ordering {
        // Sigmoid can round distinct logits to the same score.
        other
            .logit
            .total_cmp(&self.logit)
            .then_with(|| self.index.cmp(&other.index))
    }
}

#[derive(Debug)]
pub struct Reranking {
    /// Sorted by descending logit, with ties broken by ascending input index.
    pub results: Vec<Ranked>,
    /// Total tokens across all pairs after truncation, including special tokens.
    pub tokens: usize,
    /// Indices of documents whose pair was truncated.
    pub truncated: Vec<usize>,
}

/// A local cross-encoder. Call inference on a blocking thread in async applications.
pub struct CrossEncoder {
    runtime: Runtime,
    spec: &'static ModelSpec,
}

impl CrossEncoder {
    pub fn load(id: &str, options: &LoadOptions) -> Result<Self, EmbedError> {
        let (spec, files) = Runtime::resolve(id, options, ModelKind::Reranker)?;
        Self::from_files(spec, &files, options)
    }

    pub fn from_files(
        spec: &'static ModelSpec,
        files: &ModelFiles,
        options: &LoadOptions,
    ) -> Result<Self, EmbedError> {
        let runtime = Runtime::load(spec, files, options, ModelKind::Reranker)?;
        Ok(Self { runtime, spec })
    }

    pub fn spec(&self) -> &'static ModelSpec {
        self.spec
    }

    pub fn tokenizer(&self) -> &TextTokenizer {
        &self.runtime.tokenizer
    }

    /// Returns the maximum items and padded tokens per batch, respectively.
    pub fn batch_limits(&self) -> (usize, usize) {
        self.runtime.batch_limits()
    }

    /// Runs one caller-planned batch, returning sigmoid scores in the supplied order.
    /// Use this model's pair tokenizer and batch limits. Empty batches return empty.
    pub fn score_encoded(&self, batch: &[Encoded]) -> Result<Vec<f32>, EmbedError> {
        Ok(self.logits_batch(batch)?.into_iter().map(sigmoid).collect())
    }

    /// Runs one caller-planned batch, returning raw logits in the supplied order.
    /// Use this model's pair tokenizer and batch limits. Empty batches return empty.
    pub fn logits_encoded(&self, batch: &[Encoded]) -> Result<Vec<f32>, EmbedError> {
        self.logits_batch(batch)
    }

    pub fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        options: &RerankOptions,
    ) -> Result<Reranking, EmbedError> {
        let encoded = self
            .tokenizer()
            .encode_pairs(query, documents, options.truncation)?;
        let lengths: Vec<_> = encoded.iter().map(|item| item.ids.len()).collect();
        let mut results = Vec::with_capacity(documents.len());

        let (max_items, max_tokens) = self.batch_limits();
        for indices in plan_batches(&lengths, max_items, max_tokens) {
            let batch: Vec<_> = indices.iter().map(|&index| &encoded[index]).collect();
            let logits = self.logits_batch(&batch)?;
            results.extend(
                indices
                    .into_iter()
                    .zip(logits)
                    .map(|(index, logit)| Ranked::from_logit(index, logit)),
            );
        }
        results.sort_unstable_by(Ranked::cmp_rank);
        if let Some(top_n) = options.top_n {
            results.truncate(top_n);
        }

        Ok(Reranking {
            results,
            tokens: lengths.into_iter().sum(),
            truncated: truncated_indices(&encoded),
        })
    }

    fn logits_batch(&self, batch: &[impl Borrow<Encoded>]) -> Result<Vec<f32>, EmbedError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime
            .predict(batch)?
            .squeeze(1)
            .and_then(|output| output.to_vec1::<f32>())
            .map_err(inference_error)
    }
}

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}
