use crate::{
    EmbedError, LoadOptions, ModelFiles, ModelKind, ModelSpec, TruncationPolicy, inference_error,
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
    /// Sigmoid of the classifier logit.
    pub score: f32,
    pub logit: f32,
}

#[derive(Debug)]
pub struct Reranking {
    /// Sorted by descending score, with ties broken by ascending input index.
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

    pub fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        options: &RerankOptions,
    ) -> Result<Reranking, EmbedError> {
        let encoded = self
            .runtime
            .tokenizer
            .encode_pairs(query, documents, options.truncation)?;
        let lengths: Vec<_> = encoded.iter().map(|item| item.ids.len()).collect();
        let mut results = Vec::with_capacity(documents.len());

        self.runtime.predict(&encoded, &lengths, |batch, output| {
            let logits = output
                .squeeze(1)
                .and_then(|output| output.to_vec1::<f32>())
                .map_err(inference_error)?;
            results.extend(batch.iter().zip(logits).map(|(&index, logit)| Ranked {
                index,
                score: 1.0 / (1.0 + (-logit).exp()),
                logit,
            }));
            Ok(())
        })?;
        results.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.index.cmp(&b.index))
        });
        if let Some(top_n) = options.top_n {
            results.truncate(top_n);
        }

        Ok(Reranking {
            results,
            tokens: lengths.into_iter().sum(),
            truncated: truncated_indices(&encoded),
        })
    }
}
