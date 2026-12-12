//! MOSS-Image's text conditioning: Qwen3.5-9B's last hidden state (after the final norm) over
//! the chat template (see `MOSS.md`), `[1, L, 4096]` f32 with every token kept.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use candle_core::{Device, Tensor};
use semantic_image_core::prompt::moss_prompt;
use semantic_image_core::tokenizer::Qwen2Tokenizer;

use crate::model::{Cond, TextEncoder};
use crate::te::qwen35::{Qwen35LoadOptions, Qwen35Model};
use crate::{Error, Result};

/// Options of [`MossTextEncoder::load`].
#[derive(Debug, Clone)]
pub struct MossTeOptions {
    /// The Qwen3.5 `tokenizer.json`.
    pub tokenizer: PathBuf,
    /// The longest prompt accepted, in tokens (template included).
    pub max_prompt_tokens: usize,
}

/// Qwen3.5-9B (text part) with its tokenizer.
pub struct MossTextEncoder {
    model: Qwen35Model,
    tokenizer: Qwen2Tokenizer,
    max_prompt_tokens: usize,
}

impl MossTextEncoder {
    /// Loads the language model from a GGUF (converted, see
    /// [`crate::convert::resolve_text_encoder`]) or safetensors file.
    pub fn load(path: &Path, opts: &MossTeOptions, device: &Device) -> Result<Self> {
        Self::load_with(path, opts, &Qwen35LoadOptions::default(), device)
    }

    /// [`Self::load`] with model options (dense f32 weights for exact tests, a truncated
    /// stack for parity checks).
    pub fn load_with(
        path: &Path,
        opts: &MossTeOptions,
        model_opts: &Qwen35LoadOptions,
        device: &Device,
    ) -> Result<Self> {
        let start = Instant::now();
        let tokenizer = Qwen2Tokenizer::from_tokenizer_json(&opts.tokenizer)?;
        let src = Arc::from(crate::weights::open(path)?);
        let model = Qwen35Model::load(src, model_opts, device)?;
        tracing::info!(
            layers = model.num_layers(),
            seconds = start.elapsed().as_secs_f64(),
            "loaded the Qwen3.5 text encoder"
        );
        Ok(Self {
            model,
            tokenizer,
            max_prompt_tokens: opts.max_prompt_tokens,
        })
    }

    pub fn model(&self) -> &Qwen35Model {
        &self.model
    }

    /// The token ids of `prompt` in MOSS-Image's chat template ([`moss_prompt`]).
    pub fn token_ids(&self, prompt: &str) -> Vec<u32> {
        self.tokenizer.encode(&moss_prompt(prompt))
    }

    /// The last hidden state `[1, L, hidden]` f32 for token ids (no length limit).
    pub fn hidden(&self, ids: &[u32]) -> Result<Tensor> {
        self.model.forward(ids)
    }

    /// Encodes several prompts in one pass over the weights (exact: the batch is right-padded
    /// and every op is causal), for example a prompt and its negative.
    pub fn encode_many(&self, prompts: &[&str]) -> Result<Vec<Cond>> {
        let ids: Vec<Vec<u32>> = prompts.iter().map(|p| self.token_ids(p)).collect();
        for t in &ids {
            let max = self.max_prompt_tokens;
            if t.len() > max {
                return Err(Error::invalid_input(format!(
                    "the prompt is {} tokens long (template included), at most {max} are allowed",
                    t.len()
                )));
            }
            tracing::info!("prompt: {} tokens", t.len());
        }
        let start = Instant::now();
        let seqs: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();
        let out = self.model.forward_batch(&seqs)?;
        tracing::debug!(
            prompts = prompts.len(),
            seconds = start.elapsed().as_secs_f64(),
            "encoded"
        );
        Ok(out.into_iter().map(|context| Cond { context }).collect())
    }
}

impl TextEncoder for MossTextEncoder {
    fn encode(&mut self, prompt: &str) -> Result<Cond> {
        Ok(self
            .encode_many(&[prompt])?
            .pop()
            .expect("one output per prompt"))
    }

    fn encode_batch(&mut self, prompts: &[&str]) -> Result<Vec<Cond>> {
        self.encode_many(prompts)
    }
}
