//! Anima's text conditioning (`comfy/text_encoders/anima.py`, `comfy/ldm/anima/model.py`):
//! Qwen3-0.6B's last hidden state (after the final norm) for the prompt's Qwen tokens, then
//! the DiT checkpoint's LLM adapter: T5 token embeddings through 6 transformer blocks
//! (self-attention, cross-attention to the Qwen states, GELU MLP; RMSNorm, rope on both), an
//! output projection and RMSNorm, scaled by the prompt weights and zero-padded to 512 tokens.
//!
//! The adapter runs here, in the text encoder stage (ComfyUI runs it once per sampling in
//! `extra_conds`), so the conditioning the denoiser gets is the final cross-attention
//! context `[1, max(T, 512), 1024]`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use semantic_image_core::config::anima::{AnimaAdapterConfig, AnimaConfig};
use semantic_image_core::prompt::{AnimaTokens, anima_tokenize};
use semantic_image_core::tokenizer::Qwen2Tokenizer;
use semantic_image_core::unigram::T5Tokenizer;

use super::load::{lin, param};
use super::ops::{self, Lin, Rope};
use crate::model::{Cond, TextEncoder};
use crate::te::qwen3::{DenseWeights, Qwen3LoadOptions, Qwen3Model, Qwen3Naming};
use crate::weights::WeightSource;
use crate::{Error, Result};

/// Qwen3-0.6B's RoPE base.
pub const QWEN3_06B_ROPE_THETA: f64 = 1_000_000.0;

struct AdapterBlock {
    norm_sa: Tensor,
    sa_q: Lin,
    sa_k: Lin,
    sa_v: Lin,
    sa_o: Lin,
    sa_qn: Tensor,
    sa_kn: Tensor,
    norm_ca: Tensor,
    ca_q: Lin,
    ca_k: Lin,
    ca_v: Lin,
    ca_o: Lin,
    ca_qn: Tensor,
    ca_kn: Tensor,
    norm_mlp: Tensor,
    mlp0: Lin,
    mlp2: Lin,
}

/// The LLM adapter of an Anima checkpoint (`llm_adapter.*`), in f32.
pub struct LlmAdapter {
    cfg: AnimaAdapterConfig,
    src: Arc<dyn WeightSource>,
    blocks: Vec<AdapterBlock>,
    out_proj: Lin,
    norm: Tensor,
    device: Device,
}

const EPS: f64 = 1e-6;

impl LlmAdapter {
    /// Loads `llm_adapter.*` from a DiT weight source (names relative to the model prefix).
    pub fn load(src: Arc<dyn WeightSource>, device: &Device) -> Result<Self> {
        let cfg = AnimaConfig::from_tensors(&src.list())?.adapter;
        let s = src.as_ref();
        let f = DType::F32;
        let blocks = (0..cfg.num_layers)
            .map(|b| {
                let p = |n: &str| format!("llm_adapter.blocks.{b}.{n}");
                Ok(AdapterBlock {
                    norm_sa: param(s, &p("norm_self_attn.weight"), device)?,
                    sa_q: lin(s, &p("self_attn.q_proj"), f, device)?,
                    sa_k: lin(s, &p("self_attn.k_proj"), f, device)?,
                    sa_v: lin(s, &p("self_attn.v_proj"), f, device)?,
                    sa_o: lin(s, &p("self_attn.o_proj"), f, device)?,
                    sa_qn: param(s, &p("self_attn.q_norm.weight"), device)?,
                    sa_kn: param(s, &p("self_attn.k_norm.weight"), device)?,
                    norm_ca: param(s, &p("norm_cross_attn.weight"), device)?,
                    ca_q: lin(s, &p("cross_attn.q_proj"), f, device)?,
                    ca_k: lin(s, &p("cross_attn.k_proj"), f, device)?,
                    ca_v: lin(s, &p("cross_attn.v_proj"), f, device)?,
                    ca_o: lin(s, &p("cross_attn.o_proj"), f, device)?,
                    ca_qn: param(s, &p("cross_attn.q_norm.weight"), device)?,
                    ca_kn: param(s, &p("cross_attn.k_norm.weight"), device)?,
                    norm_mlp: param(s, &p("norm_mlp.weight"), device)?,
                    mlp0: lin(s, &p("mlp.0"), f, device)?,
                    mlp2: lin(s, &p("mlp.2"), f, device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            out_proj: lin(s, "llm_adapter.out_proj", f, device)?,
            norm: param(s, "llm_adapter.norm.weight", device)?,
            blocks,
            src,
            cfg,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &AnimaAdapterConfig {
        &self.cfg
    }

    /// HF-style rope (`rotate_half`, theta 10000) for positions `0..len`.
    fn rope(&self, len: usize) -> Result<Rope> {
        let d = self.cfg.head_dim;
        let theta = self.cfg.rope_theta;
        let inv: Vec<f32> = (0..d / 2)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / d as f64)) as f32)
            .collect();
        let angles: Vec<f32> = (0..len)
            .flat_map(|p| inv.iter().map(move |f| p as f32 * f))
            .collect();
        Rope::from_angles(&angles, len, &self.device)
    }

    /// The adapter output `[1, T, dim]` for Qwen hidden states `source` `[1, S, source_dim]`
    /// and T5 ids `[T]`, before weights and padding.
    pub fn forward(&self, source: &Tensor, ids: &[u32]) -> Result<Tensor> {
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= self.cfg.vocab) {
            return Err(Error::invalid_input(format!(
                "T5 token id {bad} is outside the adapter's vocabulary of {}",
                self.cfg.vocab
            )));
        }
        let h = self.cfg.num_heads;
        let src = source.to_device(&self.device)?.to_dtype(DType::F32)?;
        let (_, s, sw) = src.dims3()?;
        let ctx = src.reshape((s, sw))?;
        let t = ids.len();
        let mut x = self
            .src
            .rows("llm_adapter.embed.weight", ids, &self.device)?;
        let rope_x = self.rope(t)?;
        let rope_c = self.rope(s)?;
        let f = DType::F32;
        for b in &self.blocks {
            let hn = ops::rms_norm(&x, &b.norm_sa, EPS)?;
            let q = ops::to_heads(
                &b.sa_q.forward(&hn)?,
                h,
                Some(&b.sa_qn),
                Some(&rope_x),
                EPS,
                f,
            )?;
            let k = ops::to_heads(
                &b.sa_k.forward(&hn)?,
                h,
                Some(&b.sa_kn),
                Some(&rope_x),
                EPS,
                f,
            )?;
            let v = ops::to_heads(&b.sa_v.forward(&hn)?, h, None, None, EPS, f)?;
            let a = ops::from_heads(&ops::attention(&q, &k, &v)?)?;
            x = (x + b.sa_o.forward(&a)?)?;

            let hn = ops::rms_norm(&x, &b.norm_ca, EPS)?;
            let q = ops::to_heads(
                &b.ca_q.forward(&hn)?,
                h,
                Some(&b.ca_qn),
                Some(&rope_x),
                EPS,
                f,
            )?;
            let k = ops::to_heads(
                &b.ca_k.forward(&ctx)?,
                h,
                Some(&b.ca_kn),
                Some(&rope_c),
                EPS,
                f,
            )?;
            let v = ops::to_heads(&b.ca_v.forward(&ctx)?, h, None, None, EPS, f)?;
            let a = ops::from_heads(&ops::attention(&q, &k, &v)?)?;
            x = (x + b.ca_o.forward(&a)?)?;

            let hn = ops::rms_norm(&x, &b.norm_mlp, EPS)?;
            let m = b.mlp2.forward(&ops::gelu(b.mlp0.forward(&hn)?)?)?;
            x = (x + m)?;
        }
        let y = ops::rms_norm(&self.out_proj.forward(&x)?, &self.norm, EPS)?;
        Ok(y.unsqueeze(0)?)
    }

    /// The cross-attention context: the adapter output times the prompt weights, padded
    /// with zeros to [`AnimaAdapterConfig::min_tokens`].
    pub fn context(&self, source: &Tensor, ids: &[u32], weights: &[f32]) -> Result<Tensor> {
        let mut y = self.forward(source, ids)?;
        if weights.iter().any(|&w| w != 1.0) {
            let w = Tensor::from_slice(weights, (1, weights.len(), 1), &self.device)?;
            y = y.broadcast_mul(&w)?;
        }
        let t = ids.len();
        if t < self.cfg.min_tokens {
            y = y.pad_with_zeros(1, 0, self.cfg.min_tokens - t)?;
        }
        Ok(y)
    }
}

/// Options of [`AnimaTextEncoder::load`].
#[derive(Debug, Clone)]
pub struct AnimaTeOptions {
    /// The Qwen `tokenizer.json`.
    pub tokenizer: PathBuf,
    /// The T5 `tokenizer.json` (`google-t5/t5-base` has ComfyUI's vocabulary).
    pub t5_tokenizer: PathBuf,
    /// How Qwen3 stores its projections; f32 by default (0.6B, ~2.4 GB).
    pub dense_weights: DenseWeights,
    /// The longest prompt encoded, in Qwen or T5 tokens.
    pub max_prompt_tokens: usize,
}

/// Qwen3-0.6B, the tokenizers and the LLM adapter, producing Anima conditioning.
pub struct AnimaTextEncoder {
    qwen_tok: Qwen2Tokenizer,
    t5_tok: T5Tokenizer,
    qwen: Qwen3Model,
    final_norm: Tensor,
    eps: f64,
    adapter: LlmAdapter,
    max_prompt_tokens: usize,
}

impl AnimaTextEncoder {
    /// Loads Qwen3-0.6B from `te` (Hugging Face / ComfyUI safetensors, or GGUF) and the
    /// adapter from the DiT checkpoint `dit` (names relative to the model prefix, LoRAs
    /// merged if any).
    pub fn load(
        te: &Path,
        dit: Arc<dyn WeightSource>,
        opts: &AnimaTeOptions,
        device: &Device,
    ) -> Result<Self> {
        let qwen_tok = Qwen2Tokenizer::from_tokenizer_json(&opts.tokenizer)?;
        let t5_tok = T5Tokenizer::from_tokenizer_json(&opts.t5_tokenizer)?;
        let src: Arc<dyn WeightSource> = Arc::from(crate::weights::open(te)?);
        let naming = Qwen3Naming::detect(&*src)?;
        let load = Qwen3LoadOptions {
            dense_weights: opts.dense_weights,
            max_layers: None,
            rms_norm_eps: Some(1e-6),
            rope_theta: Some(QWEN3_06B_ROPE_THETA),
            mrope_section: None,
        };
        let final_norm = src.tensor_as(&naming.final_norm(), DType::F32, device)?;
        let qwen = Qwen3Model::load(src, &load, device)?;
        let eps = qwen.config().rms_norm_eps;
        let adapter = LlmAdapter::load(dit, device)?;
        if adapter.config().source_dim != qwen.config().hidden_size {
            return Err(Error::config(format!(
                "the LLM adapter expects {}-wide text states, the text encoder gives {}",
                adapter.config().source_dim,
                qwen.config().hidden_size
            )));
        }
        Ok(Self {
            qwen_tok,
            t5_tok,
            qwen,
            final_norm,
            eps,
            adapter,
            max_prompt_tokens: opts.max_prompt_tokens.max(1),
        })
    }

    pub fn tokenize(&self, prompt: &str) -> AnimaTokens {
        anima_tokenize(prompt, &self.qwen_tok, &self.t5_tok)
    }

    /// Qwen3's last hidden state after the final norm, `[1, L, hidden]` f32.
    pub fn qwen_hidden(&self, ids: &[u32]) -> Result<Tensor> {
        let n = self.qwen.num_layers();
        let h = self.qwen.forward_taps(ids, &[n])?.remove(0);
        ops::rms_norm(&h, &self.final_norm, self.eps)
    }

    /// The conditioning of tokenized prompt.
    pub fn encode_tokens(&self, tokens: &AnimaTokens) -> Result<Tensor> {
        let hidden = self.qwen_hidden(&tokens.qwen)?;
        self.adapter
            .context(&hidden, &tokens.t5, &tokens.t5_weights)
    }
}

impl TextEncoder for AnimaTextEncoder {
    fn encode(&mut self, prompt: &str) -> Result<Cond> {
        let tokens = self.tokenize(prompt);
        let len = tokens.qwen.len().max(tokens.t5.len());
        tracing::info!(
            "prompt: {} Qwen tokens, {} T5 tokens",
            tokens.qwen.len(),
            tokens.t5.len()
        );
        if len > self.max_prompt_tokens {
            return Err(Error::invalid_input(format!(
                "the prompt has {len} tokens, more than the limit of {}",
                self.max_prompt_tokens
            )));
        }
        Ok(Cond {
            context: self.encode_tokens(&tokens)?,
        })
    }
}
