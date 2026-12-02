//! The Krea 2 text encoder: the Krea 2 template, Qwen3-VL-4B, 12 hidden-state taps and the
//! template prefix strip (plan §5.1, `comfy/text_encoders/krea2.py`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::quantized::gguf_file::Value;
use candle_core::{Device, Tensor};
use semantic_image_core::prompt::{
    ImageSpan, KREA2_TAP_LAYERS, KREA2_TEMPLATE_PREFIX_TOKENS, expand_image_pads, krea2_prompt,
    krea2_template_end, mrope_positions, reid_prompt,
};
use semantic_image_core::tokenizer::Qwen2Tokenizer;

use super::qwen3::{MultimodalInput, Qwen3LoadOptions, Qwen3Model};
use crate::model::{Cond, TextEncoder};
use crate::reference::VisionFeatures;
use crate::weights::{GgufWeights, SafetensorsWeights, WeightSource};
use crate::{Error, Result};

/// Options for [`Krea2TextEncoder::load`].
#[derive(Debug, Clone, Default)]
pub struct Krea2TeOptions {
    /// A `tokenizer.json`. Defaults to the GGUF's embedded vocabulary, or a `tokenizer.json`
    /// next to a safetensors file.
    pub tokenizer: Option<PathBuf>,
    /// `max_layers` defaults to the deepest tap (35 of 36 layers).
    pub load: Qwen3LoadOptions,
    /// The longest prompt encoded, in tokens; [`DEFAULT_MAX_PROMPT_TOKENS`] if `None`.
    pub max_prompt_tokens: Option<usize>,
}

/// The default prompt length limit, in tokens: a safety bound only, not a constraint (ComfyUI
/// has none). Every prompt token is also a token of each denoiser step (4096 image tokens at
/// 1024²), so long prompts cost time and memory: the conditioning is 120 KB per token in
/// f32 (~1 GB at 8192 tokens). Attention never materializes the full score matrix (fused
/// SDPA on Metal, query chunks bounded to 256 MB elsewhere).
pub const DEFAULT_MAX_PROMPT_TOKENS: usize = 100_000;

/// Qwen3-VL text tower + tokenizer producing Krea 2 conditioning.
pub struct Krea2TextEncoder {
    tokenizer: Qwen2Tokenizer,
    model: Qwen3Model,
    taps: Vec<usize>,
    max_prompt_tokens: usize,
    deepstack_in_taps: bool,
}

impl Krea2TextEncoder {
    /// Loads the text encoder from a Qwen3-VL GGUF (llama.cpp names, tokenizer embedded) or
    /// safetensors file (ComfyUI `qwen3vl_4b_*.safetensors` or Hugging Face names).
    pub fn load(path: impl AsRef<Path>, opts: &Krea2TeOptions, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        let mut load = opts.load.clone();
        if load.max_layers.is_none() {
            load.max_layers = KREA2_TAP_LAYERS.iter().copied().max();
        }
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut std::fs::File::open(path)?, &mut magic)?;
        let (src, gguf_tokenizer): (Arc<dyn WeightSource>, _) = if &magic == b"GGUF" {
            let gguf = GgufWeights::open(path)?;
            let meta = gguf.metadata();
            let tokenizer = match opts.tokenizer {
                Some(_) => None,
                None => Some(tokenizer_from_gguf(meta)?),
            };
            apply_gguf_hparams(meta, &mut load);
            (Arc::new(gguf), tokenizer)
        } else {
            (Arc::new(SafetensorsWeights::open(path)?), None)
        };
        let tokenizer = match (gguf_tokenizer, &opts.tokenizer) {
            (Some(t), _) => t,
            (None, Some(p)) => Qwen2Tokenizer::from_tokenizer_json(p)?,
            (None, None) => {
                let sibling = path.with_file_name("tokenizer.json");
                if !sibling.is_file() {
                    return Err(Error::Tokenizer(format!(
                        "{} has no embedded tokenizer; pass the tokenizer.json of \
                         Qwen/Qwen3-VL-4B-Instruct",
                        path.display()
                    )));
                }
                Qwen2Tokenizer::from_tokenizer_json(sibling)?
            }
        };
        let model = Qwen3Model::load(src, &load, device)?;
        let mut te = Self::new(tokenizer, model, KREA2_TAP_LAYERS.to_vec())?;
        if let Some(max) = opts.max_prompt_tokens {
            te.set_max_prompt_tokens(max);
        }
        Ok(te)
    }

    /// Assembles an encoder from parts; `taps` are `hidden_states` indices (the Krea 2 ones are
    /// [`KREA2_TAP_LAYERS`]).
    pub fn new(tokenizer: Qwen2Tokenizer, model: Qwen3Model, taps: Vec<usize>) -> Result<Self> {
        let deepest = taps.iter().copied().max().unwrap_or(0);
        if taps.is_empty() || deepest > model.num_layers() {
            return Err(Error::config(format!(
                "taps {taps:?} need {deepest} layers, the model has {}",
                model.num_layers()
            )));
        }
        Ok(Self {
            tokenizer,
            model,
            taps,
            max_prompt_tokens: DEFAULT_MAX_PROMPT_TOKENS,
            deepstack_in_taps: false,
        })
    }

    /// Sets the longest prompt [`TextEncoder::encode`] accepts, in tokens.
    pub fn set_max_prompt_tokens(&mut self, max: usize) {
        self.max_prompt_tokens = max.max(1);
    }

    pub fn tokenizer(&self) -> &Qwen2Tokenizer {
        &self.tokenizer
    }

    pub fn model(&self) -> &Qwen3Model {
        &self.model
    }

    /// The token ids of the templated prompt, as Comfy's `Krea2Tokenizer` produces them.
    pub fn tokenize(&self, prompt: &str) -> Vec<u32> {
        self.tokenizer.encode(&krea2_prompt(prompt))
    }

    /// Runs the text tower over the full templated sequence and returns the taps of the tokens
    /// after the template prefix: `[1, L', taps, hidden]` f32.
    pub fn encode_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let start = krea2_template_end(ids);
        let taps = self.model.forward_taps(ids, &self.taps)?;
        let len = ids.len() - start;
        let taps = taps
            .iter()
            .map(|t| t.narrow(1, start, len))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Tensor::stack(&taps, 2)?)
    }
}

/// The tokens of a ReID prompt with reference images (see
/// [`Krea2TextEncoder::tokenize_with_images`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReidTokens {
    /// The full sequence, with one `<|image_pad|>` per merged vision feature.
    pub ids: Vec<u32>,
    /// The image pad runs, in image order.
    pub spans: Vec<ImageSpan>,
    /// `[t, h, w]` multimodal RoPE positions of every token.
    pub positions: Vec<[u32; 3]>,
}

impl Krea2TextEncoder {
    /// The ReID prompt (`semantic_image_core::prompt::reid_prompt`) tokenized, with each image
    /// marker expanded to one pad per merged cell (`grids`: rows, columns), and the multimodal positions.
    pub fn tokenize_with_images(
        &self,
        prompt: &str,
        grids: &[(usize, usize)],
    ) -> Result<ReidTokens> {
        let ids = self.tokenizer.encode(&reid_prompt(prompt, grids.len()));
        let (ids, spans) = expand_image_pads(&ids, grids)?;
        let positions = mrope_positions(ids.len(), &spans)?;
        Ok(ReidTokens {
            ids,
            spans,
            positions,
        })
    }

    /// Krea 2 conditioning `[1, L', taps, hidden]` for a prompt with reference images (the
    /// ReID recipe): the vision features replace the image pads, the DeepStack features are
    /// added after the first decoder layers, and the 34-token system prefix is trimmed after
    /// the taps (the image tokens, the prompt and the assistant suffix are kept). The
    /// features come from [`super::Qwen3VisionTower::encode_image`] and can be reused across
    /// prompts. Without images this is [`TextEncoder::encode`] (the text-only path).
    pub fn encode_with_images(&self, prompt: &str, images: &[VisionFeatures]) -> Result<Cond> {
        if images.is_empty() {
            let ids = self.tokenize(prompt);
            return Ok(Cond {
                context: self.encode_ids(&ids)?,
            });
        }
        let grids: Vec<_> = images.iter().map(|f| f.grid).collect();
        if images
            .iter()
            .any(|f| f.embeds.dims().first() != Some(&(f.grid.0 * f.grid.1)))
        {
            return Err(Error::invalid_input(
                "vision features do not match their grid",
            ));
        }
        let tokens = self.tokenize_with_images(prompt, &grids)?;
        let image_tokens: usize = grids.iter().map(|(h, w)| h * w).sum();
        let prompt_tokens = tokens
            .ids
            .len()
            .saturating_sub(image_tokens + KREA2_TEMPLATE_PREFIX_TOKENS);
        if prompt_tokens > self.max_prompt_tokens {
            return Err(Error::invalid_input(format!(
                "the prompt is {prompt_tokens} tokens long, at most {} are allowed",
                self.max_prompt_tokens
            )));
        }
        let start = krea2_template_end(&tokens.ids);
        if start != KREA2_TEMPLATE_PREFIX_TOKENS {
            return Err(Error::invalid_input("unexpected ReID prompt prefix"));
        }
        let embeds = Tensor::cat(&images.iter().map(|f| &f.embeds).collect::<Vec<_>>(), 0)?;
        let levels = images[0].deepstack.len();
        if images.iter().any(|f| f.deepstack.len() != levels) {
            return Err(Error::invalid_input(
                "vision features from different towers",
            ));
        }
        let deepstack = (0..levels)
            .map(|l| {
                Tensor::cat(
                    &images.iter().map(|f| &f.deepstack[l]).collect::<Vec<_>>(),
                    0,
                )
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let spans: Vec<(usize, usize)> = tokens.spans.iter().map(|s| (s.start, s.len())).collect();
        let mm = MultimodalInput {
            positions: &tokens.positions,
            spans: &spans,
            embeds: &embeds,
            deepstack: &deepstack,
        };
        tracing::debug!(
            tokens = tokens.ids.len(),
            images = images.len(),
            "encoding prompt with images"
        );
        let taps = self.model.forward_taps_multimodal(
            &tokens.ids,
            &mm,
            &self.taps,
            self.deepstack_in_taps,
        )?;
        let len = tokens.ids.len() - start;
        let taps = taps
            .iter()
            .map(|t| t.narrow(1, start, len))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Cond {
            context: Tensor::stack(&taps, 2)?,
        })
    }

    /// Whether tap `k` ≤ 3 includes the DeepStack addition after layer `k - 1`. Default: no,
    /// as transformers ≥ 5 `hidden_states`, which the ReID adapter was trained on (ai-toolkit
    /// 0.10.22 / transformers 5.5.3); ComfyUI includes it. Per recipe:
    /// `ReferenceRecipe::deepstack_in_taps`. See [`Qwen3Model::forward_taps_multimodal`].
    pub fn set_deepstack_in_taps(&mut self, yes: bool) {
        self.deepstack_in_taps = yes;
    }
}

impl TextEncoder for Krea2TextEncoder {
    fn encode_with_references(&mut self, prompt: &str, views: &[VisionFeatures]) -> Result<Cond> {
        self.encode_with_images(prompt, views)
    }

    fn encode(&mut self, prompt: &str) -> Result<Cond> {
        let ids = self.tokenize(prompt);
        // The template around the prompt: the token count of the shortest prompt minus its one
        // token.
        let template = self.tokenize(" ").len().saturating_sub(1);
        let prompt_tokens = ids.len().saturating_sub(template);
        let max = self.max_prompt_tokens;
        if prompt_tokens > max {
            return Err(Error::invalid_input(format!(
                "the prompt is {prompt_tokens} tokens long, at most {max} are allowed"
            )));
        }
        tracing::info!("prompt: {prompt_tokens} tokens");
        tracing::debug!(tokens = ids.len(), "encoding prompt");
        Ok(Cond {
            context: self.encode_ids(&ids)?,
        })
    }
}

/// The byte-level BPE tokenizer embedded in a llama.cpp GGUF (`tokenizer.ggml.*`).
pub fn tokenizer_from_gguf(meta: &HashMap<String, Value>) -> Result<Qwen2Tokenizer> {
    let get = |key: &str| {
        meta.get(key)
            .ok_or_else(|| Error::Tokenizer(format!("GGUF metadata has no {key}")))
    };
    fn bad(key: &str) -> impl Fn(candle_core::Error) -> Error + '_ {
        move |e| Error::Tokenizer(format!("{key}: {e}"))
    }
    if let Ok(model) = get("tokenizer.ggml.model")
        .and_then(|v| v.to_string().cloned().map_err(bad("tokenizer.ggml.model")))
        && model != "gpt2"
    {
        return Err(Error::Tokenizer(format!(
            "expected a gpt2 (byte-level BPE) GGUF tokenizer, got {model}"
        )));
    }
    if let Some(pre) = meta
        .get("tokenizer.ggml.pre")
        .and_then(|v| v.to_string().ok())
        && pre != "qwen2"
    {
        tracing::warn!(
            pre,
            "GGUF tokenizer pre-tokenizer is not qwen2; using qwen2's"
        );
    }
    let strings = |key: &str| -> Result<Vec<String>> {
        get(key)?
            .to_vec()
            .map_err(bad(key))?
            .iter()
            .map(|v| v.to_string().cloned().map_err(bad(key)))
            .collect()
    };
    let tokens = strings("tokenizer.ggml.tokens")?;
    let merges = strings("tokenizer.ggml.merges")?;
    let types = match meta.get("tokenizer.ggml.token_type") {
        Some(v) => Some(
            v.to_vec()
                .map_err(bad("tokenizer.ggml.token_type"))?
                .iter()
                .map(|t| t.to_i32().map_err(bad("tokenizer.ggml.token_type")))
                .collect::<Result<Vec<_>>>()?,
        ),
        None => None,
    };
    Ok(Qwen2Tokenizer::from_gguf(
        tokens,
        &merges,
        types.as_deref(),
    )?)
}

/// Fills unset eps/theta options from `{arch}.attention.layer_norm_rms_epsilon` and
/// `{arch}.rope.freq_base`.
fn apply_gguf_hparams(meta: &HashMap<String, Value>, load: &mut Qwen3LoadOptions) {
    let Some(arch) = meta
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
    else {
        return;
    };
    let f = |key: String| meta.get(&key).and_then(|v| v.to_f32().ok()).map(f64::from);
    if load.rms_norm_eps.is_none() {
        // Stored as f32: 1e-6 reads back as 9.99999997e-7; round to keep it exact.
        load.rms_norm_eps = f(format!("{arch}.attention.layer_norm_rms_epsilon"))
            .map(|e| (e as f32).to_string().parse().unwrap_or(e));
    }
    if load.rope_theta.is_none() {
        load.rope_theta = f(format!("{arch}.rope.freq_base"));
    }
}
