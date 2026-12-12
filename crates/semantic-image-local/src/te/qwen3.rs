//! The Qwen3-VL-4B text tower with layer taps (plan §5.1).
//!
//! A Qwen3 decoder without lm_head, run over the whole prompt at once (no KV cache): causal
//! attention with per-head RMSNorm on q and k before NeoX RoPE, a SwiGLU MLP and pre-norm
//! residuals. [`Qwen3Model::forward_taps`] returns `hidden_states[k]` (the input of layer `k`,
//! before any final norm) for each requested `k` and runs only the layers it needs.
//!
//! Weights load from a llama.cpp GGUF (kept quantized) or from Hugging Face / ComfyUI
//! safetensors (BF16/F16/F32, or F8_E4M3 with a per-tensor `weight_scale`). Dense weights are
//! quantized to Q8_0 on load by default, which keeps the 4B model at ~4.3 GB. The token
//! embedding table never leaves the file: only the rows of the prompt's tokens are read.

use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use semantic_image_core::config::qwen3::Qwen3TeConfig;

use crate::attention::attention;
use crate::weights::{Linear, WeightSource};
use crate::{Error, Result};

/// What to do with dense (non-GGUF) projection weights on load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseWeights {
    /// Quantize them to this GGUF type (Q8_0 by default: near-lossless, ~1/4 of f32).
    Quantize(GgmlDType),
    /// Keep them dense in this dtype (F32 for exact reference tests; F16 needs ~8 GB for 4B).
    Keep(DType),
}

impl Default for DenseWeights {
    fn default() -> Self {
        Self::Quantize(GgmlDType::Q8_0)
    }
}

/// Options for [`Qwen3Model::load`].
#[derive(Debug, Clone, Default)]
pub struct Qwen3LoadOptions {
    pub dense_weights: DenseWeights,
    /// Load only the first `n` layers (for taps no deeper than `n`). `None` loads all.
    pub max_layers: Option<usize>,
    /// Overrides the detected configuration's `rms_norm_eps` and `rope_theta`.
    pub rms_norm_eps: Option<f64>,
    pub rope_theta: Option<f64>,
    /// Overrides the multimodal RoPE sections (t, h, w); `[24, 20, 20]` for Qwen3-VL.
    pub mrope_section: Option<[usize; 3]>,
}

/// The image part of a multimodal forward pass ([`Qwen3Model::forward_taps_multimodal`]).
#[derive(Debug, Clone, Copy)]
pub struct MultimodalInput<'a> {
    /// `[t, h, w]` RoPE positions of every token (`semantic_image_core::prompt::mrope_positions`).
    pub positions: &'a [[u32; 3]],
    /// The image spans: `(first token, token count)`, in order, not overlapping.
    pub spans: &'a [(usize, usize)],
    /// The vision features replacing the image tokens' embeddings, `[n, hidden]` with `n` the
    /// total span length, in span order.
    pub embeds: &'a Tensor,
    /// DeepStack features `[n, hidden]`, added to the image tokens after decoder layer `i`
    /// for the `i`-th entry.
    pub deepstack: &'a [Tensor],
}

/// How a weight file names the text tower's tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen3Naming {
    /// llama.cpp GGUF: `token_embd`, `blk.N.attn_q`, ...
    LlamaCpp,
    /// Hugging Face / ComfyUI: `{prefix}embed_tokens`, `{prefix}layers.N.self_attn.q_proj`, ...
    /// The prefix is `model.` (Comfy), `model.language_model.` (HF Qwen3-VL) or empty.
    Hf { prefix: String },
}

/// Logical tensor names of one layer.
#[derive(Debug, Clone, Copy)]
enum Part {
    AttnNorm,
    Q,
    K,
    V,
    O,
    QNorm,
    KNorm,
    MlpNorm,
    Gate,
    Up,
    Down,
}

impl Qwen3Naming {
    /// Detects the naming from the tensor list.
    pub fn detect(src: &dyn WeightSource) -> Result<Self> {
        if src.contains("token_embd.weight") && src.contains("blk.0.attn_q.weight") {
            return Ok(Self::LlamaCpp);
        }
        let mut prefixes: Vec<String> = src
            .list()
            .into_iter()
            .filter_map(|m| {
                m.name
                    .strip_suffix("embed_tokens.weight")
                    .map(str::to_string)
            })
            .filter(|p| !p.contains("visual"))
            .collect();
        prefixes.sort_by_key(String::len);
        match prefixes.into_iter().next() {
            Some(prefix) => Ok(Self::Hf { prefix }),
            None => Err(Error::config(
                "no Qwen3 text model found (neither token_embd.weight nor *embed_tokens.weight)",
            )),
        }
    }

    pub fn embed(&self) -> String {
        match self {
            Self::LlamaCpp => "token_embd.weight".into(),
            Self::Hf { prefix } => format!("{prefix}embed_tokens.weight"),
        }
    }

    pub fn final_norm(&self) -> String {
        match self {
            Self::LlamaCpp => "output_norm.weight".into(),
            Self::Hf { prefix } => format!("{prefix}norm.weight"),
        }
    }

    /// The tensor name of a layer part; linear layers without the `.weight` suffix.
    fn layer(&self, i: usize, part: Part) -> String {
        match self {
            Self::LlamaCpp => {
                let p = match part {
                    Part::AttnNorm => "attn_norm.weight",
                    Part::Q => "attn_q",
                    Part::K => "attn_k",
                    Part::V => "attn_v",
                    Part::O => "attn_output",
                    Part::QNorm => "attn_q_norm.weight",
                    Part::KNorm => "attn_k_norm.weight",
                    Part::MlpNorm => "ffn_norm.weight",
                    Part::Gate => "ffn_gate",
                    Part::Up => "ffn_up",
                    Part::Down => "ffn_down",
                };
                format!("blk.{i}.{p}")
            }
            Self::Hf { prefix } => {
                let p = match part {
                    Part::AttnNorm => "input_layernorm.weight",
                    Part::Q => "self_attn.q_proj",
                    Part::K => "self_attn.k_proj",
                    Part::V => "self_attn.v_proj",
                    Part::O => "self_attn.o_proj",
                    Part::QNorm => "self_attn.q_norm.weight",
                    Part::KNorm => "self_attn.k_norm.weight",
                    Part::MlpNorm => "post_attention_layernorm.weight",
                    Part::Gate => "mlp.gate_proj",
                    Part::Up => "mlp.up_proj",
                    Part::Down => "mlp.down_proj",
                };
                format!("{prefix}layers.{i}.{p}")
            }
        }
    }

    /// Number of layers present in the file.
    fn count_layers(&self, src: &dyn WeightSource) -> usize {
        (0..)
            .take_while(|&i| src.contains(&format!("{}.weight", self.layer(i, Part::Q))))
            .count()
    }

    /// The configuration from tensor shapes, with eps and theta from GGUF metadata if given.
    pub fn config(&self, src: &dyn WeightSource) -> Result<Qwen3TeConfig> {
        let shape = |name: String| -> Result<Vec<usize>> {
            src.meta(&name)
                .map(|m| m.shape)
                .ok_or(Error::MissingTensor(name))
        };
        let w = |part| format!("{}.weight", self.layer(0, part));
        Qwen3TeConfig::from_shapes(
            &shape(self.embed())?,
            &shape(w(Part::Q))?,
            &shape(w(Part::K))?,
            &shape(self.layer(0, Part::QNorm))?,
            &shape(w(Part::Gate))?,
            self.count_layers(src),
        )
        .map_err(Into::into)
    }
}

struct Layer {
    attn_norm: Tensor,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    mlp_norm: Tensor,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// A Qwen3 text decoder whose layers live on one device.
pub struct Qwen3Model {
    cfg: Qwen3TeConfig,
    /// The weight file, kept open to read embedding rows.
    src: Arc<dyn WeightSource>,
    embed_name: String,
    layers: Vec<Layer>,
    device: Device,
}

impl Qwen3Model {
    /// Loads the text tower. The configuration is derived from tensor shapes (see
    /// [`Qwen3Naming::config`]); for GGUF files pass eps and theta from the metadata through
    /// `opts` if they differ from Qwen3-VL's.
    pub fn load(
        src: Arc<dyn WeightSource>,
        opts: &Qwen3LoadOptions,
        device: &Device,
    ) -> Result<Self> {
        let naming = Qwen3Naming::detect(&*src)?;
        let mut cfg = naming.config(&*src)?;
        if let Some(eps) = opts.rms_norm_eps {
            cfg.rms_norm_eps = eps;
        }
        if let Some(theta) = opts.rope_theta {
            cfg.rope_theta = theta;
        }
        if let Some(section) = opts.mrope_section {
            cfg.mrope_section = section;
        }
        let n = opts
            .max_layers
            .unwrap_or(cfg.num_layers)
            .min(cfg.num_layers);
        tracing::debug!(?naming, ?cfg, layers = n, "loading Qwen3 text model");

        let norm = |name: String| -> Result<Tensor> { src.tensor_as(&name, DType::F32, device) };
        const LINEARS: [Part; 7] = [
            Part::Q,
            Part::K,
            Part::V,
            Part::O,
            Part::Gate,
            Part::Up,
            Part::Down,
        ];
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            let l = |part| naming.layer(i, part);
            // Decode and quantize one layer's projections in parallel, then upload them.
            let prepared = LINEARS
                .par_iter()
                .map(|&part| prepare_linear(&*src, &l(part), opts.dense_weights))
                .collect::<Result<Vec<_>>>()?;
            let mut linears = LINEARS
                .iter()
                .zip(prepared)
                .map(|(&part, p)| upload_linear(&*src, &l(part), p, device))
                .collect::<Result<Vec<_>>>()?
                .into_iter();
            let mut next = || linears.next().expect("one per projection");
            layers.push(Layer {
                q: next(),
                k: next(),
                v: next(),
                o: next(),
                gate: next(),
                up: next(),
                down: next(),
                attn_norm: norm(l(Part::AttnNorm))?,
                q_norm: norm(l(Part::QNorm))?,
                k_norm: norm(l(Part::KNorm))?,
                mlp_norm: norm(l(Part::MlpNorm))?,
            });
        }
        Ok(Self {
            cfg,
            embed_name: naming.embed(),
            src,
            layers,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &Qwen3TeConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Number of loaded layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// The token embeddings `[1, L, hidden]` f32, read row by row from the weight file.
    pub fn embed(&self, ids: &[u32]) -> Result<Tensor> {
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab_size) {
            return Err(Error::invalid_input(format!(
                "token id {bad} is outside the vocabulary of {}",
                self.cfg.vocab_size
            )));
        }
        Ok(self
            .src
            .rows(&self.embed_name, ids, &self.device)?
            .unsqueeze(0)?)
    }

    /// `hidden_states[k]` `[1, L, hidden]` f32 for each `k` in `taps`, in the order given:
    /// `0` is the embedding, `k` the output of layer `k - 1` (no final norm). Runs layers
    /// `0..max(taps)` only.
    pub fn forward_taps(&self, ids: &[u32], taps: &[usize]) -> Result<Vec<Tensor>> {
        let deepest = taps.iter().copied().max().unwrap_or(0);
        if deepest > self.layers.len() {
            return Err(Error::invalid_input(format!(
                "tap {deepest} needs {deepest} layers, {} are loaded",
                self.layers.len()
            )));
        }
        if ids.is_empty() {
            return Err(Error::invalid_input("empty token sequence"));
        }
        let (cos, sin) = self.rope_tables(ids.len())?;
        let mut x = self.embed(ids)?;
        let mut out: Vec<Option<Tensor>> = vec![None; taps.len()];
        for k in 0..=deepest {
            for (slot, _) in out.iter_mut().zip(taps).filter(|(_, t)| **t == k) {
                *slot = Some(x.clone());
            }
            if k < deepest {
                x = self.layer_forward(&self.layers[k], &x, &cos, &sin)?;
            }
        }
        Ok(out
            .into_iter()
            .map(|t| t.expect("every tap is visited"))
            .collect())
    }

    /// [`Self::forward_taps`] with images (Qwen3-VL): the image tokens' embeddings are replaced
    /// by `mm.embeds`, RoPE is the interleaved multimodal one over `mm.positions`, and the
    /// DeepStack features are added to the image tokens after the first decoder layers.
    ///
    /// Tap `k` is the input of layer `k`, so for `k` in 1..=DeepStack count it includes the
    /// DeepStack addition after layer `k - 1` (ComfyUI's `Llama2_` intermediates and
    /// transformers < 5). transformers 5 records the layer output before that addition;
    /// `deepstack_in_taps = false` reproduces that.
    pub fn forward_taps_multimodal(
        &self,
        ids: &[u32],
        mm: &MultimodalInput,
        taps: &[usize],
        deepstack_in_taps: bool,
    ) -> Result<Vec<Tensor>> {
        let deepest = taps.iter().copied().max().unwrap_or(0);
        if deepest > self.layers.len() {
            return Err(Error::invalid_input(format!(
                "tap {deepest} needs {deepest} layers, {} are loaded",
                self.layers.len()
            )));
        }
        let len = ids.len();
        if len == 0 || mm.positions.len() != len {
            return Err(Error::invalid_input(format!(
                "{} positions for {len} tokens",
                mm.positions.len()
            )));
        }
        let hidden = self.cfg.hidden_size;
        let n: usize = mm.spans.iter().map(|s| s.1).sum();
        if mm.embeds.dims() != [n, hidden] || mm.deepstack.iter().any(|d| d.dims() != [n, hidden]) {
            return Err(Error::invalid_input(format!(
                "vision features must be [{n}, {hidden}] for the image spans"
            )));
        }
        // Embeddings: text runs from the file, image runs from the vision features (exact
        // copies, no arithmetic).
        let mut parts = Vec::new();
        let mut rows = Vec::with_capacity(n);
        let (mut at, mut feat) = (0, 0);
        for &(start, count) in mm.spans {
            if start < at || start + count > len {
                return Err(Error::invalid_input(
                    "image spans out of order or out of range",
                ));
            }
            if start > at {
                parts.push(self.embed(&ids[at..start])?.squeeze(0)?);
            }
            parts.push(
                mm.embeds
                    .narrow(0, feat, count)?
                    .to_dtype(DType::F32)?
                    .to_device(&self.device)?,
            );
            rows.extend((start..start + count).map(|r| r as u32));
            feat += count;
            at = start + count;
        }
        if at < len {
            parts.push(self.embed(&ids[at..])?.squeeze(0)?);
        }
        let mut x = Tensor::cat(&parts, 0)?.unsqueeze(0)?;
        let rows = Tensor::new(rows, &self.device)?;
        let deepstack = mm
            .deepstack
            .iter()
            .map(|d| {
                Ok(d.to_dtype(DType::F32)?
                    .to_device(&self.device)?
                    .unsqueeze(0)?)
            })
            .collect::<Result<Vec<_>>>()?;

        let (cos, sin) = self.mrope_tables(mm.positions)?;
        let mut out: Vec<Option<Tensor>> = vec![None; taps.len()];
        let mut before_add: Option<Tensor> = None;
        for k in 0..=deepest {
            let tap = match (&before_add, deepstack_in_taps) {
                (Some(b), false) => b.clone(),
                _ => x.clone(),
            };
            for (slot, _) in out.iter_mut().zip(taps).filter(|(_, t)| **t == k) {
                *slot = Some(tap.clone());
            }
            before_add = None;
            if k < deepest {
                x = self.layer_forward(&self.layers[k], &x, &cos, &sin)?;
                if let Some(d) = deepstack.get(k) {
                    before_add = Some(x.clone());
                    x = x.index_add(&rows, d, 1)?;
                }
            }
        }
        Ok(out
            .into_iter()
            .map(|t| t.expect("every tap is visited"))
            .collect())
    }

    /// Interleaved multimodal RoPE tables `[L, head_dim / 2]` (transformers
    /// `Qwen3VLTextRotaryEmbedding`, Comfy `precompute_freqs_cis` with `interleaved_mrope`):
    /// frequency `j` takes its position from axis h if `j % 3 == 1` and `j < 3 * section[1]`,
    /// from w if `j % 3 == 2` and `j < 3 * section[2]`, else from t. With equal positions on
    /// all axes this is the plain RoPE of [`Self::rope_tables`].
    fn mrope_tables(&self, positions: &[[u32; 3]]) -> Result<(Tensor, Tensor)> {
        let half = self.cfg.head_dim / 2;
        let theta = self.cfg.rope_theta as f32;
        let sec = self.cfg.mrope_section;
        let axis: Vec<usize> = (0..half)
            .map(|j| match j % 3 {
                1 if j < 3 * sec[1] => 1,
                2 if j < 3 * sec[2] => 2,
                _ => 0,
            })
            .collect();
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / self.cfg.head_dim as f32))
            .collect();
        let mut cos = Vec::with_capacity(positions.len() * half);
        let mut sin = Vec::with_capacity(positions.len() * half);
        for p in positions {
            for (f, &a) in inv_freq.iter().zip(&axis) {
                let angle = p[a] as f32 * f;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let len = positions.len();
        Ok((
            Tensor::from_vec(cos, (len, half), &self.device)?,
            Tensor::from_vec(sin, (len, half), &self.device)?,
        ))
    }

    /// NeoX RoPE tables `[L, head_dim / 2]` for positions `0..L`, computed like Comfy's
    /// `precompute_freqs_cis` (f32).
    fn rope_tables(&self, len: usize) -> Result<(Tensor, Tensor)> {
        let half = self.cfg.head_dim / 2;
        let theta = self.cfg.rope_theta as f32;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / self.cfg.head_dim as f32))
            .collect();
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for p in 0..len {
            for f in &inv_freq {
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        Ok((
            Tensor::from_vec(cos, (len, half), &self.device)?,
            Tensor::from_vec(sin, (len, half), &self.device)?,
        ))
    }

    fn layer_forward(&self, l: &Layer, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps as f32;
        let (b, len, _) = x.dims3()?;
        let h = rms_norm(x, &l.attn_norm, eps)?;

        let heads = |t: Tensor, n: usize, norm: Option<&Tensor>| -> Result<Tensor> {
            let t = t.reshape((b, len, n, cfg.head_dim))?;
            let t = match norm {
                Some(w) => rms_norm(&t, w, eps)?,
                None => t,
            };
            let t = t.transpose(1, 2)?.contiguous()?;
            Ok(match norm {
                Some(_) => candle_nn::rotary_emb::rope(&t, cos, sin)?,
                None => t,
            })
        };
        let q = heads(l.q.forward(&h)?, cfg.num_heads, Some(&l.q_norm))?;
        let k = heads(l.k.forward(&h)?, cfg.num_kv_heads, Some(&l.k_norm))?;
        let v = heads(l.v.forward(&h)?, cfg.num_kv_heads, None)?;
        let scale = 1.0 / (cfg.head_dim as f64).sqrt();
        let a = attention(&q, &k, &v, scale, true)?;
        let a = a
            .transpose(1, 2)?
            .reshape((b, len, cfg.num_heads * cfg.head_dim))?;
        let x = (x + l.o.forward(&a)?)?;

        let h = rms_norm(&x, &l.mlp_norm, eps)?;
        let gate = candle_nn::ops::silu(&l.gate.forward(&h)?)?;
        let m = l.down.forward(&(gate * l.up.forward(&h)?)?)?;
        Ok((x + m)?)
    }
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let x = x.contiguous()?;
    Ok(candle_nn::ops::rms_norm(&x, w, eps)?)
}

/// A linear layer's weights after the CPU-side work of loading.
pub(crate) enum Prepared {
    /// GGUF-quantized: read straight to the device by the weight source.
    Stored,
    /// Quantized on the CPU, with an f32 bias.
    Quant(QTensor, Option<Tensor>),
    /// Dense on the CPU, with an f32 bias.
    Dense(Tensor, Option<Tensor>),
}

/// Loads `{name}.weight` as a linear layer. GGUF-quantized weights stay as they are; dense
/// and F8_E4M3 (dequantized with `weight_scale` / `scale_weight`) weights follow `dense`. The
/// CPU work (fp8 decoding, quantization) of several layers can run in parallel; only
/// [`upload_linear`] touches the device.
pub(crate) fn prepare_linear(
    src: &dyn WeightSource,
    name: &str,
    dense: DenseWeights,
) -> Result<Prepared> {
    let weight = format!("{name}.weight");
    if src.is_quantized(&weight) {
        return Ok(Prepared::Stored);
    }
    let meta = src
        .meta(&weight)
        .ok_or_else(|| Error::MissingTensor(weight.clone()))?;
    let cpu = Device::Cpu;
    let mut w = src.tensor(&weight, &cpu)?;
    if w.dtype() == DType::F8E4M3 {
        let scale = [
            format!("{name}.weight_scale"),
            format!("{name}.scale_weight"),
        ]
        .into_iter()
        .find(|s| src.contains(s));
        w = w.to_dtype(DType::F32)?;
        if let Some(scale) = scale {
            let s = src.tensor_as(&scale, DType::F32, &cpu)?;
            w = w.broadcast_mul(&s.flatten_all()?.reshape(())?)?;
        }
    } else if !matches!(w.dtype(), DType::F32 | DType::F16 | DType::BF16) {
        return Err(Error::unsupported(format!(
            "{weight}: weight dtype {} is not supported",
            meta.dtype
        )));
    }
    let bias = format!("{name}.bias");
    let bias = match src.contains(&bias) {
        true => Some(src.tensor_as(&bias, DType::F32, &cpu)?),
        false => None,
    };
    Ok(match dense {
        DenseWeights::Quantize(dtype) => {
            Prepared::Quant(QTensor::quantize(&w.to_dtype(DType::F32)?, dtype)?, bias)
        }
        DenseWeights::Keep(dtype) => Prepared::Dense(w.to_dtype(dtype)?, bias),
    })
}

pub(crate) fn upload_linear(
    src: &dyn WeightSource,
    name: &str,
    prepared: Prepared,
    device: &Device,
) -> Result<Linear> {
    let bias = |b: Option<Tensor>| b.map(|b| b.to_device(device)).transpose();
    match prepared {
        Prepared::Stored => src.linear(name, device),
        Prepared::Quant(q, b) => {
            let q = match device {
                Device::Cpu => q,
                _ => {
                    let storage = QStorage::from_data(q.data()?, device, q.dtype())?;
                    QTensor::new(storage, q.shape().clone())?
                }
            };
            Linear::from_qtensor(q, bias(b)?)
        }
        Prepared::Dense(w, b) => Linear::dense(w.to_device(device)?, bias(b)?),
    }
}
