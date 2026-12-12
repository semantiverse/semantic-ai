//! The Qwen3.5 text tower (MOSS-Image's text encoder, Qwen3.5-9B; transformers
//! `Qwen3_5TextModel`, ComfyUI `qwen35.py`), without lm_head, run over whole prompts at once
//! (no cache).
//!
//! Layers alternate in groups of four: three Gated DeltaNet ("linear attention") layers, then
//! one gated full-attention layer. Every layer is pre-norm with a SwiGLU MLP.
//! - **RMSNorm** is zero-centred, `x̂ · (1 + w)`, except the DeltaNet's gated output norm,
//!   `x̂ · w · silu(z)`.
//! - **Full attention:** `q_proj` gives `[q | gate]` per head; per-head q/k norms; RoPE (NeoX
//!   halves) on the first `rotary_dim` dims of each head only (partial factor 0.25, theta 1e7);
//!   causal GQA; the output times `sigmoid(gate)`. The interleaved mrope of the vision model
//!   reduces to plain 1-D RoPE for text, whose three position ids are equal.
//! - **Gated DeltaNet:** `in_proj_qkv`, a causal depthwise conv1d with SiLU, q and k
//!   L2-normalized, `g = −exp(A_log) · softplus(a + dt_bias)`, `beta = sigmoid(b)`, the gated
//!   delta rule (key heads repeated to the value heads), the gated norm, `out_proj`.
//!
//! The delta rule runs on the CPU in f32 (see [`gated_delta_rule`]): the layer's conv output and
//! `a`, `b` go to the host in one transfer and the per-head outputs come back in one. All
//! activations are f32. Batches are right-padded: every op is causal, so a sequence's valid
//! positions never see the padding, and the result is exact per sequence.
//!
//! Weights load from the GGUF [`crate::convert::resolve_text_encoder`] writes (Q8_0 blocks,
//! read as they are) or from safetensors (dense, quantized on load per [`DenseWeights`]). The
//! token embedding table never leaves the file: only the rows of the prompt's tokens are read.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;

use crate::attention::attention;
use crate::te::DenseWeights;
use crate::te::qwen3::{prepare_linear, upload_linear};
use crate::weights::{Linear, WeightSource};
use crate::{Error, Result};

/// The kind of token mixer of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet.
    Linear,
    /// Gated full attention.
    Full,
}

/// Hyperparameters of the text tower. Derived from tensor shapes by [`Qwen35Config::detect`],
/// with transformers' Qwen3.5 defaults for what shapes do not fix.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layer_kinds: Vec<LayerKind>,
    /// Full attention: query heads, key/value heads, head dim and the rotated dims per head.
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    /// Gated DeltaNet heads and dims.
    pub linear_key_heads: usize,
    pub linear_value_heads: usize,
    pub linear_key_dim: usize,
    pub linear_value_dim: usize,
    pub conv_kernel: usize,
    pub rms_norm_eps: f64,
}

impl Qwen35Config {
    /// The configuration of the tensors under `prefix`. The DeltaNet key head dim is not fixed
    /// by the shapes (only `heads × dim` is): it is `opts.linear_key_dim`, or the value head
    /// dim (both are 128 in Qwen3.5).
    pub fn detect(src: &dyn WeightSource, prefix: &str, opts: &Qwen35LoadOptions) -> Result<Self> {
        let shape = |name: &str| -> Result<Vec<usize>> {
            let name = format!("{prefix}{name}");
            src.meta(&name)
                .map(|m| m.shape)
                .ok_or(Error::MissingTensor(name))
        };
        let bad = |what: &str| Error::config(format!("Qwen3.5 text model: {what}"));
        let embed = shape("embed_tokens.weight")?;
        let &[vocab_size, hidden_size] = embed.as_slice() else {
            return Err(bad("embed_tokens is not 2D"));
        };
        let layer_kinds: Vec<LayerKind> = (0..)
            .take_while(|i| src.contains(&format!("{prefix}layers.{i}.input_layernorm.weight")))
            .map(|i| {
                match src.contains(&format!(
                    "{prefix}layers.{i}.linear_attn.in_proj_qkv.weight"
                )) {
                    true => LayerKind::Linear,
                    false => LayerKind::Full,
                }
            })
            .collect();
        let first = |kind| layer_kinds.iter().position(|k| *k == kind);
        let intermediate_size = shape("layers.0.mlp.gate_proj.weight")?[0];

        let (mut num_heads, mut num_kv_heads, mut head_dim, mut rotary_dim) = (0, 0, 0, 0);
        if let Some(i) = first(LayerKind::Full) {
            let a = format!("layers.{i}.self_attn.");
            head_dim = shape(&format!("{a}q_norm.weight"))?[0];
            num_heads = shape(&format!("{a}q_proj.weight"))?[0] / (2 * head_dim);
            num_kv_heads = shape(&format!("{a}k_proj.weight"))?[0] / head_dim;
            rotary_dim = (head_dim as f64 * opts.partial_rotary_factor) as usize;
            if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
                return Err(bad("attention head counts"));
            }
            if rotary_dim % 2 != 0 || rotary_dim > head_dim {
                return Err(bad("rotary dims"));
            }
        }
        let (mut kh, mut vh, mut kd, mut vd, mut conv_kernel) = (0, 0, 0, 0, 0);
        if let Some(i) = first(LayerKind::Linear) {
            let a = format!("layers.{i}.linear_attn.");
            vh = shape(&format!("{a}A_log"))?[0];
            let value = shape(&format!("{a}in_proj_z.weight"))?[0];
            let conv = shape(&format!("{a}conv1d.weight"))?;
            let &[conv_dim, 1, k] = conv.as_slice() else {
                return Err(bad("conv1d is not [C, 1, K]"));
            };
            conv_kernel = k;
            vd = value / vh;
            kd = opts.linear_key_dim.unwrap_or(vd);
            let key = (conv_dim - value) / 2;
            kh = key / kd;
            if vh * vd != value || kh * kd != key || kh == 0 || vh % kh != 0 {
                return Err(bad("DeltaNet head counts"));
            }
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            layer_kinds,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: opts.rope_theta,
            linear_key_heads: kh,
            linear_value_heads: vh,
            linear_key_dim: kd,
            linear_value_dim: vd,
            conv_kernel,
            rms_norm_eps: opts.rms_norm_eps,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layer_kinds.len()
    }
}

/// Options for [`Qwen35Model::load`].
#[derive(Debug, Clone)]
pub struct Qwen35LoadOptions {
    /// Dense (safetensors) projections: Q8_0 by default, F32 for exact tests.
    pub dense_weights: DenseWeights,
    /// Load and run only the first `n` layers (the final norm still applies), for comparing
    /// truncated stacks. `None` runs all.
    pub max_layers: Option<usize>,
    /// transformers' Qwen3.5 defaults: 0.25, 1e7, 1e-6.
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    /// The DeltaNet key head dim; `None`: the value head dim.
    pub linear_key_dim: Option<usize>,
}

impl Default for Qwen35LoadOptions {
    fn default() -> Self {
        Self {
            dense_weights: DenseWeights::default(),
            max_layers: None,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            linear_key_dim: None,
        }
    }
}

/// The prefix of the language model's tensors: none in the converted GGUF,
/// `model.language_model.` (ComfyUI, HF) or `language_model.` in safetensors. The shortest
/// prefix with both the embedding and a first layer wins (the MTP head has layers too).
pub fn detect_prefix(src: &dyn WeightSource) -> Result<String> {
    let mut prefixes: Vec<String> = src
        .list()
        .into_iter()
        .filter_map(|m| {
            m.name
                .strip_suffix("embed_tokens.weight")
                .map(str::to_string)
        })
        .filter(|p| src.contains(&format!("{p}layers.0.input_layernorm.weight")))
        .collect();
    prefixes.sort_by_key(String::len);
    prefixes.into_iter().next().ok_or_else(|| {
        Error::config("no Qwen3.5 language model found (no embed_tokens.weight with layers)")
    })
}

struct DeltaNet {
    qkv: Linear,
    z: Linear,
    a: Linear,
    b: Linear,
    out: Linear,
    /// The depthwise conv kernel `[K, C]`: row `k` weighs input `t + k - (K - 1)`.
    conv: Tensor,
    /// `-exp(A_log)` and `dt_bias` per value head, on the host.
    neg_a: Vec<f32>,
    dt_bias: Vec<f32>,
    /// The gated norm's plain weight `[value_dim]`.
    norm: Tensor,
}

struct FullAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    /// `1 + w`.
    q_norm: Tensor,
    k_norm: Tensor,
}

enum Mixer {
    Linear(DeltaNet),
    Full(FullAttention),
}

struct Layer {
    /// `1 + w`.
    input_norm: Tensor,
    post_norm: Tensor,
    mixer: Mixer,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// The Qwen3.5 text tower on one device.
pub struct Qwen35Model {
    cfg: Qwen35Config,
    /// The weight file, kept open to read embedding rows.
    src: Arc<dyn WeightSource>,
    embed_name: String,
    layers: Vec<Layer>,
    /// `1 + w`.
    final_norm: Tensor,
    device: Device,
    /// Microseconds spent in the last forward pass's delta rules (transfers included).
    delta_micros: AtomicU64,
}

impl Qwen35Model {
    /// Loads the text tower from the tensors under the detected prefix ([`detect_prefix`]).
    pub fn load(
        src: Arc<dyn WeightSource>,
        opts: &Qwen35LoadOptions,
        device: &Device,
    ) -> Result<Self> {
        let prefix = detect_prefix(&*src)?;
        let mut cfg = Qwen35Config::detect(&*src, &prefix, opts)?;
        let n = opts
            .max_layers
            .unwrap_or(cfg.num_layers())
            .min(cfg.num_layers());
        cfg.layer_kinds.truncate(n);
        tracing::debug!(prefix, ?cfg, "loading the Qwen3.5 text model");

        let p = |name: &str| format!("{prefix}{name}");
        // Zero-centred norm weights become `1 + w`.
        let norm1p = |name: String| -> Result<Tensor> {
            Ok((src.tensor_as(&name, DType::F32, device)? + 1.0)?)
        };
        let host = |name: String| -> Result<Vec<f32>> {
            Ok(src
                .tensor_as(&name, DType::F32, &Device::Cpu)?
                .flatten_all()?
                .to_vec1()?)
        };
        let mut layers = Vec::with_capacity(n);
        for (i, kind) in cfg.layer_kinds.iter().enumerate() {
            let l = |part: &str| p(&format!("layers.{i}.{part}"));
            let names: &[&str] = match kind {
                LayerKind::Linear => &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.in_proj_a",
                    "linear_attn.in_proj_b",
                    "linear_attn.out_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ],
                LayerKind::Full => &[
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ],
            };
            // Decode and quantize dense projections in parallel (GGUF blocks are read as
            // they are), then upload them.
            let prepared = names
                .par_iter()
                .map(|part| prepare_linear(&*src, &l(part), opts.dense_weights))
                .collect::<Result<Vec<_>>>()?;
            let mut linears = names
                .iter()
                .zip(prepared)
                .map(|(part, pr)| upload_linear(&*src, &l(part), pr, device))
                .collect::<Result<Vec<_>>>()?
                .into_iter();
            let mut next = || linears.next().expect("one per projection");
            let mixer = match kind {
                LayerKind::Linear => {
                    let a_log = host(l("linear_attn.A_log"))?;
                    let conv =
                        src.tensor_as(&l("linear_attn.conv1d.weight"), DType::F32, device)?;
                    let conv = conv.squeeze(1)?.t()?.contiguous()?;
                    Mixer::Linear(DeltaNet {
                        qkv: next(),
                        z: next(),
                        a: next(),
                        b: next(),
                        out: next(),
                        conv,
                        neg_a: a_log.iter().map(|a| -a.exp()).collect(),
                        dt_bias: host(l("linear_attn.dt_bias"))?,
                        norm: src.tensor_as(&l("linear_attn.norm.weight"), DType::F32, device)?,
                    })
                }
                LayerKind::Full => Mixer::Full(FullAttention {
                    q: next(),
                    k: next(),
                    v: next(),
                    o: next(),
                    q_norm: norm1p(l("self_attn.q_norm.weight"))?,
                    k_norm: norm1p(l("self_attn.k_norm.weight"))?,
                }),
            };
            layers.push(Layer {
                mixer,
                gate: next(),
                up: next(),
                down: next(),
                input_norm: norm1p(l("input_layernorm.weight"))?,
                post_norm: norm1p(l("post_attention_layernorm.weight"))?,
            });
        }
        Ok(Self {
            final_norm: norm1p(p("norm.weight"))?,
            embed_name: p("embed_tokens.weight"),
            cfg,
            src,
            layers,
            device: device.clone(),
            delta_micros: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Number of loaded layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// The time the last forward pass spent in the delta rules, host transfers included.
    pub fn delta_rule_seconds(&self) -> f64 {
        self.delta_micros.load(Ordering::Relaxed) as f64 * 1e-6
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

    /// The last hidden state `[1, L, hidden]` f32 (the final norm's output) of one sequence.
    pub fn forward(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(self
            .forward_batch(&[ids])?
            .pop()
            .expect("one output per sequence"))
    }

    /// [`Self::forward`] for several sequences in one pass (right-padded to the longest, which
    /// is exact: every op is causal). Returns `[1, L_i, hidden]` per sequence.
    pub fn forward_batch(&self, seqs: &[&[u32]]) -> Result<Vec<Tensor>> {
        self.run(seqs, true)
    }

    /// The output of the last loaded layer `[1, L, hidden]` f32, without the final norm
    /// (transformers' `hidden_states[n]` with `n` = [`Self::num_layers`] < all layers).
    pub fn forward_unnormed(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(self
            .run(&[ids], false)?
            .pop()
            .expect("one output per sequence"))
    }

    fn run(&self, seqs: &[&[u32]], final_norm: bool) -> Result<Vec<Tensor>> {
        let len = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        if seqs.is_empty() || seqs.iter().any(|s| s.is_empty()) {
            return Err(Error::invalid_input("empty token sequence"));
        }
        let mut ids = Vec::with_capacity(seqs.len() * len);
        for s in seqs {
            ids.extend_from_slice(s);
            // Any valid token pads; the last one is.
            ids.extend(std::iter::repeat_n(s[s.len() - 1], len - s.len()));
        }
        let mut x = self
            .embed(&ids)?
            .reshape((seqs.len(), len, self.cfg.hidden_size))?;
        let rope = match self.cfg.layer_kinds.contains(&LayerKind::Full) {
            true => Some(self.rope_tables(len)?),
            false => None,
        };
        let eps = self.cfg.rms_norm_eps as f32;
        self.delta_micros.store(0, Ordering::Relaxed);
        for l in &self.layers {
            let h = rms_norm(&x, &l.input_norm, eps)?;
            let h = match &l.mixer {
                Mixer::Linear(m) => self.delta_net(m, &h)?,
                Mixer::Full(m) => {
                    let (cos, sin) = rope.as_ref().expect("built when a full layer exists");
                    self.full_attention(m, &h, cos, sin)?
                }
            };
            x = (x + h)?;
            let h = rms_norm(&x, &l.post_norm, eps)?;
            let gate = candle_nn::ops::silu(&l.gate.forward(&h)?)?;
            let h = l.down.forward(&(gate * l.up.forward(&h)?)?)?;
            x = (x + h)?;
        }
        if final_norm {
            x = rms_norm(&x, &self.final_norm, eps)?;
        }
        seqs.iter()
            .enumerate()
            .map(|(i, s)| Ok(x.narrow(0, i, 1)?.narrow(1, 0, s.len())?.contiguous()?))
            .collect()
    }

    /// NeoX RoPE tables `[L, rotary_dim / 2]` for positions `0..L`: `inv_freq_i =
    /// theta^(-2i / rotary_dim)`, angles in f32 as transformers computes them.
    fn rope_tables(&self, len: usize) -> Result<(Tensor, Tensor)> {
        let rot = self.cfg.rotary_dim;
        let theta = self.cfg.rope_theta as f32;
        let inv_freq: Vec<f32> = (0..rot / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / rot as f32))
            .collect();
        let mut cos = Vec::with_capacity(len * rot / 2);
        let mut sin = Vec::with_capacity(len * rot / 2);
        for p in 0..len {
            for f in &inv_freq {
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        Ok((
            Tensor::from_vec(cos, (len, rot / 2), &self.device)?,
            Tensor::from_vec(sin, (len, rot / 2), &self.device)?,
        ))
    }

    fn full_attention(
        &self,
        m: &FullAttention,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (b, len, _) = x.dims3()?;
        let (heads, kv, d) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        let eps = cfg.rms_norm_eps as f32;
        // `q_proj` gives `[q | gate]` per head.
        let qg = m.q.forward(x)?.reshape((b, len, heads, 2 * d))?;
        let gate = qg.narrow(3, d, d)?.reshape((b, len, heads * d))?;
        let rope = |t: Tensor| -> Result<Tensor> {
            let t = t.transpose(1, 2)?.contiguous()?;
            let rot = cfg.rotary_dim;
            if rot == 0 {
                return Ok(t);
            }
            let r = candle_nn::rotary_emb::rope(&t.narrow(3, 0, rot)?.contiguous()?, cos, sin)?;
            Ok(match rot < d {
                true => Tensor::cat(&[r, t.narrow(3, rot, d - rot)?], 3)?,
                false => r,
            })
        };
        let q = rope(rms_norm(&qg.narrow(3, 0, d)?, &m.q_norm, eps)?)?;
        drop(qg);
        let k = m.k.forward(x)?.reshape((b, len, kv, d))?;
        let k = rope(rms_norm(&k, &m.k_norm, eps)?)?;
        let v =
            m.v.forward(x)?
                .reshape((b, len, kv, d))?
                .transpose(1, 2)?
                .contiguous()?;
        let a = attention(&q, &k, &v, 1.0 / (d as f64).sqrt(), true)?;
        let a = a.transpose(1, 2)?.reshape((b, len, heads * d))?;
        let a = (a * candle_nn::ops::sigmoid(&gate)?)?;
        m.o.forward(&a)
    }

    fn delta_net(&self, m: &DeltaNet, x: &Tensor) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (b, len, _) = x.dims3()?;
        let (vh, vd) = (cfg.linear_value_heads, cfg.linear_value_dim);
        let eps = cfg.rms_norm_eps as f32;

        // Causal depthwise conv1d (no bias) and SiLU over `[B, L, C]`.
        let qkv = m.qkv.forward(x)?;
        let k_size = cfg.conv_kernel;
        let padded = qkv.pad_with_zeros(1, k_size - 1, 0)?;
        drop(qkv);
        let mut conv = padded.narrow(1, 0, len)?.broadcast_mul(&m.conv.get(0)?)?;
        for k in 1..k_size {
            conv = (conv + padded.narrow(1, k, len)?.broadcast_mul(&m.conv.get(k)?)?)?;
        }
        drop(padded);
        let conv = candle_nn::ops::silu(&conv)?;

        // One transfer to the host: `[conv | a | b]` per token.
        let start = Instant::now();
        let packed = Tensor::cat(&[conv, m.a.forward(x)?, m.b.forward(x)?], 2)?;
        let width = packed.dim(2)?;
        let host: Vec<f32> = packed.flatten_all()?.to_vec1()?;
        drop(packed);
        let dims = DeltaDims {
            batch: b,
            len,
            width,
            key_heads: cfg.linear_key_heads,
            value_heads: vh,
            key_dim: cfg.linear_key_dim,
            value_dim: vd,
        };
        let out = gated_delta_rule(&host, &dims, &m.neg_a, &m.dt_bias);
        drop(host);
        // And one back: `[B, H, L, Dv]`.
        let out = Tensor::from_vec(out, (b, vh, len, vd), &self.device)?.transpose(1, 2)?;
        self.delta_micros
            .fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);

        let z = m.z.forward(x)?.reshape((b, len, vh, vd))?;
        let o = (rms_norm(&out, &m.norm, eps)? * candle_nn::ops::silu(&z)?)?;
        m.out.forward(&o.reshape((b, len, vh * vd))?)
    }
}

/// x̂ · w over the last dim (f32).
fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let x = x.contiguous()?;
    Ok(candle_nn::ops::rms_norm(&x, w, eps)?)
}

/// The layout of [`gated_delta_rule`]'s input.
#[derive(Debug, Clone, Copy)]
pub struct DeltaDims {
    pub batch: usize,
    pub len: usize,
    /// Floats per token: `2 · key_heads · key_dim + value_heads · value_dim` (the conv output
    /// q, k, v) then `value_heads` of `a` and `value_heads` of `b`.
    pub width: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
}

/// The gated delta rule over `input` (`[batch, len, width]`, see [`DeltaDims`]), in f32 on
/// the host, one rayon task per (sequence, value head). Returns `[batch, value_heads, len,
/// value_dim]`.
///
/// Per value head `h` (key head `h / (value_heads / key_heads)`, transformers'
/// `repeat_interleave`), with state `S` `[key_dim, value_dim]` starting at zero, and for each
/// token (transformers `torch_recurrent_gated_delta_rule`, which the chunked form equals):
/// - `q`, `k` are L2-normalized (`x · rsqrt(Σx² + 1e-6)`), then `q` is scaled by
///   `key_dim^-0.5`;
/// - `g = neg_a[h] · softplus(a + dt_bias[h])`, `beta = sigmoid(b)`;
/// - `S ← exp(g) · S` (decay first), then `S ← S + k ⊗ beta · (v − Sᵀk)`;
/// - the output is `Sᵀq`.
pub fn gated_delta_rule(input: &[f32], d: &DeltaDims, neg_a: &[f32], dt_bias: &[f32]) -> Vec<f32> {
    let (kd, vd, vh) = (d.key_dim, d.value_dim, d.value_heads);
    let key_total = d.key_heads * kd;
    let rep = vh / d.key_heads;
    let conv_width = 2 * key_total + vh * vd;
    assert_eq!(d.width, conv_width + 2 * vh, "delta rule input width");
    assert_eq!(
        input.len(),
        d.batch * d.len * d.width,
        "delta rule input size"
    );
    let scale = 1.0 / (kd as f32).sqrt();
    let mut out = vec![0f32; d.batch * vh * d.len * vd];
    out.par_chunks_mut(d.len * vd)
        .enumerate()
        .for_each(|(task, out)| {
            let (seq, h) = (task / vh, task % vh);
            let kh = h / rep;
            let mut state = vec![0f32; kd * vd];
            let mut q = vec![0f32; kd];
            let mut k = vec![0f32; kd];
            let mut kv = vec![0f32; vd];
            for (t, o) in out.chunks_exact_mut(vd).enumerate() {
                let row = &input[(seq * d.len + t) * d.width..][..d.width];
                let l2 = |dst: &mut [f32], src: &[f32], s: f32| {
                    let inv = 1.0 / (src.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                    dst.iter_mut().zip(src).for_each(|(d, x)| *d = x * inv * s);
                };
                l2(&mut q, &row[kh * kd..][..kd], scale);
                l2(&mut k, &row[key_total + kh * kd..][..kd], 1.0);
                let v = &row[2 * key_total + h * vd..][..vd];
                let a = row[conv_width + h] + dt_bias[h];
                // torch softplus (threshold 20).
                let softplus = if a > 20.0 { a } else { a.exp().ln_1p() };
                let decay = (neg_a[h] * softplus).exp();
                let beta = 1.0 / (1.0 + (-row[conv_width + vh + h]).exp());

                // Decay, and read the decayed state at k.
                kv.fill(0.0);
                for (s, &ki) in state.chunks_exact_mut(vd).zip(&k) {
                    let (s, kv) = (&mut s[..vd], &mut kv[..vd]);
                    for j in 0..vd {
                        s[j] *= decay;
                        kv[j] += s[j] * ki;
                    }
                }
                // delta = beta (v - Sᵀk); write k ⊗ delta and read at q.
                for j in 0..vd {
                    kv[j] = (v[j] - kv[j]) * beta;
                }
                o.fill(0.0);
                for ((s, &ki), &qi) in state.chunks_exact_mut(vd).zip(&k).zip(&q) {
                    let (s, kv, o) = (&mut s[..vd], &kv[..vd], &mut o[..vd]);
                    for j in 0..vd {
                        s[j] += ki * kv[j];
                        o[j] += s[j] * qi;
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recurrence against a direct transcription of transformers'
    /// `torch_recurrent_gated_delta_rule` on candle tensors.
    #[test]
    fn delta_rule_matches_tensor_reference() {
        use crate::test_util::{randn, rel_l2};
        let (len, kh, vh, kd, vd) = (7, 2, 4, 8, 6);
        let key_total = kh * kd;
        let width = 2 * key_total + vh * vd + 2 * vh;
        let input = randn(&[len, width], 3);
        let neg_a: Vec<f32> = (0..vh).map(|h| -0.3 * (h as f32 + 1.0)).collect();
        let dt_bias: Vec<f32> = (0..vh).map(|h| 0.5 - 0.2 * h as f32).collect();
        let dims = DeltaDims {
            batch: 1,
            len,
            width,
            key_heads: kh,
            value_heads: vh,
            key_dim: kd,
            value_dim: vd,
        };
        let host: Vec<f32> = input.flatten_all().unwrap().to_vec1().unwrap();
        let out = gated_delta_rule(&host, &dims, &neg_a, &dt_bias);
        let out = Tensor::from_vec(out, (vh, len, vd), &Device::Cpu).unwrap();

        let rows: Vec<Vec<f32>> = input.to_vec2().unwrap();
        let mut expected = vec![0f32; vh * len * vd];
        for h in 0..vh {
            let g = h / (vh / kh);
            let mut s = Tensor::zeros((kd, vd), DType::F32, &Device::Cpu).unwrap();
            for (t, r) in rows.iter().enumerate() {
                let vec =
                    |off: usize, n: usize| Tensor::new(&r[off..off + n], &Device::Cpu).unwrap();
                let l2 = |x: Tensor| {
                    let n = (x.sqr().unwrap().sum_all().unwrap() + 1e-6)
                        .unwrap()
                        .sqrt()
                        .unwrap();
                    x.broadcast_div(&n).unwrap()
                };
                let q = (l2(vec(g * kd, kd)) / (kd as f64).sqrt()).unwrap();
                let k = l2(vec(key_total + g * kd, kd));
                let v = vec(2 * key_total + h * vd, vd);
                let a = r[width - 2 * vh + h] as f64 + dt_bias[h] as f64;
                let decay = (neg_a[h] as f64 * a.exp().ln_1p()).exp();
                let beta = 1.0 / (1.0 + (-r[width - vh + h] as f64).exp());
                s = (s * decay).unwrap();
                let kv = k
                    .unsqueeze(0)
                    .unwrap()
                    .matmul(&s)
                    .unwrap()
                    .squeeze(0)
                    .unwrap();
                let delta = ((v - kv).unwrap() * beta).unwrap();
                s = (s + k
                    .unsqueeze(1)
                    .unwrap()
                    .matmul(&delta.unsqueeze(0).unwrap())
                    .unwrap())
                .unwrap();
                let o: Vec<f32> = q
                    .unsqueeze(0)
                    .unwrap()
                    .matmul(&s)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap();
                expected[(h * len + t) * vd..][..vd].copy_from_slice(&o);
            }
        }
        let expected = Tensor::from_vec(expected, (vh, len, vd), &Device::Cpu).unwrap();
        let err = rel_l2(&out, &expected);
        assert!(err < 1e-5, "rel L2 {err}");
    }
}
