//! The causal streaming transformer of Kyutai's models (see the candle crate's module of the
//! same name): LayerNorm or RMSNorm, plain or gated feed-forward, optional layer scale,
//! grouped-query attention, interleaved RoPE and an optional attention window.

use burn::tensor::Tensor;
use rayon::prelude::*;

use super::Linear;
use crate::Result;
use crate::kernels::{self, Activation};
use crate::weights::Weights;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Norm {
    LayerNorm { eps: f32 },
    RmsNorm { eps: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FeedForward {
    Plain { hidden: usize, exact_gelu: bool },
    GatedSilu { hidden: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub feed_forward: FeedForward,
    pub norm: Norm,
    pub layer_scale: bool,
    pub context: Option<usize>,
    pub max_period: f64,
    pub quantize: bool,
}

#[derive(Debug, Clone)]
pub struct Transformer {
    layers: Vec<Layer>,
    num_heads: usize,
    context: Option<usize>,
    inv_freq: Vec<f32>,
}

/// Streaming state: the attention caches and the number of steps processed so far. Cloning is
/// cheap and the copies are independent (burn tensors are copy-on-write).
#[derive(Debug, Clone)]
pub struct TransformerState {
    caches: Vec<KvCache>,
    position: usize,
}

impl TransformerState {
    pub fn num_layers(&self) -> usize {
        self.caches.len()
    }

    #[allow(dead_code)] // For saving voices, not ported yet.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Per layer `(keys, values)` as `[batch, kv_heads, time, head_dim]`.
    #[allow(dead_code)] // For saving voices, not ported yet.
    pub fn layer_caches(&self) -> Vec<Option<(Tensor<4>, Tensor<4>)>> {
        self.caches.iter().map(KvCache::current).collect()
    }

    /// Rebuilds a state from per-layer `(keys, values)` covering positions `0..position`.
    pub fn from_layer_caches(layers: Vec<(Tensor<4>, Tensor<4>)>, context: Option<usize>) -> Self {
        let position = layers.first().map_or(0, |(k, _)| k.dims()[2]);
        let caches = layers
            .into_iter()
            .map(|(k, v)| {
                let mut cache = KvCache::new(context);
                cache.append(k, v);
                cache
            })
            .collect();
        Self { caches, position }
    }
}

impl Transformer {
    pub fn new(cfg: &TransformerConfig, w: &Weights) -> Result<Self> {
        let wl = w.pp("layers");
        let layers = (0..cfg.num_layers)
            .into_par_iter()
            .map(|i| Layer::new(cfg, &wl.pp(i)))
            .collect::<Result<_>>()?;
        let half = cfg.head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| (-(cfg.max_period.ln()) * 2.0 * i as f64 / cfg.head_dim as f64).exp() as f32)
            .collect();
        Ok(Self {
            layers,
            num_heads: cfg.num_heads,
            context: cfg.context,
            inv_freq,
        })
    }

    pub fn init_state(&self) -> TransformerState {
        TransformerState {
            caches: self
                .layers
                .iter()
                .map(|_| KvCache::new(self.context))
                .collect(),
            position: 0,
        }
    }

    /// Processes `xs` (`[batch, time, d_model]`) following the steps already in `state`.
    pub fn forward(&self, xs: Tensor<3>, state: &mut TransformerState) -> Tensor<3> {
        let t = xs.dims()[1];
        match self.context {
            Some(context) if t > context => {
                let blocks = (0..t)
                    .step_by(context)
                    .map(|start| {
                        self.forward_block(
                            xs.clone().narrow(1, start, context.min(t - start)),
                            state,
                        )
                    })
                    .collect();
                Tensor::cat(blocks, 1)
            }
            _ => self.forward_block(xs, state),
        }
    }

    fn forward_block(&self, xs: Tensor<3>, state: &mut TransformerState) -> Tensor<3> {
        let t = xs.dims()[1];
        if t == 0 {
            return xs;
        }
        let half = self.inv_freq.len();
        let (mut cos, mut sin) = (Vec::with_capacity(t * half), Vec::with_capacity(t * half));
        for p in state.position..state.position + t {
            for f in &self.inv_freq {
                // As candle: f32 positions times f32 frequencies.
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        let tables =
            (!kernels::is_flex(&xs)).then(|| kernels::rope_tables(&cos, &sin, t, &xs.device()));
        let rope = Rope { cos, sin, tables };
        let mut xs = xs;
        for (layer, cache) in self.layers.iter().zip(state.caches.iter_mut()) {
            xs = layer.forward(
                xs,
                &rope,
                cache,
                state.position,
                self.num_heads,
                self.context,
            );
        }
        state.position += t;
        xs
    }
}

struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// The same on the device, off flex.
    tables: Option<(Tensor<4>, Tensor<4>)>,
}

#[derive(Debug, Clone)]
struct Layer {
    norm1: NormLayer,
    norm2: NormLayer,
    attention: Attention,
    feed_forward: FeedForwardLayer,
    layer_scale: Option<(Tensor<1>, Tensor<1>)>,
}

impl Layer {
    fn new(cfg: &TransformerConfig, w: &Weights) -> Result<Self> {
        let layer_scale = if cfg.layer_scale {
            Some((
                w.pp("layer_scale_1").get("scale", [cfg.d_model])?,
                w.pp("layer_scale_2").get("scale", [cfg.d_model])?,
            ))
        } else {
            None
        };
        Ok(Self {
            norm1: NormLayer::new(cfg.norm, cfg.d_model, &w.pp("norm1"))?,
            norm2: NormLayer::new(cfg.norm, cfg.d_model, &w.pp("norm2"))?,
            attention: Attention::new(cfg, &w.pp("self_attn"))?,
            feed_forward: FeedForwardLayer::new(cfg, w)?,
            layer_scale,
        })
    }

    fn forward(
        &self,
        xs: Tensor<3>,
        rope: &Rope,
        cache: &mut KvCache,
        position: usize,
        num_heads: usize,
        context: Option<usize>,
    ) -> Tensor<3> {
        let update = self.attention.forward(
            self.norm1.forward(xs.clone()),
            rope,
            cache,
            position,
            num_heads,
            context,
        );
        let update = match &self.layer_scale {
            Some((s, _)) => update * s.clone().unsqueeze::<3>(),
            None => update,
        };
        let xs = xs + update;
        let update = self.feed_forward.forward(self.norm2.forward(xs.clone()));
        let update = match &self.layer_scale {
            Some((_, s)) => update * s.clone().unsqueeze::<3>(),
            None => update,
        };
        xs + update
    }
}

#[derive(Debug, Clone)]
enum NormLayer {
    LayerNorm {
        weight: Tensor<1>,
        bias: Tensor<1>,
        eps: f32,
    },
    RmsNorm {
        alpha: Tensor<1>,
        eps: f32,
    },
}

impl NormLayer {
    fn new(norm: Norm, dim: usize, w: &Weights) -> Result<Self> {
        Ok(match norm {
            Norm::LayerNorm { eps } => Self::LayerNorm {
                weight: w.get("weight", [dim])?,
                bias: w.get("bias", [dim])?,
                eps,
            },
            Norm::RmsNorm { eps } => Self::RmsNorm {
                alpha: w.get("alpha", [dim])?,
                eps,
            },
        })
    }

    fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        match self {
            Self::LayerNorm { weight, bias, eps } => {
                kernels::layer_norm(xs, Some(weight), Some(bias), *eps as f64)
            }
            Self::RmsNorm { alpha, eps } => kernels::rms_norm(xs, alpha, *eps as f64),
        }
    }
}

#[derive(Debug, Clone)]
struct Attention {
    in_proj: Linear,
    out_proj: Linear,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(cfg: &TransformerConfig, w: &Weights) -> Result<Self> {
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let shape = [q_dim + 2 * kv_dim, cfg.d_model];
        let in_proj = if w.contains("in_proj_weight") {
            w.get("in_proj_weight", shape)?
        } else {
            w.pp("in_proj").get("weight", shape)?
        };
        Ok(Self {
            in_proj: Linear::from_weight(in_proj, None, cfg.quantize),
            out_proj: Linear::load(&w.pp("out_proj"), cfg.d_model, q_dim, cfg.quantize)?,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
        })
    }

    fn forward(
        &self,
        xs: Tensor<3>,
        rope: &Rope,
        cache: &mut KvCache,
        position: usize,
        num_heads: usize,
        context: Option<usize>,
    ) -> Tensor<3> {
        let [b, t, _] = xs.dims();
        let (hd, kvh) = (self.head_dim, self.num_kv_heads);
        let qkv = self.in_proj.forward(xs);
        let split = |offset: usize, heads: usize| -> Tensor<4> {
            qkv.clone()
                .narrow(2, offset * hd, heads * hd)
                .reshape([b, t, heads, hd])
                .swap_dims(1, 2)
        };
        let q = kernels::rope(
            split(0, num_heads),
            &rope.cos,
            &rope.sin,
            rope.tables.as_ref(),
        );
        let k = kernels::rope(
            split(num_heads, kvh),
            &rope.cos,
            &rope.sin,
            rope.tables.as_ref(),
        );
        let v = split(num_heads + kvh, kvh);
        let (k, v, first_key) = cache.append(k, v);
        let out = kernels::attention(q, k, v, position, first_key, context);
        self.out_proj.forward(out.reshape([b, t, num_heads * hd]))
    }
}

#[derive(Debug, Clone)]
enum FeedForwardLayer {
    Plain {
        linear1: Linear,
        linear2: Linear,
        exact_gelu: bool,
    },
    Gated {
        linear_in: Linear,
        linear_out: Linear,
    },
}

impl FeedForwardLayer {
    fn new(cfg: &TransformerConfig, w: &Weights) -> Result<Self> {
        let d = cfg.d_model;
        let q = cfg.quantize;
        Ok(match cfg.feed_forward {
            FeedForward::Plain { hidden, exact_gelu } => Self::Plain {
                linear1: Linear::load(&w.pp("linear1"), hidden, d, q)?,
                linear2: Linear::load(&w.pp("linear2"), d, hidden, q)?,
                exact_gelu,
            },
            FeedForward::GatedSilu { hidden } => {
                let w = w.pp("gating");
                Self::Gated {
                    linear_in: Linear::load(&w.pp("linear_in"), 2 * hidden, d, q)?,
                    linear_out: Linear::load(&w.pp("linear_out"), d, hidden, q)?,
                }
            }
        })
    }

    fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        match self {
            Self::Plain {
                linear1,
                linear2,
                exact_gelu,
            } => {
                let h = linear1.forward(xs);
                let h = if *exact_gelu {
                    burn::tensor::activation::gelu(h)
                } else {
                    kernels::activate(Activation::GeluTanh, h)
                };
                linear2.forward(h)
            }
            Self::Gated {
                linear_in,
                linear_out,
            } => {
                let h = linear_in.forward(xs);
                let half = h.dims()[2] / 2;
                let gate = kernels::activate(Activation::Silu, h.clone().narrow(2, 0, half));
                linear_out.forward(gate * h.narrow(2, half, half))
            }
        }
    }
}

/// Keys and values of past steps, preallocated and grown geometrically. With a window, entries
/// that fell out of it are dropped when the buffer is compacted.
#[derive(Debug, Clone)]
struct KvCache {
    buffers: Option<(Tensor<4>, Tensor<4>)>,
    len: usize,
    start: usize,
    window: Option<usize>,
}

impl KvCache {
    fn new(window: Option<usize>) -> Self {
        Self {
            buffers: None,
            len: 0,
            start: 0,
            window,
        }
    }

    #[allow(dead_code)]
    fn current(&self) -> Option<(Tensor<4>, Tensor<4>)> {
        let (k, v) = self.buffers.as_ref()?;
        Some((
            k.clone().narrow(2, 0, self.len),
            v.clone().narrow(2, 0, self.len),
        ))
    }

    /// Appends `[batch, heads, t, dim]` keys and values. Returns the visible cached keys and
    /// values and the absolute position of the first one.
    fn append(&mut self, k: Tensor<4>, v: Tensor<4>) -> (Tensor<4>, Tensor<4>, usize) {
        let [b, h, t, d] = k.dims();
        let capacity = self.buffers.as_ref().map_or(0, |(k, _)| k.dims()[2]);
        if self.len + t > capacity {
            let keep = self.window.map_or(self.len, |w| self.len.min(w));
            let drop = self.len - keep;
            let new_capacity = match self.window {
                Some(w) => 2 * w + t,
                None => (2 * capacity).max(keep + t).max(64),
            };
            let device = k.device();
            let mut new_k = Tensor::<4>::zeros([b, h, new_capacity, d], &device);
            let mut new_v = Tensor::<4>::zeros([b, h, new_capacity, d], &device);
            if let Some((old_k, old_v)) = self.buffers.take()
                && keep > 0
            {
                new_k =
                    new_k.slice_assign([0..b, 0..h, 0..keep, 0..d], old_k.narrow(2, drop, keep));
                new_v =
                    new_v.slice_assign([0..b, 0..h, 0..keep, 0..d], old_v.narrow(2, drop, keep));
            }
            self.buffers = Some((new_k, new_v));
            self.start += drop;
            self.len = keep;
        }
        let (ck, cv) = self.buffers.take().expect("allocated above");
        let range = [0..b, 0..h, self.len..self.len + t, 0..d];
        let ck = ck.slice_assign(range.clone(), k);
        let cv = cv.slice_assign(range, v);
        self.len += t;
        let visible = match self.window {
            Some(w) => self.len.min(w + t - 1),
            None => self.len,
        };
        let offset = self.len - visible;
        let out = (
            ck.clone().narrow(2, offset, visible),
            cv.clone().narrow(2, offset, visible),
            self.start + offset,
        );
        self.buffers = Some((ck, cv));
        out
    }
}
