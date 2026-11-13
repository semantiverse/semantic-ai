//! Kyutai STT networks: the residual vector quantizer of the Mimi encoder, and the language
//! model (see the candle crate's module of the same name).

use burn::tensor::Tensor;
use semantic_voice_core::stt::{Prediction, SttConfig};

use crate::Result;
use crate::kernels;
use crate::nn::Linear;
use crate::nn::transformer::{FeedForward, Norm, Transformer, TransformerConfig, TransformerState};
use crate::weights::Weights;

#[derive(Debug, Clone)]
pub(crate) struct Quantizer {
    first: ResidualQuantizer,
    rest: ResidualQuantizer,
}

impl Quantizer {
    pub fn new(n_q: usize, bins: usize, w: &Weights) -> Result<Self> {
        Ok(Self {
            first: ResidualQuantizer::new(1, bins, &w.pp("rvq_first"))?,
            rest: ResidualQuantizer::new(n_q - 1, bins, &w.pp("rvq_rest"))?,
        })
    }

    /// `[1, 512, frames]` latents to per-frame codes.
    pub fn encode(&self, xs: Tensor<3>) -> Vec<Vec<u32>> {
        let a = self.first.encode(xs.clone());
        let b = self.rest.encode(xs);
        a.into_iter()
            .zip(b)
            .map(|(mut a, b)| {
                a.extend(b);
                a
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
struct ResidualQuantizer {
    /// `[256, 512]`
    input_proj: Tensor<2>,
    codebooks: Vec<Codebook>,
}

impl ResidualQuantizer {
    const DIM: usize = 256;

    fn new(n_q: usize, bins: usize, w: &Weights) -> Result<Self> {
        Ok(Self {
            input_proj: w.pp("input_proj").get("weight", [Self::DIM, 512])?,
            codebooks: (0..n_q)
                .map(|i| Codebook::new(bins, &w.pp("vq.layers").pp(i).pp("_codebook")))
                .collect::<Result<_>>()?,
        })
    }

    /// Per frame, the codes of each codebook.
    fn encode(&self, xs: Tensor<3>) -> Vec<Vec<u32>> {
        let [_, _, t] = xs.dims();
        // `[t, 256]`
        let x: Tensor<2> = self
            .input_proj
            .clone()
            .unsqueeze::<3>()
            .matmul(xs)
            .reshape([Self::DIM, t])
            .transpose();
        let mut residual = kernels::host(x);
        let mut codes = vec![Vec::with_capacity(self.codebooks.len()); t];
        for cb in &self.codebooks {
            for (frame, r) in residual
                .as_chunks_mut::<{ Self::DIM }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let i = cb.nearest(r);
                codes[frame].push(i as u32);
                let e = &cb.embedding[i * Self::DIM..(i + 1) * Self::DIM];
                r.iter_mut().zip(e).for_each(|(r, e)| *r -= e);
            }
        }
        codes
    }
}

/// On the host: the codebooks are small, and the search is a product per frame plus an argmin.
#[derive(Debug, Clone)]
struct Codebook {
    embedding: Vec<f32>,
    half_norms: Vec<f32>,
}

impl Codebook {
    fn new(bins: usize, w: &Weights) -> Result<Self> {
        let usage = w.values("cluster_usage")?.0;
        let mut embedding = w.values("embedding_sum")?.0;
        for (row, u) in embedding
            .as_chunks_mut::<{ ResidualQuantizer::DIM }>()
            .0
            .iter_mut()
            .zip(&usage)
        {
            let u = u.max(1e-5);
            row.iter_mut().for_each(|v| *v /= u);
        }
        let half_norms = embedding
            .as_chunks::<{ ResidualQuantizer::DIM }>()
            .0
            .iter()
            .map(|r| r.iter().map(|v| v * v).sum::<f32>() / 2.0)
            .collect();
        debug_assert_eq!(embedding.len(), bins * ResidualQuantizer::DIM);
        Ok(Self {
            embedding,
            half_norms,
        })
    }

    /// argmin over entries of `half_norm - x · e`, first index on ties.
    fn nearest(&self, x: &[f32]) -> usize {
        let mut out = vec![0f32; self.half_norms.len()];
        semantic_voice_core::kernels::matvec(x, &self.embedding, None, &mut out);
        let mut best = (0, f32::INFINITY);
        for (i, (h, d)) in self.half_norms.iter().zip(&out).enumerate() {
            let v = h - d;
            if v < best.1 {
                best = (i, v);
            }
        }
        best.0
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LanguageModel {
    text_embedding: Tensor<2>,
    audio_embeddings: Vec<Tensor<2>>,
    transformer: Transformer,
    out_norm: Tensor<1>,
    text_linear: Linear,
    extra_heads: Vec<Linear>,
}

impl LanguageModel {
    pub fn new(cfg: &SttConfig, quantize: bool, w: &Weights) -> Result<Self> {
        let dim = cfg.dim;
        let ff = (cfg.hidden_scale * dim as f64) as usize;
        let tcfg = TransformerConfig {
            d_model: dim,
            num_layers: cfg.num_layers,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_heads,
            head_dim: dim / cfg.num_heads,
            feed_forward: FeedForward::GatedSilu { hidden: 2 * ff / 3 },
            norm: Norm::RmsNorm { eps: 1e-8 },
            layer_scale: false,
            context: Some(cfg.context),
            max_period: cfg.max_period,
            quantize,
        };
        let extra_heads = match (cfg.extra_heads_num_heads, cfg.extra_heads_dim) {
            (Some(n), Some(hd)) => (0..n)
                .map(|i| Linear::load(&w.pp("extra_heads").pp(i), hd, dim, false))
                .collect::<Result<_>>()?,
            _ => Vec::new(),
        };
        Ok(Self {
            text_embedding: w.pp("text_emb").get("weight", [cfg.text_card + 1, dim])?,
            audio_embeddings: (0..cfg.n_q)
                .map(|i| w.pp("emb").pp(i).get("weight", [cfg.card + 1, dim]))
                .collect::<Result<_>>()?,
            transformer: Transformer::new(&tcfg, &w.pp("transformer"))?,
            out_norm: w.pp("out_norm").get("alpha", [dim])?,
            text_linear: Linear::load(&w.pp("text_linear"), cfg.text_card, dim, quantize)?,
            extra_heads,
        })
    }

    pub fn init_state(&self) -> TransformerState {
        self.transformer.init_state()
    }

    pub fn step(
        &self,
        text_token: u32,
        audio_tokens: &[u32],
        state: &mut TransformerState,
    ) -> Prediction {
        let mut xs = kernels::embedding(&self.text_embedding, &[text_token]);
        for (e, &t) in self.audio_embeddings.iter().zip(audio_tokens) {
            xs = xs + kernels::embedding(e, &[t]);
        }
        let ys = self.transformer.forward(xs, state);
        let ys = kernels::rms_norm(ys, &self.out_norm, 1e-8);
        let logits = kernels::host(self.text_linear.forward(ys.clone()));
        // argmax, first index on ties.
        let mut best = (0, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > best.1 {
                best = (i, v);
            }
        }
        let extra_head_probabilities = self
            .extra_heads
            .iter()
            .map(|h| {
                let l = kernels::host(h.forward(ys.clone()));
                let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s: f32 = l.iter().map(|v| (v - m).exp()).sum();
                (l[0] - m).exp() / s
            })
            .collect();
        Prediction {
            text_token: best.0 as u32,
            extra_head_probabilities,
        }
    }
}
