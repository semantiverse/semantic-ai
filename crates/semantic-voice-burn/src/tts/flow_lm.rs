//! The Pocket TTS flow language model (see the candle crate's module of the same name).

use burn::tensor::{Device, Tensor};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use semantic_voice_core::tts_config::{FlowKind, FlowLmConfig};

use crate::kernels::{self, Activation};
use crate::nn::Linear;
use crate::nn::transformer::{FeedForward, Norm, Transformer, TransformerConfig, TransformerState};
use crate::weights::Weights;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    pub temperature: f32,
    pub noise_clamp: Option<f32>,
    pub decode_steps: usize,
    pub eos_threshold: f32,
}

#[derive(Debug, Clone)]
pub struct FlowLm {
    text_embedding: Tensor<2>,
    text_projection: Option<Linear>,
    input_linear: Linear,
    transformer: Transformer,
    out_norm: (Tensor<1>, Tensor<1>),
    z_proj: Option<Linear>,
    out_eos: Linear,
    head: FlowHead,
    bos: Tensor<3>,
    bos_before_voice: Option<Tensor<3>>,
    speaker_projection: Option<Linear>,
    pub emb_mean: Tensor<1>,
    pub emb_std: Tensor<1>,
    latent_dim: usize,
    device: Device,
}

impl FlowLm {
    pub fn new(
        cfg: &FlowLmConfig,
        latent_dim: usize,
        voice_dim: usize,
        quantize: bool,
        w: &Weights,
    ) -> Result<Self> {
        let t = &cfg.transformer;
        let d_model = t.d_model;
        let attn_dim = t.attn_dim.unwrap_or(d_model);
        let tcfg = TransformerConfig {
            d_model,
            num_layers: t.num_layers,
            num_heads: t.num_heads,
            num_kv_heads: t.num_kv_heads.unwrap_or(t.num_heads),
            head_dim: attn_dim / t.num_heads,
            feed_forward: FeedForward::Plain {
                hidden: t.dim_feedforward.unwrap_or(d_model * t.hidden_scale),
                exact_gelu: false,
            },
            norm: Norm::LayerNorm { eps: 1e-5 },
            layer_scale: false,
            context: None,
            max_period: t.max_period,
            quantize,
        };
        let linear = |w: Weights, out, inp| Linear::load(&w, out, inp, false);
        let lut = &cfg.lookup_table;
        let table_width = lut.rank.unwrap_or(lut.dim);
        let text_embedding = w
            .pp("conditioner.embed")
            .get("weight", [lut.n_bins + 1, table_width])?;
        let text_projection = lut
            .rank
            .map(|rank| linear(w.pp("conditioner.proj"), lut.dim, rank))
            .transpose()?;
        let z_dim = cfg.z_dim.unwrap_or(d_model);
        let eos = w.pp("out_eos");
        let speaker_projection = w
            .contains("speaker_proj_weight")
            .then(|| {
                w.get("speaker_proj_weight", [d_model, voice_dim])
                    .map(|x| Linear::new(x, None))
            })
            .transpose()?;
        Ok(Self {
            text_embedding,
            text_projection,
            input_linear: linear(w.pp("input_linear"), d_model, latent_dim)?,
            transformer: Transformer::new(&tcfg, &w.pp("transformer"))?,
            out_norm: (
                w.pp("out_norm").get("weight", [d_model])?,
                w.pp("out_norm").get("bias", [d_model])?,
            ),
            z_proj: cfg
                .z_dim
                .map(|z| linear(w.pp("z_proj"), z, d_model))
                .transpose()?,
            out_eos: Linear::new(eos.get("weight", [1, z_dim])?, Some(eos.get("bias", [1])?)),
            head: FlowHead::new(cfg, latent_dim, z_dim, &w.pp("flow_net"))?,
            bos: w.get("bos_emb", [1, 1, latent_dim])?,
            bos_before_voice: cfg
                .insert_bos_before_voice
                .then(|| w.get("bos_before_voice", [1, 1, d_model]))
                .transpose()?,
            speaker_projection,
            emb_mean: w.get("emb_mean", [latent_dim])?,
            emb_std: w.get("emb_std", [latent_dim])?,
            latent_dim,
            device: w.device().clone(),
        })
    }

    pub fn init_state(&self) -> TransformerState {
        self.transformer.init_state()
    }

    pub fn supports_voice_cloning(&self) -> bool {
        self.speaker_projection.is_some()
    }

    /// Feeds encoded voice latents (`[1, frames, voice_dim]`).
    pub fn prompt_voice(&self, latents: Tensor<3>, state: &mut TransformerState) -> Result<()> {
        let p = self
            .speaker_projection
            .as_ref()
            .ok_or_else(|| Error::config("the model weights have no speaker projection"))?;
        let mut c = p.forward(latents);
        if let Some(bos) = &self.bos_before_voice {
            c = Tensor::cat(vec![bos.clone(), c], 1);
        }
        self.transformer.forward(c, state);
        Ok(())
    }

    pub fn prompt_text(&self, tokens: &[u32], state: &mut TransformerState) {
        let mut e = kernels::embedding(&self.text_embedding, tokens);
        if let Some(p) = &self.text_projection {
            e = p.forward(e);
        }
        self.transformer.forward(e, state);
    }

    /// One autoregressive step: the next latent (`[1, 1, latent_dim]`) and the end signal.
    pub fn step(
        &self,
        previous: Option<Tensor<3>>,
        state: &mut TransformerState,
        sampling: &Sampling,
        rng: &mut impl Rng,
    ) -> (Tensor<3>, bool) {
        let input = previous.unwrap_or_else(|| self.bos.clone());
        let xs = self.input_linear.forward(input);
        let xs = self.transformer.forward(xs, state);
        let (w, b) = &self.out_norm;
        let d = xs.dims()[2];
        let mut z: Tensor<2> = kernels::layer_norm(xs, Some(w), Some(b), 1e-5).reshape([1, d]);
        if let Some(p) = &self.z_proj {
            z = p.forward(z);
        }
        let eos_logit = kernels::host(self.out_eos.forward(z.clone()))[0];
        let noise = self.sample_noise(sampling, rng);
        let latent = self.head.decode(z, noise, sampling.decode_steps);
        (latent.unsqueeze_dim(1), eos_logit > sampling.eos_threshold)
    }

    fn sample_noise(&self, sampling: &Sampling, rng: &mut impl Rng) -> Tensor<2> {
        let std = sampling.temperature.max(0.0).sqrt();
        let noise: Vec<f32> = (0..self.latent_dim)
            .map(|_| {
                loop {
                    let x: f32 = StandardNormal.sample(rng);
                    let x = x * std;
                    match sampling.noise_clamp {
                        Some(c) if x.abs() > c => continue,
                        _ => break x,
                    }
                }
            })
            .collect();
        kernels::from_vec(noise, [1, self.latent_dim], &self.device)
    }
}

#[derive(Debug, Clone)]
struct FlowHead {
    kind: FlowKind,
    time_embeddings: Vec<TimestepEmbedder>,
    cond_embed: Linear,
    input_proj: Linear,
    res_blocks: Vec<ResBlock>,
    final_modulation: Linear,
    final_linear: Linear,
}

/// `x * (1 + scale) + shift`
fn modulate(xs: Tensor<2>, shift: Tensor<2>, scale: Tensor<2>) -> Tensor<2> {
    xs * scale.add_scalar(1.0) + shift
}

impl FlowHead {
    fn new(cfg: &FlowLmConfig, latent_dim: usize, cond_dim: usize, w: &Weights) -> Result<Self> {
        let dim = cfg.flow.dim;
        let time_embeddings = (0..cfg.flow.kind.num_time_conditions())
            .map(|i| TimestepEmbedder::new(dim, &w.pp("time_embed").pp(i)))
            .collect::<Result<_>>()?;
        let res_blocks = (0..cfg.flow.depth)
            .map(|i| ResBlock::new(dim, &w.pp("res_blocks").pp(i)))
            .collect::<Result<_>>()?;
        let f = w.pp("final_layer");
        Ok(Self {
            kind: cfg.flow.kind,
            time_embeddings,
            cond_embed: Linear::load_bias(&w.pp("cond_embed"), dim, cond_dim)?,
            input_proj: Linear::load_bias(&w.pp("input_proj"), dim, latent_dim)?,
            res_blocks,
            final_modulation: Linear::load_bias(&f.pp("adaLN_modulation").pp(1), 2 * dim, dim)?,
            final_linear: Linear::load_bias(&f.pp("linear"), latent_dim, dim)?,
        })
    }

    fn forward(&self, cond: Tensor<2>, times: &[f32], xs: Tensor<2>) -> Tensor<2> {
        let mut y = self.cond_embed.forward(cond);
        if !self.time_embeddings.is_empty() {
            let mut sum: Option<Tensor<2>> = None;
            for (e, &t) in self.time_embeddings.iter().zip(times) {
                let v = e.forward(t);
                sum = Some(match sum {
                    Some(s) => s + v,
                    None => v,
                });
            }
            y = y + sum
                .expect("non-empty")
                .div_scalar(self.time_embeddings.len() as f32);
        }
        let mut xs = self.input_proj.forward(xs);
        for block in &self.res_blocks {
            xs = block.forward(xs, y.clone());
        }
        let m = self
            .final_modulation
            .forward(kernels::activate(Activation::Silu, y))
            .chunk(2, 1);
        let xs = modulate(
            kernels::layer_norm(xs, None, None, 1e-6),
            m[0].clone(),
            m[1].clone(),
        );
        self.final_linear.forward(xs)
    }

    fn decode(&self, cond: Tensor<2>, noise: Tensor<2>, steps: usize) -> Tensor<2> {
        let steps = steps.max(1);
        match self.kind {
            FlowKind::Lsd => {
                let mut x = noise;
                for i in 0..steps {
                    let s = i as f32 / steps as f32;
                    let t = (i + 1) as f32 / steps as f32;
                    let flow = self.forward(cond.clone(), &[s, t], x.clone());
                    x = x + flow.div_scalar(steps as f32);
                }
                x
            }
            FlowKind::FlowMatching => {
                let mut x = noise;
                for i in 0..steps {
                    let t = i as f32 / steps as f32;
                    let flow = self.forward(cond.clone(), &[t], x.clone());
                    x = x + flow.div_scalar(steps as f32);
                }
                x
            }
            FlowKind::Drifting => self.forward(cond, &[], noise),
            FlowKind::Pointwise => noise.clone() + self.forward(cond, &[], noise),
        }
    }
}

#[derive(Debug, Clone)]
struct TimestepEmbedder {
    freqs: Vec<f32>,
    linear1: Linear,
    linear2: Linear,
    norm_alpha: Tensor<1>,
    device: Device,
}

impl TimestepEmbedder {
    const FREQUENCY_DIM: usize = 256;

    fn new(dim: usize, w: &Weights) -> Result<Self> {
        let mlp = w.pp("mlp");
        Ok(Self {
            freqs: w.values("freqs")?.0,
            linear1: Linear::load_bias(&mlp.pp(0), dim, Self::FREQUENCY_DIM)?,
            linear2: Linear::load_bias(&mlp.pp(2), dim, dim)?,
            norm_alpha: mlp.pp(3).get("alpha", [dim])?,
            device: w.device().clone(),
        })
    }

    fn forward(&self, t: f32) -> Tensor<2> {
        // As candle: f32 freqs times the f64 time, in f32.
        let args: Vec<f32> = self
            .freqs
            .iter()
            .map(|f| (*f as f64 * t as f64) as f32)
            .collect();
        let emb: Vec<f32> = args
            .iter()
            .map(|a| a.cos())
            .chain(args.iter().map(|a| a.sin()))
            .collect();
        let emb = kernels::from_vec(emb, [1, Self::FREQUENCY_DIM], &self.device);
        let xs = self.linear2.forward(kernels::activate(
            Activation::Silu,
            self.linear1.forward(emb),
        ));
        // RMSNorm dividing by the unbiased variance.
        let n = xs.dims()[1] as f32;
        let centered = xs.clone() - xs.clone().mean_dim(1);
        let var = centered.powi_scalar(2).sum_dim(1).div_scalar(n - 1.0);
        xs * var.add_scalar(1e-5).sqrt().recip() * self.norm_alpha.clone().unsqueeze::<2>()
    }
}

#[derive(Debug, Clone)]
struct ResBlock {
    norm: (Tensor<1>, Tensor<1>),
    mlp1: Linear,
    mlp2: Linear,
    modulation: Linear,
}

impl ResBlock {
    fn new(dim: usize, w: &Weights) -> Result<Self> {
        let ln = w.pp("in_ln");
        Ok(Self {
            norm: (ln.get("weight", [dim])?, ln.get("bias", [dim])?),
            mlp1: Linear::load_bias(&w.pp("mlp").pp(0), dim, dim)?,
            mlp2: Linear::load_bias(&w.pp("mlp").pp(2), dim, dim)?,
            modulation: Linear::load_bias(&w.pp("adaLN_modulation").pp(1), 3 * dim, dim)?,
        })
    }

    fn forward(&self, xs: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        let m = self
            .modulation
            .forward(kernels::activate(Activation::Silu, y))
            .chunk(3, 1);
        let (w, b) = &self.norm;
        let h = kernels::layer_norm(xs.clone(), Some(w), Some(b), 1e-6);
        let h = modulate(h, m[0].clone(), m[1].clone());
        let h = self
            .mlp2
            .forward(kernels::activate(Activation::Silu, self.mlp1.forward(h)));
        xs + m[2].clone() * h
    }
}
