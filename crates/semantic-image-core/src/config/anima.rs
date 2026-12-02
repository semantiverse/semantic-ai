//! `AnimaConfig`: the hyperparameters of Anima's DiT (a Cosmos-Predict2 `MiniTrainDIT`) and
//! its LLM adapter, derived from tensor shapes as ComfyUI's `detect_unet_config` does
//! (`comfy/model_detection.py`, "Cosmos predict2" with `llm_adapter`), with the constructor
//! defaults of `MiniTrainDIT` / `LLMAdapter` (`comfy/ldm/cosmos/predict2.py`,
//! `comfy/ldm/anima/model.py`) for what the weights do not encode.

use crate::{Error, Result, TensorMeta};

/// Anima's DiT and LLM adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimaConfig {
    /// Model width (2048 for the 2B model).
    pub model_channels: usize,
    /// Latent channels (16); the patch embedding also takes a zero padding-mask channel.
    pub in_channels: usize,
    pub out_channels: usize,
    /// Spatial patch size (2).
    pub patch: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    /// GELU MLP hidden width (4 x model_channels).
    pub mlp_hidden: usize,
    /// Cross-attention context width (1024, the adapter's output).
    pub context_dim: usize,
    /// AdaLN-LoRA bottleneck (256).
    pub adaln_lora_dim: usize,
    /// RoPE NTK extrapolation ratios for height, width, time (4, 4, 1 for 16 input channels).
    pub rope_extrapolation: [f64; 3],
    /// LayerNorm / RMSNorm epsilon (1e-6).
    pub eps: f64,
    pub adapter: AnimaAdapterConfig,
}

/// The LLM adapter: T5 token embeddings attending to the Qwen3 hidden states.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimaAdapterConfig {
    /// T5 vocabulary of the embedding table (32128).
    pub vocab: usize,
    /// Width (1024), equal to the Qwen3-0.6B hidden size and the DiT context width.
    pub dim: usize,
    /// Width of the source (Qwen3) hidden states (1024).
    pub source_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    /// RoPE base (10000).
    pub rope_theta: f64,
    /// The adapter output is zero-padded to at least this many tokens (512).
    pub min_tokens: usize,
}

impl AnimaConfig {
    /// Derives the configuration from a tensor listing with the model prefix stripped
    /// (`x_embedder.proj.1.weight`, `blocks.0.self_attn.q_proj.weight`, ...).
    pub fn from_tensors(tensors: &[TensorMeta]) -> Result<Self> {
        let shape = |name: &str| -> Result<&[usize]> {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| Error::config(format!("anima: tensor {name:?} not found")))
        };
        let dim = |name: &str, i: usize| -> Result<usize> {
            let s = shape(name)?;
            s.get(i).copied().ok_or_else(|| {
                Error::config(format!(
                    "anima: tensor {name:?} has shape {s:?}, no dim {i}"
                ))
            })
        };
        let count = |prefix: &str| -> usize {
            let mut n = 0;
            while tensors
                .iter()
                .any(|t| t.name.starts_with(&format!("{prefix}{n}.")))
            {
                n += 1;
            }
            n
        };
        let div = |a: usize, b: usize, what: &str| -> Result<usize> {
            if b == 0 || !a.is_multiple_of(b) {
                return Err(Error::config(format!(
                    "anima: {what}: {a} is not a multiple of {b}"
                )));
            }
            Ok(a / b)
        };
        let patch = 2;
        let model_channels = dim("x_embedder.proj.1.weight", 0)?;
        // `x_embedder` takes (in_channels + 1 padding mask) * patch² inputs.
        let in_channels = div(
            dim("x_embedder.proj.1.weight", 1)?,
            patch * patch,
            "x_embedder input",
        )? - 1;
        let head_dim = dim("blocks.0.self_attn.q_norm.weight", 0)?;
        let a_head_dim = dim("llm_adapter.blocks.0.self_attn.q_norm.weight", 0)?;
        let a_dim = dim("llm_adapter.embed.weight", 1)?;
        let rope_extrapolation = match in_channels {
            16 => [4.0, 4.0, 1.0],
            _ => [3.0, 3.0, 1.0],
        };
        let cfg = Self {
            model_channels,
            in_channels,
            out_channels: div(
                dim("final_layer.linear.weight", 0)?,
                patch * patch,
                "final layer output",
            )?,
            patch,
            num_blocks: count("blocks."),
            num_heads: div(model_channels, head_dim, "heads")?,
            head_dim,
            mlp_hidden: dim("blocks.0.mlp.layer1.weight", 0)?,
            context_dim: dim("blocks.0.cross_attn.k_proj.weight", 1)?,
            adaln_lora_dim: dim("blocks.0.adaln_modulation_self_attn.1.weight", 0)?,
            rope_extrapolation,
            eps: 1e-6,
            adapter: AnimaAdapterConfig {
                vocab: dim("llm_adapter.embed.weight", 0)?,
                dim: a_dim,
                source_dim: dim("llm_adapter.blocks.0.cross_attn.k_proj.weight", 1)?,
                num_layers: count("llm_adapter.blocks."),
                num_heads: div(a_dim, a_head_dim, "adapter heads")?,
                head_dim: a_head_dim,
                mlp_hidden: dim("llm_adapter.blocks.0.mlp.0.weight", 0)?,
                rope_theta: 10_000.0,
                min_tokens: 512,
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let bad = |what: &str| Err(Error::config(format!("anima: {what}")));
        if self.num_blocks == 0 || self.adapter.num_layers == 0 {
            return bad("no blocks");
        }
        if !self.head_dim.is_multiple_of(2) || self.head_dim < 6 {
            return bad("head dim must be even and at least 6");
        }
        if !self.adapter.head_dim.is_multiple_of(2) {
            return bad("adapter head dim must be even");
        }
        if self.context_dim != self.adapter.dim {
            return bad("the DiT context width differs from the adapter's");
        }
        if self.out_channels != self.in_channels {
            return bad("input and output channels differ");
        }
        Ok(())
    }

    /// The rope dims per axis `(t, h, w)` of a head: `h = w = D / 6 * 2`, `t` the rest
    /// (`VideoRopePosition3DEmb`), 44, 42, 42 for D = 128.
    pub fn rope_axes(&self) -> [usize; 3] {
        let h = self.head_dim / 6 * 2;
        [self.head_dim - 2 * h, h, h]
    }

    /// The rope base per axis `(t, h, w)`: `10000 * ratio^(d / (d - 2))` (NTK scaling).
    pub fn rope_thetas(&self) -> [f64; 3] {
        let axes = self.rope_axes();
        let [h, w, t] = self.rope_extrapolation;
        let ntk = |ratio: f64, d: usize| ratio.powf(d as f64 / (d as f64 - 2.0));
        [
            10_000.0 * ntk(t, axes[0]),
            10_000.0 * ntk(h, axes[1]),
            10_000.0 * ntk(w, axes[2]),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(name: &str, shape: &[usize]) -> TensorMeta {
        TensorMeta {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: "BF16".into(),
        }
    }

    #[test]
    fn anima_2b_from_shapes() {
        let mut t = vec![
            meta("x_embedder.proj.1.weight", &[2048, 68]),
            meta("final_layer.linear.weight", &[64, 2048]),
            meta("llm_adapter.embed.weight", &[32128, 1024]),
            meta("llm_adapter.blocks.0.self_attn.q_norm.weight", &[64]),
            meta(
                "llm_adapter.blocks.0.cross_attn.k_proj.weight",
                &[1024, 1024],
            ),
            meta("llm_adapter.blocks.0.mlp.0.weight", &[4096, 1024]),
        ];
        for b in 0..28 {
            let p = format!("blocks.{b}.");
            t.push(meta(&format!("{p}self_attn.q_norm.weight"), &[128]));
            t.push(meta(&format!("{p}mlp.layer1.weight"), &[8192, 2048]));
            t.push(meta(&format!("{p}cross_attn.k_proj.weight"), &[2048, 1024]));
            t.push(meta(
                &format!("{p}adaln_modulation_self_attn.1.weight"),
                &[256, 2048],
            ));
        }
        for b in 1..6 {
            t.push(meta(
                &format!("llm_adapter.blocks.{b}.norm_mlp.weight"),
                &[1024],
            ));
        }
        let c = AnimaConfig::from_tensors(&t).unwrap();
        assert_eq!(
            (
                c.model_channels,
                c.in_channels,
                c.num_blocks,
                c.num_heads,
                c.mlp_hidden
            ),
            (2048, 16, 28, 16, 8192)
        );
        assert_eq!(
            (c.context_dim, c.adaln_lora_dim, c.out_channels),
            (1024, 256, 16)
        );
        assert_eq!(
            (
                c.adapter.num_layers,
                c.adapter.num_heads,
                c.adapter.mlp_hidden,
                c.adapter.vocab
            ),
            (6, 16, 4096, 32128)
        );
        assert_eq!(c.rope_axes(), [44, 42, 42]);
        let th = c.rope_thetas();
        assert_eq!(th[0], 10_000.0);
        assert!((th[1] - 10_000.0 * 4f64.powf(42.0 / 40.0)).abs() < 1e-6);
    }
}
