//! `Qwen3TeConfig`: the Qwen3-VL-4B text tower hyperparameters (plan §5.1).

use crate::{Error, Result};

/// Hyperparameters of a Qwen3 text decoder (no lm_head).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3TeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// Qwen3-VL interleaved multimodal RoPE sections (t, h, w) over the `head_dim / 2`
    /// frequencies; only used for sequences with images.
    pub mrope_section: [usize; 3],
}

impl Qwen3TeConfig {
    /// Qwen3-VL-4B-Instruct (`comfy/text_encoders/llama.py` `Qwen3VL_4BConfig`).
    pub fn qwen3vl_4b() -> Self {
        Self {
            vocab_size: 151936,
            hidden_size: 2560,
            intermediate_size: 9728,
            num_layers: 36,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            mrope_section: [24, 20, 20],
        }
    }

    /// Derives the shape hyperparameters from tensor shapes (PyTorch order); `rms_norm_eps`
    /// and `rope_theta` are Qwen3-VL's and may be overridden afterwards.
    ///
    /// - `embed`: `[vocab, hidden]`
    /// - `q_proj`, `k_proj`: `[heads * head_dim, hidden]`, `[kv_heads * head_dim, hidden]`
    /// - `q_norm`: `[head_dim]`
    /// - `gate_proj`: `[intermediate, hidden]`
    pub fn from_shapes(
        embed: &[usize],
        q_proj: &[usize],
        k_proj: &[usize],
        q_norm: &[usize],
        gate_proj: &[usize],
        num_layers: usize,
    ) -> Result<Self> {
        let bad = |what: &str, shape: &[usize]| {
            Error::config(format!("unexpected Qwen3 {what} shape {shape:?}"))
        };
        let &[vocab_size, hidden_size] = embed else {
            return Err(bad("embedding", embed));
        };
        let &[head_dim] = q_norm else {
            return Err(bad("q_norm", q_norm));
        };
        let heads = |shape: &[usize], what| match shape {
            &[out, inp] if inp == hidden_size && head_dim > 0 && out % head_dim == 0 => {
                Ok(out / head_dim)
            }
            _ => Err(bad(what, shape)),
        };
        let num_heads = heads(q_proj, "q_proj")?;
        let num_kv_heads = heads(k_proj, "k_proj")?;
        let &[intermediate_size, h] = gate_proj else {
            return Err(bad("gate_proj", gate_proj));
        };
        if h != hidden_size || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(bad("gate_proj", gate_proj));
        }
        if num_layers == 0 {
            return Err(Error::config("Qwen3 model without layers"));
        }
        let base = Self::qwen3vl_4b();
        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps: base.rms_norm_eps,
            rope_theta: base.rope_theta,
            mrope_section: base.mrope_section,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_of_the_4b_model() {
        let cfg = Qwen3TeConfig::from_shapes(
            &[151936, 2560],
            &[4096, 2560],
            &[1024, 2560],
            &[128],
            &[9728, 2560],
            36,
        )
        .unwrap();
        assert_eq!(cfg, Qwen3TeConfig::qwen3vl_4b());
        assert!(
            Qwen3TeConfig::from_shapes(&[10, 64], &[96, 64], &[48, 64], &[32], &[128, 64], 2)
                .is_err()
        );
    }
}
