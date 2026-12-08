//! Configuration for the mGTE encoder used by the embedding and reranking models.

use std::{fs::File, io::BufReader, path::Path};

use serde::Deserialize;

use crate::EmbedError;

/// The inference-relevant fields of an mGTE `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct GteConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub pad_token_id: u32,
    pub layer_norm_eps: f64,
    #[serde(default)]
    architectures: Vec<String>,
    rope_theta: Option<f64>,
    rope_scaling: Option<LegacyScaling>,
    rope_parameters: Option<NativeParameters>,
}

#[derive(Clone, Debug, Deserialize)]
struct LegacyScaling {
    #[serde(rename = "type")]
    kind: String,
    factor: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct NativeParameters {
    rope_type: String,
    rope_theta: f64,
    factor: Option<f64>,
}

/// Parameters for rotate-half RoPE, with scaling folded into the base and divisor.
#[derive(Clone, Copy, Debug)]
pub struct RopeSpec {
    head_dim: usize,
    base: f64,
    frequency_divisor: f64,
}

impl GteConfig {
    /// Reads the Hugging Face configuration from disk.
    pub fn from_file(path: &Path) -> Result<Self, EmbedError> {
        let reader = BufReader::new(File::open(path)?);
        serde_json::from_reader(reader)
            .map_err(|error| EmbedError::Config(format!("{}: {error}", path.display())))
    }

    /// The dimension of a single attention head.
    pub fn head_dim(&self) -> Result<usize, EmbedError> {
        if self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            return Err(EmbedError::Config(
                "hidden size must be divisible by a positive attention head count".into(),
            ));
        }
        let dim = self.hidden_size / self.num_attention_heads;
        if dim == 0 || !dim.is_multiple_of(2) {
            return Err(EmbedError::Config(
                "rotate-half RoPE requires a positive even head dimension".into(),
            ));
        }
        Ok(dim)
    }

    /// Expected encoder tensor prefix based on the configured model wrapper.
    /// Loaders should verify the prefix against the tensor names in the weights.
    pub fn tensor_prefix_hint(&self) -> &'static str {
        if self.architectures.iter().any(|arch| {
            matches!(
                arch.as_str(),
                "GteForTokenClassification" | "GteForSequenceClassification"
            )
        }) {
            "new."
        } else {
            ""
        }
    }

    /// Normalizes legacy NTK, native linear, and unscaled RoPE parameters.
    pub fn rope_spec(&self) -> Result<RopeSpec, EmbedError> {
        let head_dim = self.head_dim()?;
        let (base, frequency_divisor) = match (&self.rope_parameters, &self.rope_scaling) {
            (Some(_), Some(_)) => {
                return Err(EmbedError::Config(
                    "both rope_parameters and legacy rope_scaling are set".into(),
                ));
            }
            (Some(native), None) => match native.rope_type.as_str() {
                "linear" => (
                    native.rope_theta,
                    native.factor.ok_or_else(|| {
                        EmbedError::Config("linear RoPE requires a scaling factor".into())
                    })?,
                ),
                "default" => (native.rope_theta, 1.0),
                other => {
                    return Err(EmbedError::Config(format!(
                        "unsupported RoPE type {other:?}"
                    )));
                }
            },
            (None, legacy) => {
                let theta = self
                    .rope_theta
                    .ok_or_else(|| EmbedError::Config("missing rope_theta".into()))?;
                match legacy {
                    None => (theta, 1.0),
                    Some(scaling) if scaling.kind == "ntk" => (
                        theta * scaling.factor,
                        scaling.factor.powf(2.0 / head_dim as f64),
                    ),
                    Some(scaling) => {
                        return Err(EmbedError::Config(format!(
                            "unsupported legacy RoPE type {:?}",
                            scaling.kind
                        )));
                    }
                }
            }
        };
        if !base.is_finite()
            || base <= 0.0
            || !frequency_divisor.is_finite()
            || frequency_divisor <= 0.0
        {
            return Err(EmbedError::Config(
                "RoPE base and frequency divisor must be finite and positive".into(),
            ));
        }
        Ok(RopeSpec {
            head_dim,
            base,
            frequency_divisor,
        })
    }
}

impl RopeSpec {
    /// Inverse frequencies for half a head, in order. Rotate-half RoPE duplicates these
    /// frequencies across the two halves when it builds the position cache.
    pub fn inv_freq(&self) -> Vec<f32> {
        (0..self.head_dim)
            .step_by(2)
            .map(|index| {
                (self.base.powf(-(index as f64) / self.head_dim as f64) / self.frequency_divisor)
                    as f32
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn frequencies(parameters: Value) -> Vec<f32> {
        let mut config = json!({
            "vocab_size": 250048,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "max_position_embeddings": 8192,
            "type_vocab_size": 1,
            "pad_token_id": 1,
            "layer_norm_eps": 1e-12
        });
        config
            .as_object_mut()
            .unwrap()
            .extend(parameters.as_object().unwrap().clone());
        let config: GteConfig = serde_json::from_value(config).unwrap();
        config.rope_spec().unwrap().inv_freq()
    }

    #[test]
    fn gte_rope_dialects_produce_the_expected_frequencies() {
        let legacy = frequencies(json!({
            "rope_theta": 20000,
            "rope_scaling": {"type": "ntk", "factor": 8}
        }));
        let native = frequencies(json!({
            "rope_parameters": {
                "rope_type": "linear", "factor": 1.0671404006768237, "rope_theta": 160000
            }
        }));
        let plain = frequencies(json!({"rope_theta": 160000, "rope_scaling": null}));

        for (freq, scaled) in [(&legacy, true), (&native, true), (&plain, false)] {
            // Adjacent inverse frequencies have a constant ratio for rotate-half RoPE.
            let ratio = 160_000_f64.powf(-1.0 / 32.0);
            let first = if scaled { 8_f64.powf(-1.0 / 32.0) } else { 1.0 };
            let expected = (0..32).map(|i| first * ratio.powi(i));
            assert_eq!(freq.len() * 2, 768 / 12);
            for (&actual, expected) in freq.iter().zip(expected) {
                assert!((f64::from(actual) - expected).abs() < 1e-6);
            }
        }
        assert!(legacy.iter().zip(native).all(|(a, b)| (a - b).abs() < 1e-6));
    }
}
