//! Architecture detection from tensor names, and the name prefix each file uses.
//!
//! The GGUF `general.architecture` key is not trusted (the Civitai Krea 2 file says
//! `qwen_image`); like ComfyUI's `detect_unet_config`, models are identified by marker tensors.

use crate::TensorMeta;

/// The diffusion model families this crate knows, detected from tensor names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Krea2,
    /// Anima (CircleStone Labs): a Cosmos-Predict2 MiniTrainDIT with an LLM adapter
    /// (ComfyUI `image_model: anima`).
    Anima,
}

impl ModelFamily {
    pub fn name(self) -> &'static str {
        match self {
            Self::Krea2 => "Krea 2",
            Self::Anima => "Anima",
        }
    }
}

/// Name prefixes diffusion model files are known to use, most specific first.
pub const DIFFUSION_PREFIXES: [&str; 4] =
    ["model.diffusion_model.", "diffusion_model.", "model.", ""];

/// A detected diffusion model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Detection {
    pub family: ModelFamily,
    /// The prefix of all the model's tensor names (`""` for the usual GGUF files).
    pub prefix: String,
}

/// `(family, marker tensor, further required tensors)`, all relative to the prefix.
const MARKERS: [(ModelFamily, &str, &[&str]); 2] = [
    (
        ModelFamily::Krea2,
        "txtfusion.projector.weight",
        &["first.weight", "blocks.0.attn.wq.weight", "tproj.1.weight"],
    ),
    // ComfyUI `detect_unet_config`: Cosmos Predict2 (`blocks.0.mlp.layer1.weight`) with an
    // LLM adapter is Anima. Checkpoints use `model.diffusion_model.` (ComfyUI) or `net.`
    // (the original Cosmos layout).
    (
        ModelFamily::Anima,
        "llm_adapter.blocks.0.cross_attn.q_proj.weight",
        &[
            "blocks.0.mlp.layer1.weight",
            "x_embedder.proj.1.weight",
            "t_embedder.1.linear_1.weight",
        ],
    ),
];

/// Detects the diffusion model family and its name prefix from the tensor names of a file.
pub fn detect_diffusion_model<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<Detection> {
    let names: std::collections::HashSet<&str> = names.into_iter().collect();
    for (family, marker, required) in MARKERS {
        for prefix in DIFFUSION_PREFIXES {
            let has = |n: &str| names.contains(format!("{prefix}{n}").as_str());
            if has(marker) && required.iter().all(|n| has(n)) {
                return Some(Detection {
                    family,
                    prefix: prefix.to_string(),
                });
            }
        }
        // An unusual prefix: take it from the marker itself.
        let found = names.iter().find_map(|n| n.strip_suffix(marker));
        if let Some(prefix) = found
            && required
                .iter()
                .all(|n| names.contains(format!("{prefix}{n}").as_str()))
        {
            return Some(Detection {
                family,
                prefix: prefix.to_string(),
            });
        }
    }
    None
}

/// The tensors under `prefix`, with the prefix stripped from their names.
pub fn strip_prefix(tensors: &[TensorMeta], prefix: &str) -> Vec<TensorMeta> {
    tensors
        .iter()
        .filter_map(|t| {
            Some(TensorMeta {
                name: t.name.strip_prefix(prefix)?.to_string(),
                ..t.clone()
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_prefixes() {
        let base = [
            "txtfusion.projector.weight",
            "first.weight",
            "blocks.0.attn.wq.weight",
            "tproj.1.weight",
        ];
        for prefix in ["", "model.diffusion_model.", "foo.bar."] {
            let names: Vec<String> = base.iter().map(|n| format!("{prefix}{n}")).collect();
            let d = detect_diffusion_model(names.iter().map(String::as_str)).unwrap();
            assert_eq!(d.family, ModelFamily::Krea2);
            assert_eq!(d.prefix, prefix);
        }
        assert_eq!(detect_diffusion_model(base[1..].iter().copied()), None);
    }

    #[test]
    fn detects_anima() {
        let base = [
            "llm_adapter.blocks.0.cross_attn.q_proj.weight",
            "blocks.0.mlp.layer1.weight",
            "x_embedder.proj.1.weight",
            "t_embedder.1.linear_1.weight",
        ];
        for prefix in ["model.diffusion_model.", "net.", ""] {
            let names: Vec<String> = base.iter().map(|n| format!("{prefix}{n}")).collect();
            let d = detect_diffusion_model(names.iter().map(String::as_str)).unwrap();
            assert_eq!(d.family, ModelFamily::Anima);
            assert_eq!(d.prefix, prefix);
        }
        // Cosmos Predict2 without the adapter is not Anima.
        assert_eq!(detect_diffusion_model(base[1..].iter().copied()), None);
    }
}
