//! LoRA merged at load time, for any model: [`LoraSource`] wraps a model's [`WeightSource`]
//! and returns each patched weight as `W + sum(strength * alpha / rank * up @ down)`, computed
//! in f32 from the original (dequantized, fp8-scaled) weight. Loaders that read dense weights
//! through the source get merged weights without knowing about LoRAs; the merged weights never
//! exist twice (each is built when the loader asks for it).
//!
//! Key formats (as ComfyUI's `comfy/lora.py` accepts them for linear layers), with the
//! target's name relative to the model and an optional `diffusion_model.` /
//! `model.diffusion_model.` / `transformer.` / `unet.` prefix:
//! - PEFT / diffusers: `<target>.lora_A.weight`, `<target>.lora_B.weight`, optional `<target>.alpha`;
//! - kohya: `<target>.lora_down.weight`, `<target>.lora_up.weight`, `<target>.alpha`, also as
//!   `lora_unet_<target with dots as underscores>.*`;
//! - `<target>.lora.down.weight`, `<target>.lora.up.weight`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use semantic_image_core::TensorMeta;

use crate::weights::{SafetensorsWeights, WeightSource};
use crate::{Error, Result};

/// A LoRA file and its strength.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub strength: f32,
}

impl LoraSpec {
    pub fn new(path: impl Into<PathBuf>, strength: f32) -> Self {
        Self {
            path: path.into(),
            strength,
        }
    }
}

/// One low-rank update of a weight.
struct Patch {
    lora: Arc<SafetensorsWeights>,
    down: String,
    up: String,
    /// `strength * alpha / rank`.
    scale: f64,
}

/// A weight source with LoRAs merged into its weights.
pub struct LoraSource {
    base: Arc<dyn WeightSource>,
    /// Patches by target weight name (`blocks.0.self_attn.q_proj.weight`).
    patches: HashMap<String, Vec<Patch>>,
    /// Scale tensors of patched fp8 weights, hidden (the merged weight is already scaled).
    hidden: std::collections::HashSet<String>,
}

const PREFIXES: [&str; 6] = [
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "unet.",
    "model.",
    "",
];

impl LoraSource {
    /// Wraps `base` with the LoRAs. Fails if a LoRA matches no weight of the model; keys of a
    /// LoRA that match nothing are logged.
    pub fn new(base: Arc<dyn WeightSource>, loras: &[LoraSpec]) -> Result<Self> {
        let names: Vec<TensorMeta> = base.list();
        let weights: HashMap<String, &TensorMeta> = names
            .iter()
            .filter(|m| m.name.ends_with(".weight"))
            .map(|m| (m.name.clone(), m))
            .collect();
        // kohya names: dots of the target as underscores.
        let kohya: HashMap<String, String> = weights
            .keys()
            .map(|w| {
                let target = w.trim_end_matches(".weight");
                (target.replace('.', "_"), w.clone())
            })
            .collect();
        let mut patches: HashMap<String, Vec<Patch>> = HashMap::new();
        for spec in loras {
            let lora = Arc::new(SafetensorsWeights::open(&spec.path)?);
            let mut matched = 0;
            let mut unmatched = Vec::new();
            for m in lora.list() {
                let Some((stem, up)) = split_down_key(&m.name) else {
                    continue;
                };
                let target = PREFIXES.iter().find_map(|p| {
                    let t = stem.strip_prefix(p)?;
                    let w = format!("{t}.weight");
                    weights.contains_key(&w).then_some(w)
                });
                let target = target.or_else(|| {
                    let k = stem.strip_prefix("lora_unet_")?;
                    kohya.get(k).cloned()
                });
                let Some(target) = target else {
                    unmatched.push(m.name.clone());
                    continue;
                };
                if !lora.contains(&up) {
                    return Err(Error::config(format!(
                        "{}: {} has no matching {up}",
                        spec.path.display(),
                        m.name
                    )));
                }
                let rank = m.shape.first().copied().unwrap_or(1).max(1);
                let alpha = format!("{stem}.alpha");
                let alpha = match lora.contains(&alpha) {
                    true => lora
                        .tensor_as(&alpha, DType::F32, &Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f32>()?[0] as f64,
                    false => rank as f64,
                };
                let (out_dim, in_dim) = match weights[&target].shape.as_slice() {
                    [o, i] => (*o, *i),
                    s => {
                        return Err(Error::unsupported(format!(
                            "LoRA on {target} of shape {s:?} (only linear layers)"
                        )));
                    }
                };
                let up_shape = lora.meta(&up).map(|u| u.shape).unwrap_or_default();
                if m.shape != [rank, in_dim] || up_shape != [out_dim, rank] {
                    return Err(Error::config(format!(
                        "{}: {} {:?} / {up} {up_shape:?} do not fit {target} [{out_dim}, {in_dim}]",
                        spec.path.display(),
                        m.name,
                        m.shape
                    )));
                }
                patches.entry(target).or_default().push(Patch {
                    lora: lora.clone(),
                    down: m.name.clone(),
                    up,
                    scale: spec.strength as f64 * alpha / rank as f64,
                });
                matched += 1;
            }
            if matched == 0 {
                return Err(Error::config(format!(
                    "the LoRA {} matches no weight of the model",
                    spec.path.display()
                )));
            }
            if !unmatched.is_empty() {
                tracing::warn!(
                    "LoRA {}: {} updates match no weight (e.g. {})",
                    spec.path.display(),
                    unmatched.len(),
                    unmatched[0]
                );
            }
            tracing::info!(
                "LoRA {} at {}: {matched} weights",
                spec.path.display(),
                spec.strength
            );
        }
        let hidden = patches
            .keys()
            .flat_map(|w| {
                let base = w.trim_end_matches(".weight");
                [
                    format!("{base}.weight_scale"),
                    format!("{base}.scale_weight"),
                ]
            })
            .collect();
        Ok(Self {
            base,
            patches,
            hidden,
        })
    }

    /// Wraps `base` if there are LoRAs, else returns it.
    pub fn wrap(base: Arc<dyn WeightSource>, loras: &[LoraSpec]) -> Result<Arc<dyn WeightSource>> {
        match loras.is_empty() {
            true => Ok(base),
            false => Ok(Arc::new(Self::new(base, loras)?)),
        }
    }

    /// Number of patched weights.
    pub fn patched(&self) -> usize {
        self.patches.len()
    }

    /// The base weight in f32 on `device`, dequantized and fp8-scaled.
    fn base_f32(&self, name: &str, device: &Device) -> Result<Tensor> {
        let meta = self
            .base
            .meta(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        if !self.base.is_quantized(name) && matches!(meta.dtype.as_str(), "BF16" | "F16" | "F32") {
            let t = self.base.tensor(name, device)?;
            return Ok(match t.to_dtype(DType::F32) {
                Ok(t) => t,
                Err(_) => self
                    .base
                    .tensor(name, &Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_device(device)?,
            });
        }
        let mut t = self.base.tensor(name, &Device::Cpu)?.to_dtype(DType::F32)?;
        let stem = name.trim_end_matches(".weight");
        if let Some(scale) = [
            format!("{stem}.weight_scale"),
            format!("{stem}.scale_weight"),
        ]
        .into_iter()
        .find(|s| self.base.contains(s))
        {
            let s = self
                .base
                .tensor(&scale, &Device::Cpu)?
                .to_dtype(DType::F32)?;
            t = match s.elem_count() {
                1 => t.broadcast_mul(&s.flatten_all()?.reshape(())?)?,
                n => t.broadcast_mul(&s.reshape((n, 1))?)?,
            };
        }
        Ok(t.to_device(device)?)
    }

    fn merged(&self, name: &str, patches: &[Patch], device: &Device) -> Result<Tensor> {
        let mut w = self.base_f32(name, device)?;
        for p in patches {
            let down = p.lora.tensor_as(&p.down, DType::F32, device)?;
            let up = p.lora.tensor_as(&p.up, DType::F32, device)?;
            w = (w + (up.matmul(&down)? * p.scale)?)?;
        }
        Ok(w)
    }
}

/// `(stem, up key)` of a LoRA down-projection key.
fn split_down_key(name: &str) -> Option<(&str, String)> {
    for (down, up) in [
        (".lora_A.weight", ".lora_B.weight"),
        (".lora_down.weight", ".lora_up.weight"),
        (".lora.down.weight", ".lora.up.weight"),
    ] {
        if let Some(stem) = name.strip_suffix(down) {
            return Some((stem, format!("{stem}{up}")));
        }
    }
    None
}

impl WeightSource for LoraSource {
    fn list(&self) -> Vec<TensorMeta> {
        self.base
            .list()
            .into_iter()
            .filter(|m| !self.hidden.contains(&m.name))
            .map(|m| match self.patches.contains_key(&m.name) {
                true => TensorMeta {
                    dtype: "F32".into(),
                    ..m
                },
                false => m,
            })
            .collect()
    }

    fn meta(&self, name: &str) -> Option<TensorMeta> {
        if self.hidden.contains(name) {
            return None;
        }
        let m = self.base.meta(name)?;
        Some(match self.patches.contains_key(name) {
            true => TensorMeta {
                dtype: "F32".into(),
                ..m
            },
            false => m,
        })
    }

    fn is_quantized(&self, name: &str) -> bool {
        !self.patches.contains_key(name) && self.base.is_quantized(name)
    }

    fn qtensor(&self, name: &str, device: &Device) -> Result<QTensor> {
        match self.patches.get(name) {
            Some(p) => Ok(QTensor::quantize(
                &self.merged(name, p, device)?,
                GgmlDType::F32,
            )?),
            None => self.base.qtensor(name, device),
        }
    }

    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        match self.patches.get(name) {
            Some(p) => self.merged(name, p, device),
            None => self.base.tensor(name, device),
        }
    }

    fn rows(&self, name: &str, ids: &[u32], device: &Device) -> Result<Tensor> {
        match self.patches.get(name) {
            Some(p) => {
                let t = self.merged(name, p, &Device::Cpu)?;
                let ids = Tensor::new(ids, &Device::Cpu)?;
                Ok(t.index_select(&ids, 0)?.to_device(device)?)
            }
            None => self.base.rows(name, ids, device),
        }
    }
}

/// The LoRA file paths of specs, for display.
pub fn describe(loras: &[LoraSpec]) -> String {
    loras
        .iter()
        .map(|l| {
            format!(
                "{}@{}",
                l.path
                    .file_name()
                    .map(Path::new)
                    .unwrap_or(&l.path)
                    .display(),
                l.strength
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{SafetensorsWriter, randn, rel_l2};

    #[test]
    fn merges_peft_and_kohya() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.safetensors");
        let w = randn(&[6, 4], 1);
        let other = randn(&[3, 4], 2);
        let mut m = SafetensorsWriter::new();
        m.tensor(
            "model.diffusion_model.blocks.0.attn.q_proj.weight",
            w.to_dtype(DType::BF16).unwrap(),
        )
        .tensor("model.diffusion_model.blocks.0.other.weight", other.clone());
        m.write(&model).unwrap();

        let (a, b) = (randn(&[2, 4], 3), randn(&[6, 2], 4));
        let peft = dir.path().join("peft.safetensors");
        let mut l = SafetensorsWriter::new();
        l.tensor(
            "diffusion_model.blocks.0.attn.q_proj.lora_A.weight",
            a.clone(),
        )
        .tensor(
            "diffusion_model.blocks.0.attn.q_proj.lora_B.weight",
            b.clone(),
        )
        .tensor("diffusion_model.unknown.lora_A.weight", a.clone())
        .tensor("diffusion_model.unknown.lora_B.weight", b.clone());
        l.write(&peft).unwrap();
        let kohya = dir.path().join("kohya.safetensors");
        let mut k = SafetensorsWriter::new();
        k.tensor("lora_unet_blocks_0_attn_q_proj.lora_down.weight", a.clone())
            .tensor("lora_unet_blocks_0_attn_q_proj.lora_up.weight", b.clone())
            .tensor(
                "lora_unet_blocks_0_attn_q_proj.alpha",
                Tensor::new(&[1f32], &Device::Cpu).unwrap(),
            );
        k.write(&kohya).unwrap();

        let base: Arc<dyn WeightSource> = Arc::new(
            SafetensorsWeights::open(&model)
                .unwrap()
                .with_prefix("model.diffusion_model."),
        );
        let src = LoraSource::new(
            base,
            &[LoraSpec::new(&peft, 0.5), LoraSpec::new(&kohya, 2.0)],
        )
        .unwrap();
        assert_eq!(src.patched(), 1);
        let got = src
            .tensor("blocks.0.attn.q_proj.weight", &Device::Cpu)
            .unwrap();
        let wb = w
            .to_dtype(DType::BF16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let delta = b.matmul(&a).unwrap();
        // PEFT: 0.5 * (rank/rank); kohya: 2.0 * alpha 1 / rank 2.
        let want = (wb + (delta * 1.5).unwrap()).unwrap();
        assert!(rel_l2(&got, &want) < 1e-6);
        assert_eq!(
            src.meta("blocks.0.attn.q_proj.weight").unwrap().dtype,
            "F32"
        );
        let o = src.tensor("blocks.0.other.weight", &Device::Cpu).unwrap();
        assert_eq!(rel_l2(&o, &other), 0.0);

        let none = dir.path().join("none.safetensors");
        let mut n = SafetensorsWriter::new();
        n.tensor("x.lora_A.weight", a.clone())
            .tensor("x.lora_B.weight", b);
        n.write(&none).unwrap();
        let base: Arc<dyn WeightSource> = Arc::new(SafetensorsWeights::open(&model).unwrap());
        assert!(LoraSource::new(base, &[LoraSpec::new(&none, 1.0)]).is_err());
    }
}
