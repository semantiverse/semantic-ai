//! Unmerged LoRA for the Krea 2 DiT: `y = x W^T + strength * (alpha / rank) * (x A^T) B^T`,
//! computed beside the (quantized) base projection, so the base weights stay untouched and an
//! adapter can be attached or removed without reloading the model.
//!
//! [`Krea2Lora`] reads a PEFT/kohya-style safetensors file and maps every update onto the
//! DiT's projections in all three namespaces: `blocks.{i}`, `txtfusion.layerwise_blocks.{i}`
//! and `txtfusion.refiner_blocks.{i}`, targets `attn.{gate,wq,wk,wv,wo}` and
//! `mlp.{gate,up,down}`. Updates that match no projection, duplicates and shape mismatches are
//! errors. The model applies the same row permutations and fusions to `B` as to its weights
//! (see [`LoraDelta`]).

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use crate::weights::{SafetensorsWeights, WeightSource};
use crate::{Error, Result};

/// Key prefixes of LoRA files for the diffusion model.
const PREFIXES: [&str; 4] = [
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "",
];

/// The projections an update may target, relative to a block.
const TARGETS: [&str; 8] = [
    "attn.gate",
    "attn.wq",
    "attn.wk",
    "attn.wv",
    "attn.wo",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
];

/// One low-rank update: `A` `[r, in]`, `B` `[out, r]` (f32, CPU) and its `alpha`.
#[derive(Debug, Clone)]
pub struct LoraPair {
    pub a: Tensor,
    pub b: Tensor,
    pub alpha: f32,
}

impl LoraPair {
    pub fn rank(&self) -> usize {
        self.a.dim(0).unwrap_or(1)
    }
}

/// A LoRA file for the Krea 2 DiT, parsed and validated against the model's projection
/// shapes, keyed by target (`blocks.3.attn.wq`, `txtfusion.refiner_blocks.1.mlp.down`).
#[derive(Debug, Clone)]
pub struct Krea2Lora {
    pub pairs: HashMap<String, LoraPair>,
    /// A label for logs and cache keys (the file name).
    pub name: String,
    /// The number of updates in the file (also after [`Self::only_txtfusion`]).
    pub updates: usize,
}

impl Krea2Lora {
    /// Reads `path`. `alpha` overrides the file's per-target `.alpha` tensors; without both,
    /// `alpha = rank` (PEFT's default, e.g. ReID's rank 32 / alpha 32).
    /// `shape_of(target)` gives the model's `[out, in]` of a target, or `None` if the model has
    /// no such projection.
    pub fn load(
        path: impl AsRef<Path>,
        alpha: Option<f32>,
        shape_of: &dyn Fn(&str) -> Option<(usize, usize)>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let src = SafetensorsWeights::open(path)?;
        let err = |m: String| Error::config(format!("LoRA {}: {m}", path.display()));
        let mut pairs = HashMap::new();
        let mut keys: Vec<String> = src.list().into_iter().map(|m| m.name).collect();
        keys.sort();
        let mut used = std::collections::HashSet::new();
        for key in &keys {
            let Some((stem, up)) = split_down_key(key) else {
                continue;
            };
            let target = PREFIXES
                .iter()
                .find_map(|p| stem.strip_prefix(p).filter(|t| shape_of(t).is_some()))
                .ok_or_else(|| err(format!("{key} matches no projection of the model")))?
                .to_string();
            if !src.contains(&up) {
                return Err(err(format!("{key} has no {up}")));
            }
            let (out, inp) = shape_of(&target).expect("checked above");
            let a = src.tensor_as(key, DType::F32, &Device::Cpu)?;
            let b = src.tensor_as(&up, DType::F32, &Device::Cpu)?;
            let rank = a.dim(0)?;
            if a.dims() != [rank, inp] || b.dims() != [out, rank] {
                return Err(err(format!(
                    "{key} {:?} / {up} {:?} do not fit {target} [{out}, {inp}]",
                    a.dims(),
                    b.dims()
                )));
            }
            let alpha_key = format!("{stem}.alpha");
            let alpha = match (alpha, src.contains(&alpha_key)) {
                (Some(a), _) => a,
                (None, true) => src
                    .tensor_as(&alpha_key, DType::F32, &Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?[0],
                (None, false) => rank as f32,
            };
            if pairs
                .insert(target.clone(), LoraPair { a, b, alpha })
                .is_some()
            {
                return Err(err(format!("duplicate updates for {target}")));
            }
            used.insert(key.clone());
            used.insert(up);
            used.insert(alpha_key);
        }
        let unused: Vec<&String> = keys.iter().filter(|k| !used.contains(*k)).collect();
        if !unused.is_empty() {
            return Err(err(format!(
                "{} tensors are not LoRA updates of the model (e.g. {})",
                unused.len(),
                unused[0]
            )));
        }
        if pairs.is_empty() {
            return Err(err("no LoRA updates".into()));
        }
        Ok(Self {
            updates: pairs.len(),
            pairs,
            name: path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        })
    }

    /// Only the text-fusion updates (the ones the model still needs after attaching the
    /// adapter to its resident blocks: text fusion is loaded on demand).
    pub fn only_txtfusion(&self) -> Self {
        Self {
            pairs: self
                .pairs
                .iter()
                .filter(|(k, _)| k.starts_with("txtfusion."))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            name: self.name.clone(),
            updates: self.updates,
        }
    }

    /// The update of `target`, if any.
    pub fn pair(&self, target: &str) -> Option<&LoraPair> {
        self.pairs.get(target)
    }
}

/// The projection names an update may target in a model with `layers` blocks and the given
/// text-fusion block counts.
pub fn targets(layers: usize, layerwise: usize, refiner: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut add = |prefix: String| {
        for t in TARGETS {
            out.push(format!("{prefix}.{t}"));
        }
    };
    for i in 0..layers {
        add(format!("blocks.{i}"));
    }
    for i in 0..layerwise {
        add(format!("txtfusion.layerwise_blocks.{i}"));
    }
    for i in 0..refiner {
        add(format!("txtfusion.refiner_blocks.{i}"));
    }
    out
}

/// `(stem, up key)` of a LoRA down-projection key.
pub(crate) fn split_down_key(name: &str) -> Option<(&str, String)> {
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

/// The low-rank side path of one projection: `delta = (x A^T) B^T` with `A` `[r, in]` and `B`
/// `[out, r]` in the projection's stored row order, the scale `strength * alpha / rank` folded
/// into `B`. Fused projections (the MLP's gate/up) keep one delta per part.
#[derive(Debug, Clone)]
pub struct LoraDelta {
    a: Tensor,
    b: Tensor,
}

impl LoraDelta {
    /// The update of `pair` (if any) with the stored rows permuted by `perm` (new row `i` is
    /// old row `perm[i]`), in `dtype` on `device`.
    pub fn build(
        pair: Option<&LoraPair>,
        perm: Option<&[usize]>,
        strength: f32,
        dtype: DType,
        device: &Device,
    ) -> Result<Option<Self>> {
        let Some(p) = pair else {
            return Ok(None);
        };
        let scale = (strength * p.alpha / p.rank() as f32) as f64;
        let b = (&p.b * scale)?;
        let b = match perm {
            Some(perm) => {
                let idx: Vec<u32> = perm.iter().map(|&i| i as u32).collect();
                b.index_select(&Tensor::new(idx, &Device::Cpu)?, 0)?
            }
            None => b,
        };
        Ok(Some(Self {
            a: p.a.to_dtype(dtype)?.to_device(device)?,
            b: b.to_dtype(dtype)?.to_device(device)?,
        }))
    }

    /// `x A^T` for `x` `[.., in]`: `[.., r]` in the update's dtype.
    pub fn down(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_dtype(self.a.dtype())?;
        Ok(x.broadcast_matmul(&self.a.t()?)?)
    }

    /// `u B[rows]^T` for `u = down(x)`: the update of output rows `start..start + rows`.
    pub fn up_rows(&self, u: &Tensor, start: usize, rows: usize) -> Result<Tensor> {
        Ok(u.broadcast_matmul(&self.b.narrow(0, start, rows)?.t()?)?)
    }

    /// `y + (x A^T) B^T`, in `y`'s dtype.
    pub fn add(&self, x: &Tensor, y: &Tensor) -> Result<Tensor> {
        let out = self.b.dim(0)?;
        let d = self.up_rows(&self.down(x)?, 0, out)?;
        Ok((y + d.to_dtype(y.dtype())?)?)
    }

    /// Bytes of `A` and `B`.
    pub fn bytes(&self) -> usize {
        (self.a.elem_count() + self.b.elem_count()) * self.a.dtype().size_in_bytes()
    }
}

/// Adds an optional update to a projection's output.
pub fn add_opt(delta: &Option<LoraDelta>, x: &Tensor, y: Tensor) -> Result<Tensor> {
    match delta {
        Some(d) => d.add(x, &y),
        None => Ok(y),
    }
}
