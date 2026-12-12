//! Unmerged LoRA for the MOSS-Image DiT: `y += strength * alpha / rank * up(down(x))` beside
//! each targeted (quantized) linear, so the base weights stay untouched.
//!
//! [`MossLoras`] reads LoRA files (kohya `lora_down`/`lora_up`/`alpha`, also as
//! `lora_unet_<target with underscores>`, or PEFT `lora_A`/`lora_B`, with an optional
//! `diffusion_model.` / `model.diffusion_model.` / `transformer.` prefix) and keeps the updates
//! by target: `layers.N.proj.{q,k,v,qkv,o,ffn_up_gate,ffn_down}`, `text_embedder.proj` and
//! `text_embedder.blocks.N.{qkv,proj,ffn_gate,ffn_up,ffn_down}`. Several files stack. A file
//! matching no target is an error; its keys that match nothing are logged.
//!
//! [`SideLinear`] is the side path of one model linear: the down projections of every update
//! that lands on it (several LoRAs, and on the fused `proj.qkv` the q/k/v updates, which apply
//! to the row slices `[0, d)`, `[d, 2d)`, `[2d, 3d)` as in ComfyUI's `lora.py`) are stacked
//! into one matrix, so the side path costs one down GEMM per input.

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{D, DType, Device, Tensor};
use semantic_image_core::config::moss::MossConfig;

use crate::lora::LoraSpec;
use crate::weights::{SafetensorsWeights, WeightSource};
use crate::{Error, Result};

const PREFIXES: [&str; 4] = [
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "",
];

/// One update: the keys of `A` `[r, in]` and `B` `[out, r]` in its file (read when a side
/// path is built), and `strength * alpha / r`.
#[derive(Clone)]
struct LoraUpdate {
    file: Arc<SafetensorsWeights>,
    down: String,
    up: String,
    scale: f32,
}

impl LoraUpdate {
    /// The factor `name` as f32 on `device`: F32/F16 data goes from the file mapping straight
    /// to the device and is converted there (no host-side conversion pass); BF16 converts on
    /// the host.
    fn read(&self, name: &str, device: &Device) -> Result<Tensor> {
        let meta = self
            .file
            .meta(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let dtype = match meta.dtype.as_str() {
            "F32" => DType::F32,
            "F16" => DType::F16,
            _ => {
                return Ok(self
                    .file
                    .tensor_as(name, DType::F32, &Device::Cpu)?
                    .to_device(device)?);
            }
        };
        let bytes = self.file.raw_bytes(name)?;
        Ok(Tensor::from_raw_buffer(bytes, dtype, &meta.shape, device)?.to_dtype(DType::F32)?)
    }
}

/// The updates of one or more LoRA files, by target.
#[derive(Clone, Default)]
pub struct MossLoras {
    updates: HashMap<String, Vec<LoraUpdate>>,
}

/// `(out, in)` of every LoRA target of a model with this config.
fn target_shapes(cfg: &MossConfig) -> HashMap<String, (usize, usize)> {
    let (d, f) = (cfg.dim, cfg.ffn_dim);
    let mut out = HashMap::new();
    for i in 0..cfg.num_layers {
        let p = format!("layers.{i}.proj");
        for (n, s) in [
            ("q", (d, d)),
            ("k", (d, d)),
            ("v", (d, d)),
            ("qkv", (3 * d, d)),
            ("o", (d, d)),
            ("ffn_up_gate", (2 * f, d)),
            ("ffn_down", (d, f)),
        ] {
            out.insert(format!("{p}.{n}"), s);
        }
    }
    out.insert("text_embedder.proj".into(), (d, cfg.text_dim));
    for i in 0..cfg.text_blocks {
        let p = format!("text_embedder.blocks.{i}");
        for (n, s) in [
            ("qkv", (3 * d, d)),
            ("proj", (d, d)),
            ("ffn_gate", (f, d)),
            ("ffn_up", (f, d)),
            ("ffn_down", (d, f)),
        ] {
            out.insert(format!("{p}.{n}"), s);
        }
    }
    out
}

impl MossLoras {
    /// Reads the files of `specs` for a model with config `cfg`.
    pub fn load(specs: &[LoraSpec], cfg: &MossConfig) -> Result<Self> {
        let shapes = target_shapes(cfg);
        let kohya: HashMap<String, &String> =
            shapes.keys().map(|t| (t.replace('.', "_"), t)).collect();
        let mut updates: HashMap<String, Vec<LoraUpdate>> = HashMap::new();
        for spec in specs {
            let path = &spec.path;
            let err = |m: String| Error::config(format!("LoRA {}: {m}", path.display()));
            let src = Arc::new(SafetensorsWeights::open(path)?);
            let mut keys: Vec<String> = src.list().into_iter().map(|m| m.name).collect();
            keys.sort();
            let (mut matched, mut unmatched) = (0, Vec::new());
            for key in &keys {
                let Some((stem, up)) = crate::dit::lora::split_down_key(key) else {
                    continue;
                };
                let target = PREFIXES
                    .iter()
                    .find_map(|p| stem.strip_prefix(p).filter(|t| shapes.contains_key(*t)))
                    .map(str::to_string)
                    .or_else(|| {
                        let k = stem.strip_prefix("lora_unet_")?;
                        kohya.get(k).map(|t| t.to_string())
                    });
                let Some(target) = target else {
                    unmatched.push(key.clone());
                    continue;
                };
                if !src.contains(&up) {
                    return Err(err(format!("{key} has no {up}")));
                }
                let (out, inp) = shapes[&target];
                let a = src.meta(key).map(|m| m.shape).unwrap_or_default();
                let b = src.meta(&up).map(|m| m.shape).unwrap_or_default();
                let rank = a.first().copied().unwrap_or(0);
                if rank == 0 || a != [rank, inp] || b != [out, rank] {
                    return Err(err(format!(
                        "{key} {a:?} / {up} {b:?} do not fit {target} [{out}, {inp}]"
                    )));
                }
                let alpha_key = format!("{stem}.alpha");
                let alpha = match src.contains(&alpha_key) {
                    true => src
                        .tensor_as(&alpha_key, DType::F32, &Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f32>()?[0],
                    false => rank as f32,
                };
                updates.entry(target).or_default().push(LoraUpdate {
                    file: src.clone(),
                    down: key.clone(),
                    up,
                    scale: spec.strength * alpha / rank as f32,
                });
                matched += 1;
            }
            if matched == 0 {
                return Err(err("matches no projection of the MOSS-Image DiT".into()));
            }
            if !unmatched.is_empty() {
                tracing::warn!(
                    "LoRA {}: {} updates match no supported projection (e.g. {}); ignored",
                    path.display(),
                    unmatched.len(),
                    unmatched[0]
                );
            }
            tracing::info!(
                "LoRA {} at {}: {matched} projections",
                path.display(),
                spec.strength
            );
        }
        Ok(Self { updates })
    }

    /// Whether there are no updates.
    /// The largest rank of any update targeting a DiT block (`layers.*`), 0 without one.
    pub fn max_block_rank(&self) -> usize {
        self.updates
            .iter()
            .filter(|(t, _)| t.starts_with("layers."))
            .flat_map(|(_, us)| us)
            .filter_map(|u| u.file.meta(&u.down).and_then(|m| m.shape.first().copied()))
            .max()
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.updates.is_empty()
    }

    /// Keeps only the targets for which `keep` holds.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.updates.retain(|t, _| keep(t));
    }

    /// The side path of the linear whose output rows are the targets `parts` stacked:
    /// `(target, first row)`. `None` if no update lands on it.
    pub fn side(
        &self,
        parts: &[(&str, usize)],
        dtype: DType,
        device: &Device,
    ) -> Result<Option<SideLinear>> {
        let mut downs = Vec::new();
        let mut ups = Vec::new();
        let mut col = 0;
        for &(target, start) in parts {
            for u in self.updates.get(target).into_iter().flatten() {
                let a = u.read(&u.down, device)?.to_dtype(dtype)?;
                let rank = a.dim(0)?;
                downs.push(a);
                let b = (u.read(&u.up, device)? * u.scale as f64)?.to_dtype(dtype)?;
                ups.push(UpPart {
                    start,
                    rows: b.dim(0)?,
                    col,
                    rank,
                    b,
                });
                col += rank;
            }
        }
        if downs.is_empty() {
            return Ok(None);
        }
        let a = match downs.len() {
            1 => downs.pop().expect("one"),
            _ => Tensor::cat(&downs, 0)?,
        };
        Ok(Some(SideLinear { a, ups }))
    }
}

/// One update's up projection within a [`SideLinear`].
#[derive(Debug, Clone)]
struct UpPart {
    /// Output rows `start..start + rows` of the model linear.
    start: usize,
    rows: usize,
    /// Its columns `col..col + rank` of the stacked down output.
    col: usize,
    rank: usize,
    /// `[rows, rank]`, scale folded in.
    b: Tensor,
}

/// The LoRA side path of one model linear (see the module docs).
#[derive(Debug, Clone)]
pub struct SideLinear {
    /// The stacked down projections `[R, in]`.
    a: Tensor,
    ups: Vec<UpPart>,
}

impl SideLinear {
    /// `x A^T`: `[.., R]` in the side path's dtype.
    pub fn down(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_dtype(self.a.dtype())?;
        Ok(x.broadcast_matmul(&self.a.t()?)?)
    }

    /// The update of output rows `start..start + rows` from `u = down(x)`: `[.., rows]`, or
    /// `None` if no update reaches them.
    pub fn up_rows(&self, u: &Tensor, start: usize, rows: usize) -> Result<Option<Tensor>> {
        let end = start + rows;
        let mut acc: Option<Tensor> = None;
        for p in &self.ups {
            let (lo, hi) = (start.max(p.start), end.min(p.start + p.rows));
            if lo >= hi {
                continue;
            }
            let uc = u.narrow(D::Minus1, p.col, p.rank)?.contiguous()?;
            let b = p.b.narrow(0, lo - p.start, hi - lo)?;
            let mut part = uc.broadcast_matmul(&b.t()?)?;
            if lo > start || hi < end {
                part = part.pad_with_zeros(D::Minus1, lo - start, end - hi)?;
            }
            acc = Some(match acc {
                Some(a) => (a + part)?,
                None => part,
            });
        }
        Ok(acc)
    }

    /// `y + update(rows start..start + rows)` in `y`'s dtype, `u` from [`Self::down`].
    pub fn add_rows(&self, y: Tensor, u: &Tensor, start: usize, rows: usize) -> Result<Tensor> {
        match self.up_rows(u, start, rows)? {
            Some(d) => {
                let d = d.to_dtype(y.dtype())?;
                Ok((y + d)?)
            }
            None => Ok(y),
        }
    }

    /// `y + update(x)` over all rows of `y`.
    pub fn add(&self, x: &Tensor, y: Tensor) -> Result<Tensor> {
        let rows = y.dim(D::Minus1)?;
        let u = self.down(x)?;
        self.add_rows(y, &u, 0, rows)
    }

    /// The weight update `B A` of output rows `start..start + rows`: `[rows, in]` in the side
    /// path's dtype, or `None` if no update reaches them (for merging into the weights).
    pub fn weight_delta(&self, start: usize, rows: usize) -> Result<Option<Tensor>> {
        let end = start + rows;
        let mut acc: Option<Tensor> = None;
        for p in &self.ups {
            let (lo, hi) = (start.max(p.start), end.min(p.start + p.rows));
            if lo >= hi {
                continue;
            }
            let b = p.b.narrow(0, lo - p.start, hi - lo)?;
            let a = self.a.narrow(0, p.col, p.rank)?;
            let mut part = b.matmul(&a)?;
            if lo > start || hi < end {
                part = part.pad_with_zeros(0, lo - start, end - hi)?;
            }
            acc = Some(match acc {
                Some(a) => (a + part)?,
                None => part,
            });
        }
        Ok(acc)
    }

    /// `[rows, in]` zeros in the side path's dtype and device.
    pub fn zero_rows(&self, rows: usize) -> Result<Tensor> {
        Ok(Tensor::zeros(
            (rows, self.a.dim(1)?),
            self.a.dtype(),
            self.a.device(),
        )?)
    }

    /// The model linear's input dim.
    pub fn in_dim(&self) -> Result<usize> {
        Ok(self.a.dim(1)?)
    }

    /// Bytes of the factors.
    pub fn bytes(&self) -> usize {
        let n = self.a.elem_count() + self.ups.iter().map(|p| p.b.elem_count()).sum::<usize>();
        n * self.a.dtype().size_in_bytes()
    }
}

/// `y + side(x)` if there is a side path.
pub fn add_side(side: &Option<SideLinear>, x: &Tensor, y: Tensor) -> Result<Tensor> {
    match side {
        Some(s) => s.add(x, y),
        None => Ok(y),
    }
}
