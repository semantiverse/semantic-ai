//! The Qwen3-VL vision tower (`Qwen3VLVisionModel`): images to the merged features that
//! replace the `<|image_pad|>` embeddings of the text tower, plus the three DeepStack features
//! added after its first decoder layers.
//!
//! Sources: transformers `models/qwen3_vl/modeling_qwen3_vl.py`, ComfyUI
//! `comfy/text_encoders/qwen35.py` (`Qwen35VisionModel`) and `qwen_vl.py` (preprocessing).
//!
//! Per image (one still frame):
//! 1. Resize to multiples of 32 (`smart_resize`, bilinear, Comfy's `process_qwen2vl_images`),
//!    scale to `[-1, 1]`, cut 16×16 patches in merge-cell-major order (2×2 cells of patches,
//!    cells row-major).
//! 2. Patch embedding: the Conv3d over the duplicated frame, folded into one linear layer on
//!    the single frame (`W[:, :, 0] + W[:, :, 1]`; the bias once).
//! 3. Learned 48×48 position table, bilinearly interpolated (align corners) to the grid.
//! 4. 24 pre-norm blocks (LayerNorm, bidirectional attention with 2D rotary positions over the
//!    patch row/column, tanh-GELU MLP).
//! 5. DeepStack mergers after blocks 5, 11, 17 (2×2 cells → LayerNorm(4096) → MLP) and the
//!    main merger after the last block (LayerNorm(1024) → 2×2 cells → MLP), exact GELU.
//!
//! Weights load from the llama.cpp projector GGUF (`v.*`, `mm.*`, `v.deepstack.*`) or Hugging
//! Face / ComfyUI safetensors (`model.visual.*`, also inside `qwen3vl_4b_*.safetensors`).

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use semantic_image_core::image_io::RgbImage;

use crate::attention::attention;
use crate::reference::{VisionFeatures, VisionPixels};
use crate::weights::{GgufWeights, SafetensorsWeights, WeightSource};
use crate::{Error, Result};

/// Qwen3-VL vision hyperparameters (derived from the weights).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub patch: usize,
    pub merge: usize,
    /// Side of the learned square position table (48 for 2304 positions).
    pub pos_side: usize,
    /// Width of the merged features (the text tower's hidden size).
    pub out_hidden: usize,
    /// Blocks after which the DeepStack mergers run, in merger order.
    pub deepstack: Vec<usize>,
    pub ln_eps: f64,
    pub rope_theta: f32,
}

/// Options for [`Qwen3VisionTower::load`].
#[derive(Debug, Clone)]
pub struct VisionLoadOptions {
    /// Weight storage dtype on the device: F32 (default; ~1.7 GB) or F16 (~0.83 GB; each GEMM
    /// upcasts its weight to f32, so compute stays f32). See [`Self::for_device`].
    pub dtype: DType,
    /// Attention heads; not derivable from the weights (16 for Qwen3-VL).
    pub heads: usize,
    /// The blocks after which the DeepStack mergers run, for Hugging Face names (GGUF files
    /// name them); `[5, 11, 17]` (Qwen3-VL 2B/4B) if `None`.
    pub deepstack: Option<Vec<usize>>,
}

impl VisionLoadOptions {
    /// F16 weights on Metal (~0.83 GB resident; upcast per GEMM, f32 compute), F32 elsewhere.
    pub fn for_device(device: &Device) -> Self {
        Self {
            dtype: match device.is_metal() {
                true => DType::F16,
                false => DType::F32,
            },
            ..Default::default()
        }
    }
}

impl Default for VisionLoadOptions {
    fn default() -> Self {
        Self {
            dtype: DType::F32,
            heads: 16,
            deepstack: None,
        }
    }
}

/// How a file names the vision tower's tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionNaming {
    /// llama.cpp `mmproj` GGUF.
    Gguf,
    /// Hugging Face / ComfyUI, e.g. prefix `model.visual.`.
    Hf { prefix: String },
}

#[derive(Debug, Clone, Copy)]
enum T {
    PatchW,
    PatchB,
    Pos,
    Ln1(usize),
    Ln2(usize),
    Qkv(usize),
    Proj(usize),
    Fc1(usize),
    Fc2(usize),
    MergerNorm,
    MergerFc1,
    MergerFc2,
    /// DeepStack merger `i` (0-based) after block `layer`.
    DsNorm(usize, usize),
    DsFc1(usize, usize),
    DsFc2(usize, usize),
}

impl VisionNaming {
    pub fn detect(src: &dyn WeightSource) -> Result<Self> {
        if src.contains("v.patch_embd.weight") && src.contains("v.position_embd.weight") {
            return Ok(Self::Gguf);
        }
        src.list()
            .into_iter()
            .find_map(|m| {
                m.name
                    .strip_suffix("patch_embed.proj.weight")
                    .filter(|p| p.ends_with("visual.") || p.is_empty())
                    .map(str::to_string)
            })
            .map(|prefix| Self::Hf { prefix })
            .ok_or_else(|| Error::config("no Qwen3-VL vision tower in the weights"))
    }

    /// The tensor name (linear and norm layers without `.weight` / `.bias`).
    fn name(&self, t: T) -> String {
        match self {
            Self::Gguf => match t {
                T::PatchW => "v.patch_embd.weight".into(),
                T::PatchB => "v.patch_embd.bias".into(),
                T::Pos => "v.position_embd.weight".into(),
                T::Ln1(i) => format!("v.blk.{i}.ln1"),
                T::Ln2(i) => format!("v.blk.{i}.ln2"),
                T::Qkv(i) => format!("v.blk.{i}.attn_qkv"),
                T::Proj(i) => format!("v.blk.{i}.attn_out"),
                T::Fc1(i) => format!("v.blk.{i}.ffn_up"),
                T::Fc2(i) => format!("v.blk.{i}.ffn_down"),
                T::MergerNorm => "v.post_ln".into(),
                T::MergerFc1 => "mm.0".into(),
                T::MergerFc2 => "mm.2".into(),
                T::DsNorm(_, l) => format!("v.deepstack.{l}.norm"),
                T::DsFc1(_, l) => format!("v.deepstack.{l}.fc1"),
                T::DsFc2(_, l) => format!("v.deepstack.{l}.fc2"),
            },
            Self::Hf { prefix: p } => match t {
                T::PatchW => format!("{p}patch_embed.proj.weight"),
                T::PatchB => format!("{p}patch_embed.proj.bias"),
                T::Pos => format!("{p}pos_embed.weight"),
                T::Ln1(i) => format!("{p}blocks.{i}.norm1"),
                T::Ln2(i) => format!("{p}blocks.{i}.norm2"),
                T::Qkv(i) => format!("{p}blocks.{i}.attn.qkv"),
                T::Proj(i) => format!("{p}blocks.{i}.attn.proj"),
                T::Fc1(i) => format!("{p}blocks.{i}.mlp.linear_fc1"),
                T::Fc2(i) => format!("{p}blocks.{i}.mlp.linear_fc2"),
                T::MergerNorm => format!("{p}merger.norm"),
                T::MergerFc1 => format!("{p}merger.linear_fc1"),
                T::MergerFc2 => format!("{p}merger.linear_fc2"),
                T::DsNorm(i, _) => format!("{p}deepstack_merger_list.{i}.norm"),
                T::DsFc1(i, _) => format!("{p}deepstack_merger_list.{i}.linear_fc1"),
                T::DsFc2(i, _) => format!("{p}deepstack_merger_list.{i}.linear_fc2"),
            },
        }
    }

    /// The configuration from tensor shapes. GGUF files list the DeepStack layers by name;
    /// Hugging Face files only by index, so `[5, 11, 17]` (Qwen3-VL 2B/4B) is assumed unless
    /// `deepstack` is given.
    pub fn config(
        &self,
        src: &dyn WeightSource,
        heads: usize,
        deepstack: Option<Vec<usize>>,
    ) -> Result<VisionConfig> {
        let shape = |t: T, suffix: &str| -> Result<Vec<usize>> {
            let name = match t {
                T::PatchW | T::Pos => self.name(t),
                _ => format!("{}{suffix}", self.name(t)),
            };
            src.meta(&name)
                .map(|m| m.shape)
                .ok_or(Error::MissingTensor(name))
        };
        let patch = shape(T::PatchW, "")?;
        let (hidden, patch_size) = match patch.as_slice() {
            [h, 3, 2, p, q] | [h, 3, p, q] if p == q => (*h, *p),
            other => return Err(Error::config(format!("vision patch embed shape {other:?}"))),
        };
        let pos = shape(T::Pos, "")?;
        let pos_side = (pos[0] as f64).sqrt().round() as usize;
        if pos.len() != 2 || pos[1] != hidden || pos_side * pos_side != pos[0] {
            return Err(Error::config(format!(
                "vision position table shape {pos:?}"
            )));
        }
        let fc1 = shape(T::Fc1(0), ".weight")?;
        let merger_fc1 = shape(T::MergerFc1, ".weight")?;
        let merger_fc2 = shape(T::MergerFc2, ".weight")?;
        let merge_dim = merger_fc1[1];
        let merge = ((merge_dim / hidden) as f64).sqrt().round() as usize;
        if merge * merge * hidden != merge_dim || heads == 0 || hidden % heads != 0 {
            return Err(Error::config(format!("vision merger input {merge_dim}")));
        }
        let layers = (0..)
            .take_while(|&i| src.contains(&format!("{}.weight", self.name(T::Qkv(i)))))
            .count();
        let deepstack = match self {
            Self::Gguf => (0..layers)
                .filter(|&l| src.contains(&format!("v.deepstack.{l}.fc1.weight")))
                .collect(),
            Self::Hf { .. } => {
                let n = (0..)
                    .take_while(|&i| src.contains(&format!("{}.weight", self.name(T::DsFc1(i, 0)))))
                    .count();
                match deepstack {
                    Some(d) if d.len() == n => d,
                    Some(d) => {
                        return Err(Error::config(format!(
                            "{n} DeepStack mergers, {} layers given",
                            d.len()
                        )));
                    }
                    None if n == 3 => vec![5, 11, 17],
                    None if n == 0 => vec![],
                    None => {
                        return Err(Error::config(format!(
                            "{n} DeepStack mergers: pass their layers"
                        )));
                    }
                }
            }
        };
        Ok(VisionConfig {
            hidden,
            heads,
            layers,
            intermediate: fc1[0],
            patch: patch_size,
            merge,
            pos_side,
            out_hidden: merger_fc2[0],
            deepstack,
            ln_eps: 1e-6,
            rope_theta: 10_000.0,
        })
    }
}

/// One image prepared for the vision tower: patches of the (single) frame.
#[derive(Debug, Clone)]
pub struct VisionInput {
    /// Grid in patches (rows, columns), both multiples of the merge size.
    pub grid_h: usize,
    pub grid_w: usize,
    /// `[grid_h * grid_w, 3 * patch * patch]` values in `[-1, 1]`, patches in merge-cell-major
    /// order, each flattened as (channel, row, column).
    pub patches: Vec<f32>,
}

/// The Qwen2-VL processor's target size (Comfy `smart_resize`): multiples of `factor`, area
/// within `[min_pixels, max_pixels]`. Rounds half to even like Python's `round`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let f = factor as f64;
    let round = |v: f64| v.round_ties_even();
    let mut h = (round(height as f64 / f) * f) as usize;
    let mut w = (round(width as f64 / f) * f) as usize;
    let (hf, wf) = (height as f64, width as f64);
    if h * w > max_pixels {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        h = factor.max(((hf / beta / f).floor() * f) as usize);
        w = factor.max(((wf / beta / f).floor() * f) as usize);
    } else if h * w < min_pixels {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        h = ((hf * beta / f).ceil() * f) as usize;
        w = ((wf * beta / f).ceil() * f) as usize;
    }
    (h, w)
}

/// ComfyUI's `process_qwen2vl_images` bounds.
pub const MIN_PIXELS: usize = 3136;
pub const MAX_PIXELS: usize = 12_845_056;

impl VisionInput {
    /// Prepares an RGB image like ComfyUI's Qwen3-VL path: [`smart_resize`] to multiples of
    /// `patch * merge` (32), bilinear resampling (`F.interpolate`, `align_corners=False`, no
    /// antialiasing) of the `[0, 1]` image, `(x - 0.5) / 0.5`, patches.
    pub fn from_rgb(image: &RgbImage, patch: usize, merge: usize) -> Result<Self> {
        let (w, h) = (image.width as usize, image.height as usize);
        if w == 0 || h == 0 {
            return Err(Error::invalid_input("empty image"));
        }
        let (th, tw) = smart_resize(h, w, patch * merge, MIN_PIXELS, MAX_PIXELS);
        let chw = image.to_chw_f32();
        let resized = resize_bilinear(&chw, h, w, th, tw);
        let pixels: Vec<f32> = resized.iter().map(|v| (v - 0.5) / 0.5).collect();
        Self::from_pixels(&pixels, th, tw, patch, merge)
    }

    /// Patches from `[3, h, w]` pixels already sized and normalized.
    pub fn from_pixels(
        chw: &[f32],
        h: usize,
        w: usize,
        patch: usize,
        merge: usize,
    ) -> Result<Self> {
        let cell = patch * merge;
        if chw.len() != 3 * h * w
            || !h.is_multiple_of(cell)
            || !w.is_multiple_of(cell)
            || h == 0
            || w == 0
        {
            return Err(Error::invalid_input(format!(
                "vision input {h}x{w} must be a non-empty multiple of {cell}"
            )));
        }
        let (gh, gw) = (h / patch, w / patch);
        let mut patches = Vec::with_capacity(chw.len());
        for cy in 0..gh / merge {
            for cx in 0..gw / merge {
                for iy in 0..merge {
                    for ix in 0..merge {
                        let (py, px) = ((cy * merge + iy) * patch, (cx * merge + ix) * patch);
                        for c in 0..3 {
                            for y in 0..patch {
                                let row = c * h * w + (py + y) * w + px;
                                patches.extend_from_slice(&chw[row..row + patch]);
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            grid_h: gh,
            grid_w: gw,
            patches,
        })
    }
}

/// `F.interpolate(mode="bilinear", align_corners=False)` of `[C, h, w]`, no antialiasing.
fn resize_bilinear(chw: &[f32], h: usize, w: usize, th: usize, tw: usize) -> Vec<f32> {
    let coords = |out: usize, inp: usize| -> Vec<(usize, usize, f32)> {
        let scale = inp as f32 / out as f32;
        (0..out)
            .map(|o| {
                let src = ((o as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (src.floor() as usize).min(inp - 1);
                let i1 = (i0 + 1).min(inp - 1);
                (i0, i1, src - i0 as f32)
            })
            .collect()
    };
    let (ys, xs) = (coords(th, h), coords(tw, w));
    let mut out = Vec::with_capacity(3 * th * tw);
    for c in 0..chw.len() / (h * w) {
        let plane = &chw[c * h * w..(c + 1) * h * w];
        for &(y0, y1, fy) in &ys {
            for &(x0, x1, fx) in &xs {
                let a = plane[y0 * w + x0] * (1.0 - fx) + plane[y0 * w + x1] * fx;
                let b = plane[y1 * w + x0] * (1.0 - fx) + plane[y1 * w + x1] * fx;
                out.push(a * (1.0 - fy) + b * fy);
            }
        }
    }
    out
}

struct LayerNorm {
    w: Tensor,
    b: Tensor,
}

impl LayerNorm {
    fn forward(&self, x: &Tensor, eps: f64) -> Result<Tensor> {
        Ok(candle_nn::ops::layer_norm(
            &x.contiguous()?,
            &self.w,
            &self.b,
            eps as f32,
        )?)
    }
}

/// Dense linear `x W^T + b` with the weight in the tower's dtype, f32 in and out.
struct Lin {
    w: Tensor,
    b: Tensor,
}

impl Lin {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Weights may be stored in f16 (from BF16 files: exact except underflow); the GEMM runs
        // in f32 on an upcast copy, as f16 activations cost ~5e-3 relative error at the output.
        let w = match self.w.dtype() {
            DType::F32 => self.w.clone(),
            _ => self.w.to_dtype(DType::F32)?,
        };
        Ok(x.matmul(&w.t()?)?.broadcast_add(&self.b)?)
    }
}

struct Block {
    ln1: LayerNorm,
    ln2: LayerNorm,
    qkv: Lin,
    proj: Lin,
    fc1: Lin,
    fc2: Lin,
}

struct Merger {
    norm: LayerNorm,
    fc1: Lin,
    fc2: Lin,
    /// Normalize the merged `merge² · hidden` vector (DeepStack) instead of each token.
    post_shuffle: bool,
}

/// The Qwen3-VL vision tower on one device. Drop it to free its memory.
pub struct Qwen3VisionTower {
    cfg: VisionConfig,
    /// Folded patch embedding `[hidden, 3 * patch²]` and bias.
    patch: Lin,
    /// The learned position table `[pos_side², hidden]` f32, on the CPU (interpolated there).
    pos: Vec<f32>,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack: Vec<Merger>,
    device: Device,
}

impl Qwen3VisionTower {
    /// Loads the tower from a projector GGUF or a safetensors file with `model.visual.*`.
    pub fn load(path: impl AsRef<Path>, opts: &VisionLoadOptions, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut std::fs::File::open(path)?, &mut magic)?;
        let src: Box<dyn WeightSource> = match &magic {
            b"GGUF" => Box::new(GgufWeights::open(path)?),
            _ => Box::new(SafetensorsWeights::open(path)?),
        };
        Self::from_source(src.as_ref(), opts, device)
    }

    pub fn from_source(
        src: &dyn WeightSource,
        opts: &VisionLoadOptions,
        device: &Device,
    ) -> Result<Self> {
        let naming = VisionNaming::detect(src)?;
        let cfg = naming.config(src, opts.heads, opts.deepstack.clone())?;
        tracing::debug!(?naming, ?cfg, "loading the Qwen3-VL vision tower");
        let cpu = Device::Cpu;
        let f32_cpu = |name: &str| src.tensor_as(name, DType::F32, &cpu);
        let up = |t: Tensor, dtype: DType| -> Result<Tensor> {
            Ok(t.to_dtype(dtype)?.to_device(device)?)
        };
        let lin = |t: T| -> Result<Lin> {
            let base = naming.name(t);
            Ok(Lin {
                w: up(f32_cpu(&format!("{base}.weight"))?, opts.dtype)?,
                b: up(f32_cpu(&format!("{base}.bias"))?, DType::F32)?,
            })
        };
        let ln = |t: T| -> Result<LayerNorm> {
            let base = naming.name(t);
            Ok(LayerNorm {
                w: up(f32_cpu(&format!("{base}.weight"))?, DType::F32)?,
                b: up(f32_cpu(&format!("{base}.bias"))?, DType::F32)?,
            })
        };

        // Patch embedding, folded over the two identical frames of a still image.
        let hidden = cfg.hidden;
        let pp = 3 * cfg.patch * cfg.patch;
        let w = match &naming {
            VisionNaming::Gguf => {
                let a = f32_cpu("v.patch_embd.weight")?.reshape((hidden, pp))?;
                let b = f32_cpu("v.patch_embd.weight.1")?.reshape((hidden, pp))?;
                (a + b)?
            }
            VisionNaming::Hf { .. } => {
                let w = f32_cpu(&naming.name(T::PatchW))?; // [hidden, 3, 2, p, p]
                let a = w.narrow(2, 0, 1)?.contiguous()?.reshape((hidden, pp))?;
                let b = w.narrow(2, 1, 1)?.contiguous()?.reshape((hidden, pp))?;
                (a + b)?
            }
        };
        let patch = Lin {
            w: up(w, opts.dtype)?,
            b: up(f32_cpu(&naming.name(T::PatchB))?, DType::F32)?,
        };
        let pos = f32_cpu(&naming.name(T::Pos))?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let blocks = (0..cfg.layers)
            .map(|i| {
                Ok(Block {
                    ln1: ln(T::Ln1(i))?,
                    ln2: ln(T::Ln2(i))?,
                    qkv: lin(T::Qkv(i))?,
                    proj: lin(T::Proj(i))?,
                    fc1: lin(T::Fc1(i))?,
                    fc2: lin(T::Fc2(i))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merger = Merger {
            norm: ln(T::MergerNorm)?,
            fc1: lin(T::MergerFc1)?,
            fc2: lin(T::MergerFc2)?,
            post_shuffle: false,
        };
        let deepstack = cfg
            .deepstack
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                Ok(Merger {
                    norm: ln(T::DsNorm(i, l))?,
                    fc1: lin(T::DsFc1(i, l))?,
                    fc2: lin(T::DsFc2(i, l))?,
                    post_shuffle: true,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg,
            patch,
            pos,
            blocks,
            merger,
            deepstack,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Prepares and encodes an RGB image (see [`VisionInput::from_rgb`]).
    pub fn encode_image(&self, image: &RgbImage) -> Result<VisionFeatures> {
        let input = VisionInput::from_rgb(image, self.cfg.patch, self.cfg.merge)?;
        self.encode(&input)
    }

    /// Encodes prepared patches.
    pub fn encode(&self, input: &VisionInput) -> Result<VisionFeatures> {
        let cfg = &self.cfg;
        let (gh, gw, m) = (input.grid_h, input.grid_w, cfg.merge);
        let n = gh * gw;
        let pp = 3 * cfg.patch * cfg.patch;
        if gh % m != 0 || gw % m != 0 || n == 0 || input.patches.len() != n * pp {
            return Err(Error::invalid_input(format!(
                "vision input: {} values for a {gh}x{gw} grid of {pp}",
                input.patches.len()
            )));
        }
        let dev = &self.device;
        let x = Tensor::from_slice(&input.patches, (n, pp), dev)?;
        let x = self.patch.forward(&x)?;
        let pos = Tensor::from_vec(self.interpolated_positions(gh, gw), (n, cfg.hidden), dev)?;
        let mut x = (x + pos)?;
        let (cos, sin) = self.rope_tables(gh, gw)?;

        let head_dim = cfg.hidden / cfg.heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut deepstack = Vec::with_capacity(self.deepstack.len());
        for (i, b) in self.blocks.iter().enumerate() {
            let h = b.ln1.forward(&x, cfg.ln_eps)?;
            let qkv = b.qkv.forward(&h)?.reshape((n, 3, cfg.heads, head_dim))?;
            let part = |j: usize| -> Result<Tensor> {
                Ok(qkv
                    .narrow(1, j, 1)?
                    .squeeze(1)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .unsqueeze(0)?)
            };
            let q = candle_nn::rotary_emb::rope(&part(0)?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&part(1)?, &cos, &sin)?;
            let v = part(2)?;
            let a = attention(&q, &k, &v, scale, false)?
                .squeeze(0)?
                .transpose(0, 1)?
                .reshape((n, cfg.hidden))?;
            x = (x + b.proj.forward(&a)?)?;
            let h = b.ln2.forward(&x, cfg.ln_eps)?;
            let h = b.fc1.forward(&h)?.gelu()?;
            x = (x + b.fc2.forward(&h)?)?;
            if let Some(j) = cfg.deepstack.iter().position(|&l| l == i) {
                deepstack.push(self.merge(&self.deepstack[j], &x)?);
            }
        }
        let embeds = self.merge(&self.merger, &x)?;
        Ok(VisionFeatures {
            embeds,
            deepstack,
            grid: (gh / m, gw / m),
        })
    }

    /// A patch merger: 2×2 cells of consecutive tokens → `out_hidden`, to the CPU.
    fn merge(&self, mg: &Merger, x: &Tensor) -> Result<Tensor> {
        let cfg = &self.cfg;
        let cell = cfg.merge * cfg.merge;
        let (n, h) = x.dims2()?;
        let y = match mg.post_shuffle {
            true => mg
                .norm
                .forward(&x.reshape((n / cell, cell * h))?, cfg.ln_eps)?,
            false => mg
                .norm
                .forward(x, cfg.ln_eps)?
                .reshape((n / cell, cell * h))?,
        };
        let y = mg.fc1.forward(&y)?.gelu_erf()?;
        Ok(mg.fc2.forward(&y)?.to_device(&Device::Cpu)?)
    }

    /// The learned positions bilinearly resampled (align corners) to the `gh × gw` patch grid,
    /// in merge-cell-major order (transformers `get_vision_interpolation_indices_and_weights`,
    /// Comfy `fast_pos_embed_interpolate`).
    fn interpolated_positions(&self, gh: usize, gw: usize) -> Vec<f32> {
        let side = self.cfg.pos_side;
        let hidden = self.cfg.hidden;
        let m = self.cfg.merge;
        let taps = |n: usize| -> Vec<(usize, usize, f32)> {
            (0..n)
                .map(|i| {
                    // torch.linspace(0, side - 1, n) in f32.
                    let v = match n {
                        1 => 0.0,
                        _ => i as f32 * ((side - 1) as f32 / (n - 1) as f32),
                    };
                    let lo = v as usize;
                    let hi = (lo + 1).min(side - 1);
                    (lo, hi, v - lo as f32)
                })
                .collect()
        };
        let (hs, ws) = (taps(gh), taps(gw));
        let mut out = Vec::with_capacity(gh * gw * hidden);
        let row = |i: usize| &self.pos[i * hidden..(i + 1) * hidden];
        for cy in 0..gh / m {
            for cx in 0..gw / m {
                for iy in 0..m {
                    for ix in 0..m {
                        let (h0, h1, dh) = hs[cy * m + iy];
                        let (w0, w1, dw) = ws[cx * m + ix];
                        let corners = [
                            (row(h0 * side + w0), (1.0 - dh) * (1.0 - dw)),
                            (row(h0 * side + w1), (1.0 - dh) * dw),
                            (row(h1 * side + w0), dh * (1.0 - dw)),
                            (row(h1 * side + w1), dh * dw),
                        ];
                        for c in 0..hidden {
                            out.push(corners.iter().map(|(r, wt)| r[c] * wt).sum());
                        }
                    }
                }
            }
        }
        out
    }

    /// 2D rotary tables `[n, head_dim / 2]`: frequencies `1 / θ^(2i / (head_dim / 2))` for the
    /// patch row (first quarter of the head) and column (second quarter), in merge-cell-major
    /// order; rotate-half over the full head.
    fn rope_tables(&self, gh: usize, gw: usize) -> Result<(Tensor, Tensor)> {
        let cfg = &self.cfg;
        let rot = cfg.hidden / cfg.heads / 2;
        let inv: Vec<f32> = (0..rot / 2)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / rot as f32))
            .collect();
        let m = cfg.merge;
        let mut cos = Vec::with_capacity(gh * gw * rot);
        let mut sin = Vec::with_capacity(gh * gw * rot);
        for cy in 0..gh / m {
            for cx in 0..gw / m {
                for iy in 0..m {
                    for ix in 0..m {
                        let (r, c) = ((cy * m + iy) as f32, (cx * m + ix) as f32);
                        for p in [r, c] {
                            for f in &inv {
                                cos.push((p * f).cos());
                                sin.push((p * f).sin());
                            }
                        }
                    }
                }
            }
        }
        let n = gh * gw;
        Ok((
            Tensor::from_vec(cos, (n, rot), &self.device)?,
            Tensor::from_vec(sin, (n, rot), &self.device)?,
        ))
    }
}

impl crate::reference::VisionEncoder for Qwen3VisionTower {
    /// Encodes one view prepared by `semantic_image_core::reference::prepare_view` (pixels
    /// already resized and normalized).
    fn encode(&self, view: &VisionPixels) -> Result<VisionFeatures> {
        let p = &view.pixels;
        let input = VisionInput::from_pixels(
            &p.data,
            p.height as usize,
            p.width as usize,
            self.cfg.patch,
            self.cfg.merge,
        )?;
        if (input.grid_h, input.grid_w) != (view.grid_h as usize, view.grid_w as usize) {
            return Err(Error::invalid_input(format!(
                "view grid {}x{} does not match its {}x{} pixels",
                view.grid_h, view.grid_w, p.height, p.width
            )));
        }
        Qwen3VisionTower::encode(self, &input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_comfy() {
        // round(12.5) = 12 (half to even), round(13.5) = 14.
        assert_eq!(
            smart_resize(400, 432, 32, MIN_PIXELS, MAX_PIXELS),
            (384, 448)
        );
        assert_eq!(
            smart_resize(384, 384, 32, MIN_PIXELS, MAX_PIXELS),
            (384, 384)
        );
        assert_eq!(smart_resize(10, 10, 32, MIN_PIXELS, MAX_PIXELS), (64, 64));
    }

    #[test]
    fn patch_order_is_merge_cell_major() {
        // A 64x32 image: 4 rows and 2 columns of 16x16 patches.
        let (h, w, p) = (64, 32, 16);
        let chw: Vec<f32> = (0..3 * h * w).map(|i| i as f32).collect();
        let input = VisionInput::from_pixels(&chw, h, w, p, 2).unwrap();
        assert_eq!((input.grid_h, input.grid_w), (4, 2));
        let pp = 3 * p * p;
        // Token 2 is cell (0,0), inner (1,0): patch row 1, col 0 → pixel (16, 0) of channel 0.
        assert_eq!(input.patches[2 * pp], (16 * w) as f32);
        // Token 4 is cell (1,0), inner (0,0): patch row 2 → pixel (32, 0).
        assert_eq!(input.patches[4 * pp], (32 * w) as f32);
        // Within a patch: channel 1 starts after p*p values.
        assert_eq!(input.patches[p * p], (h * w) as f32);
    }

    #[test]
    fn bilinear_matches_torch_half_pixel() {
        // 2 -> 4 upsampling of [0, 1]: torch gives [0, 0.25, 0.75, 1].
        let out = resize_bilinear(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0], 1, 2, 1, 4);
        assert_eq!(&out[..4], &[0.0, 0.25, 0.75, 1.0]);
    }
}
