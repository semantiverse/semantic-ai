//! Converting safetensors checkpoints to a block-quantized GGUF, cached on disk.
//!
//! Dense Krea 2 checkpoints would need ~48 GB as f32, so safetensors files are re-quantized
//! once into the layout of the native GGUF files (block linears quantized, everything else
//! f32), which then loads like any GGUF. The same applies to MOSS-Image DiTs (block linears
//! Q8_0 by default, see `MOSS.md`) and to MOSS's Qwen3.5-9B text encoder (the language model
//! only; [`resolve_text_encoder`]). Which tensors are quantized is the [`Layout`]'s choice,
//! detected from the tensor names. Supported source encodings, per tensor:
//!
//! - BF16 / F16 / F32.
//! - ComfyUI `float8_e4m3fn` ("fp8_scaled"): `W = f32(fp8) * weight_scale` (also the legacy
//!   `scale_weight` name).
//! - ComfyUI `int8_tensorwise`, optionally with ConvRot (`comfy_kitchen`
//!   `dequantize_int8_convrot_weight`): `W = (Q * s) H` per group of `convrot_groupsize` input
//!   features, `s` per output row (`weight_scale` `[N, 1]`) or per tensor, and `H` the
//!   normalized *regular* Hadamard matrix `H4 ⊗ H4 ⊗ …` with
//!   `H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]` (symmetric and orthogonal, so the
//!   stored `Q * s = W H` rotates back with `H` again). The layer config is the JSON in the
//!   `{layer}.comfy_quant` U8 tensor.
//! - ComfyUI / `comfy_kitchen` `nvfp4` (`TensorCoreNVFP4Layout`, `dequantize_nvfp4`): the weight
//!   is U8 `[N, K/2]`, two e2m1 codes per byte with the *high* nibble first; `weight_scale` holds
//!   one F8_E4M3 scale per 16 input features in cuBLAS's swizzled block-scale layout
//!   (`to_blocked`: `[roundup(N, 128), roundup(K/16, 4)]` in 128x4 tiles), and `weight_scale_2`
//!   is the per-tensor f32 scale: `W[n, k] = e2m1(q) * fp8(bs[n, k/16]) * s2`. (ComfyUI forms
//!   the product of the two scales in the model dtype; this computes it in f32, which differs
//!   far below the Q4_0 re-quantization error.)
//!
//! The conversion streams: tensors are processed one after another in row chunks (parallel
//! within a batch of chunks, ~128 MB of output per batch) and written straight to the GGUF,
//! so host memory stays bounded whatever the checkpoint size.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub use candle_core::quantized::GgmlDType;
use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use semantic_image_core::gguf_meta::{ModelFamily, detect_diffusion_model};

use crate::weights::{SafetensorsWeights, WeightSource};
use crate::{Error, Result};

/// Bumped whenever the conversion output changes, to invalidate cached files.
const CONVERTER_VERSION: u32 = 1;

/// Which model a checkpoint holds, and so which of its tensors are quantized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Krea 2 (and anything unrecognized): `blocks.*`, `txtfusion.layerwise_blocks.*`,
    /// `txtfusion.refiner_blocks.*` linears.
    Krea2,
    /// MOSS-Image: the 42 `layers.*` linears and the text embedder's `blocks.*` linears.
    Moss,
    /// Qwen3.5 (MOSS-Image's text encoder): the language model's projections and the token
    /// embedding; the vision tower, the MTP head and `lm_head` are dropped.
    Qwen35Te,
}

impl Layout {
    /// The layout of the tensors under `prefix` (names with the prefix stripped).
    pub fn detect<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut layout = Self::Krea2;
        for n in names {
            if n == "shared_block_modulation.weight" {
                return Self::Moss;
            }
            if n.starts_with("layers.0.linear_attn.") {
                layout = Self::Qwen35Te;
            }
        }
        layout
    }

    /// The default quantization of the layout's linears: Q4_0 for Krea 2 (like the native
    /// GGUF files), Q8_0 for MOSS (5 GB on 16 GB machines, near-lossless from int8) and its
    /// text encoder.
    pub fn default_quant(self) -> GgmlDType {
        match self {
            Self::Krea2 => GgmlDType::Q4_0,
            Self::Moss | Self::Qwen35Te => GgmlDType::Q8_0,
        }
    }

    /// Whether `name` (prefix stripped) is converted at all.
    fn keeps(self, name: &str) -> bool {
        match self {
            // Constant buffers and ComfyUI runtime hints.
            Self::Moss => name != "rope.bands" && !name.ends_with(".comfy_attention.config"),
            Self::Krea2 => true,
            Self::Qwen35Te => {
                name == "embed_tokens.weight"
                    || name == "norm.weight"
                    || name.starts_with("layers.")
            }
        }
    }

    /// Whether `name` (prefix stripped) is a linear weight that is stored quantized.
    fn quantized(self, name: &str, shape: &[usize]) -> bool {
        if shape.len() != 2 || !name.ends_with(".weight") {
            return false;
        }
        match self {
            Self::Krea2 => {
                name.starts_with("blocks.")
                    || name.starts_with("txtfusion.layerwise_blocks.")
                    || name.starts_with("txtfusion.refiner_blocks.")
            }
            Self::Moss => {
                (name.starts_with("layers.") && name.contains(".proj."))
                    || (name.starts_with("text_embedder.blocks.") && !name.contains("norm"))
            }
            // Norm weights are 1-D; `in_proj_a`/`in_proj_b` ([32, 4096]) quantize fine.
            Self::Qwen35Te => name == "embed_tokens.weight" || name.starts_with("layers."),
        }
    }
}

/// GGUF data alignment (the format's default).
const ALIGNMENT: usize = 32;

/// How to re-quantize a safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertOptions {
    /// The type of the transformer blocks' linear weights: Q4_0, Q5_K or Q8_0; F32 keeps them
    /// unquantized (tests). `None`: the model's default ([`Layout::default_quant`]: Q4_0 for
    /// Krea 2, Q8_0 for MOSS-Image).
    pub quant: Option<GgmlDType>,
    pub cache: ConvertCache,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            quant: None,
            cache: ConvertCache::Default,
        }
    }
}

/// Where converted files go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConvertCache {
    /// [`default_cache_dir`]: reused by later loads.
    Default,
    /// A given directory, reused by later loads.
    Dir(PathBuf),
    /// A temporary file, deleted when the [`ResolvedModel`] is dropped: every load converts.
    Off,
}

/// `$SEMANTIC_IMAGE_CACHE`, else `~/Library/Caches/semantic-image/converted` on macOS and
/// `$XDG_CACHE_HOME/semantic-image/converted` (default `~/.cache/…`) elsewhere.
pub fn default_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("SEMANTIC_IMAGE_CACHE").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(dir).join("converted"));
    }
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from);
    let base = if cfg!(target_os = "macos") {
        home?.join("Library/Caches")
    } else {
        match std::env::var_os("XDG_CACHE_HOME").filter(|d| !d.is_empty()) {
            Some(d) => PathBuf::from(d),
            None => home?.join(".cache"),
        }
    };
    Some(base.join("semantic-image/converted"))
}

/// A model file ready to load: the original GGUF, or a converted one.
#[derive(Debug)]
pub struct ResolvedModel {
    path: PathBuf,
    /// Delete `path` on drop ([`ConvertCache::Off`]).
    temporary: bool,
    /// Whether this call converted (false: native GGUF or cache hit).
    pub converted: bool,
}

impl ResolvedModel {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ResolvedModel {
    fn drop(&mut self) {
        if self.temporary {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Statistics of one conversion.
#[derive(Debug, Clone)]
pub struct ConvertStats {
    pub tensors: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub seconds: f64,
}

/// Whether `path` is a safetensors file (anything but GGUF), which [`resolve_diffusion_model`]
/// converts.
pub fn needs_conversion(path: &Path) -> Result<bool> {
    let mut magic = [0u8; 4];
    std::io::Read::read_exact(&mut File::open(path)?, &mut magic)?;
    Ok(&magic != b"GGUF")
}

/// The GGUF to load for the diffusion model at `path`: `path` itself if it is a GGUF, else a
/// converted copy (from the cache if there, converting first otherwise).
pub fn resolve_diffusion_model(path: &Path, opts: &ConvertOptions) -> Result<ResolvedModel> {
    if !needs_conversion(path)? {
        return Ok(ResolvedModel {
            path: path.to_path_buf(),
            temporary: false,
            converted: false,
        });
    }
    let src = SafetensorsWeights::open(path)?;
    let names: Vec<String> = src.list().into_iter().map(|m| m.name).collect();
    let det = detect_diffusion_model(names.iter().map(String::as_str))
        .filter(|d| matches!(d.family, ModelFamily::Krea2 | ModelFamily::Moss))
        .ok_or_else(|| {
            Error::unsupported(format!(
                "{} is not a known diffusion model (no Krea 2 or MOSS-Image tensors)",
                path.display()
            ))
        })?;
    resolve(path, src, &det.prefix, opts)
}

/// The GGUF to load for MOSS-Image's Qwen3.5 text encoder at `path`: `path` itself if it is a
/// GGUF, else the language model of the safetensors file (ComfyUI
/// `model.language_model.*`, or `language_model.*`) converted once: projections and the
/// token embedding at [`ConvertOptions::quant`] (default Q8_0), the rest f32.
pub fn resolve_text_encoder(path: &Path, opts: &ConvertOptions) -> Result<ResolvedModel> {
    if !needs_conversion(path)? {
        return Ok(ResolvedModel {
            path: path.to_path_buf(),
            temporary: false,
            converted: false,
        });
    }
    let src = SafetensorsWeights::open(path)?;
    let prefix = src
        .list()
        .into_iter()
        .find_map(|m| {
            m.name
                .strip_suffix("layers.0.input_layernorm.weight")
                .map(str::to_string)
        })
        .filter(|p| src.contains(&format!("{p}layers.0.mlp.gate_proj.weight")))
        .ok_or_else(|| {
            Error::unsupported(format!(
                "{} is not a Qwen3.5 text encoder (no language model layers)",
                path.display()
            ))
        })?;
    resolve(path, src, &prefix, opts)
}

fn resolve(
    path: &Path,
    src: SafetensorsWeights,
    prefix: &str,
    opts: &ConvertOptions,
) -> Result<ResolvedModel> {
    let layout = Layout::detect(
        src.list()
            .iter()
            .filter_map(|m| m.name.strip_prefix(prefix)),
    );
    let quant = opts.quant.unwrap_or_else(|| layout.default_quant());

    let dir = match &opts.cache {
        ConvertCache::Default => Some(default_cache_dir().ok_or_else(|| {
            Error::config("no cache directory (HOME unset); set SEMANTIC_IMAGE_CACHE")
        })?),
        ConvertCache::Dir(d) => Some(d.clone()),
        ConvertCache::Off => None,
    };
    let Some(dir) = dir else {
        let tmp = std::env::temp_dir().join(format!(
            "semantic-image-{}-{:016x}.gguf",
            std::process::id(),
            cache_key(path, quant)?
        ));
        convert_checkpoint(&src, prefix, &tmp, quant)?;
        return Ok(ResolvedModel {
            path: tmp,
            temporary: true,
            converted: true,
        });
    };

    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "-_.".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();
    let target = dir.join(format!(
        "{stem}.{:016x}.{}.gguf",
        cache_key(path, quant)?,
        quant_name(quant)
    ));
    if target.is_file() {
        tracing::info!(path = %target.display(), "using converted model from the cache");
        return Ok(ResolvedModel {
            path: target,
            temporary: false,
            converted: false,
        });
    }
    std::fs::create_dir_all(&dir)?;
    let partial = target.with_extension(format!("partial-{}", std::process::id()));
    let result = convert_checkpoint(&src, prefix, &partial, quant)
        .and_then(|_| Ok(std::fs::rename(&partial, &target)?));
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    result?;
    Ok(ResolvedModel {
        path: target,
        temporary: false,
        converted: true,
    })
}

fn quant_name(q: GgmlDType) -> String {
    format!("{q:?}").to_lowercase()
}

/// FNV-1a over the canonical source path, its size and mtime, the target type and the
/// converter version.
fn cache_key(path: &Path, quant: GgmlDType) -> Result<u64> {
    let meta = std::fs::metadata(path)?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let key = format!(
        "{}\0{}\0{mtime}\0{}\0{CONVERTER_VERSION}",
        canonical.display(),
        meta.len(),
        quant_name(quant)
    );
    let mut h: u64 = 0xcbf29ce484222325;
    for b in key.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    Ok(h)
}

/// How a source tensor's elements are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Elem {
    F32,
    F16,
    BF16,
    F8E4M3,
    I8,
    /// Two e2m1 codes per byte, high nibble first (`nvfp4`).
    Fp4x2,
}

impl Elem {
    fn parse(dtype: &str) -> Option<Self> {
        Some(match dtype {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "F8_E4M3" => Self::F8E4M3,
            "I8" => Self::I8,
            _ => return None,
        })
    }

    /// The stored bytes of `n` elements.
    fn bytes(self, n: usize) -> usize {
        match self {
            Self::F32 => 4 * n,
            Self::F16 | Self::BF16 => 2 * n,
            Self::F8E4M3 | Self::I8 => n,
            Self::Fp4x2 => n / 2,
        }
    }
}

/// A scale applied after decoding.
#[derive(Debug, Clone)]
enum Scale {
    None,
    Tensor(f32),
    Row(Vec<f32>),
    /// `nvfp4`: one scale per 16 columns, row-major `[rows, cols / 16]`, already multiplied by
    /// the per-tensor scale.
    Block16(Vec<f32>),
}

/// One output tensor of the GGUF.
#[derive(Debug, Clone)]
struct Plan {
    /// Name in the source (prefix included) and in the output (prefix stripped).
    src_name: String,
    out_name: String,
    shape: Vec<usize>,
    elem: Elem,
    scale: Scale,
    /// ConvRot group size.
    rotate: Option<usize>,
    out: GgmlDType,
}

impl Plan {
    fn rows_cols(&self) -> (usize, usize) {
        match self.shape.as_slice() {
            [] => (1, 1),
            [n] => (1, *n),
            [r, rest @ ..] => (*r, rest.iter().product()),
        }
    }

    fn out_row_bytes(&self) -> usize {
        let (_, cols) = self.rows_cols();
        cols / self.out.block_size() * self.out.type_size()
    }

    fn out_bytes(&self) -> usize {
        self.rows_cols().0 * self.out_row_bytes()
    }
}

/// Suffixes of the per-layer quantization side tensors, which are folded into the weight.
const SIDE_TENSORS: [&str; 6] = [
    ".comfy_quant",
    ".weight_scale",
    ".weight_scale_2",
    ".scale_weight",
    ".input_scale",
    ".scale_input",
];

/// The e2m1 values of the 16 fp4 codes.
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The index of block scale `(row, col)` in cuBLAS's swizzled layout (`comfy_kitchen`
/// `to_blocked`): 128x4 tiles, row-major over the tiles, each stored as `[32, 4 * 4]` with
/// `(r % 32, (r % 128) / 32 * 4 + c % 4)`.
fn swizzled_index(row: usize, col: usize, tile_cols: usize) -> usize {
    let tile = (row / 128) * tile_cols + col / 4;
    let r = row % 128;
    tile * 512 + (r % 32) * 16 + (r / 32) * 4 + col % 4
}

/// The `nvfp4` block scales of a `[rows, cols]` weight, unswizzled to `[rows, cols / 16]` and
/// multiplied by the per-tensor scale.
fn nvfp4_block_scales(
    src: &SafetensorsWeights,
    layer: &str,
    rows: usize,
    cols: usize,
    lut: &[f32; 256],
) -> Result<Vec<f32>> {
    let bs_name = format!("{layer}.weight_scale");
    let global_name = format!("{layer}.weight_scale_2");
    let global = read_f32s(src, &global_name)
        .map_err(|e| Error::unsupported(format!("{global_name}: missing nvfp4 scale ({e})")))?;
    let [global] = global[..] else {
        return Err(Error::unsupported(format!(
            "{global_name}: {} values (expected one per-tensor scale)",
            global.len()
        )));
    };
    let meta = src
        .list()
        .into_iter()
        .find(|m| m.name == bs_name)
        .ok_or_else(|| Error::unsupported(format!("{bs_name}: missing nvfp4 block scales")))?;
    if !matches!(meta.dtype.as_str(), "F8_E4M3" | "U8") {
        return Err(Error::unsupported(format!(
            "{bs_name}: block scales of dtype {}",
            meta.dtype
        )));
    }
    let blocks = cols / 16;
    let tile_cols = blocks.div_ceil(4);
    let padded = (rows.div_ceil(128) * 128, tile_cols * 4);
    let raw = src.raw_bytes(&bs_name)?;
    if raw.len() != padded.0 * padded.1 {
        return Err(Error::unsupported(format!(
            "{bs_name}: {} block scales for a [{rows}, {cols}] weight (expected the swizzled \
             [{}, {}])",
            raw.len(),
            padded.0,
            padded.1
        )));
    }
    let mut out = Vec::with_capacity(rows * blocks);
    for r in 0..rows {
        for c in 0..blocks {
            out.push(lut[raw[swizzled_index(r, c, tile_cols)] as usize] * global);
        }
    }
    Ok(out)
}

fn read_f32s(src: &SafetensorsWeights, name: &str) -> Result<Vec<f32>> {
    Ok(src
        .tensor_as(name, DType::F32, &Device::Cpu)?
        .flatten_all()?
        .to_vec1()?)
}

/// The output tensors of a checkpoint, in file order.
fn plan(src: &SafetensorsWeights, prefix: &str, quant: GgmlDType) -> Result<Vec<Plan>> {
    let metas = src.list();
    let all: HashMap<&str, _> = metas.iter().map(|m| (m.name.as_str(), m)).collect();
    let layout = Layout::detect(metas.iter().filter_map(|m| m.name.strip_prefix(prefix)));
    let is_block_linear = |name: &str, shape: &[usize]| layout.quantized(name, shape);
    let mut plans = Vec::new();
    for m in &metas {
        let Some(out_name) = m.name.strip_prefix(prefix) else {
            continue;
        };
        if !layout.keeps(out_name) {
            continue;
        }
        if SIDE_TENSORS.iter().any(|s| m.name.ends_with(s)) || out_name == "scaled_fp8" {
            continue;
        }
        let layer = m.name.strip_suffix(".weight").unwrap_or(&m.name);
        let conf = match all.get(format!("{layer}.comfy_quant").as_str()) {
            Some(_) => {
                let bytes = src.raw_bytes(&format!("{layer}.comfy_quant"))?;
                let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| {
                    Error::config(format!("{layer}.comfy_quant: invalid JSON: {e}"))
                })?;
                Some(v)
            }
            None => None,
        };
        let get = |key: &str| {
            conf.as_ref().and_then(|c| {
                c.get(key)
                    .or_else(|| c.get("params").and_then(|p| p.get(key)))
                    .cloned()
            })
        };
        let format = get("format").and_then(|f| f.as_str().map(str::to_string));
        let elem = match (format.as_deref(), m.dtype.as_str()) {
            (Some("nvfp4"), "U8") => Some(Elem::Fp4x2),
            _ => Elem::parse(&m.dtype),
        }
        .ok_or_else(|| Error::unsupported(format!("{}: tensor dtype {}", m.name, m.dtype)))?;
        match (format.as_deref(), elem) {
            (None, _) | (Some("float8_e4m3fn"), Elem::F8E4M3) => {}
            (Some("int8_tensorwise"), Elem::I8) | (Some("nvfp4"), Elem::Fp4x2) => {}
            (Some(f), _) => {
                return Err(Error::unsupported(format!(
                    "{}: quantization format {f:?} with dtype {} (supported: \
                     float8_e4m3fn/F8_E4M3, int8_tensorwise/I8 with or without ConvRot, \
                     nvfp4/U8)",
                    m.name, m.dtype
                )));
            }
        }
        if elem == Elem::I8 && format.is_none() {
            return Err(Error::unsupported(format!(
                "{}: int8 weight without a comfy_quant config",
                m.name
            )));
        }
        let rotate = match get("convrot").and_then(|v| v.as_bool()).unwrap_or(false) {
            true => Some(
                get("convrot_groupsize")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(256) as usize,
            ),
            false => None,
        };
        if elem == Elem::Fp4x2 {
            if all.contains_key(format!("{layer}.pre_quant_scale").as_str()) {
                return Err(Error::unsupported(format!(
                    "{layer}: nvfp4 with a pre_quant_scale"
                )));
            }
            let [rows, packed] = m.shape[..] else {
                return Err(Error::unsupported(format!(
                    "{}: nvfp4 weight of shape {:?}",
                    m.name, m.shape
                )));
            };
            let cols = packed * 2;
            if !m.name.ends_with(".weight") || !cols.is_multiple_of(16) || rotate.is_some() {
                return Err(Error::unsupported(format!(
                    "{}: nvfp4 weight of shape {:?}",
                    m.name, m.shape
                )));
            }
            let blocks = nvfp4_block_scales(src, layer, rows, cols, &fp8_e4m3_lut())?;
            let shape = vec![rows, cols];
            let out = match is_block_linear(out_name, &shape) {
                true if cols.is_multiple_of(quant.block_size()) => quant,
                true if cols.is_multiple_of(32) && quant != GgmlDType::F32 => GgmlDType::Q8_0,
                _ => GgmlDType::F32,
            };
            plans.push(Plan {
                src_name: m.name.clone(),
                out_name: out_name.to_string(),
                shape,
                elem,
                scale: Scale::Block16(blocks),
                rotate: None,
                out,
            });
            continue;
        }
        let mut scale = Scale::None;
        for s in [
            format!("{layer}.weight_scale"),
            format!("{layer}.scale_weight"),
        ] {
            if m.name.ends_with(".weight") && all.contains_key(s.as_str()) {
                let v = read_f32s(src, &s)?;
                let rows = m.shape.first().copied().unwrap_or(1);
                scale = match v.len() {
                    1 => Scale::Tensor(v[0]),
                    n if n == rows => Scale::Row(v),
                    n => {
                        return Err(Error::unsupported(format!(
                            "{s}: {n} scales for {rows} rows (block scales)"
                        )));
                    }
                };
                break;
            }
        }
        let cols: usize = m.shape.iter().skip(1).product();
        if let Some(g) = rotate {
            let power_of_4 = g >= 4 && g.is_power_of_two() && g.trailing_zeros() % 2 == 0;
            if m.shape.len() != 2 || !power_of_4 || !cols.is_multiple_of(g) {
                return Err(Error::unsupported(format!(
                    "{}: ConvRot group size {g} for shape {:?}",
                    m.name, m.shape
                )));
            }
        }
        let out = match is_block_linear(out_name, &m.shape) {
            true if cols.is_multiple_of(quant.block_size()) => quant,
            true if cols.is_multiple_of(32) && quant != GgmlDType::F32 => GgmlDType::Q8_0,
            _ => GgmlDType::F32,
        };
        plans.push(Plan {
            src_name: m.name.clone(),
            out_name: out_name.to_string(),
            shape: m.shape.clone(),
            elem,
            scale,
            rotate,
            out,
        });
    }
    if plans.is_empty() {
        return Err(Error::invalid_input("no tensors to convert"));
    }
    tracing::info!("checkpoint layout: {}", layout_summary(&plans));
    Ok(plans)
}

/// The source encodings of a plan, counted (`int8+convrot256/row: 196, bf16: 41, ...`), so a
/// conversion log shows what a checkpoint actually contains.
fn layout_summary(plans: &[Plan]) -> String {
    let mut counts: Vec<(String, usize)> = vec![];
    for p in plans {
        let mut key = format!("{:?}", p.elem).to_lowercase();
        if let Some(g) = p.rotate {
            key.push_str(&format!("+convrot{g}"));
        }
        key.push_str(match p.scale {
            Scale::None => "",
            Scale::Tensor(_) => "/tensor",
            Scale::Row(_) => "/row",
            Scale::Block16(_) => "/block16",
        });
        match counts.iter_mut().find(|(k, _)| *k == key) {
            Some((_, n)) => *n += 1,
            None => counts.push((key, 1)),
        }
    }
    counts
        .iter()
        .map(|(k, n)| format!("{k}: {n}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn fp8_e4m3_lut() -> [f32; 256] {
    std::array::from_fn(|b| {
        let b = b as u8;
        let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
        let exp = ((b >> 3) & 0x0f) as i32;
        let man = (b & 0x07) as f32;
        if exp == 0x0f && b & 0x07 == 0x07 {
            return f32::NAN;
        }
        sign * match exp {
            0 => man / 8.0 * 2f32.powi(-6),
            _ => (1.0 + man / 8.0) * 2f32.powi(exp - 7),
        }
    })
}

/// `x <- H x` for the normalized regular Hadamard matrix of size `x.len()` (a power of 4):
/// `H4` along every base-4 digit of the index.
fn regular_hadamard(x: &mut [f32]) {
    let n = x.len();
    let mut stride = 1;
    while stride < n {
        for base in (0..n).step_by(stride * 4) {
            for i in base..base + stride {
                let (a, b, c, d) = (x[i], x[i + stride], x[i + 2 * stride], x[i + 3 * stride]);
                x[i] = a + b + c - d;
                x[i + stride] = a + b - c + d;
                x[i + 2 * stride] = a - b + c + d;
                x[i + 3 * stride] = -a + b + c + d;
            }
        }
        stride *= 4;
    }
    let norm = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= norm);
}

/// Decodes rows `start..start + count` of a planned tensor to f32 (scaled and un-rotated).
fn decode_rows(plan: &Plan, data: &[u8], lut: &[f32; 256], start: usize, count: usize) -> Vec<f32> {
    let (_, cols) = plan.rows_cols();
    let row_bytes = plan.elem.bytes(cols);
    let bytes = &data[start * row_bytes..(start + count) * row_bytes];
    let mut out: Vec<f32> = match plan.elem {
        Elem::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Elem::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect(),
        Elem::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect(),
        Elem::F8E4M3 => bytes.iter().map(|&b| lut[b as usize]).collect(),
        Elem::I8 => bytes.iter().map(|&b| b as i8 as f32).collect(),
        Elem::Fp4x2 => bytes
            .iter()
            .flat_map(|&b| [E2M1[(b >> 4) as usize], E2M1[(b & 0x0f) as usize]])
            .collect(),
    };
    for (r, row) in out.chunks_exact_mut(cols).enumerate() {
        let s = match &plan.scale {
            Scale::None => 1.0,
            Scale::Tensor(s) => *s,
            Scale::Row(v) => v[start + r],
            Scale::Block16(v) => {
                let blocks = &v[(start + r) * (cols / 16)..][..cols / 16];
                for (chunk, s) in row.as_chunks_mut::<16>().0.iter_mut().zip(blocks) {
                    chunk.iter_mut().for_each(|x| *x *= s);
                }
                1.0
            }
        };
        if s != 1.0 {
            row.iter_mut().for_each(|v| *v *= s);
        }
        if let Some(g) = plan.rotate {
            row.chunks_exact_mut(g).for_each(regular_hadamard);
        }
    }
    out
}

/// Encodes f32 rows into the plan's output type.
fn encode_rows(plan: &Plan, rows: Vec<f32>, count: usize, out: &mut [u8]) -> Result<()> {
    if plan.out == GgmlDType::F32 {
        for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(&rows) {
            o.copy_from_slice(&v.to_le_bytes());
        }
        return Ok(());
    }
    let (_, cols) = plan.rows_cols();
    let t = Tensor::from_vec(rows, (count, cols), &Device::Cpu)?;
    let q = QTensor::quantize(&t, plan.out)?;
    out.copy_from_slice(&q.data()?);
    Ok(())
}

/// Converts the tensors of `src` under `prefix` into a GGUF at `dst` (prefix stripped).
pub fn convert_checkpoint(
    src: &SafetensorsWeights,
    prefix: &str,
    dst: &Path,
    quant: GgmlDType,
) -> Result<ConvertStats> {
    let t0 = Instant::now();
    let plans = plan(src, prefix, quant)?;
    let bytes_in: u64 = plans
        .iter()
        .map(|p| src.raw_bytes(&p.src_name).map(|b| b.len() as u64))
        .sum::<Result<u64>>()?;
    tracing::info!(
        tensors = plans.len(),
        gb = bytes_in as f64 / 1e9,
        quant = ?quant,
        dst = %dst.display(),
        "converting checkpoint to GGUF (once; cached for later loads)"
    );
    src.advise_sequential();

    let mut w = BufWriter::with_capacity(8 << 20, File::create(dst)?);
    let mut pos = write_header(&mut w, &plans, src)?;
    let pad = |w: &mut BufWriter<File>, pos: &mut usize| -> Result<()> {
        let n = pos.next_multiple_of(ALIGNMENT) - *pos;
        w.write_all(&[0u8; ALIGNMENT][..n])?;
        *pos += n;
        Ok(())
    };
    pad(&mut w, &mut pos)?;

    let lut = fp8_e4m3_lut();
    let done = AtomicU64::new(0);
    let mut last_pct = 0;
    let mut bytes_out = 0u64;
    let mut buf = Vec::new();
    for p in &plans {
        let data = src.raw_bytes(&p.src_name)?;
        let (rows, cols) = p.rows_cols();
        if data.len() != p.elem.bytes(rows * cols) {
            return Err(Error::invalid_input(format!(
                "{}: {} bytes for shape {:?}",
                p.src_name,
                data.len(),
                p.shape
            )));
        }
        let row_bytes = p.out_row_bytes();
        // ~1M elements per chunk (whole quant blocks), ~128 MB of output per batch.
        let chunk_rows = ((1 << 20) / cols.max(1)).clamp(1, rows);
        let chunk_bytes = chunk_rows * row_bytes;
        let batch_chunks = ((128 << 20) / chunk_bytes.max(1)).max(1);
        for batch_start in (0..rows).step_by(chunk_rows * batch_chunks) {
            let batch_rows = (chunk_rows * batch_chunks).min(rows - batch_start);
            buf.clear();
            buf.resize(batch_rows * row_bytes, 0);
            buf.par_chunks_mut(chunk_bytes)
                .enumerate()
                .try_for_each(|(i, out)| -> Result<()> {
                    let start = batch_start + i * chunk_rows;
                    let count = out.len() / row_bytes;
                    let rows_f32 = decode_rows(p, data, &lut, start, count);
                    encode_rows(p, rows_f32, count, out)
                })?;
            w.write_all(&buf)?;
            pos += buf.len();
            let d = done.fetch_add(p.elem.bytes(batch_rows * cols) as u64, Ordering::Relaxed);
            let pct = ((d as f64 / bytes_in as f64) * 100.0) as u64 / 10 * 10;
            if pct > last_pct {
                last_pct = pct;
                tracing::info!("converting: {pct}% ({:.0} s)", t0.elapsed().as_secs_f64());
            }
        }
        bytes_out += p.out_bytes() as u64;
        pad(&mut w, &mut pos)?;
    }
    w.flush()?;
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    drop(buf);
    release_host_memory();
    let stats = ConvertStats {
        tensors: plans.len(),
        bytes_in,
        bytes_out,
        seconds: t0.elapsed().as_secs_f64(),
    };
    tracing::info!(
        seconds = stats.seconds,
        gb_out = stats.bytes_out as f64 / 1e9,
        "conversion done"
    );
    Ok(stats)
}

/// Asks macOS's allocator to return freed pages, which it otherwise keeps cached.
fn release_host_memory() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: libmalloc API; a null zone means all zones, goal 0 means as much as possible.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    }
}

fn ggml_type_id(t: GgmlDType) -> u32 {
    match t {
        GgmlDType::F32 => 0,
        GgmlDType::F16 => 1,
        GgmlDType::Q4_0 => 2,
        GgmlDType::Q4_1 => 3,
        GgmlDType::Q5_0 => 6,
        GgmlDType::Q5_1 => 7,
        GgmlDType::Q8_0 => 8,
        GgmlDType::Q8_1 => 9,
        GgmlDType::Q2K => 10,
        GgmlDType::Q3K => 11,
        GgmlDType::Q4K => 12,
        GgmlDType::Q5K => 13,
        GgmlDType::Q6K => 14,
        GgmlDType::Q8K => 15,
        GgmlDType::BF16 => 30,
    }
}

fn write_str(w: &mut impl Write, s: &str) -> std::io::Result<usize> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(8 + s.len())
}

/// Writes the GGUF v3 header, metadata and tensor infos; returns the bytes written.
fn write_header(w: &mut impl Write, plans: &[Plan], src: &SafetensorsWeights) -> Result<usize> {
    let source = src.metadata().get("source").cloned().unwrap_or_default();
    let kv = [
        ("general.architecture", "krea2".to_string()),
        (
            "semantic.converter",
            format!("semantic-image convert v{CONVERTER_VERSION}"),
        ),
        ("semantic.source", source),
    ];
    let mut n = 0;
    w.write_all(b"GGUF")?;
    w.write_all(&3u32.to_le_bytes())?;
    w.write_all(&(plans.len() as u64).to_le_bytes())?;
    w.write_all(&(kv.len() as u64).to_le_bytes())?;
    n += 24;
    for (k, v) in &kv {
        n += write_str(w, k)?;
        w.write_all(&8u32.to_le_bytes())?; // string
        n += 4 + write_str(w, v)?;
    }
    let mut offset = 0usize;
    for p in plans {
        n += write_str(w, &p.out_name)?;
        let dims: Vec<usize> = match p.shape.as_slice() {
            [] => vec![1],
            s => s.to_vec(),
        };
        w.write_all(&(dims.len() as u32).to_le_bytes())?;
        for d in dims.iter().rev() {
            w.write_all(&(*d as u64).to_le_bytes())?;
        }
        w.write_all(&ggml_type_id(p.out).to_le_bytes())?;
        w.write_all(&(offset as u64).to_le_bytes())?;
        n += 4 + 8 * dims.len() + 4 + 8;
        offset = (offset + p.out_bytes()).next_multiple_of(ALIGNMENT);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The normalized regular Hadamard matrix, built like `comfy_kitchen._build_hadamard`.
    pub(crate) fn hadamard_matrix(n: usize) -> Vec<f32> {
        let h4 = [
            [1.0f32, 1., 1., -1.],
            [1., 1., -1., 1.],
            [1., -1., 1., 1.],
            [-1., 1., 1., 1.],
        ];
        let mut h = vec![1.0f32];
        let mut size = 1;
        while size < n {
            let mut next = vec![0.0; size * 4 * size * 4];
            for i in 0..size {
                for j in 0..size {
                    for a in 0..4 {
                        for b in 0..4 {
                            next[(i * 4 + a) * size * 4 + j * 4 + b] = h[i * size + j] * h4[a][b];
                        }
                    }
                }
            }
            h = next;
            size *= 4;
        }
        let s = 1.0 / (n as f32).sqrt();
        h.iter().map(|v| v * s).collect()
    }

    #[test]
    fn fast_regular_hadamard_matches_matrix() {
        for n in [4, 16, 64, 256] {
            let h = hadamard_matrix(n);
            let x: Vec<f32> = (0..n).map(|i| ((i * 7919) % 13) as f32 - 6.0).collect();
            let mut y = x.clone();
            regular_hadamard(&mut y);
            for i in 0..n {
                let r: f32 = (0..n).map(|j| x[j] * h[j * n + i]).sum();
                assert!((y[i] - r).abs() < 1e-4, "n={n} i={i}: {} vs {r}", y[i]);
            }
            // Involution: H H = I.
            regular_hadamard(&mut y);
            for i in 0..n {
                assert!((y[i] - x[i]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn swizzled_block_scale_index() {
        // `comfy_kitchen.from_blocked` maps (row, col) of a [256, 8] scale matrix to
        // tile (row / 128) * 2 + col / 4, then [32, 16] at (row % 32, (row % 128) / 32 * 4 + col % 4).
        assert_eq!(swizzled_index(0, 0, 2), 0);
        assert_eq!(swizzled_index(0, 3, 2), 3);
        assert_eq!(swizzled_index(32, 0, 2), 4);
        assert_eq!(swizzled_index(1, 0, 2), 16);
        assert_eq!(swizzled_index(0, 4, 2), 512);
        assert_eq!(swizzled_index(128, 0, 2), 1024);
        assert_eq!(swizzled_index(255, 7, 2), 2047);
    }

    #[test]
    fn fp8_lut_matches_candle() {
        let lut = fp8_e4m3_lut();
        let bytes: Vec<u8> = (0..=255u8).filter(|b| b & 0x7f != 0x7f).collect();
        let t = Tensor::from_vec(bytes.clone(), bytes.len(), &Device::Cpu).unwrap();
        // Reinterpret the bytes as F8E4M3 through a safetensors round trip of raw data.
        let f8 =
            Tensor::from_raw_buffer(&bytes, DType::F8E4M3, &[bytes.len()], &Device::Cpu).unwrap();
        let expected: Vec<f32> = f8.to_dtype(DType::F32).unwrap().to_vec1().unwrap();
        drop(t);
        for (b, e) in bytes.iter().zip(expected) {
            assert_eq!(lut[*b as usize], e, "byte {b:#x}");
        }
    }
}
