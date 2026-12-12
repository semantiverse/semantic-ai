//! The Wan 2.1 VAE decoder as a 2D network, with tiled decode (plan §5.3).
//!
//! Source: `comfy/ldm/wan/vae.py`. For a single frame the causal 3D network reduces exactly to
//! a 2D one: `WanVAE.decode` runs one decoder pass without a feature cache, each causal
//! `k x 3 x 3` conv sees two zero frames before the real one so only its last temporal kernel
//! slice matters, and `Resample(upsample3d)` skips its `time_conv`. The weights are loaded as
//! `w[:, :, -1]`.
//!
//! Memory (the decoder is run on 16 GB Macs): the activations are kept in NCHW, the 3x3 convs
//! run in row bands so candle's im2col buffer stays below [`WanVaeOptions::conv_chunk`]
//! elements, the nearest 2x upsample is done per band inside the following conv (the full
//! upsampled tensor is never built), 1x1 convs are plain matmuls, and the single-head
//! attention is chunked over queries and computed in f32. A one-shot decode of 1024x1024 in
//! f16 then peaks at about 1.3 GB; larger images are decoded in overlapping tiles.

use std::sync::Mutex;

use candle_core::{DType, Device, Tensor};
use semantic_image_core::config::wan::{
    UpLayer, WAN21_LATENT_MEAN, WAN21_LATENT_STD, WanVaeConfig,
};

mod encoder;
pub(crate) mod kernels;

pub use encoder::WanVaeEncoder;

use crate::attention::attention;
use crate::model::{Decoder, LatentFormat};
use crate::weights::WeightSource;
use crate::{Error, Result};

/// How the latent is split for decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tiling {
    /// One pass if [`estimate_decode_bytes`] fits [`WanVaeOptions::memory_budget`], else the
    /// largest square tiles that fit, with an overlap of 8 latents.
    Auto,
    /// Always one pass.
    Off,
    /// Tiles of `tile x tile` latents overlapping by `overlap` latents, blended linearly over
    /// the overlap as in Comfy's `tiled_scale`.
    Tiles { tile: usize, overlap: usize },
}

/// Options of [`WanVaeDecoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WanVaeOptions {
    /// Compute dtype: F32, or F16 (half the memory and faster on Metal). The weights are
    /// stored in BF16 and converted on load.
    pub dtype: DType,
    pub tiling: Tiling,
    /// Activation memory [`Tiling::Auto`] aims for, in bytes.
    pub memory_budget: usize,
    /// The largest im2col buffer of a 3x3 conv, in elements; bigger convs run in row bands.
    pub conv_chunk: usize,
    /// With a non-F32 `dtype`: decode again in f32 (weights converted on first use) when the
    /// output is not finite.
    pub f32_fallback: bool,
}

impl WanVaeOptions {
    /// F16 on Metal and CUDA, F32 on the CPU, automatic tiling with a 3 GiB budget.
    pub fn for_device(device: &Device) -> Self {
        let dtype = match device {
            Device::Cpu => DType::F32,
            _ => DType::F16,
        };
        Self {
            dtype,
            tiling: Tiling::Auto,
            memory_budget: 3 << 30,
            conv_chunk: 1 << 27,
            f32_fallback: true,
        }
    }
}

/// The Wan 2.1 VAE decoder. [`Decoder::decode`] takes latents in the sampler's space
/// (`[B, 16, h, w]`, before Wan21 `process_out`) and returns images `[B, 3, 8h, 8w]` in
/// `[0, 1]`, f32, on the decoder's device.
pub struct WanVaeDecoder {
    config: WanVaeConfig,
    runner: Runner<Net>,
    mean: Tensor,
    std: Tensor,
}

impl WanVaeDecoder {
    /// Loads the decoder from a VAE file (`decoder.*` and `conv2.*`; the encoder is not read).
    pub fn load(src: &dyn WeightSource, device: &Device, options: WanVaeOptions) -> Result<Self> {
        let config = WanVaeConfig::from_tensors(&src.list())?;
        let loader = Loader::new(src, device, &options)?;
        let net = Net::load(&config, &loader)?;
        let (mean, std) = latent_stats(&config, device)?;
        Ok(Self {
            mean,
            std,
            config,
            runner: Runner::new(net, options, device),
        })
    }

    pub fn config(&self) -> &WanVaeConfig {
        &self.config
    }

    pub fn options(&self) -> &WanVaeOptions {
        &self.runner.options
    }

    pub fn device(&self) -> &Device {
        &self.runner.device
    }

    /// The tiling [`Self::decode`] uses for a latent of `h x w`: `None` for one pass, else
    /// `(tile, overlap)` in latents.
    pub fn plan_tiles(&self, h: usize, w: usize) -> Option<(usize, usize)> {
        self.runner.plan_tiles(h, w, &|h, w, dtype| {
            estimate_decode_bytes(&self.config, h, w, dtype)
        })
    }

    /// Decodes the first latent of `z` in one pass (no tiling) and returns the wall-clock
    /// time of each layer and the peak device memory. The device is synchronized after every
    /// layer, so the total is slower than [`Decoder::decode`].
    pub fn profile(&self, z: &Tensor) -> Result<Profile> {
        let zi = z
            .narrow(0, 0, 1)?
            .to_device(self.device())?
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.std)?
            .broadcast_add(&self.mean)?;
        self.runner.profile(&zi)
    }

    /// Like [`Decoder::decode`], calling `on_tile(done, total)` before each tile (a one-pass
    /// decode is one tile). An error from `on_tile`, such as [`Error::Cancelled`], stops the
    /// decode.
    pub fn decode_with(
        &self,
        z: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        let (b, c, h, w) = z.dims4()?;
        if c != self.config.z_dim {
            return Err(Error::invalid_input(format!(
                "the VAE decodes {} latent channels, got {c}",
                self.config.z_dim
            )));
        }
        let up = self.config.upscale();
        let out_ch = self.config.out_channels;
        let tiles = self.plan_tiles(h, w);
        let per_item = tile_count(h, w, tiles);
        let mut images = Vec::with_capacity(b);
        for i in 0..b {
            // Wan21 `process_out`, in f32.
            let zi = z
                .narrow(0, i, 1)?
                .to_device(self.device())?
                .to_dtype(DType::F32)?
                .broadcast_mul(&self.std)?
                .broadcast_add(&self.mean)?;
            let mut done = i * per_item;
            let total = b * per_item;
            let mut run = |zt: &Tensor| -> Result<Tensor> {
                on_tile(done, total)?;
                done += 1;
                self.runner.run(zt)
            };
            let raw = match tiles {
                None => run(&zi)?,
                Some(t) => tiled(&zi, t, (1, up), out_ch, &mut run)?,
            };
            // `process_output`.
            images.push(((raw + 1.0)? / 2.0)?.clamp(0f32, 1f32)?);
        }
        Ok(Tensor::cat(&images, 0)?)
    }
}

/// The Wan21 latent mean and std as `[1, 16, 1, 1]` f32.
fn latent_stats(config: &WanVaeConfig, device: &Device) -> Result<(Tensor, Tensor)> {
    let channels = config.z_dim;
    if channels != WAN21_LATENT_MEAN.len() {
        return Err(Error::config(format!(
            "the Wan 2.1 latent format has 16 channels, the VAE {channels}"
        )));
    }
    let stats = |v: &[f32]| Tensor::from_slice(v, (1, channels, 1, 1), device);
    Ok((stats(&WAN21_LATENT_MEAN)?, stats(&WAN21_LATENT_STD)?))
}

/// Tiles per batch item of an `h x w` latent.
pub(crate) fn tile_count(h: usize, w: usize, tiles: Option<(usize, usize)>) -> usize {
    tiles.map_or(1, |(t, o)| {
        tile_starts(h, t, o).len() * tile_starts(w, t, o).len()
    })
}

/// A network of the VAE (encoder or decoder).
pub(crate) trait Network: Sized {
    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor>;
    fn to_dtype(&self, dtype: DType) -> Result<Self>;
}

/// Per-pass settings threaded through the layers.
#[derive(Clone, Copy)]
pub(crate) struct Ctx<'a> {
    /// See [`WanVaeOptions::conv_chunk`].
    pub(crate) chunk: usize,
    pub(crate) prof: Option<&'a Profiler>,
}

impl Ctx<'_> {
    /// Records the time since the last mark under `label`, if profiling.
    pub(crate) fn mark(&self, kind: &str, t: &Tensor) -> Result<()> {
        match self.prof {
            Some(p) => {
                let (_, c, h, w) = t.dims4()?;
                p.mark(format!("{kind} {c}x{h}x{w}"))
            }
            None => Ok(()),
        }
    }
}

/// A per-layer profile of one pass, see [`WanVaeDecoder::profile`].
#[derive(Debug, Clone, Default)]
pub struct Profile {
    /// Wall-clock per layer, labelled `"{kind} {C}x{H}x{W}"`, in execution order.
    pub layers: Vec<(String, std::time::Duration)>,
    /// On Metal: the largest `currentAllocatedSize` of the device seen at a layer boundary
    /// (before candle trims its buffer pool), in bytes.
    pub peak_device_bytes: Option<usize>,
}

/// Wall-clock per layer, synchronizing the device at each mark.
pub(crate) struct Profiler {
    device: Device,
    state: Mutex<(std::time::Instant, Profile)>,
}

/// The bytes the Metal device has allocated, `None` on other devices.
fn device_allocated(device: &Device) -> Option<usize> {
    match device {
        #[cfg(feature = "metal")]
        Device::Metal(m) => Some(m.metal_device().current_allocated_size()),
        _ => None,
    }
}

impl Profiler {
    fn new(device: &Device) -> Result<Self> {
        device.synchronize()?;
        Ok(Self {
            device: device.clone(),
            state: Mutex::new((std::time::Instant::now(), Profile::default())),
        })
    }

    fn mark(&self, label: String) -> Result<()> {
        let allocated = device_allocated(&self.device);
        self.device.synchronize()?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let elapsed = now - state.0;
        state.1.layers.push((label, elapsed));
        if let Some(a) = allocated {
            let peak = state.1.peak_device_bytes.get_or_insert(0);
            *peak = (*peak).max(a);
        }
        state.0 = now;
        Ok(())
    }

    fn take(&self) -> Profile {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut state.1)
    }
}

/// Runs a network in the compute dtype, with the f32 fallback and the tiling plan.
pub(crate) struct Runner<N> {
    pub(crate) options: WanVaeOptions,
    pub(crate) device: Device,
    net: N,
}

impl<N: Network> Runner<N> {
    pub(crate) fn new(net: N, options: WanVaeOptions, device: &Device) -> Self {
        Self {
            options,
            device: device.clone(),
            net,
        }
    }

    pub(crate) fn net(&self) -> &N {
        &self.net
    }

    /// `estimate(h, w, dtype)` is the activation memory of one pass over an `h x w` latent.
    pub(crate) fn plan_tiles(
        &self,
        h: usize,
        w: usize,
        estimate: &dyn Fn(usize, usize, DType) -> usize,
    ) -> Option<(usize, usize)> {
        let o = &self.options;
        let (tile, overlap) = match o.tiling {
            Tiling::Off => return None,
            Tiling::Tiles { tile, overlap } => (tile.max(1), overlap.min(tile.max(1) - 1)),
            Tiling::Auto => {
                let fits = |h, w| {
                    estimate(h, w, o.dtype) + o.conv_chunk * o.dtype.size_in_bytes()
                        <= o.memory_budget
                };
                if fits(h, w) {
                    return None;
                }
                let mut tile = h.max(w).next_multiple_of(8);
                while tile > 32 && !fits(tile, tile) {
                    tile -= 8;
                }
                (tile, 8)
            }
        };
        (h > tile || w > tile).then_some((tile, overlap))
    }

    /// One pass over an f32 input, returning f32. A non-finite half-precision result is
    /// computed again in f32 if the options allow.
    pub(crate) fn run(&self, x: &Tensor) -> Result<Tensor> {
        let cx = Ctx {
            chunk: self.options.conv_chunk,
            prof: None,
        };
        let y = self.net.forward(x, cx)?.to_dtype(DType::F32)?;
        if self.options.dtype == DType::F32 || !self.options.f32_fallback || is_finite(&y)? {
            return Ok(y);
        }
        tracing::warn!(
            "the VAE output in {:?} is not finite, computing again in f32",
            self.options.dtype
        );
        // A temporary f32 copy of the weights, dropped after this pass.
        self.net.to_dtype(DType::F32)?.forward(x, cx)
    }

    /// One pass with every layer timed (the device is synchronized after each).
    pub(crate) fn profile(&self, x: &Tensor) -> Result<Profile> {
        let prof = Profiler::new(x.device())?;
        let cx = Ctx {
            chunk: self.options.conv_chunk,
            prof: Some(&prof),
        };
        self.net.forward(x, cx)?;
        Ok(prof.take())
    }
}

impl Decoder for WanVaeDecoder {
    fn decode(&self, z: &Tensor) -> Result<Tensor> {
        WanVaeDecoder::decode_with(self, z, &mut |_, _| Ok(()))
    }

    fn decode_with(
        &self,
        z: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        WanVaeDecoder::decode_with(self, z, on_tile)
    }

    fn latent_format(&self) -> LatentFormat {
        LatentFormat {
            channels: self.config.z_dim,
            downscale: self.config.upscale(),
        }
    }
}

/// Rough peak activation memory of a one-pass decode of an `h x w` latent, excluding the conv
/// im2col bands: about five full-resolution head-width tensors live at once in a residual
/// block, plus the f32 attention at latent resolution.
pub fn estimate_decode_bytes(config: &WanVaeConfig, h: usize, w: usize, dtype: DType) -> usize {
    let up = config.upscale();
    let full = h * up * w * up * config.head_dim() * dtype.size_in_bytes();
    let tokens = h * w;
    let mid = config.decoder_dims()[0];
    let attention = tokens * mid * 4 * 6 + tokens * ATTENTION_QUERY_CHUNK * 4 * 2;
    5 * full + attention
}

/// Queries per chunk of `attention::attention`'s matmul path.
const ATTENTION_QUERY_CHUNK: usize = 1024;

fn is_finite(t: &Tensor) -> Result<bool> {
    let s = t.sum_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()?;
    Ok(s.is_finite())
}

/// Tile start offsets along an axis of `size` latents: steps of `tile - overlap`, the last
/// tile ending at `size`.
fn tile_starts(size: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if size <= tile {
        return vec![0];
    }
    let step = (tile - overlap).max(1);
    let mut starts: Vec<usize> = (0..)
        .map(|i| i * step)
        .take_while(|&s| s + tile < size)
        .collect();
    starts.push(size - tile);
    starts
}

/// Comfy's `tiled_scale` feather: weights `(t + 1) / f` over the first and last `f` samples of
/// a tile of `len`, multiplied where the ramps overlap.
fn feather(len: usize, f: usize) -> Vec<f32> {
    (0..len)
        .map(|t| {
            let mut m = 1.0;
            if f > 0 && f < len {
                if t < f {
                    m *= (t + 1) as f32 / f as f32;
                }
                if len - 1 - t < f {
                    m *= (len - t) as f32 / f as f32;
                }
            }
            m
        })
        .collect()
}

/// Maps `x [1, C, h, w]` with `f` in overlapping tiles and blends the results on the host.
///
/// Tiles are laid out on a grid of `x`'s size divided by `in_scale` (the latent grid): a tile
/// of `tile` grid cells is `tile * in_scale` input samples and must map to `tile * out_scale`
/// output samples with `out_ch` channels. The decoder uses scales `(1, 8)`, the encoder
/// `(8, 1)`. Low memory: only one tile's activations exist at a time and the output is
/// accumulated in host vectors.
pub(crate) fn tiled(
    x: &Tensor,
    (tile, overlap): (usize, usize),
    (in_scale, out_scale): (usize, usize),
    out_ch: usize,
    f: &mut dyn FnMut(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let (gh, gw) = (h / in_scale, w / in_scale);
    let (oh, ow) = (gh * out_scale, gw * out_scale);
    let mut acc = vec![0f32; out_ch * oh * ow];
    let mut weight = vec![0f32; oh * ow];
    for &y0 in &tile_starts(gh, tile, overlap) {
        for &x0 in &tile_starts(gw, tile, overlap) {
            let (th, tw) = (tile.min(gh - y0), tile.min(gw - x0));
            let xt = x
                .narrow(2, y0 * in_scale, th * in_scale)?
                .narrow(3, x0 * in_scale, tw * in_scale)?
                .contiguous()?;
            let out = f(&xt)?;
            let (ph, pw) = (th * out_scale, tw * out_scale);
            let data = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            if data.len() != out_ch * ph * pw {
                return Err(Error::invalid_input("tile function returned a wrong shape"));
            }
            let f = overlap * out_scale;
            let (my, mx) = (feather(ph, f), feather(pw, f));
            for y in 0..ph {
                let row = (y0 * out_scale + y) * ow + x0 * out_scale;
                for x in 0..pw {
                    let m = my[y] * mx[x];
                    weight[row + x] += m;
                    for c in 0..out_ch {
                        acc[c * oh * ow + row + x] += m * data[(c * ph + y) * pw + x];
                    }
                }
            }
        }
    }
    let plane = oh * ow;
    for (i, v) in acc.iter_mut().enumerate() {
        *v /= weight[i % plane];
    }
    Ok(Tensor::from_vec(acc, (1, out_ch, oh, ow), x.device())?)
}

// ------------------------------------------------------------------------------------------
// The network.

pub(crate) struct Loader<'a> {
    src: &'a dyn WeightSource,
    pub(crate) device: &'a Device,
    pub(crate) dtype: DType,
}

impl<'a> Loader<'a> {
    pub(crate) fn new(
        src: &'a dyn WeightSource,
        device: &'a Device,
        options: &WanVaeOptions,
    ) -> Result<Self> {
        if !matches!(options.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::invalid_input(format!(
                "the VAE computes in F32, F16 or BF16, not {:?}",
                options.dtype
            )));
        }
        Ok(Self {
            src,
            device,
            dtype: options.dtype,
        })
    }

    /// Reads on the CPU (BF16 is converted there, Metal may lack BF16) and moves to the
    /// device in the compute dtype.
    pub(crate) fn raw(&self, name: &str) -> Result<Tensor> {
        Ok(self.src.tensor(name, &Device::Cpu)?.to_dtype(DType::F32)?)
    }

    pub(crate) fn finish(&self, t: Tensor) -> Result<Tensor> {
        Ok(t.to_dtype(self.dtype)?
            .contiguous()?
            .to_device(self.device)?)
    }

    /// A conv: 5D causal weights reduce to their last temporal slice; 1x1 kernels become
    /// matrices; 3x3 kernels are converted to the Metal kernel's layout where it applies.
    pub(crate) fn conv(&self, name: &str) -> Result<Conv> {
        self.conv_plain(name)?.prepare(self.device, self.dtype)
    }

    /// Like [`Self::conv`], but with the 3x3 weights in their plain OIHW layout.
    pub(crate) fn conv_plain(&self, name: &str) -> Result<Conv> {
        let mut w = self.raw(&format!("{name}.weight"))?;
        if w.rank() == 5 {
            let kt = w.dim(2)?;
            w = w.narrow(2, kt - 1, 1)?.squeeze(2)?;
        }
        let (o, i, kh, kw) = w.dims4()?;
        let b = self.raw(&format!("{name}.bias"))?;
        match (kh, kw) {
            (1, 1) => Ok(Conv::Pointwise {
                w: self.finish(w.reshape((o, i))?)?,
                b: self.finish(b.reshape((o, 1))?)?,
            }),
            (3, 3) => Ok(Conv::K3(Weights::Plain {
                w: self.finish(w)?,
                b: self.finish(b.reshape((1, o, 1, 1))?)?,
            })),
            _ => Err(Error::config(format!(
                "{name}: unexpected kernel {kh}x{kw}"
            ))),
        }
    }

    fn norm(&self, name: &str) -> Result<RmsNorm> {
        let g = self.raw(&format!("{name}.gamma"))?.flatten_all()?;
        let c = g.dim(0)?;
        Ok(RmsNorm {
            gamma: self.finish((g * (c as f64).sqrt())?.reshape((1, c, 1, 1))?)?,
        })
    }

    fn res(&self, name: &str, in_dim: usize, out_dim: usize) -> Result<ResBlock> {
        Ok(ResBlock {
            norm1: self.norm(&format!("{name}.residual.0"))?,
            conv1: self.conv(&format!("{name}.residual.2"))?,
            norm2: self.norm(&format!("{name}.residual.3"))?,
            conv2: self.conv(&format!("{name}.residual.6"))?,
            shortcut: (in_dim != out_dim)
                .then(|| self.conv(&format!("{name}.shortcut")))
                .transpose()?,
        })
    }
}

#[derive(Clone)]
pub(crate) enum Conv {
    /// 1x1: `w [O, I]`, `b [O, 1]`.
    Pointwise { w: Tensor, b: Tensor },
    /// 3x3 (padding 1, or the downsample's stride 2): `w [O, I, 3, 3]`.
    K3(Weights),
    /// Nearest 2x upsample then 3x3, as four 2x2 phase convs: `w [4 O, I, 2, 2]`, see
    /// [`phase_weights`].
    Phase(Weights),
}

/// The weights of a 3x3 or phase conv: for candle's conv2d (OIHW, bias `[1, O, 1, 1]`), or
/// precomputed once in the layout of the Metal kernel (`[Cout, taps * Cin + 1]` with the bias
/// as last column, see `kernels::gemm_weight`).
#[derive(Clone)]
pub(crate) enum Weights {
    Plain { w: Tensor, b: Tensor },
    Gemm(Tensor),
}

impl Weights {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(match self {
            Self::Plain { w, b } => Self::Plain {
                w: w.to_dtype(dtype)?,
                b: b.to_dtype(dtype)?,
            },
            Self::Gemm(wb) => Self::Gemm(wb.to_dtype(dtype)?),
        })
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Plain { w, .. } | Self::Gemm(w) => w.dtype(),
        }
    }

    /// Runs the Metal kernel on [`Weights::Gemm`]; `None` for plain weights.
    fn gemm(
        &self,
        x: &Tensor,
        skip: Option<&Tensor>,
        geom: kernels::ConvGeom,
    ) -> Result<Option<Tensor>> {
        match self {
            Self::Plain { .. } => Ok(None),
            Self::Gemm(wb) => kernels::conv2d(x, wb, skip, geom)?
                .map(Some)
                .ok_or_else(|| Error::unsupported("the VAE conv kernel needs Metal, F16 or F32")),
        }
    }
}

/// Whether the 3x3 convs use the custom Metal kernel.
fn use_gemm(device: &Device, dtype: DType) -> bool {
    cfg!(feature = "metal") && device.is_metal() && matches!(dtype, DType::F16 | DType::F32)
}

impl Conv {
    pub(crate) fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(match self {
            Self::Pointwise { w, b } => Self::Pointwise {
                w: w.to_dtype(dtype)?,
                b: b.to_dtype(dtype)?,
            },
            Self::K3(w) => Self::K3(w.to_dtype(dtype)?),
            Self::Phase(w) => Self::Phase(w.to_dtype(dtype)?),
        })
    }

    /// Converts plain 3x3 and phase weights to the Metal kernel's layout if it applies.
    pub(crate) fn prepare(self, device: &Device, dtype: DType) -> Result<Self> {
        if !use_gemm(device, dtype) {
            return Ok(self);
        }
        Ok(match self {
            Self::K3(Weights::Plain { w, b }) => {
                Self::K3(Weights::Gemm(kernels::gemm_weight(&w, &b.flatten_all()?)?))
            }
            Self::Phase(Weights::Plain { w, b }) => {
                let b4 = b.flatten_all()?.repeat(4)?;
                Self::Phase(Weights::Gemm(kernels::gemm_weight(&w, &b4)?))
            }
            other => other,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        match self {
            Self::Pointwise { w, b } => pointwise(x, w, b),
            Self::K3(wts) => {
                let (_, _, h, wd) = x.dims4()?;
                if let Some(y) = wts.gemm(x, None, same3x3(h, wd))? {
                    return Ok(y);
                }
                let Weights::Plain { w, b } = wts else {
                    unreachable!("gemm weights ran above")
                };
                conv3x3(x, w, b, (h, wd), cx.chunk, &|a, e| {
                    Ok(x.narrow(2, a, e - a)?)
                })
            }
            Self::Phase(w) => phase_forward(w, x, cx),
        }
    }

    /// `self.forward(x) + skip`, fused on Metal.
    pub(crate) fn forward_skip(&self, x: &Tensor, skip: &Tensor, cx: Ctx) -> Result<Tensor> {
        if let Self::K3(wts) = self {
            let (_, _, h, wd) = x.dims4()?;
            if let Some(y) = wts.gemm(x, Some(skip), same3x3(h, wd))? {
                return Ok(y);
            }
        }
        Ok((self.forward(x, cx)? + skip)?)
    }

    /// `conv(upsample_nearest_2x(x))` as four 2x2 "phase" convs at the low resolution (exact,
    /// 2.25x fewer FLOPs than the 3x3 conv at the high resolution), see [`phase_weights`].
    pub(crate) fn forward_up2(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        match self {
            Self::Phase(w) => phase_forward(w, x, cx),
            _ => Err(Error::config("resample conv must be a phase conv")),
        }
    }

    /// The plain 3x3 kernel as phase weights for [`Self::forward_up2`].
    pub(crate) fn into_phase(self) -> Result<Self> {
        match self {
            Self::K3(Weights::Plain { w, b }) => Ok(Self::Phase(Weights::Plain {
                w: phase_weights(&w)?,
                b,
            })),
            _ => Err(Error::config("resample conv must be a plain 3x3")),
        }
    }

    pub(crate) fn dtype(&self) -> DType {
        match self {
            Self::Pointwise { w, .. } => w.dtype(),
            Self::K3(w) | Self::Phase(w) => w.dtype(),
        }
    }

    /// Keeps the first `n` output channels of a 1x1 conv.
    pub(crate) fn first_outputs(&self, n: usize) -> Result<Self> {
        match self {
            Self::Pointwise { w, b } => Ok(Self::Pointwise {
                w: w.narrow(0, 0, n)?.contiguous()?,
                b: b.narrow(0, 0, n)?.contiguous()?,
            }),
            _ => Err(Error::config("only 1x1 convs are sliced")),
        }
    }

    /// `Resample(downsample2d)`: zero pad right and bottom by one, then this 3x3 conv with
    /// stride 2 and no padding. Runs in bands of output rows like [`conv3x3`].
    pub(crate) fn forward_down2(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let Self::K3(wts) = self else {
            return Err(Error::config("downsample conv must be 3x3"));
        };
        let (n, _, h, wd) = x.dims4()?;
        // Output size with the padded input of (h + 1) x (wd + 1).
        let (oh, ow) = ((h + 1 - 3) / 2 + 1, (wd + 1 - 3) / 2 + 1);
        let geom = kernels::ConvGeom {
            kh: 3,
            kw: 3,
            stride: 2,
            pad_t: 0,
            pad_l: 0,
            oh,
            ow,
            phase: false,
        };
        if let Some(y) = wts.gemm(x, None, geom)? {
            return Ok(y);
        }
        let Weights::Plain { w, b } = wts else {
            unreachable!("gemm weights ran above")
        };
        let (o, i, _, _) = w.dims4()?;
        let per_row = n * i * 9 * ow;
        let band = (cx.chunk / per_row.max(1)).max(1).min(oh);
        // Output rows [r0, r1) read padded input rows [2 r0, 2 r1 + 1); padded row h is zero.
        let rows = |r0: usize, r1: usize| -> Result<Tensor> {
            let (a, e) = (2 * r0, 2 * r1 + 1);
            let t = x.narrow(2, a, e.min(h) - a)?.pad_with_zeros(3, 0, 1)?;
            let t = match e > h {
                true => t.pad_with_zeros(2, 0, e - h)?,
                false => t,
            };
            Ok(t.conv2d(w, 0, 2, 1, 1)?.broadcast_add(b)?)
        };
        if band >= oh {
            return rows(0, oh);
        }
        let out = Tensor::zeros((n, o, oh, ow), x.dtype(), x.device())?;
        for r0 in (0..oh).step_by(band) {
            let r1 = (r0 + band).min(oh);
            out.slice_set(&rows(r0, r1)?.contiguous()?, 2, r0)?;
        }
        Ok(out)
    }
}

/// Nearest 2x upsampling followed by a 3x3 conv (padding 1), computed at low resolution.
///
/// Output pixel `(2i + a, 2j + b)` of the 3x3 conv over the upsampled input only sees source
/// rows `i - 1 + a, i + a` and columns `j - 1 + b, j + b`: along each axis, phase 0 uses the
/// taps `[w0, w1 + w2]` and phase 1 `[w0 + w1, w2]`. With the source zero-padded by one on
/// every side, phase `(a, b)` at `(i, j)` is the valid 2x2 conv at `(i + a, j + b)`; all four
/// phases are one conv with `4 O` output channels, interleaved afterwards. Returns `[4 O, I,
/// 2, 2]`, phases `(a, b)` in the order `(0,0), (0,1), (1,0), (1,1)`.
pub(crate) fn phase_weights(w3: &Tensor) -> Result<Tensor> {
    let dtype = w3.dtype();
    let w3 = w3.to_dtype(DType::F32)?;
    // Along one axis: phase 0 -> [k0, k1 + k2], phase 1 -> [k0 + k1, k2].
    let fold = |w: &Tensor, dim: usize, phase: usize| -> Result<Tensor> {
        let k = |i| w.narrow(dim, i, 1);
        Ok(match phase {
            0 => Tensor::cat(&[k(0)?, (k(1)? + k(2)?)?], dim)?,
            _ => Tensor::cat(&[(k(0)? + k(1)?)?, k(2)?], dim)?,
        })
    };
    let mut phases = Vec::with_capacity(4);
    for a in 0..2 {
        let rows = fold(&w3, 2, a)?;
        for b in 0..2 {
            phases.push(fold(&rows, 3, b)?);
        }
    }
    Ok(Tensor::cat(&phases, 0)?.to_dtype(dtype)?.contiguous()?)
}

/// The upsampling phase conv with weights from [`phase_weights`].
fn phase_forward(wts: &Weights, x: &Tensor, cx: Ctx) -> Result<Tensor> {
    let (n, i, h, w) = x.dims4()?;
    let geom = kernels::ConvGeom {
        kh: 2,
        kw: 2,
        stride: 1,
        pad_t: 1,
        pad_l: 1,
        oh: h + 1,
        ow: w + 1,
        phase: true,
    };
    if let Some(y) = wts.gemm(x, None, geom)? {
        return Ok(y);
    }
    let Weights::Plain { w: wp, b } = wts else {
        unreachable!("gemm weights ran above")
    };
    let o = wp.dim(0)? / 4;
    let padded = x.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?;
    // Low-res output rows per band; a band of `rb` rows reads `rb + 2` padded rows.
    let per_row = n * i * 4 * (w + 1);
    let band = (cx.chunk / per_row.max(1)).max(1).min(h);
    let out = Tensor::zeros((n, o, 2 * h, 2 * w), x.dtype(), x.device())?;
    for r0 in (0..h).step_by(band) {
        let rb = band.min(h - r0);
        // Valid 2x2 conv rows [r0, r0 + rb + 1) of the padded input.
        let y = padded.narrow(2, r0, rb + 2)?.conv2d(wp, 0, 1, 1, 1)?;
        let phase = |p: usize, a: usize, b: usize| -> Result<Tensor> {
            Ok(y.narrow(1, p * o, o)?.narrow(2, a, rb)?.narrow(3, b, w)?)
        };
        // [n, o, rb, 2 (a), w, 2 (b)] -> [n, o, 2 rb, 2 w]
        let row = |a: usize| -> Result<Tensor> {
            Ok(Tensor::stack(
                &[phase(2 * a, a, 0)?, phase(2 * a + 1, a, 1)?],
                4,
            )?)
        };
        let y = Tensor::stack(&[row(0)?, row(1)?], 3)?
            .reshape((n, o, 2 * rb, 2 * w))?
            .broadcast_add(b)?;
        if band >= h {
            return Ok(y);
        }
        out.slice_set(&y, 2, 2 * r0)?;
    }
    Ok(out)
}

/// The geometry of a 3x3 conv with padding 1 over `h x w`.
fn same3x3(h: usize, w: usize) -> kernels::ConvGeom {
    kernels::ConvGeom {
        kh: 3,
        kw: 3,
        stride: 1,
        pad_t: 1,
        pad_l: 1,
        oh: h,
        ow: w,
        phase: false,
    }
}

/// A 1x1 conv as a matmul over the channel axis, output contiguous NCHW.
fn pointwise(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (n, c, h, wd) = x.dims4()?;
    let x = x.contiguous()?.reshape((n, c, h * wd))?;
    let o = w.dim(0)?;
    let y = batched_left_matmul(w, &x)?.broadcast_add(b)?;
    Ok(y.reshape((n, o, h, wd))?)
}

/// `w [O, C] @ x [N, C, L]` as N plain 2D matmuls (no stride-0 batch for the GPU kernels).
fn batched_left_matmul(w: &Tensor, x: &Tensor) -> Result<Tensor> {
    let n = x.dim(0)?;
    let ys = (0..n)
        .map(|i| Ok(w.matmul(&x.get(i)?)?.unsqueeze(0)?))
        .collect::<Result<Vec<_>>>()?;
    Ok(match n {
        1 => ys.into_iter().next().expect("one item"),
        _ => Tensor::cat(&ys, 0)?,
    })
}

/// A 3x3 conv with zero padding 1 over an input of `h x width` whose row ranges `[a, e)`
/// come from `rows`. Runs in bands of output rows so that the im2col buffer stays below `chunk`
/// elements; each band reads one halo row on either side and drops the outputs of the halo.
fn conv3x3(
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    (h, width): (usize, usize),
    chunk: usize,
    rows: &dyn Fn(usize, usize) -> Result<Tensor>,
) -> Result<Tensor> {
    let (n, _, _, _) = x.dims4()?;
    let (o, i, _, _) = w.dims4()?;
    let per_row = n * i * 9 * width;
    let band = (chunk / per_row.max(1)).max(1);
    if band >= h {
        return Ok(rows(0, h)?.conv2d(w, 1, 1, 1, 1)?.broadcast_add(b)?);
    }
    let out = Tensor::zeros((n, o, h, width), x.dtype(), x.device())?;
    for r0 in (0..h).step_by(band) {
        let r1 = (r0 + band).min(h);
        let (a, e) = (r0.saturating_sub(1), (r1 + 1).min(h));
        let y = rows(a, e)?
            .conv2d(w, 1, 1, 1, 1)?
            .narrow(2, r0 - a, r1 - r0)?
            .broadcast_add(b)?
            .contiguous()?;
        out.slice_set(&y, 2, r0)?;
    }
    Ok(out)
}

/// Wan's `RMS_norm`: `F.normalize` over the channels (L2, eps 1e-12) times `sqrt(C) gamma`
/// (folded into `gamma` on load).
#[derive(Clone)]
struct RmsNorm {
    gamma: Tensor,
}

/// Rows per band of the f32 norm statistics, bounding the f32 copy for half-precision inputs.
const NORM_BAND_ELEMS: usize = 1 << 25;

impl RmsNorm {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            gamma: self.gamma.to_dtype(dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.apply(x, false)
    }

    /// `silu(norm(x))`.
    fn forward_silu(&self, x: &Tensor) -> Result<Tensor> {
        self.apply(x, true)
    }

    fn apply(&self, x: &Tensor, silu: bool) -> Result<Tensor> {
        if let Some(y) = kernels::channel_norm(x, &self.gamma, silu)? {
            return Ok(y);
        }
        let inv = inv_channel_norm(x)?;
        let y = x.broadcast_mul(&inv)?.broadcast_mul(&self.gamma)?;
        Ok(if silu { y.silu()? } else { y })
    }
}

/// `1 / max(||x||_2, 1e-12)` over the channel axis, `[N, 1, H, W]` in `x`'s dtype. The sums
/// of squares are computed in f32 (an f16 sum of 384 squares overflows easily), in row bands
/// for half-precision inputs. The sum over channels is a `ones [1, C]` matmul.
fn inv_channel_norm(x: &Tensor) -> Result<Tensor> {
    let (n, c, h, w) = x.dims4()?;
    let ones = Tensor::ones((1, c), DType::F32, x.device())?;
    let sumsq = |t: &Tensor| -> Result<Tensor> {
        let rows = t.dim(2)?;
        let t = t.to_dtype(DType::F32)?.sqr()?.reshape((n, c, rows * w))?;
        batched_left_matmul(&ones, &t)?
            .reshape((n, 1, rows, w))
            .map_err(Into::into)
    };
    let ss = if x.dtype() == DType::F32 {
        sumsq(&x.contiguous()?)?
    } else {
        let band = (NORM_BAND_ELEMS / (n * c * w).max(1)).max(1);
        let parts = (0..h)
            .step_by(band)
            .map(|r| sumsq(&x.narrow(2, r, band.min(h - r))?))
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&parts, 2)?
    };
    let inv = ss.sqrt()?.maximum(1e-12)?.recip()?;
    let inv = match x.dtype() {
        DType::F16 => inv.minimum(f64::from(half::f16::MAX))?,
        _ => inv,
    };
    Ok(inv.to_dtype(x.dtype())?)
}

#[derive(Clone)]
struct ResBlock {
    norm1: RmsNorm,
    conv1: Conv,
    norm2: RmsNorm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

impl ResBlock {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            norm1: self.norm1.to_dtype(dtype)?,
            conv1: self.conv1.to_dtype(dtype)?,
            norm2: self.norm2.to_dtype(dtype)?,
            conv2: self.conv2.to_dtype(dtype)?,
            shortcut: self
                .shortcut
                .as_ref()
                .map(|s| s.to_dtype(dtype))
                .transpose()?,
        })
    }

    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let h = self.norm1.forward_silu(x)?;
        cx.mark("norm+silu", &h)?;
        let h = self.conv1.forward(&h, cx)?;
        cx.mark("conv3x3", &h)?;
        let h = self.norm2.forward_silu(&h)?;
        cx.mark("norm+silu", &h)?;
        let skip = match &self.shortcut {
            Some(s) => {
                let s = s.forward(x, cx)?;
                cx.mark("shortcut", &s)?;
                s
            }
            None => x.clone(),
        };
        let y = self.conv2.forward_skip(&h, &skip, cx)?;
        cx.mark("conv3x3 + residual", &y)?;
        Ok(y)
    }
}

/// Single-head self-attention over all pixels, scale `1/sqrt(C)`, computed in f32.
#[derive(Clone)]
struct AttnBlock {
    norm: RmsNorm,
    to_qkv: Conv,
    proj: Conv,
}

impl AttnBlock {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            norm: self.norm.to_dtype(dtype)?,
            to_qkv: self.to_qkv.to_dtype(dtype)?,
            proj: self.proj.to_dtype(dtype)?,
        })
    }

    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let (n, c, h, w) = x.dims4()?;
        let qkv = self.to_qkv.forward(&self.norm.forward(x)?, cx)?;
        cx.mark("attention qkv", &qkv)?;
        let qkv = qkv.to_dtype(DType::F32)?.reshape((n, 3 * c, h * w))?;
        // [N, C, HW] -> [N, 1, HW, C]
        let part = |i: usize| -> Result<Tensor> {
            Ok(qkv
                .narrow(1, i * c, c)?
                .transpose(1, 2)?
                .contiguous()?
                .unsqueeze(1)?)
        };
        let q = (part(0)? * (1.0 / (c as f64).sqrt()))?;
        let a = attention(&q, &part(1)?, &part(2)?, 1.0, false)?;
        // [N, 1, HW, C] -> [N, C, H, W]
        let a = a
            .squeeze(1)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n, c, h, w))?
            .to_dtype(x.dtype())?;
        cx.mark("attention", &a)?;
        let y = (self.proj.forward(&a, cx)? + x)?;
        cx.mark("attention proj", &y)?;
        Ok(y)
    }
}

#[derive(Clone)]
enum Up {
    Res(ResBlock),
    Resample(Conv),
}

#[derive(Clone)]
struct Net {
    conv2: Conv,
    conv1: Conv,
    mid1: ResBlock,
    attn: AttnBlock,
    mid2: ResBlock,
    ups: Vec<Up>,
    head_norm: RmsNorm,
    head_conv: Conv,
}

impl Net {
    fn load(config: &WanVaeConfig, l: &Loader) -> Result<Self> {
        let mid = config.decoder_dims()[0];
        let ups = config
            .up_layers()
            .into_iter()
            .enumerate()
            .map(|(i, layer)| {
                let name = format!("decoder.upsamples.{i}");
                Ok(match layer {
                    UpLayer::Res { in_dim, out_dim } => Up::Res(l.res(&name, in_dim, out_dim)?),
                    UpLayer::Up { .. } => Up::Resample(
                        l.conv_plain(&format!("{name}.resample.1"))?
                            .into_phase()?
                            .prepare(l.device, l.dtype)?,
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv2: l.conv("conv2")?,
            conv1: l.conv("decoder.conv1")?,
            mid1: l.res("decoder.middle.0", mid, mid)?,
            attn: AttnBlock {
                norm: l.norm("decoder.middle.1.norm")?,
                to_qkv: l.conv("decoder.middle.1.to_qkv")?,
                proj: l.conv("decoder.middle.1.proj")?,
            },
            mid2: l.res("decoder.middle.2", mid, mid)?,
            ups,
            head_norm: l.norm("decoder.head.0")?,
            head_conv: l.conv("decoder.head.2")?,
        })
    }
}

impl Network for Net {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            conv2: self.conv2.to_dtype(dtype)?,
            conv1: self.conv1.to_dtype(dtype)?,
            mid1: self.mid1.to_dtype(dtype)?,
            attn: self.attn.to_dtype(dtype)?,
            mid2: self.mid2.to_dtype(dtype)?,
            ups: self
                .ups
                .iter()
                .map(|u| {
                    Ok(match u {
                        Up::Res(r) => Up::Res(r.to_dtype(dtype)?),
                        Up::Resample(c) => Up::Resample(c.to_dtype(dtype)?),
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            head_norm: self.head_norm.to_dtype(dtype)?,
            head_conv: self.head_conv.to_dtype(dtype)?,
        })
    }

    /// Denormalised latents `[N, z, h, w]` (any dtype, converted) to the raw output.
    fn forward(&self, z: &Tensor, cx: Ctx) -> Result<Tensor> {
        let z = z.to_dtype(self.conv1.dtype())?;
        let x = self.conv2.forward(&z, cx)?;
        let x = self.conv1.forward(&x, cx)?;
        cx.mark("conv_in", &x)?;
        let x = self.mid1.forward(&x, cx)?;
        let x = self.attn.forward(&x, cx)?;
        let mut x = self.mid2.forward(&x, cx)?;
        for up in &self.ups {
            x = match up {
                Up::Res(r) => r.forward(&x, cx)?,
                Up::Resample(c) => {
                    let y = c.forward_up2(&x, cx)?;
                    cx.mark("upsample conv", &y)?;
                    y
                }
            };
        }
        let x = self.head_norm.forward_silu(&x)?;
        cx.mark("norm+silu", &x)?;
        let y = self.head_conv.forward(&x, cx)?;
        cx.mark("conv_out", &y)?;
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{SafetensorsWriter, randn, rel_l2, tempdir};
    use crate::weights::SafetensorsWeights;

    fn cx(chunk: usize) -> Ctx<'static> {
        Ctx { chunk, prof: None }
    }

    /// Direct causal 3D conv of one frame `x [I, H, W]` with `w [O, I, kt, 3, 3]`: `kt - 1`
    /// zero frames before the frame, zero padding 1 in space.
    fn naive_causal_conv3d(
        x: &[f32],
        (i, h, w): (usize, usize, usize),
        wt: &[f32],
        o: usize,
        kt: usize,
        b: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0f32; o * h * w];
        for oc in 0..o {
            for y in 0..h {
                for xx in 0..w {
                    let mut s = b[oc];
                    for ic in 0..i {
                        for t in 0..kt {
                            // Frame index in the padded clip: kt - 1 is the real frame.
                            if t != kt - 1 {
                                continue; // zero frame
                            }
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let (sy, sx) = (
                                        y as isize + ky as isize - 1,
                                        xx as isize + kx as isize - 1,
                                    );
                                    if sy < 0 || sx < 0 || sy >= h as isize || sx >= w as isize {
                                        continue;
                                    }
                                    let wv = wt[(((oc * i + ic) * kt + t) * 3 + ky) * 3 + kx];
                                    s += wv * x[(ic * h + sy as usize) * w + sx as usize];
                                }
                            }
                        }
                    }
                    out[(oc * h + y) * w + xx] = s;
                }
            }
        }
        out
    }

    fn loader_for(tensors: Vec<(&str, Tensor)>) -> (crate::test_util::TempDir, SafetensorsWeights) {
        let dir = tempdir().unwrap();
        let path = dir.path().join("w.safetensors");
        let mut writer = SafetensorsWriter::new();
        for (name, t) in tensors {
            writer.tensor(name, t);
        }
        writer.write(&path).unwrap();
        let src = SafetensorsWeights::open(&path).unwrap();
        (dir, src)
    }

    #[test]
    fn causal_conv3d_reduces_to_last_slice() {
        let (i, o, h, w) = (5, 4, 7, 6);
        let wt = randn(&[o, i, 3, 3, 3], 1);
        let b = randn(&[o], 2);
        let x = randn(&[1, i, h, w], 3);
        let (_dir, src) = loader_for(vec![("c.weight", wt.clone()), ("c.bias", b.clone())]);
        let l = Loader {
            src: &src,
            device: &Device::Cpu,
            dtype: DType::F32,
        };
        let conv = l.conv("c").unwrap();
        let expected = naive_causal_conv3d(
            &x.flatten_all().unwrap().to_vec1().unwrap(),
            (i, h, w),
            &wt.flatten_all().unwrap().to_vec1().unwrap(),
            o,
            3,
            &b.to_vec1().unwrap(),
        );
        let expected = Tensor::from_vec(expected, (1, o, h, w), &Device::Cpu).unwrap();
        // One pass, and in bands of one and two rows.
        for chunk in [1 << 20, 1, i * 9 * w * 2] {
            let y = conv.forward(&x, cx(chunk)).unwrap();
            assert!(
                rel_l2(&y, &expected) < 1e-6,
                "chunk {chunk}: {}",
                rel_l2(&y, &expected)
            );
        }
    }

    #[test]
    fn banded_upsample_conv_matches_full() {
        let (i, o, h, w) = (3, 2, 5, 4);
        let (_dir, src) = loader_for(vec![
            ("c.weight", randn(&[o, i, 3, 3], 4)),
            ("c.bias", randn(&[o], 5)),
        ]);
        let l = Loader {
            src: &src,
            device: &Device::Cpu,
            dtype: DType::F32,
        };
        let conv = l.conv("c").unwrap();
        let x = randn(&[1, i, h, w], 6);
        let up = x.upsample_nearest2d(2 * h, 2 * w).unwrap();
        let expected = conv.forward(&up, cx(1 << 20)).unwrap();
        let phase = conv.into_phase().unwrap();
        for chunk in [1 << 20, 1, i * 4 * (w + 1) * 2] {
            let y = phase.forward_up2(&x, cx(chunk)).unwrap();
            assert_eq!(y.dims(), [1, o, 2 * h, 2 * w]);
            assert!(rel_l2(&y, &expected) < 1e-6, "chunk {chunk}");
        }
    }

    #[test]
    fn rms_norm_matches_normalize() {
        let x = (randn(&[1, 6, 3, 4], 7) * 50.0).unwrap();
        let gamma = randn(&[6], 8);
        let norm = RmsNorm {
            gamma: (gamma.reshape((1, 6, 1, 1)).unwrap() * 6f64.sqrt()).unwrap(),
        };
        let y = norm.forward(&x).unwrap();
        let l2 = x.sqr().unwrap().sum_keepdim(1).unwrap().sqrt().unwrap();
        let expected = x
            .broadcast_div(&l2)
            .unwrap()
            .broadcast_mul(&gamma.reshape((1, 6, 1, 1)).unwrap())
            .unwrap()
            .affine(6f64.sqrt(), 0.0)
            .unwrap();
        assert!(rel_l2(&y, &expected) < 1e-6);
        // f16 with large values: the f32 statistics keep it finite and accurate.
        let x16 = (x * 100.0).unwrap().to_dtype(DType::F16).unwrap();
        let norm16 = norm.to_dtype(DType::F16).unwrap();
        let y16 = norm16.forward(&x16).unwrap();
        assert!(
            rel_l2(&y16, &expected) < 2e-3,
            "{}",
            rel_l2(&y16, &expected)
        );
    }

    #[test]
    fn tile_layout() {
        assert_eq!(tile_starts(10, 16, 4), [0]);
        assert_eq!(tile_starts(16, 16, 4), [0]);
        assert_eq!(tile_starts(17, 16, 4), [0, 1]);
        assert_eq!(tile_starts(40, 16, 4), [0, 12, 24]);
        assert_eq!(tile_starts(41, 16, 4), [0, 12, 24, 25]);
        assert_eq!(feather(6, 2), [0.5, 1.0, 1.0, 1.0, 1.0, 0.5]);
        assert_eq!(feather(3, 4), [1.0; 3]);
    }

    #[test]
    fn tiled_blending_is_exact_for_local_decoders() {
        // A per-pixel decoder (nearest 4x upsample of 3 of 5 channels, squared): any tiling
        // must reproduce it exactly.
        let z = randn(&[1, 5, 13, 9], 9);
        let mut f = |t: &Tensor| -> Result<Tensor> {
            let (_, _, h, w) = t.dims4()?;
            Ok(t.narrow(1, 1, 3)?.upsample_nearest2d(4 * h, 4 * w)?.sqr()?)
        };
        let expected = f(&z).unwrap();
        for (tile, overlap) in [(4, 2), (5, 1), (8, 3), (16, 4), (3, 0)] {
            let y = tiled(&z, (tile, overlap), (1, 4), 3, &mut f).unwrap();
            assert!(
                rel_l2(&y, &expected) < 1e-6,
                "tile {tile} overlap {overlap}"
            );
        }
    }
}
