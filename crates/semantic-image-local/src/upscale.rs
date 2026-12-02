//! GAN super-resolution upscalers: Real-ESRGAN's RRDBNet (`RealESRGAN_x4plus`,
//! `RealESRGAN_x2plus`) and SRVGGNetCompact (`realesr-general-x4v3`).
//!
//! Sources: `basicsr/archs/rrdbnet_arch.py` and `realesrgan/archs/srvgg_arch.py` (BSD-3). The
//! architecture and its size are detected from the tensor names and shapes, so any checkpoint
//! with the official key names works (safetensors, or the official `.pth` files with their
//! `params_ema` / `params` state dict).
//!
//! - RRDBNet: `conv_first`, `blocks` residual-in-residual dense blocks (3 dense blocks of 5
//!   convs each, LeakyReLU 0.2, residual scale 0.2), `conv_body`, two nearest 2x upsamples
//!   each followed by a conv and LeakyReLU, `conv_hr`, `conv_last`. The 2x model works on the
//!   pixel-unshuffled image (12 channels at half resolution), so both reach their scale with
//!   the same two upsamples.
//! - SRVGGNetCompact: a plain stack of 3x3 convs with PReLU, a pixel shuffle and the nearest
//!   upsampled input added.
//!
//! On Metal every 3x3 conv runs on the VAE's implicit-GEMM kernel (`vae::conv_kernels`) with
//! the activation fused into its epilogue; the upsample+conv pairs run as four phase convs at
//! the low resolution (exact, 2.25x fewer FLOPs). The dense blocks write each conv's output
//! into one channel buffer whose prefixes are the next convs' inputs (no concatenation
//! copies). Elsewhere candle's conv2d computes the same network (the reference for tests).
//!
//! Large images are upscaled in tiles with a margin of context on every side whose outputs
//! are cropped away (Real-ESRGAN's `tile_pad`), so only one tile's activations exist at a
//! time; with a margin at least the receptive field the result equals the one-pass output.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};

use crate::vae::conv_kernels::{self as kernels, Act, ConvGeom};
use crate::{Error, Result};

/// An upscale stage after decoding (see [`crate::GenerateRequest::upscale`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upscale {
    /// The upscaler weights (RRDBNet or SRVGGNetCompact; safetensors or `.pth`).
    pub weights: PathBuf,
    /// The output size factor: the model's own scale, or a divisor of it (the model's output
    /// is then area-downscaled, e.g. 2x with a 4x model).
    pub factor: u32,
}

/// The network of an upscaler file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Real-ESRGAN RRDBNet: `blocks` RRDBs of `feat` channels and growth `grow`.
    Rrdb {
        scale: usize,
        blocks: usize,
        feat: usize,
        grow: usize,
    },
    /// SRVGGNetCompact with PReLU: `convs` body convs of `feat` channels.
    Compact {
        scale: usize,
        convs: usize,
        feat: usize,
    },
}

impl Arch {
    /// The model's upscaling factor.
    pub fn scale(&self) -> usize {
        match *self {
            Self::Rrdb { scale, .. } | Self::Compact { scale, .. } => scale,
        }
    }

    /// RRDBNet's pixel-unshuffle factor of the input (2 for a 2x model, 4 for 1x), else 1.
    fn unshuffle(&self) -> usize {
        match *self {
            Self::Rrdb { scale, .. } => 4 / scale,
            Self::Compact { .. } => 1,
        }
    }

    /// A rough bound of the activation bytes per input pixel at `dtype`, for the tile size.
    pub fn bytes_per_pixel(&self, dtype: DType) -> usize {
        let d = dtype.size_in_bytes();
        match *self {
            Self::Rrdb {
                scale, feat, grow, ..
            } => {
                let u = self.unshuffle();
                // Body at 1/u² of the pixels: the block inputs, the dense buffer, a conv
                // output; the upsampling tail at scale² pixels: two feature maps.
                let body = (4 * feat + 5 * grow) / (u * u);
                let tail = 2 * feat * scale * scale + 3 * feat * (scale * scale / 4).max(1);
                (body + tail) * d
            }
            Self::Compact { scale, feat, .. } => (3 * feat + 4 * 3 * scale * scale) * d,
        }
    }

    /// The receptive field radius in input pixels (how far context reaches).
    pub fn receptive_radius(&self) -> usize {
        match *self {
            Self::Rrdb { blocks, scale, .. } => {
                // conv_first + 15 convs per block + conv_body at 1/u resolution, then the tail
                // (one conv at 2/u, three at 4/u resolution) contributes less than 2 pixels.
                let u = 4 / scale;
                (2 + 15 * blocks) * u + 2
            }
            Self::Compact { convs, .. } => convs + 2,
        }
    }

    /// Detects the network from the tensors' names and shapes.
    fn detect(t: &HashMap<String, Tensor>) -> Result<Self> {
        let dims = |name: &str| -> Result<Vec<usize>> {
            Ok(t.get(name)
                .ok_or_else(|| Error::MissingTensor(name.into()))?
                .dims()
                .to_vec())
        };
        if t.contains_key("conv_first.weight") {
            let first = dims("conv_first.weight")?;
            let scale = match first[1] {
                3 => 4,
                12 => 2,
                48 => 1,
                c => {
                    return Err(Error::config(format!(
                        "RRDBNet with {c} input channels (expected 3, 12 or 48)"
                    )));
                }
            };
            let blocks = (0..)
                .take_while(|i| t.contains_key(&format!("body.{i}.rdb1.conv1.weight")))
                .count();
            let grow = dims("body.0.rdb1.conv1.weight")?[0];
            if dims("conv_last.weight")?[0] != 3 {
                return Err(Error::unsupported(
                    "RRDBNet with other than 3 output channels",
                ));
            }
            return Ok(Self::Rrdb {
                scale,
                blocks,
                feat: first[0],
                grow,
            });
        }
        if let Some(w0) = t.get("body.0.weight")
            && w0.rank() == 4
        {
            let last = (0..)
                .take_while(|i| t.contains_key(&format!("body.{i}.weight")))
                .count()
                - 1;
            if last < 2 || last % 2 != 0 {
                return Err(Error::config("SRVGGNetCompact: unexpected body layout"));
            }
            if !t.contains_key("body.1.weight") || t["body.1.weight"].rank() != 1 {
                return Err(Error::unsupported(
                    "SRVGGNetCompact without PReLU weights (only act_type prelu is supported)",
                ));
            }
            let out = dims(&format!("body.{last}.weight"))?[0];
            let scale = (1..=8).find(|s| 3 * s * s == out).ok_or_else(|| {
                Error::config(format!("SRVGGNetCompact with {out} output channels"))
            })?;
            return Ok(Self::Compact {
                scale,
                convs: (last - 2) / 2,
                feat: w0.dim(0)?,
            });
        }
        Err(Error::unsupported(
            "unknown upscaler architecture (expected Real-ESRGAN RRDBNet or SRVGGNetCompact)",
        ))
    }
}

/// Options of [`Upscaler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpscalerOptions {
    /// F16 or F32 (F16 is the default on Metal, F32 elsewhere).
    pub dtype: DType,
    /// The tile size in input pixels; `None` picks the largest that keeps the activations of
    /// one tile within [`Self::memory_budget`].
    pub tile: Option<usize>,
    /// The context margin of each tile in input pixels (cropped from the output).
    pub pad: usize,
    /// Activation memory per tile, in bytes.
    pub memory_budget: usize,
}

impl UpscalerOptions {
    pub fn for_device(device: &Device) -> Self {
        let metal = device.is_metal();
        Self {
            dtype: if metal { DType::F16 } else { DType::F32 },
            tile: None,
            pad: 24,
            memory_budget: 1 << 30,
        }
    }
}

/// A loaded upscaler.
pub struct Upscaler {
    arch: Arch,
    net: Net,
    device: Device,
    opts: UpscalerOptions,
}

impl Upscaler {
    /// Loads an upscaler file (safetensors, or a PyTorch `.pth`).
    pub fn load(path: &Path, device: &Device, opts: UpscalerOptions) -> Result<Self> {
        let tensors = read_tensors(path)?;
        Self::from_tensors(tensors, device, opts)
    }

    /// An upscaler from tensors with the official key names (on any device, any float dtype).
    pub fn from_tensors(
        tensors: HashMap<String, Tensor>,
        device: &Device,
        opts: UpscalerOptions,
    ) -> Result<Self> {
        if !matches!(opts.dtype, DType::F16 | DType::F32) {
            return Err(Error::invalid_input("the upscaler computes in F16 or F32"));
        }
        let arch = Arch::detect(&tensors)?;
        let l = Loader {
            t: &tensors,
            device,
            dtype: opts.dtype,
        };
        let lrelu = Act::Leaky(0.2);
        let net = match arch {
            Arch::Rrdb { blocks, .. } => {
                let body = (0..blocks)
                    .map(|i| {
                        let rdb = |j: usize| -> Result<[Conv; 5]> {
                            let c = |k: usize, act: Act, scale: f64| {
                                l.conv(&format!("body.{i}.rdb{j}.conv{k}"), act, scale, false)
                            };
                            Ok([
                                c(1, lrelu, 1.0)?,
                                c(2, lrelu, 1.0)?,
                                c(3, lrelu, 1.0)?,
                                c(4, lrelu, 1.0)?,
                                // The dense block's residual scale 0.2, folded in.
                                c(5, Act::None, 0.2)?,
                            ])
                        };
                        Ok([rdb(1)?, rdb(2)?, rdb(3)?])
                    })
                    .collect::<Result<Vec<_>>>()?;
                Net::Rrdb {
                    first: l.conv("conv_first", Act::None, 1.0, false)?,
                    body,
                    conv_body: l.conv("conv_body", Act::None, 1.0, false)?,
                    up1: l.conv("conv_up1", lrelu, 1.0, true)?,
                    up2: l.conv("conv_up2", lrelu, 1.0, true)?,
                    hr: l.conv("conv_hr", lrelu, 1.0, false)?,
                    last: l.conv("conv_last", Act::None, 1.0, false)?,
                }
            }
            Arch::Compact { convs, .. } => {
                let mut body = Vec::with_capacity(convs + 2);
                for i in 0..=convs {
                    body.push(
                        l.conv_prelu(&format!("body.{}", 2 * i), &format!("body.{}", 2 * i + 1))?,
                    );
                }
                body.push(l.conv(&format!("body.{}", 2 * convs + 2), Act::None, 1.0, false)?);
                Net::Compact { body }
            }
        };
        Ok(Self {
            arch,
            net,
            device: device.clone(),
            opts,
        })
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    pub fn scale(&self) -> usize {
        self.arch.scale()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The tile size in input pixels for these options.
    pub fn tile_size(&self) -> usize {
        let u = self.arch.unshuffle().max(2);
        let tile = self.opts.tile.unwrap_or_else(|| {
            let px = self.opts.memory_budget / self.arch.bytes_per_pixel(self.opts.dtype).max(1);
            // The tile with its margins within the budget, in steps of 32.
            let side = ((px as f64).sqrt() as usize).saturating_sub(2 * self.opts.pad);
            (side / 32 * 32).max(64)
        });
        (tile / u * u).max(u)
    }

    /// The number of tiles an image of `h x w` is upscaled in.
    pub fn tile_count(&self, h: usize, w: usize) -> usize {
        let t = self.tile_size();
        h.div_ceil(t) * w.div_ceil(t)
    }

    /// Upscales `image [1, 3, H, W]` (values in `[0, 1]`, any device) by `factor` (the model's
    /// scale or a divisor of it). Returns `[1, 3, factor H, factor W]` f32 on the CPU, clamped
    /// to `[0, 1]`. `progress(done, total)` is called before each tile and may cancel.
    pub fn upscale(
        &self,
        image: &Tensor,
        factor: usize,
        progress: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        let (n, c, h, w) = image.dims4()?;
        if n != 1 || c != 3 {
            return Err(Error::invalid_input(format!(
                "the upscaler takes one RGB image, not [{n}, {c}, ..]"
            )));
        }
        let scale = self.scale();
        if factor == 0 || !scale.is_multiple_of(factor) {
            return Err(Error::invalid_input(format!(
                "a {scale}x upscaler cannot upscale by {factor}x"
            )));
        }
        let down = scale / factor;
        // Reflect-pad to a multiple of the unshuffle factor (Real-ESRGAN's mod_pad).
        let u = self.arch.unshuffle();
        let image = image.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let image = reflect_pad(&image, h.next_multiple_of(u) - h, w.next_multiple_of(u) - w)?;
        let (_, _, ph, pw) = image.dims4()?;
        let tile = self.tile_size();
        let pad = self.opts.pad.next_multiple_of(u);
        let (oh, ow) = (h * factor, w * factor);
        let mut out = vec![0f32; 3 * oh * ow];
        let ys: Vec<usize> = (0..ph).step_by(tile).collect();
        let xs: Vec<usize> = (0..pw).step_by(tile).collect();
        let total = ys.len() * xs.len();
        let mut done = 0;
        for &y0 in &ys {
            for &x0 in &xs {
                progress(done, total)?;
                done += 1;
                let (y1, x1) = ((y0 + tile).min(ph), (x0 + tile).min(pw));
                let (ry0, rx0) = (y0.saturating_sub(pad), x0.saturating_sub(pad));
                let (ry1, rx1) = ((y1 + pad).min(ph), (x1 + pad).min(pw));
                let input = image.narrow(2, ry0, ry1 - ry0)?.narrow(3, rx0, rx1 - rx0)?;
                let y = self.forward(&input)?;
                let y = match down {
                    1 => y,
                    d => y.to_dtype(DType::F32)?.avg_pool2d(d)?,
                };
                // The tile's core, without the margins and the mod padding.
                let (cy0, cx0) = ((y0 - ry0) * factor, (x0 - rx0) * factor);
                let (ch, cw) = ((y1.min(h) - y0) * factor, (x1.min(w) - x0) * factor);
                if ch == 0 || cw == 0 {
                    continue;
                }
                let core = y
                    .narrow(2, cy0, ch)?
                    .narrow(3, cx0, cw)?
                    .to_dtype(DType::F32)?
                    .clamp(0f32, 1f32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for c in 0..3 {
                    for r in 0..ch {
                        let src = (c * ch + r) * cw;
                        let dst = (c * oh + y0 * factor + r) * ow + x0 * factor;
                        out[dst..dst + cw].copy_from_slice(&core[src..src + cw]);
                    }
                }
            }
        }
        Ok(Tensor::from_vec(out, (1, 3, oh, ow), &Device::Cpu)?)
    }

    /// One pass of the network over `x [1, 3, H, W]` f32 on the CPU (H, W multiples of the
    /// unshuffle factor); returns `[1, 3, scale H, scale W]` on the device, unclamped.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // A tile is a narrowed view: copy just it (not the whole image) to the device.
        let x = x.contiguous()?.to_dtype(self.opts.dtype)?;
        match &self.net {
            Net::Rrdb {
                first,
                body,
                conv_body,
                up1,
                up2,
                hr,
                last,
            } => {
                let u = self.arch.unshuffle();
                let x = match u {
                    1 => x,
                    _ => pixel_unshuffle(&x, u)?,
                };
                let feat = first.forward(&x.to_device(&self.device)?, None)?;
                let (_, nf, bh, bw) = feat.dims4()?;
                let grow = body.first().map_or(0, |b| b[0][0].out_channels());
                // The dense buffer: [x, x1, x2, x3, x4] along the channels.
                let dense = Tensor::zeros((1, nf + 4 * grow, bh, bw), feat.dtype(), &self.device)?;
                let mut h = feat.clone();
                for rrdb in body {
                    let mut r = h.clone();
                    for rdb in rrdb {
                        dense.slice_set(&r, 1, 0)?;
                        for (k, conv) in rdb[..4].iter().enumerate() {
                            let y = conv.forward(&dense.narrow(1, 0, nf + k * grow)?, None)?;
                            dense.slice_set(&y, 1, nf + k * grow)?;
                        }
                        r = rdb[4].forward(&dense, Some(&r))?;
                    }
                    h = ((r * 0.2)? + h)?;
                }
                drop(dense);
                let h = conv_body.forward(&h, Some(&feat))?;
                drop(feat);
                let h = up1.forward(&h, None)?;
                let h = up2.forward(&h, None)?;
                let h = hr.forward(&h, None)?;
                last.forward(&h, None)
            }
            Net::Compact { body } => {
                let x = x.to_device(&self.device)?;
                let mut h = x.clone();
                for conv in body {
                    h = conv.forward(&h, None)?;
                }
                let s = self.scale();
                let (_, _, xh, xw) = x.dims4()?;
                let base = x.upsample_nearest2d(xh * s, xw * s)?;
                Ok((pixel_shuffle(&h, s)? + base)?)
            }
        }
    }
}

// One instance per loaded model: the size difference of the variants does not matter.
#[allow(clippy::large_enum_variant)]
enum Net {
    Rrdb {
        first: Conv,
        body: Vec<[[Conv; 5]; 3]>,
        conv_body: Conv,
        up1: Conv,
        up2: Conv,
        hr: Conv,
        last: Conv,
    },
    Compact {
        body: Vec<Conv>,
    },
}

/// A 3x3 conv (padding 1) with bias and activation, optionally after a nearest 2x upsample.
struct Conv {
    weights: Weights,
    act: Act,
    up2: bool,
    out: usize,
}

enum Weights {
    /// candle's conv2d: `w [O, I, 3, 3]`, `b [1, O, 1, 1]`, PReLU slopes `[1, O, 1, 1]`.
    Plain {
        w: Tensor,
        b: Tensor,
        slopes: Option<Tensor>,
    },
    /// The Metal kernel's layout (phase weights for `up2`).
    Gemm(Tensor),
}

impl Conv {
    fn out_channels(&self) -> usize {
        self.out
    }

    /// `act(conv(up2?(x)) + b) (+ skip)`.
    fn forward(&self, x: &Tensor, skip: Option<&Tensor>) -> Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        match &self.weights {
            Weights::Gemm(wb) => {
                let geom = match self.up2 {
                    true => ConvGeom {
                        kh: 2,
                        kw: 2,
                        stride: 1,
                        pad_t: 1,
                        pad_l: 1,
                        oh: h + 1,
                        ow: w + 1,
                        phase: true,
                    },
                    false => ConvGeom {
                        kh: 3,
                        kw: 3,
                        stride: 1,
                        pad_t: 1,
                        pad_l: 1,
                        oh: h,
                        ow: w,
                        phase: false,
                    },
                };
                kernels::conv2d_act(x, wb, skip, geom, self.act)?
                    .ok_or_else(|| Error::unsupported("the upscaler's conv kernel needs Metal"))
            }
            Weights::Plain { w: wt, b, slopes } => {
                let x = match self.up2 {
                    true => x.upsample_nearest2d(2 * h, 2 * w)?,
                    false => x.clone(),
                };
                let y = x.conv2d(wt, 1, 1, 1, 1)?.broadcast_add(b)?;
                let y = match (self.act, slopes) {
                    (Act::None, _) => y,
                    (Act::Leaky(s), _) => y.maximum(&(&y * s as f64)?)?,
                    (Act::PRelu, Some(a)) => (y.relu()? + y.minimum(0f32)?.broadcast_mul(a)?)?,
                    (Act::PRelu, None) => unreachable!("PReLU convs carry slopes"),
                };
                Ok(match skip {
                    Some(s) => (y + s)?,
                    None => y,
                })
            }
        }
    }
}

struct Loader<'a> {
    t: &'a HashMap<String, Tensor>,
    device: &'a Device,
    dtype: DType,
}

impl Loader<'_> {
    fn get(&self, name: &str) -> Result<Tensor> {
        Ok(self
            .t
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.into()))?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?)
    }

    fn gemm(&self) -> bool {
        cfg!(feature = "metal") && self.device.is_metal()
    }

    fn finish(&self, t: Tensor) -> Result<Tensor> {
        Ok(t.to_dtype(self.dtype)?
            .contiguous()?
            .to_device(self.device)?)
    }

    /// `{name}.weight` / `{name}.bias`, the weights and bias scaled by `scale`.
    fn conv(&self, name: &str, act: Act, scale: f64, up2: bool) -> Result<Conv> {
        let w = (self.get(&format!("{name}.weight"))? * scale)?;
        let b = (self.get(&format!("{name}.bias"))? * scale)?;
        self.build(name, w, b, None, act, up2)
    }

    /// A conv followed by the PReLU `{act}.weight`.
    fn conv_prelu(&self, name: &str, act: &str) -> Result<Conv> {
        let w = self.get(&format!("{name}.weight"))?;
        let b = self.get(&format!("{name}.bias"))?;
        let a = self.get(&format!("{act}.weight"))?;
        self.build(name, w, b, Some(a), Act::PRelu, false)
    }

    fn build(
        &self,
        name: &str,
        w: Tensor,
        b: Tensor,
        slopes: Option<Tensor>,
        act: Act,
        up2: bool,
    ) -> Result<Conv> {
        let (o, _, kh, kw) = w.dims4()?;
        if (kh, kw) != (3, 3) {
            return Err(Error::config(format!(
                "{name}: expected a 3x3 conv, not {kh}x{kw}"
            )));
        }
        let weights = if self.gemm() {
            let (w, b, a) = match up2 {
                true => (
                    crate::vae::wan::phase_weights(&w)?,
                    b.repeat(4)?,
                    slopes.map(|a| a.repeat(4)).transpose()?,
                ),
                false => (w, b, slopes),
            };
            let wb = match a {
                Some(a) => kernels::gemm_weight_prelu(&w, &b, &a)?,
                None => kernels::gemm_weight(&w, &b)?,
            };
            Weights::Gemm(self.finish(wb)?)
        } else {
            Weights::Plain {
                w: self.finish(w)?,
                b: self.finish(b.reshape((1, o, 1, 1))?)?,
                slopes: slopes
                    .map(|a| self.finish(a.reshape((1, o, 1, 1))?))
                    .transpose()?,
            }
        };
        Ok(Conv {
            weights,
            act,
            up2,
            out: o,
        })
    }
}

/// Reads all tensors of an upscaler file on the CPU: safetensors, or a PyTorch checkpoint
/// (`params_ema`, else `params`, else the top-level state dict). A `module.` prefix is
/// dropped.
pub fn read_tensors(path: &Path) -> Result<HashMap<String, Tensor>> {
    let err = |reason: String| Error::Weights {
        path: path.display().to_string(),
        reason,
    };
    let pth = matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("pth" | "pt" | "ckpt" | "bin")
    );
    let tensors: Vec<(String, Tensor)> = if pth {
        let mut found = None;
        let mut last_err = None;
        for key in [Some("params_ema"), Some("params"), None] {
            match candle_core::pickle::read_all_with_key(path, key) {
                Ok(t) if !t.is_empty() => {
                    found = Some(t);
                    break;
                }
                Ok(_) => {}
                Err(e) => last_err = Some(e.to_string()),
            }
        }
        found.ok_or_else(|| err(last_err.unwrap_or_else(|| "no tensors".into())))?
    } else {
        candle_core::safetensors::load(path, &Device::Cpu)
            .map_err(|e| err(e.to_string()))?
            .into_iter()
            .collect()
    };
    Ok(tensors
        .into_iter()
        .map(|(k, v)| {
            (
                k.strip_prefix("module.").map(str::to_string).unwrap_or(k),
                v,
            )
        })
        .collect())
}

/// The architecture of an upscaler file (reads its tensors).
pub fn detect(path: &Path) -> Result<Arch> {
    Arch::detect(&read_tensors(path)?)
}

/// `[N, C, H r, W r] -> [N, C r², H, W]`, channel `c r² + i r + j` = pixel `(y r + i, x r + j)`
/// (torch's `pixel_unshuffle`).
fn pixel_unshuffle(x: &Tensor, r: usize) -> Result<Tensor> {
    let (n, c, h, w) = x.dims4()?;
    let (h, w) = (h / r, w / r);
    Ok(x.reshape((n * c, h, r, w, r))?
        .permute((0, 2, 4, 1, 3))?
        .contiguous()?
        .reshape((n, c * r * r, h, w))?)
}

/// The inverse of [`pixel_unshuffle`] (torch's `pixel_shuffle`).
fn pixel_shuffle(x: &Tensor, r: usize) -> Result<Tensor> {
    let (n, c, h, w) = x.dims4()?;
    let c = c / (r * r);
    Ok(x.reshape((n * c, r, r, h, w))?
        .permute((0, 3, 1, 4, 2))?
        .contiguous()?
        .reshape((n, c, h * r, w * r))?)
}

/// Pads `[N, C, H, W]` at the bottom and right by reflection (no edge repeat).
fn reflect_pad(x: &Tensor, bottom: usize, right: usize) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let idx = |len: usize, extra: usize| -> Result<Tensor> {
        let ids: Vec<u32> = (0..len + extra)
            .map(|i| match i < len {
                true => i,
                false => (2 * (len - 1)).saturating_sub(i),
            } as u32)
            .collect();
        Ok(Tensor::new(ids, x.device())?)
    };
    let mut x = x.clone();
    if bottom > 0 {
        x = x.index_select(&idx(h, bottom)?, 2)?;
    }
    if right > 0 {
        x = x.index_select(&idx(w, right)?, 3)?;
    }
    Ok(x)
}

/// Upscales an 8-bit image by `factor` with a loaded upscaler (see [`Upscaler::upscale`]).
pub fn upscale_rgb(
    up: &Upscaler,
    image: &crate::RgbImage,
    factor: usize,
    progress: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<crate::RgbImage> {
    let (w, h) = (image.width as usize, image.height as usize);
    let hwc = Tensor::from_vec(image.data.clone(), (h, w, 3), &Device::Cpu)?;
    let x = (hwc.permute((2, 0, 1))?.to_dtype(DType::F32)? / 255.0)?.unsqueeze(0)?;
    let y = up.upscale(&x, factor, progress)?;
    let chw: Vec<f32> = y.flatten_all()?.to_vec1()?;
    Ok(crate::RgbImage::from_chw_f32(
        &chw,
        (w * factor) as u32,
        (h * factor) as u32,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};

    /// Random weights with the official names: RRDBNet (`scale`, `blocks`) or compact.
    pub(crate) fn rrdb_tensors(
        scale: usize,
        blocks: usize,
        nf: usize,
        gc: usize,
        seed: u64,
    ) -> HashMap<String, Tensor> {
        let mut t = HashMap::new();
        let mut s = seed;
        let mut conv = |t: &mut HashMap<String, Tensor>, name: &str, o: usize, i: usize| {
            s += 1;
            let std = (1.0 / (9.0 * i as f64)).sqrt();
            t.insert(
                format!("{name}.weight"),
                (randn(&[o, i, 3, 3], s) * std).unwrap(),
            );
            t.insert(
                format!("{name}.bias"),
                (randn(&[o], s + 1000) * 0.05).unwrap(),
            );
        };
        let u = 4 / scale;
        conv(&mut t, "conv_first", nf, 3 * u * u);
        for b in 0..blocks {
            for r in 1..=3 {
                for k in 1..=5 {
                    let o = if k == 5 { nf } else { gc };
                    conv(
                        &mut t,
                        &format!("body.{b}.rdb{r}.conv{k}"),
                        o,
                        nf + (k - 1) * gc,
                    );
                }
            }
        }
        for n in ["conv_body", "conv_up1", "conv_up2", "conv_hr"] {
            conv(&mut t, n, nf, nf);
        }
        conv(&mut t, "conv_last", 3, nf);
        t
    }

    pub(crate) fn compact_tensors(
        scale: usize,
        convs: usize,
        nf: usize,
        seed: u64,
    ) -> HashMap<String, Tensor> {
        let mut t = HashMap::new();
        let mut s = seed;
        let mut conv = |t: &mut HashMap<String, Tensor>, idx: usize, o: usize, i: usize| {
            s += 1;
            let std = (1.0 / (9.0 * i as f64)).sqrt();
            t.insert(
                format!("body.{idx}.weight"),
                (randn(&[o, i, 3, 3], s) * std).unwrap(),
            );
            t.insert(
                format!("body.{idx}.bias"),
                (randn(&[o], s + 1000) * 0.05).unwrap(),
            );
        };
        conv(&mut t, 0, nf, 3);
        for i in 0..convs {
            conv(&mut t, 2 + 2 * i, nf, nf);
        }
        conv(&mut t, 2 + 2 * convs, 3 * scale * scale, nf);
        for i in 0..=convs {
            let a = ((randn(&[nf], 500 + i as u64) * 0.1).unwrap() + 0.25).unwrap();
            t.insert(format!("body.{}.weight", 2 * i + 1), a);
        }
        t
    }

    fn image(h: usize, w: usize, seed: u64) -> Tensor {
        let x = randn(&[1, 3, h, w], seed);
        // Smooth-ish values in [0, 1].
        (candle_nn::ops::sigmoid(&x).unwrap())
            .to_dtype(DType::F32)
            .unwrap()
    }

    fn cpu(tile: Option<usize>, pad: usize) -> UpscalerOptions {
        UpscalerOptions {
            dtype: DType::F32,
            tile,
            pad,
            memory_budget: 1 << 30,
        }
    }

    #[test]
    fn detects_architectures() {
        for scale in [1, 2, 4] {
            let a = Arch::detect(&rrdb_tensors(scale, 2, 8, 4, 1)).unwrap();
            assert_eq!(
                a,
                Arch::Rrdb {
                    scale,
                    blocks: 2,
                    feat: 8,
                    grow: 4
                }
            );
        }
        let a = Arch::detect(&compact_tensors(4, 3, 8, 1)).unwrap();
        assert_eq!(
            a,
            Arch::Compact {
                scale: 4,
                convs: 3,
                feat: 8
            }
        );
        assert!(Arch::detect(&HashMap::new()).is_err());
    }

    #[test]
    fn shapes_and_range() {
        let dev = Device::Cpu;
        for (t, scale) in [
            (rrdb_tensors(4, 1, 8, 4, 2), 4),
            (rrdb_tensors(2, 1, 8, 4, 3), 2),
            (compact_tensors(4, 2, 8, 4), 4),
        ] {
            let up = Upscaler::from_tensors(t, &dev, cpu(None, 8)).unwrap();
            assert_eq!(up.scale(), scale);
            // Odd sizes get reflect-padded for the 2x model's unshuffle and cropped back.
            let x = image(13, 18, 5);
            for factor in [scale, scale / 2] {
                let y = up.upscale(&x, factor, &mut |_, _| Ok(())).unwrap();
                assert_eq!(y.dims(), &[1, 3, 13 * factor, 18 * factor]);
                let v: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
                assert!(v.iter().all(|v| (0.0..=1.0).contains(v)));
            }
            assert!(up.upscale(&x, 3, &mut |_, _| Ok(())).is_err());
        }
    }

    #[test]
    fn pixel_shuffles_match_torch_order() {
        let x = Tensor::arange(0f32, 2.0 * 16.0, &Device::Cpu)
            .unwrap()
            .reshape((1, 2, 4, 4))
            .unwrap();
        let u = pixel_unshuffle(&x, 2).unwrap();
        assert_eq!(u.dims(), &[1, 8, 2, 2]);
        // Channel c*4 + i*2 + j at (y, x) is pixel (2y + i, 2x + j) of channel c.
        let v: Vec<f32> = u.flatten_all().unwrap().to_vec1().unwrap();
        let at = |c: usize, y: usize, x: usize| v[(c * 2 + y) * 2 + x];
        assert_eq!(at(1, 0, 1), 3.0); // c0, i0 j1 at (0, 1): pixel (0, 3)
        assert_eq!(at(2, 1, 0), 12.0); // c0, i1 j0 at (1, 0): pixel (3, 0)
        assert_eq!(at(4 + 3, 1, 1), 16.0 + 15.0); // c1, i1 j1 at (1, 1): pixel (3, 3)
        let back = pixel_shuffle(&u, 2).unwrap();
        assert_eq!(rel_l2(&back, &x), 0.0);
    }

    #[test]
    fn reflect_padding() {
        let x = Tensor::arange(0f32, 3.0, &Device::Cpu)
            .unwrap()
            .reshape((1, 1, 1, 3))
            .unwrap();
        let y = reflect_pad(&x, 0, 2).unwrap();
        let v: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(v, [0.0, 1.0, 2.0, 1.0, 0.0]);
    }

    /// With a margin covering the receptive field, tiles equal the one-pass result.
    #[test]
    fn tiles_equal_one_pass() {
        let dev = Device::Cpu;
        for (t, name) in [
            (rrdb_tensors(4, 1, 8, 4, 7), "x4 rrdb"),
            (rrdb_tensors(2, 1, 8, 4, 8), "x2 rrdb"),
            (compact_tensors(4, 3, 8, 9), "compact"),
        ] {
            let arch = Arch::detect(&t).unwrap();
            let pad = arch.receptive_radius();
            let one = Upscaler::from_tensors(t.clone(), &dev, cpu(Some(4096), 0)).unwrap();
            let tiled = Upscaler::from_tensors(t, &dev, cpu(Some(16), pad)).unwrap();
            let x = image(40, 36, 11);
            let a = one.upscale(&x, one.scale(), &mut |_, _| Ok(())).unwrap();
            let mut calls = 0;
            let b = tiled
                .upscale(&x, one.scale(), &mut |_, n| {
                    calls += 1;
                    assert_eq!(n, 9);
                    Ok(())
                })
                .unwrap();
            assert_eq!(calls, 9);
            let err = rel_l2(&b, &a);
            assert!(err < 1e-5, "{name}: {err}");
            // A small margin is close, not exact.
            let small = Upscaler::from_tensors(
                match name {
                    "compact" => compact_tensors(4, 3, 8, 9),
                    "x2 rrdb" => rrdb_tensors(2, 1, 8, 4, 8),
                    _ => rrdb_tensors(4, 1, 8, 4, 7),
                },
                &dev,
                cpu(Some(16), 4),
            )
            .unwrap();
            let c = small.upscale(&x, one.scale(), &mut |_, _| Ok(())).unwrap();
            assert!(rel_l2(&c, &a) < 0.1, "{name}: {}", rel_l2(&c, &a));
        }
    }

    #[test]
    fn auto_tiles_fit_the_budget() {
        let up = Upscaler::from_tensors(
            rrdb_tensors(4, 1, 64, 32, 1),
            &Device::Cpu,
            UpscalerOptions {
                dtype: DType::F16,
                tile: None,
                pad: 16,
                memory_budget: 1 << 30,
            },
        )
        .unwrap();
        let t = up.tile_size();
        let px = (t + 32) * (t + 32);
        assert!(px * up.arch().bytes_per_pixel(DType::F16) <= 1 << 30, "{t}");
        assert!(t >= 256, "{t}");
        let x2 = Upscaler::from_tensors(
            rrdb_tensors(2, 1, 64, 32, 1),
            &Device::Cpu,
            UpscalerOptions::for_device(&Device::Cpu),
        )
        .unwrap();
        assert!(x2.tile_size() > t);
        let tiny = Upscaler::from_tensors(
            rrdb_tensors(2, 1, 8, 4, 1),
            &Device::Cpu,
            UpscalerOptions::for_device(&Device::Cpu),
        )
        .unwrap();
        eprintln!(
            "tiny tile {} bpp {}",
            tiny.tile_size(),
            tiny.arch().bytes_per_pixel(DType::F32)
        );
        assert_eq!(tiny.tile_count(512, 512), 1);
    }

    /// The Metal kernels (fused activations, phase convs, the dense buffer) against the CPU.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_matches_cpu() {
        let Ok(metal) = Device::new_metal(0) else {
            return;
        };
        for t in [
            rrdb_tensors(4, 2, 16, 8, 21),
            rrdb_tensors(2, 1, 16, 8, 22),
            compact_tensors(4, 3, 16, 23),
        ] {
            let x = image(24, 20, 3);
            let cpu_up = Upscaler::from_tensors(t.clone(), &Device::Cpu, cpu(None, 8)).unwrap();
            let expected = cpu_up
                .upscale(&x, cpu_up.scale(), &mut |_, _| Ok(()))
                .unwrap();
            for dtype in [DType::F32, DType::F16] {
                let opts = UpscalerOptions {
                    dtype,
                    ..cpu(None, 8)
                };
                let up = Upscaler::from_tensors(t.clone(), &metal, opts).unwrap();
                let y = up.upscale(&x, up.scale(), &mut |_, _| Ok(())).unwrap();
                let err = rel_l2(&y, &expected);
                let tol = if dtype == DType::F32 { 1e-5 } else { 5e-3 };
                assert!(err < tol, "{dtype:?}: {err}");
            }
        }
    }
}
