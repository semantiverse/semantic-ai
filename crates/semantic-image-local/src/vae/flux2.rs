//! The FLUX.2 VAE (`AutoencoderKLFlux2`, used by MOSS-Image; see `MOSS.md`).
//!
//! The sampler works in the BatchNorm-normalized, 2x2-patchified latent `[B, 128, h, w]`.
//! [`Flux2VaeDecoder`] undoes that exactly as `pipeline_moss_image.py` does: `z sqrt(var +
//! 1e-4) + mean` with the `bn` running statistics, unpatchify to `[B, 32, 2h, 2w]` (channel
//! `c 4 + dy 2 + dx`), `post_quant_conv`, the decoder, clamp to [-1, 1] and map to [0, 1].
//! [`Flux2VaeEncoder`] is the inverse with the posterior mean (diffusers
//! `Flux2Pipeline._encode_vae_image`): [0, 1] to [-1, 1], the encoder, `quant_conv`, the first
//! 32 channels, patchify, normalize.
//!
//! Both key layouts load: diffusers (`flux2-vae_small.safetensors`, the official `vae/`,
//! decoder widths `[96, 192, 384, 384]`) and ldm/ComfyUI (`flux2-vae.safetensors`, decoder
//! `[128, 256, 512, 512]`); the widths come from the tensor shapes (see [`net::Keys`]).
//!
//! Compute: the Wan VAE's convs (f16 implicit-GEMM 3x3 kernel on Metal with the residual add
//! fused, the nearest-2x upsample + conv as four phase convs at low resolution), a fused
//! GroupNorm+SiLU Metal kernel ([`kernels`]), and the mid attention in f32 in query chunks.
//! A one-pass decode of the small decoder in f16 peaks at about 1.0 GB at 1024x1024 and
//! 1.6 GB at 1152x1440 (see [`Flux2VaeDecoder::estimate_bytes`]), so the decode is one pass up
//! to [`Flux2VaeOptions::memory_budget`] and tiled above it or when
//! [`Flux2VaeOptions::tile`] is set. GroupNorm statistics then differ per tile, so tiled
//! output is close to, not equal to, the one-pass output (as with ComfyUI's tiled decode).

mod kernels;
mod net;

use candle_core::{DType, Device, Tensor};

use self::net::{DecNet, EncNet, Keys, Load};
use super::wan::{Loader, Runner, Tiling, WanVaeOptions, tile_count, tiled};
use crate::model::{Decoder, Encoder, LatentFormat};
use crate::weights::WeightSource;
use crate::{Error, Result};

/// `batch_norm_eps` of `AutoencoderKLFlux2`.
const BN_EPS: f64 = 1e-4;

/// How the VAE computes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flux2VaeOptions {
    /// F32, or F16 (half the memory, and the fast kernels on Metal). The weights are
    /// converted on load.
    pub dtype: DType,
    /// Work in overlapping tiles of this many pixels per side (`None`: one pass unless the
    /// estimate exceeds [`Self::memory_budget`]). The overlap is a quarter tile, at most 64
    /// pixels.
    pub tile: Option<usize>,
    /// Activation memory a one-pass decode or encode may use, in bytes.
    pub memory_budget: usize,
    /// `norm_num_groups` (32 in the released VAEs; not recorded in the weights).
    pub groups: usize,
    /// The largest im2col buffer of a candle 3x3 conv (CPU path), in elements.
    pub conv_chunk: usize,
    /// With a half-precision `dtype`: compute again in f32 when the output is not finite.
    pub f32_fallback: bool,
}

impl Flux2VaeOptions {
    /// F16 on Metal, F32 elsewhere; a 3 GiB one-pass budget.
    pub fn for_device(device: &Device) -> Self {
        Self {
            dtype: match device.is_metal() {
                true => DType::F16,
                false => DType::F32,
            },
            tile: None,
            memory_budget: 3 << 30,
            groups: 32,
            conv_chunk: 1 << 27,
            f32_fallback: true,
        }
    }

    /// The Wan runner's options: tiles in latents (8 pixels).
    fn runner(&self) -> WanVaeOptions {
        let tiling = match self.tile {
            None => Tiling::Auto,
            Some(px) => {
                let tile = (px / 8).max(1);
                Tiling::Tiles {
                    tile,
                    overlap: (tile / 4).clamp(1, 8),
                }
            }
        };
        WanVaeOptions {
            dtype: self.dtype,
            tiling,
            memory_budget: self.memory_budget,
            conv_chunk: self.conv_chunk,
            f32_fallback: self.f32_fallback,
        }
    }
}

/// The `bn` running statistics as `[1, 128, 1, 1]` f32: mean and `sqrt(var + eps)`.
struct LatentNorm {
    mean: Tensor,
    std: Tensor,
}

impl LatentNorm {
    fn load(src: &dyn WeightSource, keys: &Keys, device: &Device, channels: usize) -> Result<Self> {
        let stat = |s: &str| -> Result<Tensor> {
            let t = src
                .tensor_as(&keys.name(&format!("bn.{s}")), DType::F32, &Device::Cpu)?
                .flatten_all()?;
            if t.dim(0)? != channels {
                return Err(Error::config(format!(
                    "bn.{s} has {} channels, the patchified latent {channels}",
                    t.dim(0)?
                )));
            }
            Ok(t.reshape((1, channels, 1, 1))?.to_device(device)?)
        };
        Ok(Self {
            mean: stat("running_mean")?,
            std: (stat("running_var")? + BN_EPS)?.sqrt()?,
        })
    }
}

/// `[B, 4 C, h, w]` to `[B, C, 2h, 2w]`, channel `c 4 + dy 2 + dx`.
fn unpatchify(z: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = z.dims4()?;
    Ok(z.reshape(vec![b, c / 4, 2, 2, h, w])?
        .permute(vec![0, 1, 4, 2, 5, 3])?
        .reshape((b, c / 4, 2 * h, 2 * w))?)
}

/// The inverse of [`unpatchify`].
fn patchify(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    Ok(x.reshape(vec![b, c, h / 2, 2, w / 2, 2])?
        .permute(vec![0, 1, 3, 5, 2, 4])?
        .reshape((b, c * 4, h / 2, w / 2))?)
}

/// Opens the key layout and a loader in the compute dtype.
fn open<'a>(
    src: &'a dyn WeightSource,
    device: &'a Device,
    keys: &'a Keys,
    opts: &Flux2VaeOptions,
) -> Result<Load<'a>> {
    Ok(Load {
        l: Loader::new(src, device, &opts.runner())?,
        keys,
        src,
        groups: opts.groups,
    })
}

/// The decoder: sampler-space latents `[B, 128, h, w]` to images `[B, 3, 16h, 16w]` in
/// [0, 1], f32, on the decoder's device.
pub struct Flux2VaeDecoder {
    runner: Runner<DecNet>,
    norm: LatentNorm,
}

impl Flux2VaeDecoder {
    /// Loads the decoder (`decoder.*`, `post_quant_conv`, `bn`) from a VAE file in either
    /// key layout.
    pub fn load(src: &dyn WeightSource, device: &Device, opts: Flux2VaeOptions) -> Result<Self> {
        let keys = Keys::detect(src)?;
        let net = DecNet::load(&open(src, device, &keys, &opts)?)?;
        let norm = LatentNorm::load(src, &keys, device, 4 * net.latent)?;
        Ok(Self {
            runner: Runner::new(net, opts.runner(), device),
            norm,
        })
    }

    pub fn device(&self) -> &Device {
        &self.runner.device
    }

    /// The decoder widths from low to high resolution.
    pub fn widths(&self) -> &[usize] {
        &self.runner.net().widths
    }

    /// Rough peak activation bytes of a one-pass decode of a sampler-space `h x w` latent.
    pub fn estimate_bytes(&self, h: usize, w: usize, dtype: DType) -> usize {
        self.runner.net().estimate_bytes(2 * h, 2 * w, dtype)
    }

    /// The tiling of a sampler-space `h x w` latent: `None` for one pass, else `(tile,
    /// overlap)` in unpatchified latents (8 pixels).
    pub fn plan_tiles(&self, h: usize, w: usize) -> Option<(usize, usize)> {
        let net = self.runner.net();
        self.runner
            .plan_tiles(2 * h, 2 * w, &|h, w, dt| net.estimate_bytes(h, w, dt))
    }

    /// Decodes the first latent of `z` in one pass (no tiling) and returns the wall-clock time
    /// of each layer and the peak device memory, like [`super::WanVaeDecoder::profile`].
    pub fn profile(&self, z: &Tensor) -> Result<super::Profile> {
        self.runner
            .profile(&self.network_input(&z.narrow(0, 0, 1)?)?)
    }

    /// BN denormalization and unpatchify, in f32 on the device.
    fn network_input(&self, z: &Tensor) -> Result<Tensor> {
        let z = z
            .to_device(self.device())?
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.norm.std)?
            .broadcast_add(&self.norm.mean)?;
        Ok(unpatchify(&z)?.contiguous()?)
    }

    /// Like [`Decoder::decode`], calling `on_tile(done, total)` before each tile (a one-pass
    /// decode is one tile); an error from it, such as [`Error::Cancelled`], stops the decode.
    pub fn decode_with(
        &self,
        z: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        let (b, c, h, w) = z.dims4()?;
        let net = self.runner.net();
        if c != 4 * net.latent {
            return Err(Error::invalid_input(format!(
                "the FLUX.2 VAE decodes {} latent channels, got {c}",
                4 * net.latent
            )));
        }
        let tiles = self.plan_tiles(h, w);
        let per_item = tile_count(2 * h, 2 * w, tiles);
        let mut images = Vec::with_capacity(b);
        for i in 0..b {
            let zi = self.network_input(&z.narrow(0, i, 1)?)?;
            let mut done = i * per_item;
            let total = b * per_item;
            let mut run = |zt: &Tensor| -> Result<Tensor> {
                on_tile(done, total)?;
                done += 1;
                self.runner.run(zt)
            };
            let raw = match tiles {
                None => run(&zi)?,
                Some(t) => tiled(&zi, t, (1, net.upscale()), 3, &mut run)?,
            };
            images.push(((raw.clamp(-1f32, 1f32)? + 1.0)? / 2.0)?);
        }
        Ok(Tensor::cat(&images, 0)?)
    }
}

impl Decoder for Flux2VaeDecoder {
    fn decode(&self, z: &Tensor) -> Result<Tensor> {
        self.decode_with(z, &mut |_, _| Ok(()))
    }

    fn decode_with(
        &self,
        z: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        Flux2VaeDecoder::decode_with(self, z, on_tile)
    }

    fn latent_format(&self) -> LatentFormat {
        let net = self.runner.net();
        LatentFormat {
            channels: 4 * net.latent,
            downscale: 2 * net.upscale(),
        }
    }
}

/// The encoder: images `[B, 3, H, W]` in [0, 1] to sampler-space latents `[B, 128, H/16,
/// W/16]`, f32, on the encoder's device. Sizes that are not a multiple of 16 are
/// center-cropped to one.
pub struct Flux2VaeEncoder {
    runner: Runner<EncNet>,
    norm: LatentNorm,
}

impl Flux2VaeEncoder {
    /// Loads the encoder (`encoder.*`, `quant_conv`, `bn`) from a VAE file in either key
    /// layout.
    pub fn load(src: &dyn WeightSource, device: &Device, opts: Flux2VaeOptions) -> Result<Self> {
        let keys = Keys::detect(src)?;
        let net = EncNet::load(&open(src, device, &keys, &opts)?)?;
        let norm = LatentNorm::load(src, &keys, device, 4 * net.latent)?;
        Ok(Self {
            runner: Runner::new(net, opts.runner(), device),
            norm,
        })
    }

    pub fn device(&self) -> &Device {
        &self.runner.device
    }

    /// The tiling for an image of `h x w` unpatchified latents (8 pixels each): `None` for
    /// one pass, else `(tile, overlap)` in those latents.
    pub fn plan_tiles(&self, h: usize, w: usize) -> Option<(usize, usize)> {
        let net = self.runner.net();
        self.runner
            .plan_tiles(h, w, &|h, w, dt| net.estimate_bytes(h, w, dt))
    }

    /// Like [`Encoder::encode`], calling `on_tile(done, total)` before each tile; an error
    /// from it stops the encode.
    pub fn encode_with(
        &self,
        images: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        let (b, c, h, w) = images.dims4()?;
        if c != 3 {
            return Err(Error::invalid_input(format!(
                "the FLUX.2 VAE encodes RGB images, got {c} channels"
            )));
        }
        let net = self.runner.net();
        let down = net.downscale();
        let unit = 2 * down;
        let (sh, sw) = (h / unit, w / unit);
        if sh == 0 || sw == 0 {
            return Err(Error::invalid_input(format!(
                "image {w}x{h} is smaller than one latent ({unit}x{unit})"
            )));
        }
        let images =
            images
                .narrow(2, (h % unit) / 2, sh * unit)?
                .narrow(3, (w % unit) / 2, sw * unit)?;
        let (lh, lw) = (2 * sh, 2 * sw);
        let tiles = self.plan_tiles(lh, lw);
        let per_item = tile_count(lh, lw, tiles);
        let mut latents = Vec::with_capacity(b);
        for i in 0..b {
            let x = images
                .narrow(0, i, 1)?
                .to_device(self.device())?
                .to_dtype(DType::F32)?
                .affine(2.0, -1.0)?;
            let mut done = i * per_item;
            let total = b * per_item;
            let mut run = |xt: &Tensor| -> Result<Tensor> {
                on_tile(done, total)?;
                done += 1;
                self.runner.run(xt)
            };
            let mu = match tiles {
                None => run(&x)?,
                Some(t) => tiled(&x, t, (down, 1), net.latent, &mut run)?,
            };
            latents.push(
                patchify(&mu)?
                    .broadcast_sub(&self.norm.mean)?
                    .broadcast_div(&self.norm.std)?,
            );
        }
        Ok(Tensor::cat(&latents, 0)?)
    }
}

impl Encoder for Flux2VaeEncoder {
    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        self.encode_with(image, &mut |_, _| Ok(()))
    }

    fn encode_with(
        &self,
        image: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        Flux2VaeEncoder::encode_with(self, image, on_tile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::randn;

    #[test]
    fn patchify_matches_the_pipeline_layout() {
        // Channel c 4 + dy 2 + dx of the patchified latent is pixel (2 y + dy, 2 x + dx) of
        // channel c.
        let x = randn(&[1, 3, 4, 6], 1);
        let p = patchify(&x).unwrap();
        assert_eq!(p.dims(), [1, 12, 2, 3]);
        let v = |t: &Tensor, c: usize, y: usize, xx: usize| -> f32 {
            t.get(0)
                .unwrap()
                .get(c)
                .unwrap()
                .get(y)
                .unwrap()
                .get(xx)
                .unwrap()
                .to_scalar()
                .unwrap()
        };
        for c in 0..3 {
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                assert_eq!(v(&p, c * 4 + dy * 2 + dx, 1, 2), v(&x, c, 2 + dy, 4 + dx));
            }
        }
        let back = unpatchify(&p).unwrap();
        assert_eq!(crate::test_util::rel_l2(&back, &x), 0.0);
    }
}
