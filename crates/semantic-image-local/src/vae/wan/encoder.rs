//! The Wan 2.1 VAE encoder as a 2D network (plan §15), for img2img and reference images.
//!
//! `WanVAE.encode` of a single frame runs one encoder pass without a feature cache: the causal
//! convs reduce to their last temporal kernel slice like in the decoder, and
//! `Resample(downsample3d)` skips its `time_conv`, leaving a zero pad (right, bottom) and a
//! stride-2 3x3 conv. The result is the posterior mean, the first `z_dim` channels of
//! `conv1(encoder(x))`, normalised with Wan21 `process_in`.

use candle_core::{DType, Device, Tensor};
use semantic_image_core::config::wan::{DownLayer, WanVaeConfig};
use semantic_image_core::image_io::RgbImage;

use super::{
    AttnBlock, Conv, Ctx, Loader, Network, ResBlock, RmsNorm, Runner, WanVaeOptions,
    estimate_decode_bytes, latent_stats, tile_count, tiled,
};
use crate::weights::WeightSource;
use crate::{Error, Result};

/// The Wan 2.1 VAE encoder: images `[B, 3, H, W]` in `[0, 1]` to latents `[B, 16, H/8, W/8]`
/// in the sampler's space (after Wan21 `process_in`), f32, on the encoder's device.
pub struct WanVaeEncoder {
    config: WanVaeConfig,
    runner: Runner<EncNet>,
    mean: Tensor,
    std: Tensor,
}

impl WanVaeEncoder {
    /// Loads the encoder from a VAE file (`encoder.*` and `conv1.*`).
    pub fn load(src: &dyn WeightSource, device: &Device, options: WanVaeOptions) -> Result<Self> {
        let list = src.list();
        let config = WanVaeConfig::from_tensors(&list)?;
        config.check_encoder(&list)?;
        let loader = Loader::new(src, device, &options)?;
        let net = EncNet::load(&config, &loader)?;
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

    /// The tiling for an image of `h x w` latents (`8h x 8w` pixels): `None` for one pass,
    /// else `(tile, overlap)` in latents.
    pub fn plan_tiles(&self, h: usize, w: usize) -> Option<(usize, usize)> {
        // The encoder's activations are at most the decoder's at the same size.
        self.runner.plan_tiles(h, w, &|h, w, dtype| {
            estimate_decode_bytes(&self.config, h, w, dtype)
        })
    }

    /// Encodes the first image of `images` (`[N, 3, 8h, 8w]` in `[0, 1]`) in one pass and
    /// returns the wall-clock time of each layer, like [`super::WanVaeDecoder::profile`].
    pub fn profile(&self, images: &Tensor) -> Result<super::Profile> {
        let x = images
            .narrow(0, 0, 1)?
            .to_device(self.device())?
            .to_dtype(DType::F32)?
            .affine(2.0, -1.0)?;
        self.runner.profile(&x)
    }

    pub fn encode(&self, images: &Tensor) -> Result<Tensor> {
        self.encode_with(images, &mut |_, _| Ok(()))
    }

    /// Encodes one RGB image (its size cropped to a multiple of 8 as in [`Self::encode`]).
    pub fn encode_image(&self, image: &RgbImage) -> Result<Tensor> {
        let chw = image.to_chw_f32();
        let (h, w) = (image.height as usize, image.width as usize);
        self.encode(&Tensor::from_vec(chw, (1, 3, h, w), &Device::Cpu)?)
    }

    /// Like [`Self::encode`], calling `on_tile(done, total)` before each tile; an error from
    /// it stops the encode.
    ///
    /// Sizes that are not a multiple of 8 are center-cropped to one, like Comfy's
    /// `vae_encode_crop_pixels`.
    pub fn encode_with(
        &self,
        images: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        let (b, c, h, w) = images.dims4()?;
        if c != self.config.out_channels {
            return Err(Error::invalid_input(format!(
                "the VAE encodes {}-channel images, got {c}",
                self.config.out_channels
            )));
        }
        let down = self.config.upscale();
        let (lh, lw) = (h / down, w / down);
        if lh == 0 || lw == 0 {
            return Err(Error::invalid_input(format!(
                "image {w}x{h} is smaller than one latent ({down}x{down})"
            )));
        }
        let images =
            images
                .narrow(2, (h % down) / 2, lh * down)?
                .narrow(3, (w % down) / 2, lw * down)?;
        let tiles = self.plan_tiles(lh, lw);
        let per_item = tile_count(lh, lw, tiles);
        let z = self.config.z_dim;
        let mut latents = Vec::with_capacity(b);
        for i in 0..b {
            // `process_input`: [0, 1] -> [-1, 1].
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
                Some(t) => tiled(&x, t, (down, 1), z, &mut run)?,
            };
            // Wan21 `process_in`.
            latents.push(mu.broadcast_sub(&self.mean)?.broadcast_div(&self.std)?);
        }
        Ok(Tensor::cat(&latents, 0)?)
    }
}

#[derive(Clone)]
enum Down {
    Res(ResBlock),
    Resample(Conv),
}

#[derive(Clone)]
struct EncNet {
    conv1: Conv,
    downs: Vec<Down>,
    mid1: ResBlock,
    attn: AttnBlock,
    mid2: ResBlock,
    head_norm: RmsNorm,
    head_conv: Conv,
    /// `WanVAE.conv1` restricted to the mean's channels.
    mu: Conv,
}

impl EncNet {
    fn load(config: &WanVaeConfig, l: &Loader) -> Result<Self> {
        let mid = *config.encoder_dims().last().unwrap_or(&config.dim);
        let downs = config
            .down_layers()
            .into_iter()
            .enumerate()
            .map(|(i, layer)| {
                let name = format!("encoder.downsamples.{i}");
                Ok(match layer {
                    DownLayer::Res { in_dim, out_dim } => Down::Res(l.res(&name, in_dim, out_dim)?),
                    DownLayer::Down { .. } => {
                        Down::Resample(l.conv(&format!("{name}.resample.1"))?)
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv1: l.conv("encoder.conv1")?,
            downs,
            mid1: l.res("encoder.middle.0", mid, mid)?,
            attn: AttnBlock {
                norm: l.norm("encoder.middle.1.norm")?,
                to_qkv: l.conv("encoder.middle.1.to_qkv")?,
                proj: l.conv("encoder.middle.1.proj")?,
            },
            mid2: l.res("encoder.middle.2", mid, mid)?,
            head_norm: l.norm("encoder.head.0")?,
            head_conv: l.conv("encoder.head.2")?,
            mu: l.conv("conv1")?.first_outputs(config.z_dim)?,
        })
    }
}

impl Network for EncNet {
    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            conv1: self.conv1.to_dtype(dtype)?,
            downs: self
                .downs
                .iter()
                .map(|d| {
                    Ok(match d {
                        Down::Res(r) => Down::Res(r.to_dtype(dtype)?),
                        Down::Resample(c) => Down::Resample(c.to_dtype(dtype)?),
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            mid1: self.mid1.to_dtype(dtype)?,
            attn: self.attn.to_dtype(dtype)?,
            mid2: self.mid2.to_dtype(dtype)?,
            head_norm: self.head_norm.to_dtype(dtype)?,
            head_conv: self.head_conv.to_dtype(dtype)?,
            mu: self.mu.to_dtype(dtype)?,
        })
    }

    /// Images `[N, 3, H, W]` in `[-1, 1]` (any dtype, converted) to the posterior mean
    /// `[N, z, H/8, W/8]`.
    fn forward(&self, x: &Tensor, cx: Ctx) -> Result<Tensor> {
        let x = x.to_dtype(self.conv1.dtype())?;
        let mut x = self.conv1.forward(&x, cx)?;
        cx.mark("conv_in", &x)?;
        for d in &self.downs {
            x = match d {
                Down::Res(r) => r.forward(&x, cx)?,
                Down::Resample(c) => {
                    let y = c.forward_down2(&x, cx)?;
                    cx.mark("downsample conv", &y)?;
                    y
                }
            };
        }
        let x = self.mid1.forward(&x, cx)?;
        let x = self.attn.forward(&x, cx)?;
        let x = self.mid2.forward(&x, cx)?;
        let x = self.head_norm.forward_silu(&x)?;
        cx.mark("norm+silu", &x)?;
        let x = self.head_conv.forward(&x, cx)?;
        let y = self.mu.forward(&x, cx)?;
        cx.mark("conv_out", &y)?;
        Ok(y)
    }
}
