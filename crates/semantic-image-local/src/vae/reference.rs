//! Reference views through the VAE encoder (REFERENCE_PLAN.md, package C).
//!
//! [`encode_reference`] turns a [`PreparedView`] into the normalised clean latent the DiT's
//! reference path takes: the Wan posterior mean with the Krea (Wan21) normalisation
//! `(mu - mean) / std` applied exactly once (inside [`WanVaeEncoder::encode`]), the singleton
//! frame dropped, `[1, 16, H/8, W/8]` f32. Like Comfy's `VAEEncode` it uses the mean, never a
//! posterior sample, so the result is a deterministic function of the view and the encoder:
//! [`latent_cache_key`] is a sound cache key for it and for the reference K/V built from it.

use candle_core::{DType, Device, Tensor};
use semantic_image_core::reference::PreparedView;
use sha2::{Digest, Sha256};

use super::WanVaeEncoder;
use crate::{Error, Result};

/// Encodes one prepared view: `[1, 16, H/8, W/8]` f32 on the encoder's device.
pub fn encode_reference(encoder: &WanVaeEncoder, view: &PreparedView) -> Result<Tensor> {
    let (w, h) = (view.vae.width as usize, view.vae.height as usize);
    if w % 16 != 0 || h % 16 != 0 {
        return Err(Error::invalid_input(format!(
            "reference VAE input {w}x{h} is not a multiple of 16"
        )));
    }
    let pixels = Tensor::from_slice(&view.vae.data, (1, 3, h, w), &Device::Cpu)?;
    let latent = encoder.encode(&pixels)?;
    let (lh, lw) = view.latent_hw();
    let z = encoder.config().z_dim;
    if latent.dims() != [1, z, lh, lw] {
        return Err(Error::invalid_input(format!(
            "reference latent {:?}, expected [1, {z}, {lh}, {lw}]",
            latent.dims()
        )));
    }
    Ok(latent)
}

/// Cache key of an encoded reference latent: the view digest, the VAE weights' identity
/// (`vae_fingerprint`, e.g. the file's SHA-256) and the encoder's compute dtype and tiling
/// (which change the result within tolerance).
pub fn latent_cache_key(
    view: &PreparedView,
    vae_fingerprint: &str,
    encoder: &WanVaeEncoder,
) -> [u8; 32] {
    let (lh, lw) = view.latent_hw();
    let mut h = Sha256::new();
    h.update(b"wan21-mean-krea-norm-v1");
    h.update(view.digest);
    h.update(vae_fingerprint.as_bytes());
    h.update([0]);
    h.update(format!("{:?}", encoder.options().dtype).as_bytes());
    h.update(format!("{:?}", encoder.plan_tiles(lh, lw)).as_bytes());
    h.finalize().into()
}

/// Packs a latent `[B, C, H, W]` into DiT reference tokens `[B, H/2 * W/2, C * 4]`: 2x2
/// patches in raster order, features in (channel, dy, dx) order (`b c (h ph) (w pw) -> b (h
/// w) (c ph pw)`), as in the ReID pipeline and Ostris' `_pack_refs`.
pub fn pack_latent_tokens(latent: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = latent.dims4()?;
    if h % 2 != 0 || w % 2 != 0 {
        return Err(Error::invalid_input(format!(
            "reference latent {h}x{w} is not a multiple of the 2x2 patch"
        )));
    }
    Ok(latent
        .reshape((b, c, h / 2, 2, w / 2, 2))?
        .permute((0, 2, 4, 1, 3, 5))?
        .reshape((b, h / 2 * (w / 2), c * 4))?
        .contiguous()?
        .to_dtype(DType::F32)?)
}
