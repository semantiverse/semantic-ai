//! `Decode`: the VAE decoder over a batch of latents.

use std::time::Instant;

use candle_core::Tensor;

use crate::Result;
use crate::pipeline::{BoxDecoder, CancelToken, Progress};

/// Decodes each latent, passing the images `[1, 3, H, W]` to `on_image` as they are done.
pub fn decode_each(
    decoder: &BoxDecoder,
    device: &candle_core::Device,
    latents: &[Tensor],
    progress: &mut dyn FnMut(Progress),
    cancel: &CancelToken,
    on_image: &mut dyn FnMut(usize, Tensor) -> Result<()>,
) -> Result<()> {
    latents.iter().enumerate().try_for_each(|(i, latent)| {
        cancel.check()?;
        // Finish the queued sampling work first, so decoding is timed on its own.
        let _ = device.synchronize();
        progress(Progress::Decoding);
        let t = Instant::now();
        let image = decoder.decode_with(latent, &mut |done, total| {
            cancel.check()?;
            if total > 1 {
                progress(Progress::DecodingTile {
                    i: done as u32,
                    n: total as u32,
                });
            }
            Ok(())
        })?;
        tracing::info!("decoded in {:.1?}", t.elapsed());
        on_image(i, image)
    })
}
