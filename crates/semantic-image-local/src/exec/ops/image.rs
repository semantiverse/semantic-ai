//! `EncodeImages`: the VAE encoder over input images (init and joint reference images).

use std::time::Instant;

use candle_core::Tensor;

use crate::Result;
use crate::pipeline::{BoxEncoder, CancelToken, PipelineOptions, Progress};

/// VAE-encodes images `[1, 3, H, W]` in `[0, 1]`.
pub fn encode_pixels(
    encoder: &BoxEncoder,
    opts: &PipelineOptions,
    images: &[Tensor],
    progress: &mut dyn FnMut(Progress),
    cancel: &CancelToken,
) -> Result<Vec<Tensor>> {
    progress(Progress::EncodingImages {
        images: images.len(),
    });
    let t = Instant::now();
    let latents = images
        .iter()
        .map(|i| encoder.encode_with(&i.to_device(&opts.device)?, &mut |_, _| cancel.check()))
        .collect::<Result<Vec<Tensor>>>()?;
    tracing::info!("{} images encoded in {:.1?}", latents.len(), t.elapsed());
    Ok(latents)
}
