//! `Upscale`: the GAN upscaler over decoded images (calls [`crate::upscale`]).

use std::time::Instant;

use semantic_image_core::image_io::RgbImage;

use crate::Result;
use crate::pipeline::{CancelToken, Progress};
use crate::upscale::{Upscaler, upscale_rgb};

/// Upscales each image by `factor` and passes it to `on_image`.
pub fn upscale_each(
    model: &Upscaler,
    factor: u32,
    images: &[RgbImage],
    progress: &mut dyn FnMut(Progress),
    cancel: &CancelToken,
    on_image: &mut dyn FnMut(u32, RgbImage) -> Result<()>,
) -> Result<()> {
    images.iter().enumerate().try_for_each(|(i, image)| {
        cancel.check()?;
        progress(Progress::UpscalingImage { factor });
        let t = Instant::now();
        let out = upscale_rgb(model, image, factor as usize, &mut |done, total| {
            cancel.check()?;
            if total > 1 {
                progress(Progress::UpscalingTile {
                    i: done as u32,
                    n: total as u32,
                });
            }
            Ok(())
        })?;
        tracing::info!(
            "upscaled {}x{} to {}x{} in {:.1?}",
            image.width,
            image.height,
            out.width,
            out.height,
            t.elapsed()
        );
        on_image(i as u32, out)
    })
}
