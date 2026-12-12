//! The minimal model abstraction the pipeline is written against (plan §4).

use candle_core::Tensor;

use crate::Result;

/// The conditioning computed from a prompt.
#[derive(Debug, Clone)]
pub struct Cond {
    /// For Krea 2: the text encoder taps, `[1, L, 12, 2560]` f32.
    pub context: Tensor,
}

/// What a denoiser predicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionKind {
    /// Rectified flow: the model predicts the velocity `v`, and `denoised = x - sigma * v`.
    Flow,
}

/// The shape of the latent space a decoder consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatentFormat {
    /// Latent channels (16 for Wan 2.1).
    pub channels: usize,
    /// Spatial compression from pixels to latents (8 for Wan 2.1).
    pub downscale: usize,
}

pub use semantic_image_core::schedule::{RefMethod, StepCache, UncondSkip};

pub trait TextEncoder {
    fn encode(&mut self, prompt: &str) -> Result<Cond>;

    /// Encodes several prompts (for example a prompt and its negative), in one pass where the
    /// encoder supports it. The default encodes them one by one.
    fn encode_batch(&mut self, prompts: &[&str]) -> Result<Vec<Cond>> {
        prompts.iter().map(|p| self.encode(p)).collect()
    }

    /// Encodes `prompt` grounded on reference views in order (work package B): the recipe's
    /// template with one numbered picture marker per view, whose image-pad embeddings are
    /// replaced by the view's [`crate::VisionFeatures`] (on this encoder's device).
    fn encode_with_references(
        &mut self,
        prompt: &str,
        views: &[crate::VisionFeatures],
    ) -> Result<Cond> {
        let _ = (prompt, views);
        Err(crate::Error::unsupported(
            "reference images with this text encoder",
        ))
    }
}

pub trait Denoiser {
    /// Precomputes whatever depends only on the conditioning and the sigmas, before the step
    /// loop; weights needed only for this may be freed.
    fn prepare(&mut self, cond: &Cond, sigmas: &[f64]) -> Result<()>;

    /// The model output for latent `x` at `sigmas[step]` of the last `prepare`.
    fn velocity(&self, x: &Tensor, step: usize) -> Result<Tensor>;

    /// Classifier-free guidance (cfg != 1): like [`Self::prepare`] for `cond`, and also
    /// prepares `uncond` for [`Self::velocity_uncond`]. Called instead of `prepare`.
    fn prepare_guided(&mut self, cond: &Cond, uncond: &Cond, sigmas: &[f64]) -> Result<()> {
        let _ = (cond, uncond, sigmas);
        Err(crate::Error::unsupported(
            "classifier-free guidance (cfg != 1) with this model",
        ))
    }

    /// The model output for the negative conditioning of the last `prepare_guided`.
    fn velocity_uncond(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let _ = (x, step);
        Err(crate::Error::unsupported(
            "classifier-free guidance (cfg != 1) with this model",
        ))
    }

    /// In-context reference latents (plan §15), each `[1, C, h, w]` in the sampler's latent
    /// space, appended to the image tokens with rope index `1..=n`; their outputs are
    /// discarded. Called before `prepare`/`prepare_guided` (which may precompute the t = 0
    /// modulation of [`RefMethod::IndexTimestepZero`]); an empty list clears them.
    fn set_reference_latents(&mut self, refs: &[Tensor], method: RefMethod) -> Result<()> {
        let _ = method;
        match refs.is_empty() {
            true => Ok(()),
            false => Err(crate::Error::unsupported(
                "reference images with this model",
            )),
        }
    }

    /// Runs the ordered reference views (clean latents `[1, C, h, w]`, sampler space) through
    /// all blocks at t = 0 in isolation and returns their per-layer K/V (work package A). It
    /// depends only on the views, their order and the weights (not the prompt or the noise),
    /// so the pipeline caches it.
    fn prefill_references(&mut self, latents: &[Tensor]) -> Result<crate::RefKv> {
        let _ = latents;
        Err(crate::Error::unsupported(
            "reference images with this denoiser",
        ))
    }

    /// The reference K/V the target attends to from the next `prepare` on; `None` clears it
    /// (and releases the denoiser's handle).
    fn set_reference_kv(&mut self, kv: Option<crate::RefKv>) -> Result<()> {
        match kv {
            None => Ok(()),
            Some(_) => Err(crate::Error::unsupported(
                "reference images with this denoiser",
            )),
        }
    }

    /// Step caching (opt-in, approximate; see [`StepCache`]). `None` turns it off. Applies
    /// from the next `prepare`.
    fn set_step_cache(&mut self, cache: Option<StepCache>) -> Result<()> {
        match cache {
            None => Ok(()),
            Some(_) => Err(crate::Error::unsupported("step caching with this model")),
        }
    }

    /// The steps whose model evaluation reused the cache since the last `prepare` (for the
    /// conditional branch; one entry per skipped step and image).
    fn skipped_steps(&self) -> Vec<usize> {
        Vec::new()
    }

    /// With step caching on: `(step, relative change of the first block's residual)` for each
    /// conditional evaluation since the last `prepare` (a threshold of 0 only measures).
    fn step_cache_changes(&self) -> Vec<(usize, f32)> {
        Vec::new()
    }

    /// Skip-layer guidance on the negative branch ([`UncondSkip`]): from the next
    /// `prepare_guided` on, [`Self::velocity_uncond`] at a step whose sigma lies in
    /// `sigma_range` (inclusive) skips these blocks. `None` turns it off.
    fn set_uncond_skip(&mut self, skip: Option<(&[usize], (f64, f64))>) -> Result<()> {
        match skip {
            None => Ok(()),
            Some(_) => Err(crate::Error::unsupported(
                "skip-layer guidance on the negative branch with this model",
            )),
        }
    }

    fn prediction(&self) -> PredictionKind {
        PredictionKind::Flow
    }
}

pub trait Encoder {
    /// Encodes images `[B, 3, H, W]` in `[0, 1]` to latents `[B, C, H/8, W/8]` in the
    /// sampler's space: the posterior mean with the latent format's `process_in` applied (the
    /// inverse of what [`Decoder::decode`] undoes).
    fn encode(&self, image: &Tensor) -> Result<Tensor>;

    /// Like [`Self::encode`], calling `on_tile(done, total)` before each tile; an error from
    /// it (such as [`crate::Error::Cancelled`]) stops the encode.
    fn encode_with(
        &self,
        image: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        on_tile(0, 1)?;
        self.encode(image)
    }
}

pub trait Decoder {
    /// Decodes latents `[B, C, h, w]` to images `[B, 3, H, W]` in `[0, 1]`.
    fn decode(&self, z: &Tensor) -> Result<Tensor>;

    /// Like [`Self::decode`], calling `on_tile(done, total)` before each tile; an error from
    /// it (such as [`crate::Error::Cancelled`]) stops the decode.
    fn decode_with(
        &self,
        z: &Tensor,
        on_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        on_tile(0, 1)?;
        self.decode(z)
    }

    fn latent_format(&self) -> LatentFormat;
}
