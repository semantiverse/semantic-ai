//! `Sample`: the denoiser over all passes (moved `denoise_batch`): the reference K/V prefill,
//! `prepare` over all model sigmas, the steps of every resolution, previews and captures.

use std::time::Instant;

use candle_core::Tensor;

use crate::Result;
use crate::pipeline::{
    BoxDenoiser, CancelToken, DenoiseInputs, GenerateRequest, ModelLoader, MultiResMode,
    PipelineOptions, Preview, PreviewSink, Progress, SamplingPlan, guided_steps, latent_preview,
    terminal_for,
};
use crate::sampler::{self, NoiseSource, TerminalCapture};

/// What a `Sample` run leaves besides its latents (read even when it failed).
#[derive(Debug, Default)]
pub struct SampleReport {
    pub captures: Vec<TerminalCapture>,
    pub skipped_steps: Vec<usize>,
    pub step_cache_changes: Vec<(usize, f32)>,
}

/// Samples one latent per noise source with the denoiser prepared once. Always clears the
/// reference K/V afterwards, also on error.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    dit: &mut BoxDenoiser,
    loader: &dyn ModelLoader,
    opts: &PipelineOptions,
    inputs: DenoiseInputs<'_>,
    req: &GenerateRequest,
    noises: &mut [&mut dyn NoiseSource],
    progress: &mut dyn FnMut(Progress),
    cancel: &CancelToken,
    preview: &mut Option<PreviewSink>,
) -> (Result<Vec<Tensor>>, SampleReport) {
    let format = loader.latent_format();
    let sampling = loader.sampling(req.shift);
    let plan = match SamplingPlan::new(req, &sampling, format) {
        Ok(p) => p,
        Err(e) => return (Err(e), SampleReport::default()),
    };
    tracing::debug!(?plan, "sampling {} with {}", req.scheduler, req.sampler);
    let model_sigmas = &plan.model_sigmas;
    let DenoiseInputs {
        cond,
        uncond,
        init_latent,
        mask,
        ref_latents,
        references,
    } = inputs;

    let device = opts.device.clone();
    let inpaint = match (mask, init_latent) {
        (None, _) => None,
        (Some(_), None) => {
            return (
                Err(crate::Error::invalid_input(
                    "an inpainting mask needs an init image",
                )),
                SampleReport::default(),
            );
        }
        (Some(_), Some(_)) if plan.stages.len() > 1 => {
            return (
                Err(crate::Error::unsupported(
                    "inpainting with multi-resolution sampling",
                )),
                SampleReport::default(),
            );
        }
        (Some(m), Some(l)) => match Inpaint::new(m, l, &device) {
            Ok(i) => Some(i),
            Err(e) => return (Err(e), SampleReport::default()),
        },
    };
    let mut captures = Vec::new();
    let preview_cell = std::cell::RefCell::new(preview.take());
    let result = (|| {
        if let Some(refs) = references {
            let kv = match &refs.kv {
                Some(kv) => kv.clone(),
                None => {
                    cancel.check()?;
                    progress(Progress::PrefillingReferences {
                        images: refs.latents.len(),
                    });
                    let t = Instant::now();
                    let latents = refs
                        .latents
                        .iter()
                        .map(|l| l.to_device(&device))
                        .collect::<candle_core::Result<Vec<_>>>()?;
                    let kv = dit.prefill_references(&latents)?;
                    tracing::info!(
                        "reference K/V ({} MiB) prefilled in {:.1?}",
                        kv.bytes() >> 20,
                        t.elapsed()
                    );
                    opts.reference_cache
                        .insert(refs.kv_key, crate::reference::Cached::Kv(kv.clone()));
                    kv
                }
            };
            dit.set_reference_kv(Some(kv))?;
        }
        progress(Progress::Preparing);
        let t = Instant::now();
        dit.set_reference_latents(ref_latents, req.ref_method)?;
        dit.set_step_cache(req.cache)?;
        // Skip-layer guidance on the negative branch (only with guidance).
        match req
            .uncond_skip
            .as_ref()
            .filter(|s| uncond.is_some() && !s.layers.is_empty())
        {
            Some(s) => dit.set_uncond_skip(Some((&s.layers, s.sigma_range(&sampling))))?,
            None => dit.set_uncond_skip(None)?,
        }
        match uncond {
            Some(uncond) => dit.prepare_guided(cond, uncond, model_sigmas)?,
            None => dit.prepare(cond, model_sigmas)?,
        }
        tracing::info!("denoiser prepared in {:.1?}", t.elapsed());
        let dit = &**dit;

        let cfg = req.cfg as f64;
        let guided_steps = guided_steps(req);
        let model = |x: &Tensor, i: usize| -> Result<Tensor> {
            let sigma = model_sigmas[i];
            let denoised = sampler::flow_denoised(x, &dit.velocity(x, i)?, sigma)?;
            match uncond {
                None => Ok(denoised),
                Some(_) if i >= guided_steps => Ok(denoised),
                Some(_) => {
                    let vu = dit.velocity_uncond(x, i)?;
                    let du = sampler::flow_denoised(x, &vu, sigma)?;
                    // ComfyUI `cfg_function`: uncond + (cond - uncond) * cfg.
                    Ok((&du + ((denoised - &du)? * cfg)?)?)
                }
            }
        };
        let n = req.steps;
        let mut step_started = Instant::now();
        let images = noises.len() as u32;
        let mut latents = Vec::with_capacity(noises.len());
        for (image, noise) in noises.iter_mut().enumerate() {
            let noise: &mut dyn NoiseSource = &mut **noise;
            if images > 1 {
                progress(Progress::Image {
                    i: image as u32,
                    n: images,
                });
            }
            let mut x: Option<Tensor> = None;
            // Inpainting: the first noise, to put the kept area on the flow path.
            let mut eps0: Option<Tensor> = None;
            for (si, stage) in plan.stages.iter().enumerate() {
                let shape = [1, format.channels, stage.latent_height, stage.latent_width];
                let start = match x.take() {
                    None => {
                        let eps = noise.sample(&shape, &device)?;
                        if inpaint.is_some() {
                            eps0 = Some(eps.clone());
                        }
                        match init_latent {
                            // ComfyUI `CONST.noise_scaling`:
                            // x = sigma_0 noise + (1 - sigma_0) latent.
                            Some(latent) => {
                                let sigma = stage.sigmas[0];
                                ((eps * sigma)? + (latent.to_device(&device)? * (1.0 - sigma))?)?
                            }
                            // txt2img: the empty latent with sigma_0 = 1 is pure noise.
                            None => eps,
                        }
                    }
                    Some(prev) => {
                        cancel.check()?;
                        progress(Progress::Upscaling {
                            width: stage.latent_width * format.downscale,
                            height: stage.latent_height * format.downscale,
                        });
                        let up = sampler::upscale_latent(
                            &prev,
                            stage.latent_height,
                            stage.latent_width,
                            plan.upscale,
                        )?;
                        match plan.mode {
                            // `prev` is the denoised prediction: put it back on the flow path
                            // at this stage's first sigma with fresh noise,
                            // x = (1 - sigma) x0 + sigma eps.
                            MultiResMode::Renoise => {
                                let sigma = stage.sigmas[0];
                                let eps = noise.sample(&shape, &device)?;
                                ((up * (1.0 - sigma))? + (eps * sigma)?)?
                            }
                            MultiResMode::Latent => up,
                        }
                    }
                };
                tracing::debug!(stage = si, ?shape, sigmas = ?stage.sigmas, "sampling stage");
                let offset = stage.offset;
                let mut stage_model = |x: &Tensor, i: usize| -> Result<Tensor> {
                    let denoised = match (&inpaint, &eps0) {
                        (Some(ip), Some(eps)) => {
                            let sigma = model_sigmas[offset + i];
                            ip.denoised(&model(&ip.input(x, eps, sigma)?, offset + i)?)?
                        }
                        _ => model(x, offset + i)?,
                    };
                    if let Some(sink) = preview_cell.borrow_mut().as_mut()
                        && let Some(rgb) = latent_preview(&denoised)?
                    {
                        sink(Preview {
                            image: image as u32,
                            step: (offset + i) as u32,
                            rgb,
                        });
                    }
                    Ok(denoised)
                };
                let mut before_step = |i: usize, sigma: f64| -> Result<()> {
                    cancel.check()?;
                    let i = offset + i;
                    if i > 0 {
                        // The GPU work is queued asynchronously: wait for the previous
                        // step so that its time (and the progress) are real, not just the
                        // time to queue it. Costs one sync per step.
                        let _ = device.synchronize();
                        tracing::info!("step {i}/{n} took {:.1?}", step_started.elapsed());
                    }
                    step_started = Instant::now();
                    progress(Progress::Step {
                        i: i as u32,
                        n,
                        sigma,
                    });
                    Ok(())
                };
                let last_stage = si + 1 == plan.stages.len();
                let mut capture = None;
                x = Some(sampler::sample_with(
                    req.sampler,
                    terminal_for(req.terminal, &stage.sigmas),
                    (req.capture_terminal && last_stage).then_some(&mut capture),
                    start,
                    &stage.sigmas,
                    &sampling,
                    &mut stage_model,
                    noise,
                    &mut before_step,
                )?);
                if let Some(c) = capture {
                    captures.push(c);
                }
            }
            // Metal runs the queued steps asynchronously: wait for the last one here, so
            // that it is reported as its own phase (and not hidden in the next one).
            progress(Progress::Finishing);
            let _ = device.synchronize();
            let x = x.expect("a plan has at least one stage");
            latents.push(match &inpaint {
                Some(ip) => ip.denoised(&x)?,
                None => x,
            });
        }
        Ok(latents)
    })();
    *preview = preview_cell.into_inner();
    if references.is_some()
        && let Err(e) = dit.set_reference_kv(None)
    {
        tracing::warn!("clearing the reference K/V failed: {e}");
    }
    let report = SampleReport {
        captures,
        skipped_steps: dit.skipped_steps(),
        step_cache_changes: dit.step_cache_changes(),
    };
    if req.cache.is_some() {
        tracing::info!(
            "step cache: reused steps {:?}, first-block changes {:?}",
            report.skipped_steps,
            report.step_cache_changes
        );
    }
    (result, report)
}

/// Inpainting in the sampler (ComfyUI `KSamplerX0Inpaint`): with the latent mask `m` and the
/// init latent `x0`, the model sees `x m + ((1 - sigma) x0 + sigma eps) (1 - m)` (the kept area
/// on the flow path of the first noise `eps`) and its prediction becomes
/// `d m + x0 (1 - m)`, so that the kept area converges to the init latent.
struct Inpaint {
    /// `[1, 1, h, w]` on the device, in the latent's dtype.
    mask: Tensor,
    keep: Tensor,
    init: Tensor,
}

impl Inpaint {
    /// The pixel mask `[1, 1, H, W]` area-averaged to the latent's size.
    fn new(mask: &Tensor, init: &Tensor, device: &candle_core::Device) -> Result<Self> {
        let (_, _, h, w) = init.dims4()?;
        let (_, _, mh, mw) = mask.dims4()?;
        if mh % h != 0 || mw % w != 0 || mh / h != mw / w {
            return Err(crate::Error::invalid_input(format!(
                "the inpainting mask is {mw}x{mh}, the latent {w}x{h}"
            )));
        }
        let f = mh / h;
        let m = match f {
            1 => mask.clone(),
            f => mask.avg_pool2d(f)?,
        };
        let m = m
            .clamp(0f32, 1f32)?
            .to_dtype(init.dtype())?
            .to_device(device)?;
        Ok(Self {
            keep: (1.0 - &m)?,
            mask: m,
            init: init.to_device(device)?,
        })
    }

    fn input(&self, x: &Tensor, eps: &Tensor, sigma: f64) -> Result<Tensor> {
        let kept = ((&self.init * (1.0 - sigma))? + (eps * sigma)?)?;
        Ok((x.broadcast_mul(&self.mask)? + kept.broadcast_mul(&self.keep)?)?)
    }

    fn denoised(&self, d: &Tensor) -> Result<Tensor> {
        Ok((d.broadcast_mul(&self.mask)? + self.init.broadcast_mul(&self.keep)?)?)
    }
}
