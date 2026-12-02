//! ER-SDE and Euler samplers over tensors, and the `NoiseSource` trait (plan §1.4, §5.4).
//!
//! The scalar coefficients are computed in f64 by [`semantic_image_core::sampler_coeffs`];
//! the tensors are only combined here, in the latent's dtype.

use std::collections::VecDeque;

use candle_core::{Device, Tensor};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use semantic_image_core::sampler_coeffs::er_sde_steps;
use semantic_image_core::schedule::FluxSampling;

use crate::{Error, Result};

/// Gaussian noise for the initial latent and the stochastic samplers.
pub trait NoiseSource {
    /// A standard normal f32 tensor of `shape` on `device`.
    fn sample(&mut self, shape: &[usize], device: &Device) -> Result<Tensor>;
}

/// The default noise: a standard normal stream from a seeded [`StdRng`].
///
/// The seed gives the same images across runs and devices (noise is drawn on the CPU), but not
/// the same as ComfyUI, whose torch generator is not reproduced.
pub struct SeededNoise {
    rng: StdRng,
}

impl SeededNoise {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }
}

impl NoiseSource for SeededNoise {
    fn sample(&mut self, shape: &[usize], device: &Device) -> Result<Tensor> {
        let n = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| StandardNormal.sample(&mut self.rng))
            .collect();
        Ok(Tensor::from_vec(data, shape, &Device::Cpu)?.to_device(device)?)
    }
}

/// Replays given tensors in order, for parity tests against reference runs.
#[derive(Default)]
pub struct ReplayNoise {
    queue: VecDeque<Tensor>,
}

impl ReplayNoise {
    pub fn new(tensors: impl IntoIterator<Item = Tensor>) -> Self {
        Self {
            queue: tensors.into_iter().collect(),
        }
    }
}

impl NoiseSource for ReplayNoise {
    fn sample(&mut self, shape: &[usize], device: &Device) -> Result<Tensor> {
        let t = self
            .queue
            .pop_front()
            .ok_or_else(|| Error::invalid_input("replayed noise exhausted"))?;
        if t.dims() != shape {
            return Err(Error::invalid_input(format!(
                "replayed noise has shape {:?}, expected {shape:?}",
                t.dims()
            )));
        }
        Ok(t.to_device(device)?)
    }
}

pub use semantic_image_core::schedule::{LatentUpscale, SamplerKind, TerminalStep};

/// The alternatives to the last step, recorded for A/B comparisons (see
/// [`TerminalStep`]): the last step's input `x*`, its sigma, and `x* - sigma * v_prev`.
#[derive(Debug, Clone)]
pub struct TerminalCapture {
    pub input: Tensor,
    pub sigma: f64,
    pub previous_velocity: Option<Tensor>,
}

/// The last step without the model: `x*` or `x* - sigma * v_prev`.
fn terminal_fallback(
    terminal: TerminalStep,
    x: &Tensor,
    sigma: f64,
    previous_velocity: Option<&Tensor>,
) -> Result<Tensor> {
    match (terminal, previous_velocity) {
        (TerminalStep::PreviousVelocity, Some(v)) => Ok((x - (v * sigma)?)?),
        (TerminalStep::PreviousVelocity, None) => Err(Error::invalid_input(
            "terminal step previous-velocity needs at least two steps",
        )),
        _ => Ok(x.clone()),
    }
}

/// The model as the sampler sees it: the denoised prediction for `x` at step `i` (at
/// `model_sigmas[i]`).
pub type DenoiseFn<'a> = dyn FnMut(&Tensor, usize) -> Result<Tensor> + 'a;

/// `denoised = x - sigma * v` for a flow model's velocity `v` (ComfyUI `CONST`).
pub fn flow_denoised(x: &Tensor, v: &Tensor, sigma: f64) -> Result<Tensor> {
    Ok((x - (v * sigma)?)?)
}

/// Runs a sampler from the initial latent `x` (pure noise for txt2img) over the scheduler's
/// `sigmas` (ending in 0).
///
/// `before_step(i)` runs before each model call; an error from it (for example
/// [`Error::Cancelled`]) stops sampling.
pub fn sample(
    kind: SamplerKind,
    x: Tensor,
    sigmas: &[f64],
    sampling: &FluxSampling,
    model: &mut DenoiseFn<'_>,
    noise: &mut dyn NoiseSource,
    before_step: &mut dyn FnMut(usize, f64) -> Result<()>,
) -> Result<Tensor> {
    sample_with(
        kind,
        TerminalStep::Evaluate,
        None,
        x,
        sigmas,
        sampling,
        model,
        noise,
        before_step,
    )
}

/// [`sample`] with a choice for the last step, optionally recording its alternatives.
#[allow(clippy::too_many_arguments)]
pub fn sample_with(
    kind: SamplerKind,
    terminal: TerminalStep,
    capture: Option<&mut Option<TerminalCapture>>,
    x: Tensor,
    sigmas: &[f64],
    sampling: &FluxSampling,
    model: &mut DenoiseFn<'_>,
    noise: &mut dyn NoiseSource,
    before_step: &mut dyn FnMut(usize, f64) -> Result<()>,
) -> Result<Tensor> {
    match kind {
        SamplerKind::ErSde => er_sde_with(
            x,
            sigmas,
            sampling,
            3,
            1.0,
            terminal,
            capture,
            model,
            noise,
            before_step,
        ),
        SamplerKind::Euler => euler_with(x, sigmas, terminal, capture, model, before_step),
    }
}

/// ComfyUI `sample_er_sde` with `max_stage` and `s_noise`.
#[allow(clippy::too_many_arguments)]
pub fn er_sde(
    x: Tensor,
    sigmas: &[f64],
    sampling: &FluxSampling,
    max_stage: usize,
    s_noise: f64,
    model: &mut DenoiseFn<'_>,
    noise: &mut dyn NoiseSource,
    before_step: &mut dyn FnMut(usize, f64) -> Result<()>,
) -> Result<Tensor> {
    er_sde_with(
        x,
        sigmas,
        sampling,
        max_stage,
        s_noise,
        TerminalStep::Evaluate,
        None,
        model,
        noise,
        before_step,
    )
}

/// [`er_sde`] with a choice for the last step (see [`TerminalStep`]).
#[allow(clippy::too_many_arguments)]
pub fn er_sde_with(
    mut x: Tensor,
    sigmas: &[f64],
    sampling: &FluxSampling,
    max_stage: usize,
    s_noise: f64,
    terminal: TerminalStep,
    mut capture: Option<&mut Option<TerminalCapture>>,
    model: &mut DenoiseFn<'_>,
    noise: &mut dyn NoiseSource,
    before_step: &mut dyn FnMut(usize, f64) -> Result<()>,
) -> Result<Tensor> {
    let steps = er_sde_steps(sigmas, sampling, max_stage, s_noise);
    let mut old_denoised: Option<Tensor> = None;
    let mut old_denoised_d: Option<Tensor> = None;
    // The previous call's velocity `(x - denoised) / sigma` at its own x and sigma.
    let mut previous_velocity: Option<Tensor> = None;
    let wants_previous = terminal == TerminalStep::PreviousVelocity || capture.is_some();
    for (i, step) in steps.iter().enumerate() {
        if step.last {
            if let Some(c) = capture.as_deref_mut() {
                *c = Some(TerminalCapture {
                    input: x.clone(),
                    sigma: step.sigma,
                    previous_velocity: previous_velocity
                        .as_ref()
                        .map(|v| &x - (v * step.sigma)?)
                        .transpose()?,
                });
            }
            if terminal != TerminalStep::Evaluate {
                // Still reported (progress, cancel), just without the model call.
                before_step(i, step.sigma)?;
                x = terminal_fallback(terminal, &x, step.sigma, previous_velocity.as_ref())?;
                break;
            }
        }
        before_step(i, step.sigma)?;
        let denoised = model(&x, i)?;
        if step.last {
            x = denoised;
            break;
        }
        if wants_previous {
            previous_velocity = Some(((&x - &denoised)? / step.sigma)?);
        }
        // Stage 1 (Euler).
        x = ((&x * step.x_coef)? + (&denoised * step.denoised_coef)?)?;
        if step.stage >= 2 {
            let prev = old_denoised.as_ref().expect("stage 2 follows a first step");
            let denoised_d = ((&denoised - prev)? / step.d1_denom)?;
            x = (x + (&denoised_d * step.d1_coef)?)?;
            if step.stage >= 3 {
                let prev_d = old_denoised_d
                    .as_ref()
                    .expect("stage 3 follows a stage 2 step");
                let denoised_u = ((&denoised_d - prev_d)? / step.d2_denom)?;
                x = (x + (denoised_u * step.d2_coef)?)?;
            }
            old_denoised_d = Some(denoised_d);
        }
        if s_noise > 0.0 {
            let eps = noise.sample(x.dims(), x.device())?.to_dtype(x.dtype())?;
            x = (x + (eps * step.noise_coef)?)?;
        }
        old_denoised = Some(denoised);
    }
    Ok(x)
}

/// ComfyUI `sample_euler` without churn: `x += (sigma_next - sigma) (x - denoised) / sigma`.
pub fn euler(
    x: Tensor,
    sigmas: &[f64],
    model: &mut DenoiseFn<'_>,
    before_step: &mut dyn FnMut(usize, f64) -> Result<()>,
) -> Result<Tensor> {
    euler_with(x, sigmas, TerminalStep::Evaluate, None, model, before_step)
}

/// [`euler`] with a choice for the last step (see [`TerminalStep`]).
pub fn euler_with(
    mut x: Tensor,
    sigmas: &[f64],
    terminal: TerminalStep,
    mut capture: Option<&mut Option<TerminalCapture>>,
    model: &mut DenoiseFn<'_>,
    before_step: &mut dyn FnMut(usize, f64) -> Result<()>,
) -> Result<Tensor> {
    let mut previous_velocity: Option<Tensor> = None;
    for i in 0..sigmas.len().saturating_sub(1) {
        let (sigma, sigma_next) = (sigmas[i], sigmas[i + 1]);
        if sigma_next == 0.0 {
            if let Some(c) = capture.as_deref_mut() {
                *c = Some(TerminalCapture {
                    input: x.clone(),
                    sigma,
                    previous_velocity: previous_velocity
                        .as_ref()
                        .map(|v| &x - (v * sigma)?)
                        .transpose()?,
                });
            }
            if terminal != TerminalStep::Evaluate {
                before_step(i, sigma)?;
                return terminal_fallback(terminal, &x, sigma, previous_velocity.as_ref());
            }
        }
        before_step(i, sigma)?;
        let denoised = model(&x, i)?;
        let d = ((&x - denoised)? / sigma)?;
        x = (&x + (&d * (sigma_next - sigma))?)?;
        previous_velocity = Some(d);
    }
    Ok(x)
}

/// Resizes latents `[B, C, h, w]` to `[B, C, height, width]`.
pub fn upscale_latent(
    x: &Tensor,
    height: usize,
    width: usize,
    method: LatentUpscale,
) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    if (h, w) == (height, width) {
        return Ok(x.clone());
    }
    match method {
        LatentUpscale::Bilinear => Ok(x.upsample_bilinear2d(height, width, false)?),
        LatentUpscale::Bicubic => {
            let data: Vec<f32> = x
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .to_vec1()?;
            let wy = cubic_taps(h, height);
            let wx = cubic_taps(w, width);
            let mut out = vec![0f32; b * c * height * width];
            let mut rows = vec![0f32; height * w];
            for (plane, dst) in data.chunks(h * w).zip(out.chunks_mut(height * width)) {
                // Vertical pass, then horizontal.
                for (oy, (idx, wts)) in wy.iter().enumerate() {
                    for ix in 0..w {
                        rows[oy * w + ix] = (0..4).map(|k| wts[k] * plane[idx[k] * w + ix]).sum();
                    }
                }
                for oy in 0..height {
                    for (ox, (idx, wts)) in wx.iter().enumerate() {
                        dst[oy * width + ox] = (0..4).map(|k| wts[k] * rows[oy * w + idx[k]]).sum();
                    }
                }
            }
            Ok(Tensor::from_vec(out, (b, c, height, width), &Device::Cpu)?
                .to_dtype(x.dtype())?
                .to_device(x.device())?)
        }
    }
}

/// Per output index: the 4 clamped source indices and their bicubic weights (torch's
/// `upsample_bicubic2d`, `align_corners=False`).
fn cubic_taps(input: usize, output: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f64 = -0.75;
    let cc1 = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let cc2 = |x: f64| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|o| {
            let src = (o as f64 + 0.5) * scale - 0.5;
            let floor = src.floor();
            let t = src - floor;
            let weights = [cc2(t + 1.0), cc1(t), cc1(1.0 - t), cc2(2.0 - t)];
            let idx = std::array::from_fn(|k| {
                (floor as i64 - 1 + k as i64).clamp(0, input as i64 - 1) as usize
            });
            (idx, weights.map(|w| w as f32))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};
    use candle_core::DType;
    use semantic_image_core::schedule::{KREA2_SHIFT, Scheduler};

    /// A perfect flow model for the target `x0`: along the straight path
    /// `x = (1 - sigma) x0 + sigma eps`, the velocity is `(x - x0) / sigma`, so
    /// `denoised = x0` at every step.
    #[test]
    fn perfect_model_converges() {
        let target = randn(&[1, 4, 6, 6], 1);
        let sampling = FluxSampling::new(KREA2_SHIFT);
        let sigmas = Scheduler::Normal.sigmas(&sampling, 10);
        for kind in [SamplerKind::ErSde, SamplerKind::Euler] {
            let model_sigmas = kind.model_sigmas(&sigmas, &sampling);
            let mut model = |x: &Tensor, i: usize| -> Result<Tensor> {
                let sigma = model_sigmas[i];
                let v = ((x - &target)? / sigma)?;
                flow_denoised(x, &v, sigma)
            };
            let mut noise = SeededNoise::new(3);
            let x0 = noise.sample(target.dims(), &Device::Cpu).unwrap();
            let mut seen = vec![];
            let out = sample(
                kind,
                x0,
                &sigmas,
                &sampling,
                &mut model,
                &mut noise,
                &mut |i, s| {
                    seen.push((i, s));
                    Ok(())
                },
            )
            .unwrap();
            assert!(
                rel_l2(&out, &target) < 1e-5,
                "{kind}: {}",
                rel_l2(&out, &target)
            );
            assert_eq!(seen.len(), 10);
            assert_eq!(seen[0].1, model_sigmas[0]);
        }
    }

    #[test]
    fn bicubic_matches_torch() {
        let x: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Tensor::from_vec(x, (1, 2, 3, 4), &Device::Cpu).unwrap();
        let y = upscale_latent(&x, 5, 7, LatentUpscale::Bicubic).unwrap();
        let y: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        // torch.nn.functional.interpolate(x, (5, 7), mode="bicubic", align_corners=False)
        let expected = [
            (0, -0.135_256_7),
            (1, 0.018_527_42),
            (6, 0.958_049_7),
            (7, 0.422_096_12),
            (19, 0.606_774_84),
            (20, 0.497_005_76),
            (34, -0.954_693_8),
            (35, -1.014_546_9),
            (52, 0.192_142_96),
            (69, 0.782_167_3),
        ];
        assert_eq!(y.len(), 70);
        for (i, e) in expected {
            assert!((y[i] - e).abs() < 1e-5, "{i}: {} vs {e}", y[i]);
        }
        let b = upscale_latent(&x, 6, 8, LatentUpscale::Bilinear).unwrap();
        assert_eq!(b.dims(), [1, 2, 6, 8]);
    }

    #[test]
    fn seeded_noise_is_deterministic_and_cancel_stops() {
        let a = SeededNoise::new(5).sample(&[2, 3], &Device::Cpu).unwrap();
        let b = SeededNoise::new(5).sample(&[2, 3], &Device::Cpu).unwrap();
        assert_eq!(rel_l2(&a, &b), 0.0);
        assert_eq!(a.dtype(), DType::F32);

        let sampling = FluxSampling::default();
        let sigmas = Scheduler::Normal.sigmas(&sampling, 4);
        let mut calls = 0;
        let mut model = |x: &Tensor, _: usize| -> Result<Tensor> {
            calls += 1;
            Ok(x.clone())
        };
        let r = sample(
            SamplerKind::ErSde,
            a,
            &sigmas,
            &sampling,
            &mut model,
            &mut SeededNoise::new(1),
            &mut |i, _| {
                if i == 2 {
                    Err(Error::Cancelled)
                } else {
                    Ok(())
                }
            },
        );
        assert!(matches!(r, Err(Error::Cancelled)));
        assert_eq!(calls, 2);
        assert_eq!("er-sde".parse::<SamplerKind>().unwrap(), SamplerKind::ErSde);
    }
}
