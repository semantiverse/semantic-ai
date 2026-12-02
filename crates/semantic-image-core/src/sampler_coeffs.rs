//! ER-SDE scalar coefficients, in f64 (plan §1.4).
//!
//! A port of the scalar part of ComfyUI's `sample_er_sde` (`comfy/k_diffusion/sampling.py`) for
//! `CONST` (flow) model sampling. The tensor side only combines `x`, the denoised predictions
//! and the noise with these coefficients:
//!
//! ```text
//! D'  = (D_i - D_{i-1}) / d1_denom                 (stage >= 2)
//! D'' = (D' - D'_{prev}) / d2_denom                (stage >= 3)
//! x   = x_coef * x + denoised_coef * D_i + d1_coef * D' + d2_coef * D'' + noise_coef * eps_i
//! ```

use crate::schedule::FluxSampling;

/// ComfyUI's number of integration points for the stage 2 and 3 integrals.
pub const NUM_INTEGRATION_POINTS: usize = 200;

/// `offset_first_sigma_for_snr`: a first sigma of 1 or more has an infinite log-SNR, so it is
/// replaced by `percent_to_sigma(1e-4)`.
pub fn offset_first_sigma_for_snr(sigmas: &[f64], sampling: &FluxSampling) -> Vec<f64> {
    let mut sigmas = sigmas.to_vec();
    if sigmas.len() > 1 && sigmas[0] >= 1.0 {
        sigmas[0] = sampling.percent_to_sigma(1e-4);
    }
    sigmas
}

/// `exp(-half_log_snr) = sigma / (1 - sigma)` for flow models: ER-SDE's lambda. 0 at sigma 0.
pub fn er_lambda(sigma: f64) -> f64 {
    // -logit(sigma) = log((1 - sigma) / sigma); exp(-that) = sigma / (1 - sigma).
    sigma / (1.0 - sigma)
}

/// ComfyUI's default ER-SDE noise scaler `x (exp(x^0.3) + 10)`.
pub fn noise_scaler(x: f64) -> f64 {
    x * (x.powf(0.3).exp() + 10.0)
}

/// The coefficients of one ER-SDE step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErSdeStep {
    /// The sigma the model is called at (after the first-sigma offset).
    pub sigma: f64,
    pub sigma_next: f64,
    /// The solver order used in this step: `min(max_stage, i + 1)`.
    pub stage: usize,
    /// `sigma_next == 0`: the step returns the denoised prediction and nothing else applies.
    pub last: bool,
    /// `r_alpha * r`.
    pub x_coef: f64,
    /// `alpha_t * (1 - r)`.
    pub denoised_coef: f64,
    /// `er_lambda_s - er_lambda_{i-1}` (stage >= 2).
    pub d1_denom: f64,
    /// `alpha_t * (dt + s * noise_scaler(er_lambda_t))` (stage >= 2).
    pub d1_coef: f64,
    /// `(er_lambda_s - er_lambda_{i-2}) / 2` (stage 3).
    pub d2_denom: f64,
    /// `alpha_t * (dt^2 / 2 + s_u * noise_scaler(er_lambda_t))` (stage 3).
    pub d2_coef: f64,
    /// `alpha_t * s_noise * sqrt(er_lambda_t^2 - er_lambda_s^2 r^2)`, NaN as 0.
    pub noise_coef: f64,
}

/// The coefficients of all steps for a schedule.
///
/// `sigmas` are the scheduler's sigmas (ending in 0); the first is offset as in ComfyUI, and
/// the steps' [`ErSdeStep::sigma`] are the sigmas the model must be evaluated at.
pub fn er_sde_steps(
    sigmas: &[f64],
    sampling: &FluxSampling,
    max_stage: usize,
    s_noise: f64,
) -> Vec<ErSdeStep> {
    let sigmas = offset_first_sigma_for_snr(sigmas, sampling);
    let lambdas: Vec<f64> = sigmas.iter().map(|&s| er_lambda(s)).collect();
    let n = NUM_INTEGRATION_POINTS as f64;
    (0..sigmas.len().saturating_sub(1))
        .map(|i| {
            let (sigma, sigma_next) = (sigmas[i], sigmas[i + 1]);
            let stage = max_stage.min(i + 1);
            let mut step = ErSdeStep {
                sigma,
                sigma_next,
                stage,
                last: sigma_next == 0.0,
                x_coef: 0.0,
                denoised_coef: 1.0,
                d1_denom: 1.0,
                d1_coef: 0.0,
                d2_denom: 1.0,
                d2_coef: 0.0,
                noise_coef: 0.0,
            };
            if step.last {
                return step;
            }
            let (ls, lt) = (lambdas[i], lambdas[i + 1]);
            let alpha_s = sigma / ls;
            let alpha_t = sigma_next / lt;
            let r_alpha = alpha_t / alpha_s;
            let r = noise_scaler(lt) / noise_scaler(ls);
            step.x_coef = r_alpha * r;
            step.denoised_coef = alpha_t * (1.0 - r);
            if stage >= 2 {
                let dt = lt - ls;
                let h = -dt / n;
                let mut s = 0.0;
                let mut s_u = 0.0;
                for k in 0..NUM_INTEGRATION_POINTS {
                    let pos = lt + k as f64 * h;
                    let scaled = noise_scaler(pos);
                    s += 1.0 / scaled;
                    s_u += (pos - ls) / scaled;
                }
                let (s, s_u) = (s * h, s_u * h);
                step.d1_denom = ls - lambdas[i - 1];
                step.d1_coef = alpha_t * (dt + s * noise_scaler(lt));
                if stage >= 3 {
                    step.d2_denom = (ls - lambdas[i - 2]) / 2.0;
                    step.d2_coef = alpha_t * (dt * dt / 2.0 + s_u * noise_scaler(lt));
                }
            }
            if s_noise > 0.0 {
                let v = (lt * lt - ls * ls * r * r).sqrt();
                step.noise_coef = alpha_t * s_noise * if v.is_nan() { 0.0 } else { v };
            }
            step
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::{KREA2_SHIFT, Scheduler};

    #[test]
    fn offset_and_lambdas() {
        let s = FluxSampling::new(KREA2_SHIFT);
        let sigmas = offset_first_sigma_for_snr(&[1.0, 0.5, 0.0], &s);
        assert!((sigmas[0] - 0.999_968_33).abs() < 1e-8);
        assert_eq!(&sigmas[1..], &[0.5, 0.0]);
        assert_eq!(offset_first_sigma_for_snr(&[0.9, 0.0], &s), [0.9, 0.0]);
        assert_eq!(er_lambda(0.0), 0.0);
        assert_eq!(er_lambda(0.5), 1.0);
        assert_eq!(noise_scaler(0.0), 0.0);
        assert!((noise_scaler(1.0) - (1f64.exp() + 10.0)).abs() < 1e-12);
    }

    #[test]
    fn stages_and_structure() {
        let s = FluxSampling::new(KREA2_SHIFT);
        let sigmas = Scheduler::Normal.sigmas(&s, 10);
        let steps = er_sde_steps(&sigmas, &s, 3, 1.0);
        assert_eq!(steps.len(), 10);
        let stages: Vec<_> = steps.iter().map(|s| s.stage).collect();
        assert_eq!(stages, [1, 2, 3, 3, 3, 3, 3, 3, 3, 3]);
        assert!(steps[9].last && steps[..9].iter().all(|s| !s.last));
        assert!((steps[0].sigma - 0.999_968_33).abs() < 1e-8);
        assert_eq!(steps[1].sigma, sigmas[1]);
        // Stage 1 coefficients reproduce x exactly when x = denoised * alpha_s (no noise term).
        for st in &steps[..9] {
            let alpha_s = 1.0 - st.sigma;
            let alpha_t = 1.0 - st.sigma_next;
            assert!((st.x_coef * alpha_s + st.denoised_coef - alpha_t).abs() < 1e-12);
            assert!(st.noise_coef >= 0.0);
        }
        // Without noise, the noise coefficient is 0.
        assert!(
            er_sde_steps(&sigmas, &s, 3, 0.0)
                .iter()
                .all(|s| s.noise_coef == 0.0)
        );
    }
}
