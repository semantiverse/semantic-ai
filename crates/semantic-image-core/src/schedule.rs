//! Noise schedules: the sigmas of the `normal`, `simple` and `beta` schedulers with the Flux
//! shift (Krea 2) or the linear SNR shift of discrete flow models (Anima), plan §1.3.
//!
//! This follows ComfyUI's `ModelSamplingFlux` / `ModelSamplingDiscreteFlow`
//! (`comfy/model_sampling.py`) and `normal_scheduler` / `simple_scheduler` / `beta_scheduler`
//! (`comfy/samplers.py`), computed in f64.

use std::fmt;
use std::str::FromStr;

use crate::{Error, Result};

/// The Flux time shift `mu` of Krea 2 (`comfy/supported_models.py` `Krea2.sampling_settings`).
pub const KREA2_SHIFT: f64 = 1.15;

/// The time shift of Anima (`comfy/supported_models.py` `Anima.sampling_settings`).
pub const ANIMA_SHIFT: f64 = 3.0;

/// The time shift of MOSS-Image (discrete flow, multiplier 1).
pub const MOSS_SHIFT: f64 = crate::config::moss::MOSS_SHIFT;

/// Skip-layer guidance on the negative branch (ComfyUI `SkipLayerGuidanceDiTSimple`, the
/// MOSS-Image default): while the step's sigma lies in
/// `[percent_to_sigma(end), percent_to_sigma(start)]`, the unconditional evaluation runs
/// without the given DiT blocks (zero-based), so guidance pushes away from a degraded
/// prediction instead of the plain unconditional one. Only used with cfg != 1.
#[derive(Debug, Clone, PartialEq)]
pub struct UncondSkip {
    pub layers: Vec<usize>,
    /// Sampling progress in `[0, 1]` where skipping starts (0 = the first step).
    pub start: f64,
    /// Sampling progress in `[0, 1]` where skipping ends (MOSS template: 0.5).
    pub end: f64,
}

impl UncondSkip {
    /// The inclusive sigma range `(low, high)` in which the layers are skipped.
    pub fn sigma_range(&self, sampling: &FluxSampling) -> (f64, f64) {
        (
            sampling.percent_to_sigma(self.end),
            sampling.percent_to_sigma(self.start),
        )
    }
}

/// `time_snr_shift(alpha, t) = alpha t / (1 + (alpha - 1) t)` (ComfyUI
/// `ModelSamplingDiscreteFlow`).
pub fn time_snr_shift(alpha: f64, t: f64) -> f64 {
    if alpha == 1.0 {
        return t;
    }
    alpha * t / (1.0 + (alpha - 1.0) * t)
}

/// How a model maps time `t` in `(0, 1]` to sigma.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeShift {
    /// `ModelSamplingFlux`: [`flux_time_shift`] with `mu = shift`, a 10,000-entry table.
    #[default]
    Flux,
    /// `ModelSamplingDiscreteFlow` with multiplier 1: [`time_snr_shift`] with
    /// `alpha = shift`, a 1,000-entry table (`timestep(sigma) = sigma`).
    Linear,
}

/// `flux_time_shift(mu, 1, t) = e^mu / (e^mu + (1/t - 1))`.
pub fn flux_time_shift(mu: f64, t: f64) -> f64 {
    let e = mu.exp();
    e / (e + (1.0 / t - 1.0))
}

/// ComfyUI's `ModelSamplingFlux` (or, with [`TimeShift::Linear`],
/// `ModelSamplingDiscreteFlow` with multiplier 1): sigma = shifted time,
/// `timestep(sigma) = sigma`, and a table of `timesteps` sigmas `shift((i + 1) / timesteps)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluxSampling {
    pub shift: f64,
    pub timesteps: usize,
    pub kind: TimeShift,
}

impl Default for FluxSampling {
    fn default() -> Self {
        Self::new(KREA2_SHIFT)
    }
}

impl FluxSampling {
    pub fn new(shift: f64) -> Self {
        Self {
            shift,
            timesteps: 10_000,
            kind: TimeShift::Flux,
        }
    }

    /// ComfyUI `ModelSamplingDiscreteFlow` with `multiplier = 1` (Anima, shift 3).
    pub fn discrete_flow(shift: f64) -> Self {
        Self {
            shift,
            timesteps: 1_000,
            kind: TimeShift::Linear,
        }
    }

    /// `sigma(t)`: the shifted time.
    pub fn sigma(&self, t: f64) -> f64 {
        match self.kind {
            TimeShift::Flux => flux_time_shift(self.shift, t),
            TimeShift::Linear => time_snr_shift(self.shift, t),
        }
    }

    /// Entry `i` of the model sampling table, `sigma((i + 1) / timesteps)`.
    pub fn table(&self, i: usize) -> f64 {
        self.sigma((i + 1) as f64 / self.timesteps as f64)
    }

    pub fn sigma_min(&self) -> f64 {
        self.table(0)
    }

    pub fn sigma_max(&self) -> f64 {
        self.table(self.timesteps - 1)
    }

    /// `percent_to_sigma`: 1 at 0 %, 0 at 100 %, else `sigma(1 - percent)`.
    pub fn percent_to_sigma(&self, percent: f64) -> f64 {
        if percent <= 0.0 {
            1.0
        } else if percent >= 1.0 {
            0.0
        } else {
            self.sigma(1.0 - percent)
        }
    }
}

/// The scheduler, which spaces the sampling steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scheduler {
    /// ComfyUI `normal`: linear in timestep between `sigma_max` and `sigma_min`, then mapped
    /// through `sigma(t)`. On flow models this applies the shift a second time, which is what
    /// the ComfyUI workflow computes.
    #[default]
    Normal,
    /// ComfyUI `simple`: evenly spaced entries of the model sampling table.
    Simple,
    /// ComfyUI `beta` (alpha = beta = 0.6): table entries at the quantiles of a Beta(0.6, 0.6)
    /// distribution, denser at both ends. Repeated entries are dropped, so very long schedules
    /// can have fewer steps than asked for.
    Beta,
}

impl Scheduler {
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Simple => "simple",
            Self::Beta => "beta",
        }
    }

    /// The `steps + 1` sigmas of a full denoise, ending in 0.
    pub fn sigmas(self, sampling: &FluxSampling, steps: usize) -> Vec<f64> {
        self.sigmas_tail(sampling, steps, steps)
    }
}

impl fmt::Display for Scheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Scheduler {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "normal" => Ok(Self::Normal),
            "simple" => Ok(Self::Simple),
            "beta" => Ok(Self::Beta),
            _ => Err(Error::invalid_input(format!(
                "unknown scheduler {s:?}, expected normal, simple or beta"
            ))),
        }
    }
}

/// Entry `i` of `torch.linspace(start, end, steps)`, with torch's symmetric evaluation.
fn linspace_at(start: f64, end: f64, steps: usize, i: usize) -> f64 {
    if steps <= 1 {
        return start;
    }
    let step = (end - start) / (steps - 1) as f64;
    match i < steps / 2 {
        true => start + step * i as f64,
        false => end - step * (steps - 1 - i) as f64,
    }
}

// The sampling options below are shared by the engine (`semantic-image-local`) and the
// tensor-free workflow layer ([`crate::workflow`]), so they live here; the engine re-exports
// them from their former paths.

/// The sampling algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplerKind {
    /// ComfyUI `er_sde`: the 3-stage extended reverse-time SDE solver, with noise.
    #[default]
    ErSde,
    /// ComfyUI `euler` (deterministic).
    Euler,
}

impl SamplerKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ErSde => "er_sde",
            Self::Euler => "euler",
        }
    }

    /// The sigmas the model is evaluated at, one per step, for a scheduler's sigmas. For
    /// ER-SDE the first sigma is offset below 1 (ComfyUI `offset_first_sigma_for_snr`).
    /// These are what the engine's `Denoiser::prepare` gets.
    pub fn model_sigmas(self, sigmas: &[f64], sampling: &FluxSampling) -> Vec<f64> {
        let mut sigmas = match self {
            Self::ErSde => crate::sampler_coeffs::offset_first_sigma_for_snr(sigmas, sampling),
            Self::Euler => sigmas.to_vec(),
        };
        sigmas.pop();
        sigmas
    }
}

impl fmt::Display for SamplerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for SamplerKind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "er_sde" | "er-sde" => Ok(Self::ErSde),
            "euler" => Ok(Self::Euler),
            _ => Err(Error::invalid_input(format!(
                "unknown sampler {s:?}, expected er_sde or euler"
            ))),
        }
    }
}

/// What the sampler does at its last step (`sigma_next = 0`), where the model output only
/// enters as `x - sigma_last * v` with `sigma_last` ~0.001 (ER-SDE on the normal schedule).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TerminalStep {
    /// Evaluate the model (ComfyUI).
    #[default]
    Evaluate,
    /// Skip the last model call and return its input `x*`; the result differs from
    /// [`Self::Evaluate`] by exactly `sigma_last * v*`.
    Skip,
    /// Skip the last model call and apply the previous call's velocity (taken at its own `x`
    /// and sigma): `x* - sigma_last * v_prev`.
    PreviousVelocity,
}

impl FromStr for TerminalStep {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "evaluate" => Ok(Self::Evaluate),
            "skip" => Ok(Self::Skip),
            "previous-velocity" | "previous_velocity" => Ok(Self::PreviousVelocity),
            _ => Err(Error::invalid_input(format!(
                "unknown terminal step {s:?}, expected evaluate, skip or previous-velocity"
            ))),
        }
    }
}

/// How latents are resized between the stages of multi-resolution sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LatentUpscale {
    /// Bicubic like torch `interpolate(mode="bicubic", align_corners=False)` (A = -0.75),
    /// computed on the CPU in f32 (latents are small).
    #[default]
    Bicubic,
    /// Bilinear (`align_corners=False`), on the latent's device.
    Bilinear,
}

/// How multi-resolution sampling switches resolution (see the engine's `MultiRes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultiResMode {
    #[default]
    Renoise,
    Latent,
}

/// How reference latents enter the denoiser (ComfyUI `reference_latents_method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefMethod {
    /// `index_timestep_zero`: reference tokens get the modulation of t = 0.
    #[default]
    IndexTimestepZero,
    /// `index`: reference tokens share the step's timestep.
    Index,
}

/// First-block caching ("FBCache") of the denoiser's later layers across sampling steps.
///
/// Each step runs the first transformer block; if its residual changed by less than
/// `threshold` (relative L1) since the last fully computed step, the residual of all later
/// blocks from that step is reused instead of computing them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepCache {
    /// Relative L1 change of the first block's residual below which a step reuses the cache.
    pub threshold: f32,
    /// Never reuse the cache in the first this-many steps.
    pub warmup_steps: usize,
    /// At most this many reused steps in a row.
    pub max_consecutive: usize,
}

impl StepCache {
    /// A threshold with the default guards (2 warm-up steps, at most 1 skip in a row).
    pub fn with_threshold(threshold: f32) -> Self {
        Self {
            threshold,
            warmup_steps: 2,
            max_consecutive: 1,
        }
    }
}

#[cfg(test)]
fn linspace(start: f64, end: f64, steps: usize) -> Vec<f64> {
    (0..steps)
        .map(|i| linspace_at(start, end, steps, i))
        .collect()
}

impl Scheduler {
    /// Entry `j` (`0..=steps`) of [`Self::sigmas`], computed on its own, so that the tail of
    /// a very long schedule costs nothing.
    pub fn sigma_at(self, s: &FluxSampling, steps: usize, j: usize) -> f64 {
        match self {
            // ComfyUI `normal_scheduler` (without `sgm`).
            Self::Normal => {
                let start = s.sigma_max(); // timestep(sigma) = sigma
                let end = s.sigma_min();
                // With sigma(end) ≈ 0 ComfyUI takes one more point instead of appending 0.
                let points = match s.sigma(end).abs() <= 1e-5 {
                    true => steps.saturating_add(1),
                    false => steps,
                };
                match j < points {
                    true => s.sigma(linspace_at(start, end, points, j)),
                    false => 0.0,
                }
            }
            // ComfyUI `simple_scheduler`.
            Self::Simple => match j < steps {
                true => {
                    let ss = s.timesteps as f64 / steps as f64;
                    let k = ((j as f64 * ss) as usize).min(s.timesteps - 1);
                    s.table(s.timesteps - 1 - k)
                }
                false => 0.0,
            },
            Self::Beta => beta_sigmas(s, steps).get(j).copied().unwrap_or(0.0),
        }
    }

    /// The last `count + 1` sigmas of the `steps`-step schedule (ComfyUI `KSampler` with
    /// `denoise < 1`: `sigmas(steps / denoise)[-(count + 1):]`), without computing the rest
    /// (except for `beta`, whose de-duplicated list is computed whole, at most
    /// [`BETA_MAX_STEPS`] steps).
    pub fn sigmas_tail(self, s: &FluxSampling, steps: usize, count: usize) -> Vec<f64> {
        let count = count.min(steps);
        if self == Self::Beta {
            let full = beta_sigmas(s, steps.min(BETA_MAX_STEPS));
            let keep = (count + 1).min(full.len());
            return full[full.len() - keep..].to_vec();
        }
        (steps - count..=steps)
            .map(|j| self.sigma_at(s, steps, j))
            .collect()
    }
}

/// The longest `beta` schedule computed; past it, table entries repeat anyway.
pub const BETA_MAX_STEPS: usize = 100_000;

/// ComfyUI `beta_scheduler(model_sampling, steps, alpha=0.6, beta=0.6)`: for
/// `ts = 1 - linspace(0, 1, steps, endpoint=False)`, the table entries
/// `rint(ppf(ts) * (timesteps - 1))` without consecutive repeats, then 0.
pub fn beta_sigmas(s: &FluxSampling, steps: usize) -> Vec<f64> {
    const ALPHA: f64 = 0.6;
    const BETA: f64 = 0.6;
    let total = (s.timesteps - 1) as f64;
    let mut sigmas = Vec::with_capacity(steps + 1);
    let mut last = None;
    for i in 0..steps {
        let p = 1.0 - i as f64 / steps as f64;
        let t = (beta_ppf(p, ALPHA, BETA) * total).round_ties_even();
        if last != Some(t) {
            sigmas.push(s.table(t as usize));
        }
        last = Some(t);
    }
    sigmas.push(0.0);
    sigmas
}

/// `ln Γ(x)` for `x > 0` (Lanczos, g = 7, ~1e-15 relative).
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection.
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The regularized incomplete beta function `I_x(a, b)` (continued fraction, Lentz).
fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - beta_inc(b, a, 1.0 - x);
    }
    let ln_front = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    const TINY: f64 = 1e-300;
    let mut c = 1.0;
    let mut d = 1.0 - (a + b) * x / (a + 1.0);
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=10_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let num = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2));
        for num in [
            num,
            -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0)),
        ] {
            d = 1.0 + num * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = 1.0 + num / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            h *= d * c;
        }
        if (d * c - 1.0).abs() < 1e-16 {
            break;
        }
    }
    ln_front.exp() * h / a
}

/// The quantile function of Beta(a, b) (`scipy.stats.beta.ppf`), by bisection.
pub fn beta_ppf(p: f64, a: f64, b: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        match beta_inc(a, b, mid) < p {
            true => lo = mid,
            false => hi = mid,
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn flux_sampling_table() {
        let s = FluxSampling::default();
        assert_eq!(s.sigma_max(), 1.0);
        assert!(
            (s.sigma_min() - 3.1575e-4).abs() < 1e-8,
            "{}",
            s.sigma_min()
        );
        assert!((s.percent_to_sigma(1e-4) - 0.999_968_33).abs() < 1e-8);
        assert_eq!(s.percent_to_sigma(0.0), 1.0);
        assert_eq!(s.percent_to_sigma(1.0), 0.0);
    }

    /// The table of plan §1.3: the workflow's 10 steps of `normal` at shift 1.15.
    #[test]
    fn normal_schedule_table() {
        let sigmas = Scheduler::Normal.sigmas(&FluxSampling::new(KREA2_SHIFT), 10);
        let expected = [
            1.0, 0.96194, 0.917069, 0.863376, 0.797979, 0.716581, 0.612492, 0.474686, 0.283614,
            0.000997, 0.0,
        ];
        assert_close(&sigmas, &expected, 1e-6);
    }

    /// Values computed with ComfyUI itself (torch f32): `normal_scheduler` and
    /// `simple_scheduler` on `ModelSamplingFlux(shift=1.15)`.
    #[test]
    fn schedules_match_comfy() {
        let s = FluxSampling::new(KREA2_SHIFT);
        let normal4 = [1.0, 0.863_376_38, 0.612_492_08, 0.000_996_524, 0.0];
        assert_close(&Scheduler::Normal.sigmas(&s, 4), &normal4, 1e-6);
        let simple4 = [1.0, 0.904_530_76, 0.759_510_93, 0.512_844_09, 0.0];
        assert_close(&Scheduler::Simple.sigmas(&s, 4), &simple4, 1e-6);
        let simple1 = Scheduler::Simple.sigmas(&s, 1);
        assert_close(&simple1, &[1.0, 0.0], 0.0);
        assert_close(&Scheduler::Normal.sigmas(&s, 1), &[1.0, 0.0], 0.0);
    }

    /// The tail equals the end of the full list, and a huge schedule's tail is cheap.
    #[test]
    fn tails() {
        let s = FluxSampling::default();
        for scheduler in [Scheduler::Normal, Scheduler::Simple] {
            for total in [1, 7, 10, 33] {
                let full = scheduler.sigmas(&s, total);
                for count in 0..=total {
                    let tail = scheduler.sigmas_tail(&s, total, count);
                    assert_eq!(tail, full[total - count..], "{scheduler} {total} {count}");
                }
            }
            let tail = scheduler.sigmas_tail(&s, usize::MAX / 4, 4);
            assert_eq!(tail.len(), 5);
            assert_eq!(tail[4], 0.0);
            assert!(tail.iter().all(|v| v.is_finite() && *v >= 0.0 && *v < 0.01));
        }
    }

    /// Values computed with ComfyUI itself on `ModelSamplingDiscreteFlow(shift=3,
    /// multiplier=1)` (torch f32 table) and scipy.
    #[test]
    fn discrete_flow_schedules_match_comfy() {
        let s = FluxSampling::discrete_flow(ANIMA_SHIFT);
        assert!((s.sigma_min() - 0.002_994_012).abs() < 1e-8);
        assert_eq!(s.sigma_max(), 1.0);
        assert!((s.percent_to_sigma(1e-4) - 0.999_966_664_444_296).abs() < 1e-12);
        let simple8 = [
            1.0,
            0.954_545_438,
            0.899_999_976,
            0.833_333_313,
            0.75,
            0.642_857_134,
            0.5,
            0.300_000_012,
            0.0,
        ];
        assert_close(&Scheduler::Simple.sigmas(&s, 8), &simple8, 3e-7);
        let normal4 = [1.0, 0.857_692_361, 0.602_150_559, 0.008_928_572, 0.0];
        assert_close(&Scheduler::Normal.sigmas(&s, 4), &normal4, 3e-7);
        let beta4 = [1.0, 0.933_534_801, 0.750_749_29, 0.392_171_353, 0.0];
        assert_close(&Scheduler::Beta.sigmas(&s, 4), &beta4, 3e-7);
        let beta28 = [
            1.0,
            0.997_655_63,
            0.992_213_964,
            0.984_890_163,
            0.975_157_499,
            0.963_519_335,
            0.949_743_271,
            0.933_534_801,
            0.915_432_572,
            0.895_161_271,
            0.871_859_312,
            0.846_120_238,
            0.817_561_388,
            0.785_714_388,
            0.750_749_29,
            0.711_356_521,
            0.668_514_431,
            0.621_779_919,
            0.570_631_921,
            0.514_454_663,
            0.455_431_759,
            0.392_171_353,
            0.324_451_387,
            0.256_218_91,
            0.188_811_168,
            0.123_853_214,
            0.068_702_288,
            0.023_622_047,
            0.0,
        ];
        assert_close(&Scheduler::Beta.sigmas(&s, 28), &beta28, 3e-7);
        // The tail of a beta schedule is the end of the full list.
        assert_eq!(
            Scheduler::Beta.sigmas_tail(&s, 28, 5),
            beta_sigmas(&s, 28)[23..]
        );
        assert_eq!("beta".parse::<Scheduler>().unwrap(), Scheduler::Beta);
    }

    #[test]
    fn beta_ppf_matches_scipy() {
        let cases = [
            (0.001, 1.855_873_851_745_198_3e-5),
            (0.1, 0.039_584_405_588_780_854),
            (0.25, 0.175_680_378_652_694_95),
            (0.5, 0.5),
            (0.75, 0.824_319_621_347_305_1),
            (0.9, 0.960_415_594_411_219_2),
            (0.999, 0.999_981_441_261_482_6),
        ];
        for (p, want) in cases {
            let got = beta_ppf(p, 0.6, 0.6);
            assert!((got - want).abs() < 1e-12, "ppf({p}) = {got}, want {want}");
        }
    }

    #[test]
    fn linspace_like_torch() {
        assert_close(&linspace(1.0, 0.0, 5), &[1.0, 0.75, 0.5, 0.25, 0.0], 1e-15);
        assert_eq!(linspace(1.0, 0.0, 0), Vec::<f64>::new());
        assert_eq!(linspace(1.0, 0.0, 1), [1.0]);
        assert_eq!("simple".parse::<Scheduler>().unwrap(), Scheduler::Simple);
        assert!("karras".parse::<Scheduler>().is_err());
    }
}
