//! Whole-job progress and ETA for the progress stream.
//!
//! A job is planned as a sequence of phases (text encoder load and encode, init image encode,
//! denoiser load and prepare, every sampling step, finishing, VAE load, decode and PNG encode
//! per image). Each phase's duration is estimated from what earlier jobs of this server process
//! measured for the same model, phase and resolution bucket (an in-memory table, nothing is
//! stored), or from defaults before the first run. As events arrive the plan advances (phases
//! that do not happen, such as loads of models kept loaded, drop out), measured times replace
//! estimates, and the steps' estimate follows the steps actually measured in this job.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use semantic_image_core::gguf_meta::ModelFamily;

/// A phase of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Downloading the model's missing files.
    Download,
    TeLoad,
    Encode,
    EncoderLoad,
    ImageEncode,
    /// Reference images: the vision tower's load and its pass over the uncached views.
    VisionLoad,
    VisionEncode,
    DitLoad,
    /// Reference images: the denoiser's reference K/V prefill (cache miss).
    RefPrefill,
    Prepare,
    /// One sampling step (all its model evaluations).
    Step,
    Finishing,
    VaeLoad,
    Decode,
    /// The upscaler's load, and one image's upscale (sized by the generated image).
    UpscaleLoad,
    Upscale,
    Png,
}

impl Phase {
    /// Whether the duration scales with the image size.
    fn scales(self) -> bool {
        matches!(
            self,
            Self::Step
                | Self::Finishing
                | Self::Decode
                | Self::Upscale
                | Self::Png
                | Self::ImageEncode
                | Self::VisionEncode
                | Self::RefPrefill
        )
    }
}

/// Seconds a phase takes before anything was measured (M2 Pro, 1 MP, one evaluation).
fn default_seconds(family: ModelFamily, phase: Phase) -> f64 {
    let krea = family == ModelFamily::Krea2;
    // MOSS-Image: Qwen3.5-9B Q8_0 (~7.5 GB) loads per request; the 5B DiT at 1 MP.
    if family == ModelFamily::Moss {
        match phase {
            Phase::TeLoad => return 6.0,
            Phase::Encode => return 0.8,
            Phase::DitLoad => return 3.0,
            Phase::Prepare => return 0.5,
            Phase::Step | Phase::Finishing => return 9.0,
            Phase::Decode => return 3.0,
            _ => {}
        }
    }
    match phase {
        Phase::Download => 0.0,
        Phase::TeLoad => {
            if krea {
                4.5
            } else {
                2.0
            }
        }
        Phase::Encode => 0.3,
        Phase::EncoderLoad => 0.3,
        Phase::ImageEncode => 1.5,
        // Planning allowances (REFERENCE_PLAN.md), per megapixel of reference views (a 384²
        // view is 0.15 MP): ~1 s per view through the vision tower, ~3 s of prefill.
        Phase::VisionLoad => 1.5,
        Phase::VisionEncode => 6.0,
        Phase::RefPrefill => 20.0,
        Phase::DitLoad => {
            if krea {
                3.0
            } else {
                2.0
            }
        }
        Phase::Prepare => {
            if krea {
                0.8
            } else {
                0.3
            }
        }
        Phase::Step | Phase::Finishing => {
            if krea {
                24.0
            } else {
                3.0
            }
        }
        Phase::VaeLoad => 0.3,
        Phase::Decode => 3.5,
        Phase::UpscaleLoad => 0.2,
        // Real-ESRGAN x2plus, f16, per megapixel generated (M2 Pro).
        Phase::Upscale => 4.0,
        Phase::Png => 0.3,
    }
}

/// Size buckets of a quarter megapixel.
fn bucket(megapixels: f64) -> u32 {
    (megapixels * 4.0).round().max(1.0) as u32
}

type Key = (String, Phase, u32);

/// Measured phase durations of this server process.
#[derive(Debug, Default)]
pub struct Timings {
    table: Mutex<HashMap<Key, f64>>,
}

impl Timings {
    /// The estimate of one phase for a model at a size (per evaluation for steps).
    fn estimate(&self, model: &str, family: ModelFamily, phase: Phase, mp: f64) -> f64 {
        let b = if phase.scales() { bucket(mp) } else { 0 };
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&s) = table.get(&(model.to_string(), phase, b)) {
            return s;
        }
        // Finishing waits for the last step: about one step.
        if phase == Phase::Finishing {
            drop(table);
            return self.estimate(model, family, Phase::Step, mp);
        }
        // Another size of the same model, scaled.
        if phase.scales()
            && let Some((&(_, _, other), &s)) = table
                .iter()
                .find(|((m, p, _), _)| m == model && *p == phase)
        {
            let ratio = b as f64 / other as f64;
            return s * ratio.powf(if phase == Phase::Step { 1.15 } else { 1.0 });
        }
        let base = default_seconds(family, phase);
        match phase.scales() {
            true => {
                base * mp
                    .max(0.05)
                    .powf(if phase == Phase::Step { 1.15 } else { 1.0 })
            }
            false => base,
        }
    }

    fn record(&self, model: &str, phase: Phase, mp: f64, seconds: f64) {
        if !(seconds.is_finite() && seconds >= 0.0) {
            return;
        }
        let b = if phase.scales() { bucket(mp) } else { 0 };
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let entry = table
            .entry((model.to_string(), phase, b))
            .or_insert(seconds);
        *entry = 0.5 * *entry + 0.5 * seconds;
    }
}

/// What a job will do.
#[derive(Debug, Clone)]
pub struct JobShape {
    pub model: String,
    pub family: ModelFamily,
    pub images: u32,
    pub steps: u32,
    /// Model evaluations per step (2 with guidance).
    pub evals: u32,
    pub megapixels: f64,
    /// Multi-resolution: the steps at `low_megapixels`.
    pub low_steps: u32,
    pub low_megapixels: f64,
    pub init_image: bool,
    /// Reference views (planned as cache misses; cached stages drop out when skipped).
    pub references: u32,
    /// Bytes to download first (0 if the model is present).
    pub download_bytes: u64,
    /// The upscale factor after decoding (0: none).
    pub upscale: u32,
    /// The job's plan outline (WORKFLOW_GRAPH_PLAN.md §9 "ETA"); when given, the phases come
    /// from it instead of being predicted from the fields above.
    pub outline: Option<semantic_image_local::exec::PlanOutline>,
}

/// The ETA phases of a plan outline (megapixels per phase as [`JobEta::new`] keys them).
fn outline_phases(
    outline: &semantic_image_local::exec::PlanOutline,
    mut add: impl FnMut(Phase, f64, u32),
    mp: f64,
) {
    use semantic_image_local::exec::{ModelRole, PlannedPhase};
    let mpx = |w: u32, h: u32| w as f64 * h as f64 / (1u64 << 20) as f64;
    let upscaled = outline
        .phases
        .iter()
        .any(|p| matches!(p, PlannedPhase::Upscale { .. }));
    let mut last_evals = 1;
    for p in &outline.phases {
        match *p {
            PlannedPhase::Load(role) => add(
                match role {
                    ModelRole::TextEncoder => Phase::TeLoad,
                    ModelRole::ImageEncoder => Phase::EncoderLoad,
                    ModelRole::VisionEncoder => Phase::VisionLoad,
                    ModelRole::Denoiser => Phase::DitLoad,
                    ModelRole::Decoder => Phase::VaeLoad,
                    ModelRole::Upscaler => Phase::UpscaleLoad,
                },
                mp,
                1,
            ),
            PlannedPhase::Encode => add(Phase::Encode, mp, 1),
            PlannedPhase::EncodeImages { images } => {
                add(Phase::ImageEncode, mp.max(images as f64 * REFERENCE_MP), 1)
            }
            PlannedPhase::EncodeReferences { images } => {
                add(Phase::VisionEncode, images as f64 * REFERENCE_MP, 1)
            }
            PlannedPhase::RefPrefill { images } => {
                add(Phase::RefPrefill, images as f64 * REFERENCE_MP, 1)
            }
            PlannedPhase::Prepare => add(Phase::Prepare, mp, 1),
            PlannedPhase::Step {
                width,
                height,
                evals,
            } => {
                last_evals = evals;
                add(Phase::Step, mpx(width, height), evals)
            }
            PlannedPhase::Finishing { width, height } => {
                add(Phase::Finishing, mpx(width, height), last_evals)
            }
            PlannedPhase::Decode { width, height } => {
                add(Phase::Decode, mpx(width, height), 1);
                if !upscaled {
                    add(Phase::Png, mpx(width, height), 1);
                }
            }
            PlannedPhase::Upscale {
                width,
                height,
                factor,
            } => {
                let f = factor.unwrap_or(4) as f64;
                // Keyed by the generated size and factor, as below.
                add(Phase::Upscale, mpx(width, height) * f / 2.0, 1);
                add(Phase::Png, mpx(width, height) * f * f, 1);
            }
            PlannedPhase::Output { .. } => {}
        }
    }
}

/// The pixels of one prepared reference view (384²), in megapixels.
const REFERENCE_MP: f64 = 384.0 * 384.0 / 1e6;

#[derive(Debug, Clone)]
struct Planned {
    phase: Phase,
    megapixels: f64,
    seconds: f64,
}

/// The progress of one job.
pub struct JobEta {
    shape: JobShape,
    plan: Vec<Planned>,
    /// The plan entry running now (`None` before the first phase).
    current: Option<usize>,
    current_start: Instant,
    started: Instant,
    /// Steps measured in this job, per evaluation and megapixel^1.15.
    step_rate: Option<f64>,
}

impl JobEta {
    pub fn new(shape: JobShape, timings: &Timings) -> Self {
        let est = |phase, mp| timings.estimate(&shape.model, shape.family, phase, mp);
        let mut plan = vec![];
        let mut add = |phase, mp: f64, seconds: f64| {
            plan.push(Planned {
                phase,
                megapixels: mp,
                seconds,
            })
        };
        let mp = shape.megapixels;
        if shape.download_bytes > 0 {
            // Until the transfer reports its speed: ~40 MB/s.
            add(Phase::Download, mp, shape.download_bytes as f64 / 40e6);
        }
        if let Some(outline) = &shape.outline {
            outline_phases(
                outline,
                |phase, mp, evals| add(phase, mp, est(phase, mp) * evals as f64),
                mp,
            );
            let now = Instant::now();
            return Self {
                shape,
                plan,
                current: None,
                current_start: now,
                started: now,
                step_rate: None,
            };
        }
        let refs_mp = shape.references as f64 * REFERENCE_MP;
        if shape.references > 0 {
            // VAE, vision tower, then the text encoder with the image spans.
            add(Phase::EncoderLoad, mp, est(Phase::EncoderLoad, mp));
            add(
                Phase::ImageEncode,
                refs_mp,
                est(Phase::ImageEncode, refs_mp),
            );
            add(Phase::VisionLoad, mp, est(Phase::VisionLoad, mp));
            add(
                Phase::VisionEncode,
                refs_mp,
                est(Phase::VisionEncode, refs_mp),
            );
        }
        add(Phase::TeLoad, mp, est(Phase::TeLoad, mp));
        add(Phase::Encode, mp, est(Phase::Encode, mp));
        if shape.init_image {
            add(Phase::EncoderLoad, mp, est(Phase::EncoderLoad, mp));
            add(Phase::ImageEncode, mp, est(Phase::ImageEncode, mp));
        }
        add(Phase::DitLoad, mp, est(Phase::DitLoad, mp));
        if shape.references > 0 {
            add(Phase::RefPrefill, refs_mp, est(Phase::RefPrefill, refs_mp));
        }
        add(Phase::Prepare, mp, est(Phase::Prepare, mp));
        for _ in 0..shape.images {
            for k in 0..shape.steps {
                let step_mp = match k < shape.low_steps {
                    true => shape.low_megapixels,
                    false => mp,
                };
                add(
                    Phase::Step,
                    step_mp,
                    est(Phase::Step, step_mp) * shape.evals as f64,
                );
            }
            // With a sync before each step's event, the last step's work ends here.
            add(
                Phase::Finishing,
                mp,
                est(Phase::Finishing, mp) * shape.evals as f64,
            );
        }
        add(Phase::VaeLoad, mp, est(Phase::VaeLoad, mp));
        if shape.upscale > 1 {
            // All images are decoded first, then the upscaler loads and upscales each.
            let out_mp = mp * (shape.upscale * shape.upscale) as f64;
            for _ in 0..shape.images {
                add(Phase::Decode, mp, est(Phase::Decode, mp));
            }
            add(Phase::UpscaleLoad, mp, est(Phase::UpscaleLoad, mp));
            for _ in 0..shape.images {
                // Keyed by the generated size and factor: the 4x pass costs more.
                let key = mp * shape.upscale as f64 / 2.0;
                add(Phase::Upscale, key, est(Phase::Upscale, key));
                add(Phase::Png, out_mp, est(Phase::Png, out_mp));
            }
        } else {
            for _ in 0..shape.images {
                add(Phase::Decode, mp, est(Phase::Decode, mp));
                add(Phase::Png, mp, est(Phase::Png, mp));
            }
        }
        let now = Instant::now();
        Self {
            shape,
            plan,
            current: None,
            current_start: now,
            started: now,
            step_rate: None,
        }
    }

    /// A phase begins: the plan advances to its next occurrence (phases in between did not
    /// happen), and the finished phase's time is recorded.
    pub fn begin(&mut self, phase: Phase, timings: &Timings) {
        let now = Instant::now();
        let from = self.current.map_or(0, |c| c + 1);
        let Some(next) = (from..self.plan.len()).find(|&i| self.plan[i].phase == phase) else {
            return;
        };
        if let Some(c) = self.current {
            let done = &self.plan[c];
            let seconds = now.duration_since(self.current_start).as_secs_f64();
            let per_eval = match done.phase {
                Phase::Step | Phase::Finishing => seconds / self.shape.evals as f64,
                _ => seconds,
            };
            timings.record(&self.shape.model, done.phase, done.megapixels, per_eval);
            if done.phase == Phase::Step {
                // This job's own speed for the remaining steps.
                let rate = per_eval / done.megapixels.max(0.05).powf(1.15);
                self.step_rate = Some(match self.step_rate {
                    Some(r) => 0.5 * r + 0.5 * rate,
                    None => rate,
                });
            }
            self.plan[c].seconds = seconds;
        }
        // Skipped phases took no time.
        for i in from..next {
            self.plan[i].seconds = 0.0;
        }
        if let Some(rate) = self.step_rate {
            for p in &mut self.plan[next..] {
                if matches!(p.phase, Phase::Step | Phase::Finishing) {
                    p.seconds = rate * p.megapixels.max(0.05).powf(1.15) * self.shape.evals as f64;
                }
            }
        }
        self.current = Some(next);
        self.current_start = now;
    }

    /// The current phase will take `seconds` more (a download's own estimate).
    pub fn set_current_remaining(&mut self, seconds: f64) {
        if let Some(c) = self.current {
            self.plan[c].seconds = self.current_start.elapsed().as_secs_f64() + seconds;
        }
    }

    /// `(progress 0..1, eta seconds)` now.
    pub fn status(&self) -> (f64, f64) {
        let elapsed = self.started.elapsed().as_secs_f64();
        let remaining = match self.current {
            None => self.plan.iter().map(|p| p.seconds).sum(),
            Some(c) => {
                let in_current = self.current_start.elapsed().as_secs_f64();
                // An overrun phase is assumed nearly done.
                let rest_of_current = (self.plan[c].seconds - in_current)
                    .max(0.1 * self.plan[c].seconds.min(in_current));
                rest_of_current + self.plan[c + 1..].iter().map(|p| p.seconds).sum::<f64>()
            }
        };
        let progress = match elapsed + remaining {
            t if t > 0.0 => (elapsed / t).clamp(0.0, 1.0),
            _ => 0.0,
        };
        (progress, remaining)
    }

    /// The job is done.
    pub fn finish(&mut self, timings: &Timings) {
        if let Some(c) = self.current {
            let p = &self.plan[c];
            let seconds = self.current_start.elapsed().as_secs_f64();
            timings.record(&self.shape.model, p.phase, p.megapixels, seconds);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> JobShape {
        JobShape {
            model: "m".into(),
            family: ModelFamily::Krea2,
            images: 1,
            steps: 4,
            evals: 1,
            megapixels: 1.0,
            low_steps: 0,
            low_megapixels: 1.0,
            init_image: false,
            references: 0,
            download_bytes: 0,
            upscale: 0,
            outline: None,
        }
    }

    #[test]
    fn plan_progress_and_learning() {
        let timings = Timings::default();
        let mut eta = JobEta::new(shape(), &timings);
        let (p, remaining) = eta.status();
        assert!(p < 0.01, "{p}");
        // Defaults: TE 4.5 + 0.3, DiT 3 + 0.8, 5 x 24 (4 steps + finishing), VAE 0.3 + 3.5 + 0.3.
        assert!((remaining - 132.7).abs() < 0.5, "{remaining}");
        // Guidance doubles the steps.
        let mut guided = shape();
        guided.evals = 2;
        assert!(JobEta::new(guided, &timings).status().1 > 250.0);

        // Loads skipped (models kept loaded): straight to the steps.
        eta.begin(Phase::Encode, &timings);
        eta.begin(Phase::Step, &timings);
        std::thread::sleep(std::time::Duration::from_millis(30));
        eta.begin(Phase::Step, &timings);
        // The measured ~30 ms step replaces the 24 s default for the rest.
        let (p, remaining) = eta.status();
        assert!(remaining < 10.0, "{remaining}");
        assert!(p > 0.0 && p < 1.0);
        eta.finish(&timings);
        // A later job of this model starts from the measurement.
        let next = JobEta::new(shape(), &timings);
        assert!(next.status().1 < 20.0, "{}", next.status().1);
        // Another size of the same model scales it.
        let mut big = shape();
        big.megapixels = 4.0;
        assert!(JobEta::new(big, &timings).status().1 > next.status().1);
    }

    #[test]
    fn upscaling_adds_its_own_phases() {
        let timings = Timings::default();
        let plain = JobEta::new(shape(), &timings).status().1;
        let mut up = shape();
        up.upscale = 2;
        let mut eta = JobEta::new(up, &timings);
        let total = eta.status().1;
        // Load 0.2 s + 4 s per MP, and the PNG of a 4x larger image.
        assert!(
            (total - plain - 0.2 - 4.0 - 0.9).abs() < 0.05,
            "{total} vs {plain}"
        );
        // The phases run in that order: decode, upscaler load, upscale, PNG.
        for phase in [
            Phase::Step,
            Phase::VaeLoad,
            Phase::Decode,
            Phase::UpscaleLoad,
        ] {
            eta.begin(phase, &timings);
        }
        eta.begin(Phase::Upscale, &timings);
        let (p, remaining) = eta.status();
        assert!(
            p > 0.0 && remaining > 4.0 && remaining < 6.0,
            "{p} {remaining}"
        );
    }
}
