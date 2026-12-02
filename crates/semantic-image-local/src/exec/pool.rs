//! The resident models of one model set, with memory admission and measured footprints
//! (WORKFLOW_GRAPH_PLAN.md §8.2). `admit`, `learn` and the releases are the pipeline's, moved.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::Device;

use super::ModelRole;
use crate::pipeline::{
    BoxDecoder, BoxDenoiser, BoxEncoder, BoxTextEncoder, ModelLoader, ModelPaths, PipelineOptions,
    Progress, Stage, estimate_stage_bytes,
};
use crate::{BoxVisionEncoder, Error, Result};

/// What a pool needs besides itself: the loader, the options and the files (for estimates).
#[derive(Clone, Copy)]
pub struct Env<'a> {
    pub loader: &'a dyn ModelLoader,
    pub opts: &'a PipelineOptions,
    pub paths: Option<&'a ModelPaths>,
}

/// The resident models (one model set).
#[derive(Default)]
pub struct ModelPool {
    pub text_encoder: Option<BoxTextEncoder>,
    pub encoder: Option<BoxEncoder>,
    pub vision: Option<BoxVisionEncoder>,
    pub denoiser: Option<BoxDenoiser>,
    pub decoder: Option<BoxDecoder>,
    /// The loaded upscaler and its file.
    pub upscaler: Option<(PathBuf, crate::upscale::Upscaler)>,
    /// The footprint growth measured per stage in this process (load and run).
    pub measured: HashMap<Stage, u64>,
    /// The footprint before each model's load in this job, for [`Self::learn`].
    base: HashMap<Stage, Option<u64>>,
}

pub(crate) fn stage_label(stage: Stage) -> &'static str {
    match stage {
        Stage::TextEncoder => "text encoder",
        Stage::ImageEncoder => "VAE encoder",
        Stage::VisionEncoder => "vision encoder",
        Stage::Denoiser => "diffusion model",
        Stage::Decoder => "VAE decoder",
        Stage::Upscaler => "upscaler",
    }
}

/// Waits for the device's queued work. On Metal this also releases the buffers candle keeps
/// pooled whose tensors were dropped (`drop_unused_buffers`, plan §3 item 8), so the next stage
/// starts from the memory its own weights need.
/// Never fails: a failure here must not mask the stage's own result, so it is only logged.
pub fn trim(device: &Device) {
    if let Err(e) = device.synchronize() {
        tracing::warn!("releasing device memory failed: {e}");
    }
}

impl ModelPool {
    pub fn is_resident(&self, role: ModelRole) -> bool {
        match role {
            ModelRole::TextEncoder => self.text_encoder.is_some(),
            ModelRole::ImageEncoder => self.encoder.is_some(),
            ModelRole::VisionEncoder => self.vision.is_some(),
            ModelRole::Denoiser => self.denoiser.is_some(),
            ModelRole::Decoder => self.decoder.is_some(),
            ModelRole::Upscaler => self.upscaler.is_some(),
        }
    }

    /// The resident roles; the upscaler only if it is `upscaler` (another file does not
    /// count).
    pub fn residents(&self, upscaler: Option<&std::path::Path>) -> Vec<ModelRole> {
        ModelRole::ALL
            .into_iter()
            .filter(|&r| match r {
                ModelRole::Upscaler => self
                    .upscaler
                    .as_ref()
                    .is_some_and(|(p, _)| Some(p.as_path()) == upscaler),
                r => self.is_resident(r),
            })
            .collect()
    }

    /// Drops a model.
    pub fn drop_model(&mut self, role: ModelRole) {
        match role {
            ModelRole::TextEncoder => self.text_encoder = None,
            ModelRole::ImageEncoder => self.encoder = None,
            ModelRole::VisionEncoder => self.vision = None,
            ModelRole::Denoiser => self.denoiser = None,
            ModelRole::Decoder => self.decoder = None,
            ModelRole::Upscaler => self.upscaler = None,
        }
    }

    /// The memory a stage needs: the loader's figure, or the estimate from the files, or what
    /// this process measured for it before if more.
    pub fn stage_need(&self, env: Env<'_>, stage: Stage) -> u64 {
        let estimate = env
            .loader
            .stage_bytes(stage)
            .or_else(|| env.paths.map(|p| estimate_stage_bytes(p, stage)))
            .unwrap_or(0);
        estimate.max(self.measured.get(&stage).copied().unwrap_or(0))
    }

    /// Memory admission before loading `stage` (see [`PipelineOptions::memory_headroom`]).
    /// Returns the footprint before the load, for [`Self::learn`].
    pub fn admit(
        &mut self,
        env: Env<'_>,
        stage: Stage,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Option<u64>> {
        use crate::memory;
        let opts = env.opts;
        let base = memory::footprint_bytes();
        let Some(headroom) = opts.memory_headroom else {
            return Ok(base);
        };
        let need = self.stage_need(env, stage);
        let wanted = need + headroom;
        let Some(mut available) = memory::available_bytes() else {
            return Ok(base);
        };
        if available >= wanted {
            return Ok(base);
        }
        // 1. Cached reference conditioning; 2. models kept loaded for other stages.
        let cached = opts.reference_cache.stats().bytes;
        opts.reference_cache.clear();
        if stage != Stage::TextEncoder {
            self.text_encoder = None;
        }
        if !matches!(stage, Stage::ImageEncoder) {
            self.encoder = None;
        }
        if stage != Stage::VisionEncoder {
            self.vision = None;
        }
        if stage != Stage::Denoiser {
            self.denoiser = None;
        }
        if stage != Stage::Decoder {
            self.decoder = None;
        }
        if stage != Stage::Upscaler {
            self.upscaler = None;
        }
        memory::release(&opts.device);
        memory::release(opts.text_encoder_device());
        tracing::warn!(
            "{}: {:.1} GB free, {:.1} GB wanted ({:.1} + {:.1} headroom); released {:.2} GB \
             of cache and other models",
            stage_label(stage),
            memory::gb(available),
            memory::gb(wanted),
            memory::gb(need),
            memory::gb(headroom),
            memory::gb(cached as u64),
        );
        // 3. Wait for the system to reclaim what was freed (Metal frees asynchronously).
        let deadline = Instant::now() + opts.memory_wait;
        let mut announced = false;
        loop {
            available = memory::available_bytes().unwrap_or(u64::MAX);
            if available >= wanted {
                tracing::info!("{:.1} GB free now", memory::gb(available));
                return Ok(memory::footprint_bytes());
            }
            if Instant::now() >= deadline {
                break;
            }
            if !announced {
                progress(Progress::WaitingForMemory {
                    need: wanted,
                    available,
                });
                announced = true;
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        Err(Error::OutOfMemory(format!(
            "the {} needs about {:.1} GB plus {:.1} GB headroom, but only {:.1} GB is free; \
             close other applications or lower --memory-headroom-gb",
            stage_label(stage),
            memory::gb(need),
            memory::gb(headroom),
            memory::gb(available),
        )))
    }

    /// Admission, then the `Loading` event and the load of a role's model.
    pub fn load(
        &mut self,
        env: Env<'_>,
        role: ModelRole,
        upscaler: Option<&std::path::Path>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<()> {
        let stage = super::stage(role);
        if role == ModelRole::Upscaler
            && self
                .upscaler
                .as_ref()
                .is_some_and(|(p, _)| Some(p.as_path()) != upscaler)
        {
            self.upscaler = None;
        }
        if self.is_resident(role) {
            return Ok(());
        }
        let base = self.admit(env, stage, progress)?;
        self.base.insert(stage, base);
        progress(Progress::Loading { stage });
        let t = Instant::now();
        let opts = env.opts;
        match role {
            ModelRole::TextEncoder => {
                self.text_encoder = Some(env.loader.text_encoder(opts)?);
                tracing::info!("text encoder loaded in {:.1?}", t.elapsed());
            }
            ModelRole::ImageEncoder => self.encoder = Some(env.loader.encoder(opts)?),
            ModelRole::VisionEncoder => {
                self.vision = Some(env.loader.vision_encoder(opts)?);
                tracing::info!("vision tower loaded in {:.1?}", t.elapsed());
            }
            ModelRole::Denoiser => {
                self.denoiser = Some(env.loader.denoiser(opts)?);
                tracing::info!("denoiser loaded in {:.1?}", t.elapsed());
            }
            ModelRole::Decoder => {
                self.decoder = Some(env.loader.decoder(opts)?);
                tracing::info!("decoder loaded in {:.1?}", t.elapsed());
            }
            ModelRole::Upscaler => {
                use crate::upscale::{Upscaler, UpscalerOptions};
                let path =
                    upscaler.ok_or_else(|| Error::invalid_input("the job names no upscaler"))?;
                let uopts = UpscalerOptions::for_device(&opts.device);
                let model = Upscaler::load(path, &opts.device, uopts)?;
                tracing::info!(
                    "upscaler {:?} ({}x) loaded in {:.1?}",
                    model.arch(),
                    model.scale(),
                    t.elapsed()
                );
                self.upscaler = Some((path.to_path_buf(), model));
            }
        }
        Ok(())
    }

    /// Records how much the footprint grew while `stage` loaded and ran (before its release),
    /// so later admissions use the measured figure when it exceeds the estimate. Once per
    /// load.
    pub fn learn(&mut self, stage: Stage) {
        let base = self.base.remove(&stage).flatten();
        if let (Some(base), Some(now)) = (base, crate::memory::footprint_bytes()) {
            let grown = now.saturating_sub(base);
            let entry = self.measured.entry(stage).or_insert(0);
            *entry = (*entry).max(grown);
            tracing::debug!(
                "{}: footprint +{:.2} GB",
                stage_label(stage),
                crate::memory::gb(grown)
            );
        }
    }

    /// Drops a model and trims its device.
    pub fn release(&mut self, env: Env<'_>, role: ModelRole) {
        self.drop_model(role);
        trim(match role {
            ModelRole::TextEncoder => env.opts.text_encoder_device(),
            _ => &env.opts.device,
        });
    }

    /// Drops every model.
    pub fn unload(&mut self) {
        for role in ModelRole::ALL {
            self.drop_model(role);
        }
    }
}
