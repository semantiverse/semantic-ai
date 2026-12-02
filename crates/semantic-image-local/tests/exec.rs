//! The planner and the interpreter (WORKFLOW_GRAPH_PLAN.md §7, §8, §10) on CPU mocks: keep
//! policies, Belady eviction, cache-hit pruning, pinned values, slot lifetimes, the outline,
//! cancellation and error paths.

use std::sync::{Arc, Mutex};

use semantic_image_local::exec::plan::{
    self, KeepPolicy, MemoryView, PlanInputs, PlannedPhase, Step,
};
use semantic_image_local::exec::{InputImage, ModelRole};
use semantic_image_local::reference::{ReferenceImage, VisionPixels};
use semantic_image_local::{
    BoxDecoder, BoxDenoiser, BoxEncoder, BoxTextEncoder, BoxVisionEncoder, CancelToken, Cond,
    Decoder, Denoiser, Device, Encoder, Error, GenerateRequest, KeepLoaded, LatentFormat,
    ModelLoader, MultiRes, MultiResMode, PipelineOptions, Progress, RefCache, RefKv,
    ReferenceRecipe, Result, RgbImage, SamplerKind, Scheduler, Tensor, TextEncoder, Txt2Img,
    VisionEncoder, VisionFeatures,
};

type Log = Arc<Mutex<Vec<String>>>;

fn push(log: &Log, s: impl Into<String>) {
    log.lock().unwrap().push(s.into());
}

struct Te(Log);
impl TextEncoder for Te {
    fn encode(&mut self, prompt: &str) -> Result<Cond> {
        let v = prompt.len() as f32 / 100.0;
        Ok(Cond {
            context: Tensor::full(v, (1, 2, 2, 4), &Device::Cpu)?,
        })
    }
    fn encode_with_references(&mut self, prompt: &str, _: &[VisionFeatures]) -> Result<Cond> {
        self.encode(prompt)
    }
}
impl Drop for Te {
    fn drop(&mut self) {
        push(&self.0, "drop te");
    }
}

struct Dit {
    log: Log,
    fail_at: Option<usize>,
}
impl Denoiser for Dit {
    fn prepare(&mut self, _: &Cond, _: &[f64]) -> Result<()> {
        Ok(())
    }
    fn prepare_guided(&mut self, _: &Cond, _: &Cond, _: &[f64]) -> Result<()> {
        Ok(())
    }
    fn velocity(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        if self.fail_at == Some(step) {
            return Err(Error::invalid_input("velocity failed"));
        }
        Ok((x * 0.5)?)
    }
    fn velocity_uncond(&self, x: &Tensor, _: usize) -> Result<Tensor> {
        Ok((x * 0.25)?)
    }
    fn prefill_references(&mut self, _: &[Tensor]) -> Result<RefKv> {
        push(&self.log, "prefill");
        Ok(RefKv::new(0.5f64, 64))
    }
    fn set_reference_kv(&mut self, kv: Option<RefKv>) -> Result<()> {
        push(&self.log, format!("set kv {}", kv.is_some()));
        Ok(())
    }
}
impl Drop for Dit {
    fn drop(&mut self) {
        push(&self.log, "drop dit");
    }
}

struct Vae(Log, &'static str);
impl Encoder for Vae {
    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        let z = image.narrow(1, 0, 1)?.avg_pool2d(8)?;
        Ok(Tensor::cat(&[&z, &z, &z, &z], 1)?)
    }
}
impl Decoder for Vae {
    fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = z.dims4()?;
        Ok(z.narrow(1, 0, 3)?
            .upsample_nearest2d(h * 8, w * 8)?
            .clamp(0f32, 1f32)?)
    }
    fn latent_format(&self) -> LatentFormat {
        format()
    }
}
impl Drop for Vae {
    fn drop(&mut self) {
        push(&self.0, format!("drop {}", self.1));
    }
}

struct Vision(Log);
impl VisionEncoder for Vision {
    fn encode(&self, view: &VisionPixels) -> Result<VisionFeatures> {
        let n = (view.grid_h as usize / 2) * (view.grid_w as usize / 2);
        Ok(VisionFeatures {
            embeds: Tensor::zeros((n, 2), semantic_image_local::DType::F32, &Device::Cpu)?,
            deepstack: vec![],
            grid: (view.grid_h as usize / 2, view.grid_w as usize / 2),
        })
    }
}
impl Drop for Vision {
    fn drop(&mut self) {
        push(&self.0, "drop vision");
    }
}

fn format() -> LatentFormat {
    LatentFormat {
        channels: 4,
        downscale: 8,
    }
}

struct Loader {
    log: Log,
    fail_at: Option<usize>,
}
impl ModelLoader for Loader {
    fn latent_format(&self) -> LatentFormat {
        format()
    }
    fn text_encoder(&self, _: &PipelineOptions) -> Result<BoxTextEncoder> {
        push(&self.log, "load te");
        Ok(Box::new(Te(self.log.clone())))
    }
    fn denoiser(&self, _: &PipelineOptions) -> Result<BoxDenoiser> {
        push(&self.log, "load dit");
        Ok(Box::new(Dit {
            log: self.log.clone(),
            fail_at: self.fail_at,
        }))
    }
    fn encoder(&self, _: &PipelineOptions) -> Result<BoxEncoder> {
        push(&self.log, "load encoder");
        Ok(Box::new(Vae(self.log.clone(), "encoder")))
    }
    fn decoder(&self, _: &PipelineOptions) -> Result<BoxDecoder> {
        push(&self.log, "load decoder");
        Ok(Box::new(Vae(self.log.clone(), "decoder")))
    }
    fn reference_recipe(&self) -> Option<ReferenceRecipe> {
        Some(semantic_image_local::reference::REID)
    }
    fn vision_encoder(&self, _: &PipelineOptions) -> Result<BoxVisionEncoder> {
        push(&self.log, "load vision");
        Ok(Box::new(Vision(self.log.clone())))
    }
}

fn pipe(keep: KeepLoaded, cache: Arc<RefCache>, fail_at: Option<usize>) -> (Txt2Img, Log) {
    let log: Log = Default::default();
    let mut opts = PipelineOptions::new(Device::Cpu);
    opts.keep_loaded = keep;
    opts.reference_cache = cache;
    let loader = Loader {
        log: log.clone(),
        fail_at,
    };
    (Txt2Img::with_loader(Box::new(loader), opts), log)
}

fn req() -> GenerateRequest {
    GenerateRequest {
        prompt: "a fox".into(),
        width: 64,
        height: 48,
        steps: 4,
        sampler: SamplerKind::Euler,
        scheduler: Scheduler::Simple,
        ..Default::default()
    }
}

fn gradient(w: u32, h: u32, k: u32) -> RgbImage {
    let data = (0..w * h)
        .flat_map(|i| {
            [
                ((i % w) * 255 / w) as u8,
                ((i / w + k) % 255) as u8,
                k as u8,
            ]
        })
        .collect();
    RgbImage::new(w, h, data).unwrap()
}

fn view(k: u32) -> ReferenceImage {
    ReferenceImage::from_rgb(gradient(200, 300, k)).unwrap()
}

fn run(p: &mut Txt2Img, r: &GenerateRequest, n: u32) -> Result<Vec<RgbImage>> {
    let mut images = vec![];
    p.generate_batch(r, n, &mut |_| {}, &CancelToken::new(), &mut |_, i| {
        images.push(i);
        Ok(())
    })?;
    Ok(images)
}

fn no_cache() -> Arc<RefCache> {
    Arc::new(RefCache::new(0, std::time::Duration::from_secs(1)))
}

fn big_cache() -> Arc<RefCache> {
    Arc::new(RefCache::new(64 << 20, std::time::Duration::from_secs(600)))
}

#[test]
fn keep_policies_shape_loads_and_releases() {
    let (p, _) = pipe(KeepLoaded::None, no_cache(), None);
    let plan = p.plan(&req(), 1).unwrap();
    assert_eq!(
        plan.loads(),
        [
            ModelRole::TextEncoder,
            ModelRole::Denoiser,
            ModelRole::Decoder
        ]
    );
    let releases: Vec<_> = plan
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Release(r) => Some(*r),
            _ => None,
        })
        .collect();
    assert_eq!(releases, plan.loads());
    assert_eq!(plan.steps.last(), Some(&Step::JobEnd));

    let (p, _) = pipe(KeepLoaded::TextEncoder, no_cache(), None);
    let plan = p.plan(&req(), 1).unwrap();
    assert!(!plan.steps.contains(&Step::Release(ModelRole::TextEncoder)));
    let (mut p, log) = pipe(KeepLoaded::All, no_cache(), None);
    let plan = p.plan(&req(), 1).unwrap();
    assert!(!plan.steps.iter().any(|s| matches!(s, Step::Release(_))));
    run(&mut p, &req(), 1).unwrap();
    // Resident now: the next plan loads nothing.
    assert!(p.plan(&req(), 1).unwrap().loads().is_empty());
    assert!(!log.lock().unwrap().iter().any(|e| e.starts_with("drop")));
    let text = plan.to_string();
    assert!(
        text.contains("load    denoiser") && text.contains("run     Sample"),
        "{text}"
    );
}

#[test]
fn belady_eviction_when_kept_models_exceed_the_budget() {
    let (p, _) = pipe(KeepLoaded::All, no_cache(), None);
    let (ops, inputs) = p.compile_request(&req(), 1).unwrap();
    const GB: u64 = 1 << 30;
    let memory = MemoryView {
        available: Some(GB),
        headroom: Some(0),
        need: [
            (ModelRole::TextEncoder, 3 * GB),
            (ModelRole::Denoiser, GB / 2),
            (ModelRole::Decoder, GB),
            (ModelRole::ImageEncoder, GB),
        ]
        .into(),
        bytes: [(ModelRole::ImageEncoder, GB), (ModelRole::Decoder, GB)].into(),
    };
    let plan = plan::plan(PlanInputs {
        graph: &ops,
        inputs: &inputs,
        residents: vec![ModelRole::ImageEncoder, ModelRole::Decoder],
        memory,
        keep: KeepPolicy(KeepLoaded::All),
        cache: &RefCache::default(),
        ids: Default::default(),
        recipe: None,
        multiple: 16,
    })
    .unwrap();
    // The encoder (no later use) goes first, then the decoder (used last); it is loaded again.
    let head: Vec<_> = plan.steps.iter().take(5).copied().collect();
    assert_eq!(
        head,
        [
            Step::Release(ModelRole::ImageEncoder),
            Step::Trim(plan::DeviceSel::Main),
            Step::Release(ModelRole::Decoder),
            Step::Trim(plan::DeviceSel::Main),
            Step::Load(ModelRole::TextEncoder),
        ]
    );
    assert_eq!(
        plan.loads(),
        [
            ModelRole::TextEncoder,
            ModelRole::Denoiser,
            ModelRole::Decoder
        ]
    );
}

#[test]
fn cache_hits_prune_reference_work_and_pinned_values_survive_a_clear() {
    let cache = big_cache();
    let (mut p, log) = pipe(KeepLoaded::None, cache.clone(), None);
    let refs = |v: Vec<ReferenceImage>| GenerateRequest {
        references: v,
        ..req()
    };
    let cold = p.plan(&refs(vec![view(0), view(1)]), 1).unwrap();
    assert_eq!(
        cold.loads(),
        [
            ModelRole::ImageEncoder,
            ModelRole::VisionEncoder,
            ModelRole::TextEncoder,
            ModelRole::Denoiser,
            ModelRole::Decoder
        ]
    );
    assert!(
        cold.outline
            .phases
            .contains(&PlannedPhase::RefPrefill { images: 2 })
    );
    let first = run(&mut p, &refs(vec![view(0), view(1)]), 1).unwrap();

    // K/V hit: no encoder, no vision, no prefill.
    let warm = p.plan(&refs(vec![view(0), view(1)]), 1).unwrap();
    assert_eq!(
        warm.loads(),
        [
            ModelRole::TextEncoder,
            ModelRole::Denoiser,
            ModelRole::Decoder
        ]
    );
    // The pinned K/V survives a cache clear between plan and run.
    let r = refs(vec![view(0), view(1)]);
    let (ops, _) = p.compile_request(&r, 1).unwrap();
    cache.clear();
    log.lock().unwrap().clear();
    let mut images = vec![];
    p.run_plan(
        &warm,
        &ops,
        &mut |_| {},
        &CancelToken::new(),
        &mut |_, i| {
            images.push(i);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(images, first);
    assert!(!log.lock().unwrap().iter().any(|e| e == "prefill"));

    // Warm the cache again, then: a new second view (partial latent and vision hits), and the
    // views reordered (all latents and vision features cached, K/V not).
    run(&mut p, &refs(vec![view(0), view(1)]), 1).unwrap();
    let partial = p.plan(&refs(vec![view(0), view(2)]), 1).unwrap();
    assert!(
        partial
            .outline
            .phases
            .contains(&PlannedPhase::EncodeImages { images: 1 })
    );
    assert!(
        partial
            .outline
            .phases
            .contains(&PlannedPhase::EncodeReferences { images: 1 })
    );
    let reordered = p.plan(&refs(vec![view(1), view(0)]), 1).unwrap();
    assert_eq!(
        reordered.loads(),
        [
            ModelRole::TextEncoder,
            ModelRole::Denoiser,
            ModelRole::Decoder
        ]
    );
    assert!(
        reordered
            .outline
            .phases
            .contains(&PlannedPhase::RefPrefill { images: 2 })
    );
}

#[test]
fn slots_are_freed_after_their_last_reader_and_the_outline() {
    let (p, _) = pipe(KeepLoaded::None, no_cache(), None);
    let r = GenerateRequest {
        multires: Some(MultiRes {
            width: 32,
            height: 32,
            steps: 3,
            mode: MultiResMode::Renoise,
            upscale: Default::default(),
        }),
        cfg: 2.0,
        cfg_until: Some(0.5),
        ..req()
    };
    let plan = p.plan(&r, 2).unwrap();
    // The conditioning is freed right after the sampler (and its release).
    let sample = plan
        .steps
        .iter()
        .position(|s| matches!(s, Step::Run(1)))
        .unwrap();
    assert_eq!(
        &plan.steps[sample + 1..sample + 4],
        &[
            Step::Release(ModelRole::Denoiser),
            Step::Trim(plan::DeviceSel::Main),
            Step::FreeSlot(semantic_image_local::exec::SlotId(0)),
        ]
    );
    let steps: Vec<_> = plan
        .outline
        .phases
        .iter()
        .filter_map(|p| match p {
            PlannedPhase::Step {
                width,
                height,
                evals,
            } => Some((*width, *height, *evals)),
            _ => None,
        })
        .collect();
    // 2 images × 4 steps: 3 at 32², guided for the first ceil(0.5 · 4) = 2.
    assert_eq!(
        steps[..4],
        [(32, 32, 2), (32, 32, 2), (32, 32, 1), (64, 48, 1)]
    );
    assert_eq!(steps.len(), 8);
    let decodes = plan
        .outline
        .phases
        .iter()
        .filter(|p| matches!(p, PlannedPhase::Decode { .. }))
        .count();
    assert_eq!(decodes, 2);
}

#[test]
fn cancellation_before_and_within_ops() {
    let (mut p, log) = pipe(KeepLoaded::None, no_cache(), None);
    let cancel = CancelToken::new();
    cancel.cancel();
    let r = p.generate_batch(&req(), 1, &mut |_| {}, &cancel, &mut |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Cancelled)));
    assert!(log.lock().unwrap().is_empty());

    let cancel = CancelToken::new();
    let c = cancel.clone();
    let r = p.generate_batch(
        &req(),
        1,
        &mut |e| {
            if let Progress::Step { i: 2, .. } = e {
                c.cancel();
            }
        },
        &cancel,
        &mut |_, _| Ok(()),
    );
    assert!(matches!(r, Err(Error::Cancelled)));
    let l = log.lock().unwrap();
    // The denoiser is released by the keep policy; the decoder never loaded.
    assert_eq!(l.last().map(String::as_str), Some("drop dit"));
    assert!(!l.iter().any(|e| e == "load decoder"));
}

#[test]
fn errors_release_models_and_clear_the_reference_kv() {
    let (mut p, log) = pipe(KeepLoaded::TextEncoder, big_cache(), Some(1));
    let r = GenerateRequest {
        references: vec![view(3)],
        ..req()
    };
    let err = run(&mut p, &r, 1).unwrap_err();
    assert!(err.to_string().contains("velocity failed"), "{err}");
    let l = log.lock().unwrap().clone();
    let kv: Vec<_> = l.iter().filter(|e| e.starts_with("set kv")).collect();
    assert_eq!(kv, ["set kv true", "set kv false"]);
    assert_eq!(l.last().map(String::as_str), Some("drop dit"));
    // The text encoder is kept by the policy.
    assert!(!l.iter().any(|e| e == "drop te"));
    // A missing input image is reported by name.
    let (ops, mut inputs) = p.compile_request(&r, 1).unwrap();
    inputs.clear();
    let err = p
        .run_ops(
            &ops,
            &inputs,
            &mut |_| {},
            &CancelToken::new(),
            &mut |_, _| Ok(()),
        )
        .unwrap_err();
    assert!(err.to_string().contains("MissingImage"), "{err}");
    let _ = InputImage::Rgb(gradient(1, 1, 0));
}
