//! `Txt2Img` end to end on CPU with tiny mock models: stage sequencing and unloading, the
//! cfg = 1 shortcut, guidance, progress, cancellation, determinism, multi-resolution sampling
//! and input images.

use std::sync::{Arc, Mutex, MutexGuard};

use semantic_image_local::reference::VisionPixels;
use semantic_image_local::{
    BoxDecoder, BoxDenoiser, BoxEncoder, BoxTextEncoder, CancelToken, Cond, Decoder, Denoiser,
    Device, Encoder, Error, GenerateRequest, InitImage, InpaintMask, KeepLoaded, LatentFormat,
    LatentUpscale, ModelLoader, MultiRes, MultiResMode, PipelineOptions, Progress, RefMethod,
    Result, RgbImage, SamplerKind, Scheduler, Stage, Tensor, TextEncoder, Txt2Img,
};
use semantic_image_local::{
    BoxVisionEncoder, RefCache, RefKv, ReferenceRecipe, VisionEncoder, VisionFeatures,
};

#[derive(Default, Debug)]
struct Log {
    events: Vec<String>,
    /// Models alive right now, to check that stages never overlap.
    alive: Vec<&'static str>,
    max_alive: usize,
    /// `(step, h, w, sigma, mean of x)` per velocity call.
    velocity: Vec<(usize, usize, usize, f64, f32)>,
}

#[derive(Clone, Default)]
struct Shared(Arc<Mutex<Log>>);

impl Shared {
    fn borrow_mut(&self) -> MutexGuard<'_, Log> {
        self.0.lock().unwrap()
    }

    fn borrow(&self) -> MutexGuard<'_, Log> {
        self.0.lock().unwrap()
    }
}

fn birth(log: &Shared, name: &'static str) {
    let mut l = log.borrow_mut();
    l.events.push(format!("load {name}"));
    l.alive.push(name);
    l.max_alive = l.max_alive.max(l.alive.len());
}

fn death(log: &Shared, name: &'static str) {
    let mut l = log.borrow_mut();
    l.events.push(format!("drop {name}"));
    l.alive.retain(|n| *n != name);
}

/// Conditioning: `[1, L, 2, 4]` from the prompt's bytes.
struct MockTe(Shared);

impl TextEncoder for MockTe {
    fn encode(&mut self, prompt: &str) -> Result<Cond> {
        self.0
            .borrow_mut()
            .events
            .push(format!("encode {prompt:?}"));
        let len = prompt.len().max(1);
        let data: Vec<f32> = (0..len * 8)
            .map(|i| prompt.as_bytes().get(i % len).copied().unwrap_or(32) as f32 / 255.0)
            .collect();
        Ok(Cond {
            context: Tensor::from_vec(data, (1, len, 2, 4), &Device::Cpu)?,
        })
    }

    fn encode_with_references(&mut self, prompt: &str, views: &[VisionFeatures]) -> Result<Cond> {
        let grids: Vec<_> = views.iter().map(|v| v.grid).collect();
        self.0
            .borrow_mut()
            .events
            .push(format!("encode {prompt:?} with views {grids:?}"));
        self.encode(prompt)
    }
}

impl Drop for MockTe {
    fn drop(&mut self) {
        death(&self.0, "te");
    }
}

/// A flow model that moves towards a target set by the conditioning's mean.
struct MockDit {
    log: Shared,
    sigmas: Vec<f64>,
    target: Option<f64>,
    target_uncond: Option<f64>,
    /// Added to the target by the reference K/V.
    ref_shift: f64,
}

/// The mock reference K/V: the mean of the ordered latents, weighted by position.
struct MockKv(f64);

fn cond_mean(c: &Cond) -> Result<f64> {
    Ok(c.context.mean_all()?.to_scalar::<f32>()? as f64)
}

impl Denoiser for MockDit {
    fn prepare(&mut self, cond: &Cond, sigmas: &[f64]) -> Result<()> {
        self.log.borrow_mut().events.push("prepare".into());
        self.sigmas = sigmas.to_vec();
        self.target = Some(cond_mean(cond)?);
        Ok(())
    }

    fn prepare_guided(&mut self, cond: &Cond, uncond: &Cond, sigmas: &[f64]) -> Result<()> {
        self.log.borrow_mut().events.push("prepare_guided".into());
        self.prepare(cond, sigmas)?;
        self.target_uncond = Some(cond_mean(uncond)?);
        Ok(())
    }

    fn velocity(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        let mean = x.mean_all()?.to_scalar::<f32>()?;
        self.log
            .borrow_mut()
            .velocity
            .push((step, h, w, self.sigmas[step], mean));
        Ok(((x - (self.target.unwrap() + self.ref_shift))? / self.sigmas[step])?)
    }

    fn prefill_references(&mut self, latents: &[Tensor]) -> Result<RefKv> {
        let dims: Vec<_> = latents.iter().map(|r| r.dims().to_vec()).collect();
        self.log
            .borrow_mut()
            .events
            .push(format!("prefill {dims:?}"));
        let mut v = 0.0;
        for (i, l) in latents.iter().enumerate() {
            v += (i + 1) as f64 * l.mean_all()?.to_scalar::<f32>()? as f64;
        }
        Ok(RefKv::new(MockKv(v * 0.1), 1000))
    }

    fn set_reference_kv(&mut self, kv: Option<RefKv>) -> Result<()> {
        self.log
            .borrow_mut()
            .events
            .push(if kv.is_some() { "kv set" } else { "kv clear" }.into());
        self.ref_shift = kv
            .map(|k| k.downcast_ref::<MockKv>().unwrap().0)
            .unwrap_or(0.0);
        Ok(())
    }

    fn set_reference_latents(&mut self, refs: &[Tensor], method: RefMethod) -> Result<()> {
        if refs.is_empty() {
            return Ok(());
        }
        let dims: Vec<_> = refs.iter().map(|r| r.dims().to_vec()).collect();
        self.log
            .borrow_mut()
            .events
            .push(format!("refs {dims:?} {method:?}"));
        Ok(())
    }

    fn velocity_uncond(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        Ok(((x - self.target_uncond.unwrap())? / self.sigmas[step])?)
    }
}

impl Drop for MockDit {
    fn drop(&mut self) {
        death(&self.log, "dit");
    }
}

/// 8× nearest upsampling of the first 3 latent channels, clamped to [0, 1].
struct MockVae(Shared);

impl Decoder for MockVae {
    fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = z.dims4()?;
        Ok(z.narrow(1, 0, 3)?
            .upsample_nearest2d(h * 8, w * 8)?
            .clamp(0f32, 1f32)?)
    }

    fn latent_format(&self) -> LatentFormat {
        LatentFormat {
            channels: 4,
            downscale: 8,
        }
    }
}

impl Drop for MockVae {
    fn drop(&mut self) {
        death(&self.0, "vae");
    }
}

/// "Encodes" an image as its 8x average-pooled first channel, repeated to 4 channels.
struct MockVaeEncoder(Shared);

impl Encoder for MockVaeEncoder {
    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = image.dims4()?;
        self.0
            .borrow_mut()
            .events
            .push(format!("encode image {w}x{h}"));
        let z = image.narrow(1, 0, 1)?.avg_pool2d(8)?;
        Ok(Tensor::cat(&[&z, &z, &z, &z], 1)?)
    }
}

impl Drop for MockVaeEncoder {
    fn drop(&mut self) {
        death(&self.0, "vae-enc");
    }
}

struct MockLoader(Shared);

impl ModelLoader for MockLoader {
    fn latent_format(&self) -> LatentFormat {
        LatentFormat {
            channels: 4,
            downscale: 8,
        }
    }

    fn text_encoder(&self, opts: &PipelineOptions) -> Result<BoxTextEncoder> {
        assert!(opts.text_encoder_device().is_cpu());
        birth(&self.0, "te");
        Ok(Box::new(MockTe(self.0.clone())))
    }

    fn denoiser(&self, _: &PipelineOptions) -> Result<BoxDenoiser> {
        birth(&self.0, "dit");
        Ok(Box::new(MockDit {
            log: self.0.clone(),
            sigmas: vec![],
            target: None,
            target_uncond: None,
            ref_shift: 0.0,
        }))
    }

    fn encoder(&self, _: &PipelineOptions) -> Result<BoxEncoder> {
        birth(&self.0, "vae-enc");
        Ok(Box::new(MockVaeEncoder(self.0.clone())))
    }

    fn decoder(&self, _: &PipelineOptions) -> Result<BoxDecoder> {
        birth(&self.0, "vae");
        Ok(Box::new(MockVae(self.0.clone())))
    }
}

/// A "vision tower": the view's mean as a `[n, 2]` feature, grid from the pixel size / 32.
struct MockVision(Shared);

impl VisionEncoder for MockVision {
    fn encode(&self, view: &VisionPixels) -> Result<VisionFeatures> {
        let p = &view.pixels;
        self.0
            .borrow_mut()
            .events
            .push(format!("vision {}x{}", p.width, p.height));
        let grid = (view.grid_h as usize / 2, view.grid_w as usize / 2);
        let n = grid.0 * grid.1;
        let m = p.data.iter().sum::<f32>() / p.data.len() as f32;
        Ok(VisionFeatures {
            embeds: Tensor::full(m, (n, 2), &Device::Cpu)?,
            deepstack: vec![Tensor::full(m, (n, 2), &Device::Cpu)?; 3],
            grid,
        })
    }
}

impl Drop for MockVision {
    fn drop(&mut self) {
        death(&self.0, "vision");
    }
}

/// [`MockLoader`] with the ReID recipe.
struct RefLoader(MockLoader);

impl ModelLoader for RefLoader {
    fn latent_format(&self) -> LatentFormat {
        self.0.latent_format()
    }
    fn text_encoder(&self, opts: &PipelineOptions) -> Result<BoxTextEncoder> {
        self.0.text_encoder(opts)
    }
    fn denoiser(&self, opts: &PipelineOptions) -> Result<BoxDenoiser> {
        self.0.denoiser(opts)
    }
    fn encoder(&self, opts: &PipelineOptions) -> Result<BoxEncoder> {
        self.0.encoder(opts)
    }
    fn decoder(&self, opts: &PipelineOptions) -> Result<BoxDecoder> {
        self.0.decoder(opts)
    }
    fn reference_recipe(&self) -> Option<ReferenceRecipe> {
        Some(semantic_image_local::reference::REID)
    }
    fn vision_encoder(&self, _: &PipelineOptions) -> Result<BoxVisionEncoder> {
        birth(&self.0.0, "vision");
        Ok(Box::new(MockVision(self.0.0.clone())))
    }
}

fn pipeline(keep: KeepLoaded) -> (Txt2Img, Shared) {
    let log = Shared::default();
    let mut opts = PipelineOptions::new(Device::Cpu);
    opts.keep_loaded = keep;
    opts.text_encoder_device = Some(Device::Cpu);
    (
        Txt2Img::with_loader(Box::new(MockLoader(log.clone())), opts),
        log,
    )
}

fn request() -> GenerateRequest {
    GenerateRequest {
        prompt: "a red fox".into(),
        negative: Some("blurry".into()),
        width: 64,
        height: 48,
        steps: 4,
        seed: 42,
        // These tests count and check every model call, as ComfyUI makes them.
        terminal: semantic_image_local::TerminalStep::Evaluate,
        ..Default::default()
    }
}

#[test]
fn stages_run_one_at_a_time_and_cfg1_skips_negative() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let mut progress = vec![];
    let image = pipe
        .generate(&request(), &mut |p| progress.push(p), &CancelToken::new())
        .unwrap();
    assert_eq!(
        (image.width, image.height, image.data.len()),
        (64, 48, 64 * 48 * 3)
    );

    let log = log.borrow();
    assert_eq!(
        log.events,
        [
            "load te",
            "encode \"a red fox\"",
            "drop te",
            "load dit",
            "prepare",
            "drop dit",
            "load vae",
            "drop vae"
        ]
    );
    assert_eq!(log.max_alive, 1);
    assert!(log.alive.is_empty());

    let stages: Vec<_> = progress
        .iter()
        .filter_map(|p| match p {
            Progress::Loading { stage } => Some(*stage),
            _ => None,
        })
        .collect();
    assert_eq!(
        stages,
        [Stage::TextEncoder, Stage::Denoiser, Stage::Decoder]
    );
    let steps: Vec<_> = progress
        .iter()
        .filter_map(|p| match p {
            Progress::Step { i, n, sigma } => Some((*i, *n, *sigma)),
            _ => None,
        })
        .collect();
    assert_eq!(steps.len(), 4);
    assert_eq!(steps[3].1, 4);
    // ER-SDE's offset first sigma.
    assert!((steps[0].2 - 0.999_968_33).abs() < 1e-8);
    assert_eq!(progress.last(), Some(&Progress::Done));
}

#[test]
fn guidance_encodes_negative_and_mixes() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let mut req = request();
    req.cfg = 3.0;
    req.sampler = SamplerKind::Euler;
    req.scheduler = Scheduler::Simple;
    let guided = pipe
        .generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    let events = log.borrow().events.clone();
    assert!(events.contains(&"encode \"blurry\"".to_string()));
    assert!(events.contains(&"prepare_guided".to_string()));

    // With the perfect mock flow model the result is the cfg mix of the two targets.
    let c = cond_mean(&MockTe(log.clone()).encode("a red fox").unwrap()).unwrap();
    let u = cond_mean(&MockTe(log.clone()).encode("blurry").unwrap()).unwrap();
    let expected = (u + (c - u) * 3.0).clamp(0.0, 1.0);
    let got = guided.data[0] as f64 / 255.0;
    assert!((got - expected).abs() < 2.0 / 255.0, "{got} vs {expected}");

    // Guidance truncated to no steps: the conditional branch only (the cond target).
    req.cfg_until = Some(0.0);
    let truncated = pipe
        .generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    let got = truncated.data[0] as f64 / 255.0;
    assert!(
        (got - c.clamp(0.0, 1.0)).abs() < 2.0 / 255.0,
        "{got} vs {c}"
    );
    req.cfg_until = None;

    // An empty negative prompt is encoded as "".
    req.negative = None;
    log.borrow_mut().events.clear();
    pipe.generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    assert!(log.borrow().events.contains(&"encode \"\"".to_string()));
}

#[test]
fn keep_loaded_reuses_models_and_is_deterministic() {
    let (mut pipe, log) = pipeline(KeepLoaded::All);
    let a = pipe
        .generate(&request(), &mut |_| {}, &CancelToken::new())
        .unwrap();
    let b = pipe
        .generate(&request(), &mut |_| {}, &CancelToken::new())
        .unwrap();
    assert_eq!(a, b);
    let loads = |log: &Shared| {
        log.borrow()
            .events
            .iter()
            .filter(|e| e.starts_with("load"))
            .count()
    };
    assert_eq!(loads(&log), 3);
    assert_eq!(log.borrow().alive.len(), 3);
    pipe.unload().unwrap();
    assert!(log.borrow().alive.is_empty());

    let (mut pipe, log) = pipeline(KeepLoaded::TextEncoder);
    pipe.generate(&request(), &mut |_| {}, &CancelToken::new())
        .unwrap();
    pipe.generate(&request(), &mut |_| {}, &CancelToken::new())
        .unwrap();
    assert_eq!(loads(&log), 5);
    assert_eq!(log.borrow().alive, ["te"]);
}

#[test]
fn cancel_and_validation() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let cancel = CancelToken::new();
    let c = cancel.clone();
    let r = pipe.generate(
        &request(),
        &mut |p| {
            if let Progress::Step { i: 1, .. } = p {
                c.cancel();
            }
        },
        &cancel,
    );
    assert!(matches!(r, Err(Error::Cancelled)));
    // The denoiser was released on the way out, the decoder never loaded.
    assert!(log.borrow().alive.is_empty());
    assert!(!log.borrow().events.contains(&"load vae".to_string()));

    cancel.reset();
    let mut req = request();
    req.width = 40;
    assert!(matches!(
        pipe.generate(&req, &mut |_| {}, &cancel),
        Err(Error::InvalidInput(_))
    ));
    req.width = 64;
    req.steps = 0;
    assert!(pipe.generate(&req, &mut |_| {}, &cancel).is_err());
}

#[test]
fn txt2img_is_send() {
    fn send<T: Send>(_: &T) {}
    let (pipe, _) = pipeline(KeepLoaded::All);
    send(&pipe);
}

#[test]
fn multires_samples_low_then_high() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let mut req = request();
    req.width = 128;
    req.height = 96;
    req.steps = 8;
    req.sampler = SamplerKind::Euler;
    req.scheduler = Scheduler::Simple;
    let full = pipe
        .generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    for mode in [MultiResMode::Renoise, MultiResMode::Latent] {
        log.borrow_mut().velocity.clear();
        req.multires = Some(MultiRes {
            width: 64,
            height: 48,
            steps: 6,
            mode,
            upscale: LatentUpscale::Bicubic,
        });
        let mut upscaled = vec![];
        let image = pipe
            .generate(
                &req,
                &mut |p| {
                    if let Progress::Upscaling { width, height } = p {
                        upscaled.push((width, height));
                    }
                },
                &CancelToken::new(),
            )
            .unwrap();
        assert_eq!(upscaled, [(128, 96)]);
        let calls = log.borrow().velocity.clone();
        let shapes: Vec<_> = calls.iter().map(|c| (c.0, c.1, c.2)).collect();
        let mut expected: Vec<_> = (0..6).map(|i| (i, 6, 8)).collect();
        expected.extend([(6, 12, 16), (7, 12, 16)]);
        assert_eq!(shapes, expected, "{mode:?}");
        // The perfect mock model reaches its target either way.
        assert_eq!((image.width, image.height), (128, 96));
        let diff = image
            .data
            .iter()
            .zip(&full.data)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(diff <= 1, "{mode:?}: {diff}");
    }
}

#[test]
fn img2img_and_reference_images() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    // References are refused unless the experimental reference-latent path is on.
    let mut refs = request();
    refs.ref_images = vec![RgbImage::new(16, 16, vec![0; 16 * 16 * 3]).unwrap()];
    let err = pipe
        .generate(&refs, &mut |_| {}, &CancelToken::new())
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
    assert!(log.borrow().events.is_empty());

    let mut opts = PipelineOptions::new(Device::Cpu);
    opts.experimental_ref_latents = true;
    let mut pipe = Txt2Img::with_loader(Box::new(MockLoader(log.clone())), opts);
    let white = RgbImage::new(128, 64, vec![255; 128 * 64 * 3]).unwrap();
    let mut req = request();
    req.steps = 4;
    req.sampler = SamplerKind::Euler;
    req.init_image = Some(InitImage {
        image: white.clone(),
        strength: 0.5,
    });
    req.ref_images = vec![
        white.clone(),
        RgbImage::new(32, 32, vec![0; 32 * 32 * 3]).unwrap(),
    ];
    req.ref_max_pixels = 2 * 64 * 32;
    pipe.generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    let l = log.borrow();
    let events: Vec<&str> = l.events.iter().map(String::as_str).collect();
    assert_eq!(
        events,
        [
            "load te",
            "encode \"a red fox\"",
            "drop te",
            "load vae-enc",
            // The init image at the target size, then the references within the budget.
            "encode image 64x48",
            "encode image 64x32",
            "encode image 32x32",
            "drop vae-enc",
            "load dit",
            "refs [[1, 4, 4, 8], [1, 4, 4, 4]] IndexTimestepZero",
            "prepare",
            "drop dit",
            "load vae",
            "drop vae"
        ]
    );
    assert_eq!(l.max_alive, 1);
    // The first step starts at the truncated schedule's sigma_0 < 1, from
    // sigma_0 noise + (1 - sigma_0) init with an all-ones init latent.
    let (_, _, _, sigma0, mean0) = l.velocity[0];
    let all = Scheduler::Normal.sigmas(&Default::default(), 8);
    assert!((sigma0 - all[4]).abs() < 1e-12, "{sigma0}");
    assert!(
        (mean0 as f64 - (1.0 - sigma0)).abs() < 0.3,
        "{mean0} {sigma0}"
    );
}

#[test]
fn batches_share_the_conditioning() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let mut req = request();
    req.sampler = SamplerKind::Euler;
    let mut images = vec![];
    let mut progress = vec![];
    pipe.generate_batch(
        &req,
        3,
        &mut |p| progress.push(p),
        &CancelToken::new(),
        &mut |i, image| {
            images.push((i, image));
            Ok(())
        },
    )
    .unwrap();
    let events = log.borrow().events.clone();
    assert_eq!(
        events,
        [
            "load te",
            "encode \"a red fox\"",
            "drop te",
            "load dit",
            "prepare",
            "drop dit",
            "load vae",
            "drop vae"
        ]
    );
    assert_eq!(log.borrow().velocity.len(), 3 * 4);
    assert_eq!(images.iter().map(|i| i.0).collect::<Vec<_>>(), [0, 1, 2]);
    let images_seen: Vec<_> = progress
        .iter()
        .filter_map(|p| match p {
            Progress::Image { i, n } => Some((*i, *n)),
            _ => None,
        })
        .collect();
    assert_eq!(images_seen, [(0, 3), (1, 3), (2, 3)]);

    // Image i of a batch is the single image with seed + i.
    req.seed += 2;
    let single = pipe
        .generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    assert_eq!(single, images[2].1);
}

#[test]
fn inpainting_keeps_the_unmasked_pixels() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    // A gradient init image, and a mask that is white on the right half.
    let (w, h) = (64u32, 48u32);
    let mut data = vec![];
    let mut mask = vec![];
    for y in 0..h {
        for x in 0..w {
            data.extend([(x * 4) as u8, (y * 5) as u8, 90]);
            let m = if x >= w / 2 { 255 } else { 0 };
            mask.extend([m, m, m]);
        }
    }
    let init = RgbImage::new(w, h, data).unwrap();
    let mut req = request();
    req.sampler = SamplerKind::Euler;
    req.init_image = Some(InitImage {
        image: init.clone(),
        strength: 1.0,
    });
    req.mask = Some(InpaintMask {
        image: RgbImage::new(w, h, mask).unwrap(),
        blur: 0,
    });
    let out = pipe
        .generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    assert_eq!((out.width, out.height), (w, h));
    // Strength 1 with a mask still encodes the init image (the kept area).
    assert!(
        log.borrow()
            .events
            .iter()
            .any(|e| e == "encode image 64x48")
    );
    let px = |img: &RgbImage, x: u32, y: u32| {
        let i = ((y * w + x) * 3) as usize;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    let mut changed = 0;
    for y in 0..h {
        for x in 0..w {
            if x < w / 2 {
                assert_eq!(px(&out, x, y), px(&init, x, y), "kept pixel {x},{y}");
            } else if px(&out, x, y) != px(&init, x, y) {
                changed += 1;
            }
        }
    }
    assert!(
        changed > (w * h / 4) as usize,
        "the masked half is regenerated: {changed}"
    );

    // Validation: the mask must match the init image, and needs one.
    let mut bad = req.clone();
    bad.mask.as_mut().unwrap().image = RgbImage::new(32, 24, vec![0; 32 * 24 * 3]).unwrap();
    assert!(
        pipe.generate(&bad, &mut |_| {}, &CancelToken::new())
            .is_err()
    );
    let mut bad = req.clone();
    bad.init_image = None;
    assert!(
        pipe.generate(&bad, &mut |_| {}, &CancelToken::new())
            .is_err()
    );
    let mut bad = req.clone();
    bad.multires = Some(MultiRes {
        width: 32,
        height: 32,
        steps: 2,
        mode: MultiResMode::Renoise,
        upscale: LatentUpscale::Bilinear,
    });
    assert!(
        pipe.generate(&bad, &mut |_| {}, &CancelToken::new())
            .is_err()
    );
}

#[test]
fn strength_zero_is_a_vae_round_trip() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let mut req = request();
    req.init_image = Some(InitImage {
        image: RgbImage::new(64, 48, vec![200; 64 * 48 * 3]).unwrap(),
        strength: 0.0,
    });
    let image = pipe
        .generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    let events = log.borrow().events.clone();
    assert_eq!(
        events,
        [
            "load vae-enc",
            "encode image 64x48",
            "drop vae-enc",
            "load vae",
            "drop vae"
        ]
    );
    assert_eq!((image.width, image.height), (64, 48));
    req.init_image.as_mut().unwrap().strength = 1.5;
    assert!(
        pipe.generate(&req, &mut |_| {}, &CancelToken::new())
            .is_err()
    );
}

#[test]
fn vae_stages_are_cancellable() {
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let cancel = CancelToken::new();
    let c = cancel.clone();
    let r = pipe.generate(
        &request(),
        &mut |p| {
            if p == Progress::Decoding {
                c.cancel();
            }
        },
        &cancel,
    );
    assert!(matches!(r, Err(Error::Cancelled)), "{r:?}");
    assert!(log.borrow().alive.is_empty());

    let cancel = CancelToken::new();
    let c = cancel.clone();
    let mut req = request();
    req.init_image = Some(InitImage {
        image: RgbImage::new(64, 48, vec![9; 64 * 48 * 3]).unwrap(),
        strength: 0.5,
    });
    let r = pipe.generate(
        &req,
        &mut |p| {
            if let Progress::EncodingImages { .. } = p {
                c.cancel();
            }
        },
        &cancel,
    );
    assert!(matches!(r, Err(Error::Cancelled)), "{r:?}");
    assert!(log.borrow().alive.is_empty());
}

fn ref_pipeline(cache: Arc<RefCache>) -> (Txt2Img, Shared) {
    let log = Shared::default();
    let mut opts = PipelineOptions::new(Device::Cpu);
    opts.reference_cache = cache;
    (
        Txt2Img::with_loader(Box::new(RefLoader(MockLoader(log.clone()))), opts),
        log,
    )
}

fn ref_request(views: &[&RgbImage]) -> GenerateRequest {
    let mut req = request();
    req.negative = None;
    req.sampler = SamplerKind::Euler;
    req.scheduler = Scheduler::Simple;
    req.references = views
        .iter()
        .map(|v| semantic_image_local::reference::ReferenceImage::from_rgb((*v).clone()).unwrap())
        .collect();
    req
}

fn events(log: &Shared) -> Vec<String> {
    std::mem::take(&mut log.borrow_mut().events)
}

#[test]
fn references_run_in_stages_and_hit_the_cache() {
    let cache = Arc::new(RefCache::default());
    let (mut pipe, log) = ref_pipeline(cache.clone());
    let face = RgbImage::new(384, 384, vec![200; 384 * 384 * 3]).unwrap();
    let body = RgbImage::new(300, 600, vec![40; 300 * 600 * 3]).unwrap();
    let mut progress = vec![];
    let cold = pipe
        .generate(
            &ref_request(&[&face, &body]),
            &mut |p| progress.push(p),
            &CancelToken::new(),
        )
        .unwrap();
    assert_eq!(
        events(&log),
        [
            "load vae-enc",
            "encode image 384x384",
            "encode image 272x544",
            "drop vae-enc",
            "load vision",
            "vision 384x384",
            "vision 256x544",
            "drop vision",
            "load te",
            "encode \"a red fox\" with views [(12, 12), (17, 8)]",
            "encode \"a red fox\"",
            "drop te",
            "load dit",
            "prefill [[1, 4, 48, 48], [1, 4, 68, 34]]",
            "kv set",
            "prepare",
            "kv clear",
            "drop dit",
            "load vae",
            "drop vae"
        ]
    );
    assert_eq!(log.borrow().max_alive, 1);
    let stages: Vec<_> = progress
        .iter()
        .filter_map(|p| match p {
            Progress::Loading { stage } => Some(*stage),
            _ => None,
        })
        .collect();
    assert_eq!(
        stages,
        [
            Stage::ImageEncoder,
            Stage::VisionEncoder,
            Stage::TextEncoder,
            Stage::Denoiser,
            Stage::Decoder
        ]
    );
    assert!(progress.contains(&Progress::EncodingImages { images: 2 }));
    assert!(progress.contains(&Progress::EncodingReferences { images: 2 }));
    assert!(progress.contains(&Progress::PrefillingReferences { images: 2 }));

    // The same views with another prompt: no VAE, vision tower or prefill; the prompt is
    // encoded again.
    let mut req = ref_request(&[&face, &body]);
    req.prompt = "on a beach".into();
    pipe.generate(&req, &mut |_| {}, &CancelToken::new())
        .unwrap();
    assert_eq!(
        events(&log),
        [
            "load te",
            "encode \"on a beach\" with views [(12, 12), (17, 8)]",
            "encode \"on a beach\"",
            "drop te",
            "load dit",
            "kv set",
            "prepare",
            "kv clear",
            "drop dit",
            "load vae",
            "drop vae"
        ]
    );
    // Warm equals cold.
    let warm = pipe
        .generate(
            &ref_request(&[&face, &body]),
            &mut |_| {},
            &CancelToken::new(),
        )
        .unwrap();
    assert_eq!(warm, cold);
    events(&log);

    // Reordered: a new K/V from the cached latents; the result changes.
    let swapped = pipe
        .generate(
            &ref_request(&[&body, &face]),
            &mut |_| {},
            &CancelToken::new(),
        )
        .unwrap();
    let e = events(&log);
    assert!(
        !e.iter()
            .any(|e| e.contains("vae-enc") || e.contains("vision")),
        "{e:?}"
    );
    assert!(
        e.contains(&"prefill [[1, 4, 68, 34], [1, 4, 48, 48]]".to_string()),
        "{e:?}"
    );
    assert_ne!(swapped, cold);

    // A new view: only it is encoded.
    let third = RgbImage::new(64, 64, vec![90; 64 * 64 * 3]).unwrap();
    pipe.generate(
        &ref_request(&[&face, &third]),
        &mut |_| {},
        &CancelToken::new(),
    )
    .unwrap();
    let e = events(&log);
    let encodes: Vec<_> = e
        .iter()
        .filter(|e| e.starts_with("encode image") || e.starts_with("vision "))
        .collect();
    assert_eq!(encodes, ["encode image 384x384", "vision 384x384"], "{e:?}");
    let stats = cache.stats();
    assert!(stats.hits > 0 && stats.bytes > 0, "{stats:?}");

    // Without a cache everything is recomputed, with the same result.
    let (mut pipe, log) = ref_pipeline(Arc::new(RefCache::new(0, std::time::Duration::ZERO)));
    for _ in 0..2 {
        let image = pipe
            .generate(
                &ref_request(&[&face, &body]),
                &mut |_| {},
                &CancelToken::new(),
            )
            .unwrap();
        assert_eq!(image, cold);
        assert!(events(&log).iter().any(|e| e.starts_with("prefill")));
    }
}

#[test]
fn reference_validation() {
    let view = RgbImage::new(64, 64, vec![0; 64 * 64 * 3]).unwrap();
    // A model without a recipe.
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let err = pipe
        .generate(&ref_request(&[&view]), &mut |_| {}, &CancelToken::new())
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
    assert!(log.borrow().events.is_empty());

    let (mut pipe, log) = ref_pipeline(Default::default());
    let mut bad = vec![];
    bad.push(ref_request(&[&view, &view, &view, &view]));
    let mut r = ref_request(&[&view]);
    r.init_image = Some(InitImage {
        image: view.clone(),
        strength: 0.5,
    });
    bad.push(r);
    let mut r = ref_request(&[&view]);
    r.cfg = 3.0;
    bad.push(r);
    let mut r = ref_request(&[&view]);
    r.multires = Some(MultiRes {
        width: 32,
        height: 32,
        steps: 1,
        mode: MultiResMode::Renoise,
        upscale: LatentUpscale::Bicubic,
    });
    bad.push(r);
    for req in bad {
        assert!(
            pipe.generate(&req, &mut |_| {}, &CancelToken::new())
                .is_err()
        );
    }
    assert!(log.borrow().events.is_empty());
    // Three views are accepted.
    pipe.generate(
        &ref_request(&[&view, &view, &view]),
        &mut |_| {},
        &CancelToken::new(),
    )
    .unwrap();

    // Cancelled between stages: nothing stays loaded.
    let cancel = CancelToken::new();
    let other = RgbImage::new(64, 64, vec![7; 64 * 64 * 3]).unwrap();
    let mut seen = 0;
    let err = pipe
        .generate(
            &ref_request(&[&other]),
            &mut |p| {
                if matches!(p, Progress::EncodingReferences { .. }) {
                    seen += 1;
                    cancel.cancel();
                }
            },
            &CancelToken::clone(&cancel),
        )
        .unwrap_err();
    assert!(matches!(err, Error::Cancelled), "{err}");
    assert_eq!(seen, 1);
    assert!(log.borrow().alive.is_empty());
}

/// [`MockLoader`] whose denoiser needs `need` bytes.
struct HungryLoader(MockLoader, u64);

impl ModelLoader for HungryLoader {
    fn latent_format(&self) -> LatentFormat {
        self.0.latent_format()
    }
    fn text_encoder(&self, opts: &PipelineOptions) -> Result<BoxTextEncoder> {
        self.0.text_encoder(opts)
    }
    fn denoiser(&self, opts: &PipelineOptions) -> Result<BoxDenoiser> {
        self.0.denoiser(opts)
    }
    fn encoder(&self, opts: &PipelineOptions) -> Result<BoxEncoder> {
        self.0.encoder(opts)
    }
    fn decoder(&self, opts: &PipelineOptions) -> Result<BoxDecoder> {
        self.0.decoder(opts)
    }
    fn stage_bytes(&self, stage: Stage) -> Option<u64> {
        (stage == Stage::Denoiser).then_some(self.1)
    }
}

#[test]
fn memory_admission_fails_fast_instead_of_swapping() {
    let Some(available) = semantic_image_local::memory::available_bytes() else {
        return; // no memory status on this platform
    };
    let run = |need: u64, cache: Arc<RefCache>| {
        let log = Shared::default();
        let mut opts = PipelineOptions::new(Device::Cpu);
        opts.memory_headroom = Some(1);
        opts.memory_wait = std::time::Duration::from_millis(300);
        opts.reference_cache = cache;
        let mut pipe =
            Txt2Img::with_loader(Box::new(HungryLoader(MockLoader(log.clone()), need)), opts);
        let mut progress = vec![];
        let result = pipe.generate(&request(), &mut |p| progress.push(p), &CancelToken::new());
        (result, progress, log)
    };
    // Fits: runs as usual.
    let (result, progress, _) = run(1, Default::default());
    result.unwrap();
    assert!(
        !progress
            .iter()
            .any(|p| matches!(p, Progress::WaitingForMemory { .. }))
    );

    // Cannot fit: the cache is released, the job waits, then fails before loading.
    let cache = Arc::new(RefCache::default());
    cache.insert(
        semantic_image_local::reference::Digest::of(&[b"x"]),
        semantic_image_local::reference::Cached::Latent(
            Tensor::zeros(8, semantic_image_local::DType::F32, &Device::Cpu).unwrap(),
        ),
    );
    let (result, progress, log) = run(available * 4, cache.clone());
    let err = result.unwrap_err();
    assert!(matches!(err, Error::OutOfMemory(_)), "{err}");
    assert!(err.to_string().contains("diffusion model"), "{err}");
    assert!(
        progress
            .iter()
            .any(|p| matches!(p, Progress::WaitingForMemory { .. }))
    );
    assert_eq!(cache.stats().entries, 0);
    let l = log.borrow();
    assert!(!l.events.iter().any(|e| e == "load dit"), "{:?}", l.events);
    assert!(l.alive.is_empty());
}

/// A tiny random Real-ESRGAN x2 RRDBNet with the official key names.
fn tiny_upscaler(dir: &std::path::Path) -> std::path::PathBuf {
    use semantic_image_local::test_util::{SafetensorsWriter, randn};
    let (nf, gc) = (8, 4);
    let mut w = SafetensorsWriter::new();
    let mut seed = 0;
    let mut conv = |w: &mut SafetensorsWriter, name: &str, o: usize, i: usize| {
        seed += 1;
        let std = (1.0 / (9.0 * i as f64)).sqrt();
        w.tensor(
            &format!("{name}.weight"),
            (randn(&[o, i, 3, 3], seed) * std).unwrap(),
        );
        w.tensor(
            &format!("{name}.bias"),
            (randn(&[o], seed + 99) * 0.01).unwrap(),
        );
    };
    conv(&mut w, "conv_first", nf, 12);
    for r in 1..=3 {
        for k in 1..=5 {
            let o = if k == 5 { nf } else { gc };
            conv(
                &mut w,
                &format!("body.0.rdb{r}.conv{k}"),
                o,
                nf + (k - 1) * gc,
            );
        }
    }
    for n in ["conv_body", "conv_up1", "conv_up2", "conv_hr"] {
        conv(&mut w, n, nf, nf);
    }
    conv(&mut w, "conv_last", 3, nf);
    let path = dir.join("tiny_x2.safetensors");
    w.write(&path).unwrap();
    path
}

#[test]
fn upscale_runs_as_its_own_stage_after_decoding() {
    let dir = semantic_image_local::test_util::tempdir().unwrap();
    let weights = tiny_upscaler(dir.path());
    let (mut pipe, log) = pipeline(KeepLoaded::None);
    let mut req = request();
    req.upscale = Some(semantic_image_local::Upscale {
        weights: weights.clone(),
        factor: 2,
    });
    let mut progress = vec![];
    let mut images = vec![];
    pipe.generate_batch(
        &req,
        2,
        &mut |p| progress.push(p),
        &CancelToken::new(),
        &mut |i, image| {
            images.push((i, image.width, image.height));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(images, [(0, 128, 96), (1, 128, 96)]);
    // The decoder is gone before the upscaler loads.
    assert_eq!(
        log.borrow().events.last().map(String::as_str),
        Some("drop vae")
    );
    let stages: Vec<_> = progress
        .iter()
        .filter_map(|p| match p {
            Progress::Loading { stage } => Some(*stage),
            _ => None,
        })
        .collect();
    assert_eq!(
        stages,
        [
            Stage::TextEncoder,
            Stage::Denoiser,
            Stage::Decoder,
            Stage::Upscaler
        ]
    );
    let upscaling = progress
        .iter()
        .filter(|p| matches!(p, Progress::UpscalingImage { factor: 2 }))
        .count();
    assert_eq!(upscaling, 2);
    assert_eq!(progress.last(), Some(&Progress::Done));

    // img2img at strength 0 (the VAE round trip) upscales too.
    let mut rt = request();
    rt.init_image = Some(InitImage {
        image: RgbImage::new(64, 48, vec![128; 64 * 48 * 3]).unwrap(),
        strength: 0.0,
    });
    rt.upscale = req.upscale.clone();
    let image = pipe
        .generate(&rt, &mut |_| {}, &CancelToken::new())
        .unwrap();
    assert_eq!((image.width, image.height), (128, 96));

    // A factor the model cannot give, and an invalid one.
    req.upscale = Some(semantic_image_local::Upscale { weights, factor: 4 });
    assert!(
        pipe.generate(&req, &mut |_| {}, &CancelToken::new())
            .is_err()
    );
    req.upscale.as_mut().unwrap().factor = 1;
    assert!(matches!(
        pipe.generate(&req, &mut |_| {}, &CancelToken::new()),
        Err(Error::InvalidInput(_))
    ));
}
