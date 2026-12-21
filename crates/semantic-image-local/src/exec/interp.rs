//! The interpreter (WORKFLOW_GRAPH_PLAN.md §8.1): runs an [`ExecPlan`] step by step.
//!
//! `Load` runs memory admission and the `Loading` event, `Release` drops a model, `Run`
//! calls the op's stage code. Cancellation is checked before every load and op and inside the
//! ops where the pipeline always checked it. On error the error is kept; models are then
//! released by the keep policy (never masking it).

use std::path::PathBuf;

use candle_core::Tensor;
use semantic_image_core::image_io::RgbImage;
use semantic_image_core::workflow::ops::{Op, OpGraph, SampleSpec};

use super::ops::{decode, image, pixel, reference, sample, text, upscale};
use super::plan::{DeviceSel, ExecPlan, KeepPolicy, Step};
use super::pool::{Env, ModelPool, trim};
use super::{ModelRole, SlotId, Value};
use crate::pipeline::{
    CancelToken, DenoiseInputs, GenerateRequest, InitImage, MultiRes, PreviewSink, Progress,
    ReferenceInputs, to_rgb_image,
};
use crate::sampler::{NoiseSource, SeededNoise, TerminalCapture};
use crate::{Error, Result};

/// The job's callbacks.
pub struct Ctx<'a> {
    pub progress: &'a mut dyn FnMut(Progress),
    pub cancel: &'a CancelToken,
    pub preview: &'a mut Option<PreviewSink>,
    pub on_image: &'a mut dyn FnMut(u32, RgbImage) -> Result<()>,
}

/// What a run leaves besides its images.
#[derive(Debug, Default)]
pub struct RunReport {
    pub skipped_steps: Vec<usize>,
    pub step_cache_changes: Vec<(usize, f32)>,
    pub terminal_captures: Vec<TerminalCapture>,
    /// Whether a `Sample` op ran (its report replaces the previous one).
    pub sampled: bool,
}

/// The engine request of a `Sample` op: exactly its sampling state.
pub fn request_of(spec: &SampleSpec) -> GenerateRequest {
    GenerateRequest {
        width: spec.width,
        height: spec.height,
        steps: spec.steps,
        cfg: spec.cfg,
        seed: spec.seed,
        sampler: spec.sampler,
        scheduler: spec.scheduler,
        shift: spec.shift,
        multires: spec.multires.map(|m| MultiRes {
            width: m.width,
            height: m.height,
            steps: m.steps,
            mode: m.mode,
            upscale: m.upscale,
        }),
        // Only the strength matters to the sampling plan; the image is the init latent.
        init_image: spec.denoise.map(|strength| InitImage {
            image: RgbImage::new(1, 1, vec![0; 3]).expect("1x1"),
            strength,
        }),
        ref_method: spec.ref_method,
        terminal: spec.terminal,
        capture_terminal: spec.capture_terminal,
        cache: spec.cache,
        cfg_until: spec.cfg_until,
        uncond_skip: spec.uncond_skip.clone(),
        ..Default::default()
    }
}

fn take(slots: &[Option<Value>], s: SlotId) -> Result<&Value> {
    slots
        .get(s.0 as usize)
        .and_then(Option::as_ref)
        .ok_or_else(|| Error::invalid_input(format!("internal: slot {s} is empty")))
}

fn latents_of(v: &Value) -> Result<Vec<Tensor>> {
    match v {
        Value::Latents(l) => Ok(l.clone()),
        Value::Latent(l) => Ok(vec![l.clone()]),
        other => Err(Error::invalid_input(format!(
            "expected latents, got {}",
            other.kind()
        ))),
    }
}

pub(crate) fn pixels_of(v: &Value) -> Result<Tensor> {
    match v {
        Value::Pixels(t) => Ok(t.clone()),
        Value::Image(i) => pixel::to_pixels(i),
        Value::Input(i) => match i.rgb() {
            Some(rgb) => {
                if rgb.width % 16 != 0 || rgb.height % 16 != 0 {
                    return Err(Error::invalid_input(format!(
                        "an image to encode must have sides that are multiples of 16, got {}x{} \
                         (resize it first)",
                        rgb.width, rgb.height
                    )));
                }
                pixel::to_pixels(rgb)
            }
            None => Err(Error::invalid_input(
                "a prepared reference view cannot be VAE-encoded",
            )),
        },
        other => Err(Error::invalid_input(format!(
            "expected an image, got {}",
            other.kind()
        ))),
    }
}

struct Run<'a, 'c> {
    env: Env<'a>,
    pool: &'a mut ModelPool,
    graph: &'a OpGraph,
    ctx: Ctx<'c>,
    slots: Vec<Option<Value>>,
    upscaler: Option<PathBuf>,
    report: RunReport,
    streamed: bool,
    multiple: usize,
}

impl Run<'_, '_> {
    fn set(&mut self, s: SlotId, v: Value) {
        self.slots[s.0 as usize] = Some(v);
    }

    fn emit_image(&mut self, i: u32, image: RgbImage) -> Result<()> {
        (self.ctx.on_image)(i, image)
    }

    fn op(&mut self, i: usize) -> Result<()> {
        let op = &self.graph.ops[i].op;
        let opts = self.env.opts;
        match op {
            Op::LoadInput { name, .. } => {
                return Err(Error::invalid_input(format!(
                    "MissingImage: no image named {name:?}"
                )));
            }
            Op::Pixel { input, op, out } => {
                let rgb = match take(&self.slots, *input)? {
                    Value::Image(i) => i.clone(),
                    Value::Input(i) => i
                        .rgb()
                        .cloned()
                        .ok_or_else(|| Error::invalid_input("a pixel op needs an RGB image"))?,
                    Value::Images(v) if v.len() == 1 => v[0].clone(),
                    other => {
                        return Err(Error::invalid_input(format!(
                            "a pixel op needs an image, got {}",
                            other.kind()
                        )));
                    }
                };
                let v = match pixel::apply(op, &rgb, self.multiple)? {
                    pixel::PixelOut::Rgb(i) => Value::Image(i),
                    pixel::PixelOut::Pixels(t) => Value::Pixels(t),
                };
                self.set(*out, v);
            }
            Op::Mask { input, fit, out } => {
                let rgb = match take(&self.slots, *input)? {
                    Value::Image(i) => i.clone(),
                    Value::Input(i) => i
                        .rgb()
                        .cloned()
                        .ok_or_else(|| Error::invalid_input("a mask needs an RGB image"))?,
                    other => {
                        return Err(Error::invalid_input(format!(
                            "a mask needs an image, got {}",
                            other.kind()
                        )));
                    }
                };
                self.set(*out, Value::Mask(pixel::fit_mask(&rgb, fit)?));
            }
            Op::FillMask { image, mask, out } => {
                let px = pixels_of(take(&self.slots, *image)?)?;
                let Value::Mask(m) = take(&self.slots, *mask)? else {
                    return Err(Error::invalid_input("expected a mask"));
                };
                let filled = pixel::fill_mask(&px, m)?;
                self.set(*out, Value::Image(filled));
            }
            Op::Composite {
                images,
                destination,
                mask,
                out,
            } => {
                let Value::Images(input) = take(&self.slots, *images)?.clone() else {
                    return Err(Error::invalid_input("expected images"));
                };
                let dst = pixels_of(take(&self.slots, *destination)?)?;
                let Value::Mask(m) = take(&self.slots, *mask)? else {
                    return Err(Error::invalid_input("expected a mask"));
                };
                let m = m.clone();
                let result = input
                    .iter()
                    .map(|img| pixel::composite(img, &dst, &m))
                    .collect::<Result<Vec<_>>>()?;
                self.set(*out, Value::Images(result));
            }
            Op::EncodeText {
                prompt,
                negative,
                views,
                out,
            } => {
                let views = match views {
                    Some(s) => match take(&self.slots, *s)? {
                        Value::Vision(v) => v.clone(),
                        other => {
                            return Err(Error::invalid_input(format!(
                                "expected vision features, got {}",
                                other.kind()
                            )));
                        }
                    },
                    None => vec![],
                };
                let te = self.pool.text_encoder.as_mut().expect("loaded by the plan");
                let r = text::encode(
                    te,
                    opts,
                    prompt,
                    negative.as_deref(),
                    &views,
                    self.ctx.progress,
                );
                self.pool.learn(crate::pipeline::Stage::TextEncoder);
                let (c, u) = r?;
                let (c, u) = text::to_device(opts, c, u)?;
                self.set(*out, Value::Cond(c, u));
            }
            Op::EncodeImages { inputs, outs } => {
                let pixels = inputs
                    .iter()
                    .map(|s| take(&self.slots, *s).and_then(pixels_of))
                    .collect::<Result<Vec<_>>>()?;
                let enc = self.pool.encoder.as_ref().expect("loaded by the plan");
                let r =
                    image::encode_pixels(enc, opts, &pixels, self.ctx.progress, self.ctx.cancel);
                self.pool.learn(crate::pipeline::Stage::ImageEncoder);
                for (s, l) in outs.iter().zip(r?) {
                    self.set(*s, Value::Latent(l));
                }
            }
            Op::PrepareReferences { .. } => {
                return Err(Error::invalid_input(
                    "internal: references are prepared at plan time",
                ));
            }
            Op::ReferenceLatents { views, out } => {
                let Value::Views(v) = take(&self.slots, *views)? else {
                    return Err(Error::invalid_input("expected reference views"));
                };
                let v = v.clone();
                let enc = self.pool.encoder.as_ref().expect("loaded by the plan");
                let cache = &opts.reference_cache;
                let r =
                    reference::latents(enc, opts, &v, cache, self.ctx.progress, self.ctx.cancel);
                self.pool.learn(crate::pipeline::Stage::ImageEncoder);
                self.set(*out, Value::RefLatents(r?));
            }
            Op::VisionEncode { views, out } => {
                let Value::Views(v) = take(&self.slots, *views)? else {
                    return Err(Error::invalid_input("expected reference views"));
                };
                let v = v.clone();
                let tower = self.pool.vision.as_ref().expect("loaded by the plan");
                let r = reference::vision(
                    tower,
                    &v,
                    &opts.reference_cache,
                    self.ctx.progress,
                    self.ctx.cancel,
                );
                self.pool.learn(crate::pipeline::Stage::VisionEncoder);
                self.set(*out, Value::Vision(r?));
            }
            Op::Sample {
                spec,
                cond,
                init,
                mask,
                joint_refs,
                references,
                count,
                out,
            } => {
                let req = request_of(spec);
                let mask = match mask {
                    Some(s) => match take(&self.slots, *s)? {
                        Value::Mask(m) => Some(m.clone()),
                        other => {
                            return Err(Error::invalid_input(format!(
                                "expected a mask, got {}",
                                other.kind()
                            )));
                        }
                    },
                    None => None,
                };
                let Value::Cond(c, u) = take(&self.slots, *cond)?.clone() else {
                    return Err(Error::invalid_input("expected conditioning"));
                };
                let init_latent = match init {
                    Some(s) => Some(latents_of(take(&self.slots, *s)?)?.remove(0)),
                    None => None,
                };
                let ref_latents = joint_refs
                    .iter()
                    .map(|s| latents_of(take(&self.slots, *s)?).map(|mut v| v.remove(0)))
                    .collect::<Result<Vec<_>>>()?;
                let refs = match references {
                    Some(r) => {
                        let Value::Views(v) = take(&self.slots, r.views)? else {
                            return Err(Error::invalid_input("expected reference views"));
                        };
                        let (kv, latents) = match take(&self.slots, r.latents)? {
                            Value::Kv(kv) => (Some(kv.clone()), vec![]),
                            Value::RefLatents(l) => (None, l.clone()),
                            other => {
                                return Err(Error::invalid_input(format!(
                                    "expected reference latents, got {}",
                                    other.kind()
                                )));
                            }
                        };
                        Some(ReferenceInputs {
                            kv_key: v.kv_key,
                            kv,
                            latents,
                        })
                    }
                    None => None,
                };
                let inputs = DenoiseInputs {
                    cond: &c,
                    uncond: u.as_ref(),
                    init_latent: init_latent.as_ref(),
                    mask: mask.as_ref(),
                    ref_latents: &ref_latents,
                    references: refs.as_ref(),
                };
                let mut noises: Vec<SeededNoise> = (0..*count)
                    .map(|i| SeededNoise::new(spec.seed.wrapping_add(i as u64)))
                    .collect();
                let mut noises: Vec<&mut dyn NoiseSource> = noises
                    .iter_mut()
                    .map(|n| n as &mut dyn NoiseSource)
                    .collect();
                let dit = self.pool.denoiser.as_mut().expect("loaded by the plan");
                let (r, rep) = sample::sample(
                    dit,
                    self.env.loader,
                    opts,
                    inputs,
                    &req,
                    &mut noises,
                    self.ctx.progress,
                    self.ctx.cancel,
                    self.ctx.preview,
                );
                self.report.terminal_captures = rep.captures;
                self.report.skipped_steps = rep.skipped_steps;
                self.report.step_cache_changes = rep.step_cache_changes;
                self.report.sampled = true;
                self.pool.learn(crate::pipeline::Stage::Denoiser);
                self.set(*out, Value::Latents(r?));
            }
            Op::Decode {
                latents,
                out,
                stream,
            } => {
                let latents = latents_of(take(&self.slots, *latents)?)?;
                let dec = self.pool.decoder.as_ref().expect("loaded by the plan");
                let mut images = vec![];
                let on_image = &mut *self.ctx.on_image;
                let r = decode::decode_each(
                    dec,
                    &opts.device,
                    &latents,
                    self.ctx.progress,
                    self.ctx.cancel,
                    &mut |i, t| {
                        let rgb = to_rgb_image(&t)?;
                        match stream {
                            true => on_image(i as u32, rgb),
                            false => {
                                images.push(rgb);
                                Ok(())
                            }
                        }
                    },
                );
                self.pool.learn(crate::pipeline::Stage::Decoder);
                r?;
                if *stream {
                    self.streamed = true;
                }
                self.set(*out, Value::Images(images));
            }
            Op::Upscale {
                images,
                factor,
                out,
                stream,
            } => {
                let Value::Images(input) = take(&self.slots, *images)?.clone() else {
                    return Err(Error::invalid_input("expected images"));
                };
                let (_, model) = self.pool.upscaler.as_ref().expect("loaded by the plan");
                let factor = factor.unwrap_or(model.scale() as u32);
                let mut result = vec![];
                let on_image = &mut *self.ctx.on_image;
                let r = upscale::upscale_each(
                    model,
                    factor,
                    &input,
                    self.ctx.progress,
                    self.ctx.cancel,
                    &mut |i, img| match stream {
                        true => on_image(i, img),
                        false => {
                            result.push(img);
                            Ok(())
                        }
                    },
                );
                self.pool.learn(crate::pipeline::Stage::Upscaler);
                r?;
                if *stream {
                    self.streamed = true;
                }
                self.set(*out, Value::Images(result));
            }
            Op::Emit {
                images,
                outputs,
                repeat,
            } => {
                if self.streamed {
                    return Ok(());
                }
                let Value::Images(input) = take(&self.slots, *images)?.clone() else {
                    return Err(Error::invalid_input("expected images"));
                };
                let mut index = 0;
                for o in outputs {
                    for img in &input {
                        let mut img = img.clone();
                        for p in &o.pixel {
                            img = match pixel::apply(p, &img, self.multiple)? {
                                pixel::PixelOut::Rgb(i) => i,
                                pixel::PixelOut::Pixels(t) => to_rgb_image(&t)?,
                            };
                        }
                        for _ in 0..*repeat {
                            self.ctx.cancel.check()?;
                            self.emit_image(index, img.clone())?;
                            index += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Runs a plan. The upscaler file comes from the op graph's model set.
pub fn run(
    plan: &ExecPlan,
    graph: &OpGraph,
    pool: &mut ModelPool,
    env: Env<'_>,
    keep: KeepPolicy,
    ctx: Ctx<'_>,
) -> Result<RunReport> {
    let mut slots: Vec<Option<Value>> = vec![None; graph.slots as usize];
    for (s, v) in &plan.pinned {
        slots[s.0 as usize] = Some(v.clone());
    }
    let mut run = Run {
        env,
        pool,
        graph,
        ctx,
        slots,
        upscaler: graph
            .set
            .upscaler
            .as_ref()
            .map(|f| PathBuf::from(f.as_input())),
        report: RunReport::default(),
        streamed: false,
        multiple: env.loader.latent_format().downscale * 2,
    };
    let result = (|| -> Result<()> {
        for step in &plan.steps {
            match *step {
                Step::Load(role) => {
                    run.ctx.cancel.check()?;
                    let up = run.upscaler.clone();
                    run.pool
                        .load(run.env, role, up.as_deref(), run.ctx.progress)?;
                }
                Step::Release(role) => run.pool.drop_model(role),
                Step::Trim(d) => trim(match d {
                    DeviceSel::Main => &env.opts.device,
                    DeviceSel::TextEncoder => env.opts.text_encoder_device(),
                }),
                Step::Run(i) => {
                    run.ctx.cancel.check()?;
                    run.op(i)?;
                }
                Step::FreeSlot(s) => run.slots[s.0 as usize] = None,
                Step::JobEnd => {
                    (run.ctx.progress)(Progress::Done);
                    release_by_policy(run.pool, env, keep);
                }
            }
        }
        Ok(())
    })();
    if result.is_err() {
        // Never masks the error.
        release_by_policy(run.pool, env, keep);
    }
    let report = std::mem::take(&mut run.report);
    result.map(|()| report)
}

/// Drops the models the keep policy does not keep, trimming their devices.
pub fn release_by_policy(pool: &mut ModelPool, env: Env<'_>, keep: KeepPolicy) {
    let mut main = false;
    let mut te = false;
    for role in ModelRole::ALL {
        if pool.is_resident(role) && !keep.keeps(role) {
            pool.drop_model(role);
            match role {
                ModelRole::TextEncoder => te = true,
                _ => main = true,
            }
        }
    }
    if main {
        trim(&env.opts.device);
    }
    if te {
        trim(env.opts.text_encoder_device());
    }
}
