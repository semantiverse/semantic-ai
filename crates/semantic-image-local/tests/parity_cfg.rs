//! End-to-end parity with classifier-free guidance against a ComfyUI run
//! (`krea2_ref.py e2e --cfg 5 --negative ...`, fixtures `e2e_*_cfg*.safetensors`): the
//! negative prompt's conditioning, and per step the conditional, unconditional and combined
//! denoised predictions and `x`, the final latent and the image.
//!
//! Needs the real model files, so it is ignored by default:
//!
//! ```sh
//! E2E_FIXTURE=~/semantic-ref/fixtures/e2e_256_cpu_cfg5.safetensors \
//! E2E_DIT=".../Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf" \
//! E2E_TE=.../qwen3vl_4b_fp8_scaled.safetensors E2E_TOKENIZER=.../tokenizer.json \
//! E2E_VAE=.../qwen_image_vae.safetensors E2E_DEVICE=metal E2E_OUT=/tmp/e2e.png \
//! cargo test --release --features metal --test parity_cfg -- --ignored --nocapture
//! ```
//!
//! `E2E_COND=fixture` feeds ComfyUI's conditioning to the DiT instead of ours, to separate
//! the text encoder's drift from the rest; `E2E_EXACT=1` uses the exact f32 kernels. Use an
//! absolute `E2E_OUT` (tests run in the crate directory).

use std::path::PathBuf;
use std::time::Instant;

use semantic_image_core::config::wan::{WAN21_LATENT_MEAN, WAN21_LATENT_STD};
use semantic_image_core::schedule::{FluxSampling, Scheduler};
use semantic_image_local::dit::{Krea2Dit, Krea2Options};
use semantic_image_local::sampler::{self, ReplayNoise, SamplerKind};
use semantic_image_local::te::{Krea2TeOptions, Krea2TextEncoder};
use semantic_image_local::vae::{WanVaeDecoder, WanVaeOptions};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{
    Cond, DType, Decoder, Denoiser, Device, DeviceKind, NoiseSource, RgbImage, Tensor, TextEncoder,
};

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// `(rel L2, max abs)` of `a` against the reference `b`.
fn diff(a: &Tensor, b: &Tensor) -> (f32, f32) {
    let f = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
    };
    let (a, b) = (f(a), f(b));
    let d = (&a - &b).unwrap();
    let rel = (d
        .sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
        / b.sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap())
    .sqrt();
    let max = d
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    (rel, max)
}

fn report(what: &str, (rel, max): (f32, f32)) {
    println!("{what:<28} rel_l2 {rel:.3e}  max_abs {max:.3e}");
}

#[test]
#[ignore = "needs the real model files and E2E_* variables"]
fn e2e_cfg_parity() {
    let fixture = SafetensorsWeights::open(env_path("E2E_FIXTURE")).unwrap();
    let meta = fixture.metadata().clone();
    let cpu = Device::Cpu;
    let t = |name: &str| fixture.tensor(name, &cpu).unwrap();
    let device = match std::env::var("E2E_DEVICE").as_deref() {
        Ok("metal") => DeviceKind::Metal.device().unwrap(),
        _ => Device::Cpu,
    };
    let prompt = meta["prompt"].clone();
    let steps: usize = meta["steps"].parse().unwrap();
    let total = Instant::now();

    // Text encoder.
    let started = Instant::now();
    let mut te_opts = Krea2TeOptions {
        tokenizer: std::env::var("E2E_TOKENIZER").ok().map(PathBuf::from),
        ..Default::default()
    };
    if std::env::var("E2E_TE_Q4K").is_ok() {
        te_opts.load.dense_weights = semantic_image_local::te::DenseWeights::Quantize(
            candle_core::quantized::GgmlDType::Q4K,
        );
    }
    let mut te = Krea2TextEncoder::load(env_path("E2E_TE"), &te_opts, &device).unwrap();
    let te_load = started.elapsed();
    let started = Instant::now();
    let ids = te.tokenize(&prompt);
    let ref_ids: Vec<i64> = t("ids").to_vec1().unwrap();
    let ids_match = ids.iter().map(|&i| i as i64).eq(ref_ids.iter().copied());
    println!(
        "tokens: {} ours, {} comfy, equal: {ids_match}",
        ids.len(),
        ref_ids.len()
    );
    let ours = te.encode(&prompt).unwrap();
    let negative = meta["negative"].clone();
    let cfg: f64 = meta["cfg"].parse().unwrap();
    let neg_ids = te.tokenize(&negative);
    let ref_neg_ids: Vec<i64> = t("negative_ids").to_vec1().unwrap();
    println!(
        "negative {negative:?}: {} tokens ours, {} comfy, equal: {}",
        neg_ids.len(),
        ref_neg_ids.len(),
        neg_ids
            .iter()
            .map(|&i| i as i64)
            .eq(ref_neg_ids.iter().copied())
    );
    let ours_neg = te.encode(&negative).unwrap();
    let te_encode = started.elapsed();
    drop(te);
    device.synchronize().unwrap();
    let ref_cond = t("cond");
    if ours.context.dims() == ref_cond.dims() {
        report("cond", diff(&ours.context, &ref_cond));
    } else {
        println!(
            "cond shapes differ: {:?} vs {:?}",
            ours.context.dims(),
            ref_cond.dims()
        );
    }
    let ref_uncond = t("uncond");
    if ours_neg.context.dims() == ref_uncond.dims() {
        report("uncond", diff(&ours_neg.context, &ref_uncond));
    } else {
        println!(
            "uncond shapes differ: {:?} vs {:?}",
            ours_neg.context.dims(),
            ref_uncond.dims()
        );
    }
    let fixture_cond = matches!(std::env::var("E2E_COND").as_deref(), Ok("fixture"));
    let pick = |ours: &Tensor, reference: &Tensor| Cond {
        context: match fixture_cond {
            true => reference.to_device(&device).unwrap(),
            false => ours.to_device(&device).unwrap(),
        },
    };
    let cond = pick(&ours.context, &ref_cond);
    let uncond = pick(&ours_neg.context, &ref_uncond);

    // Schedule.
    let sampling = FluxSampling::default();
    let sigmas = Scheduler::Normal.sigmas(&sampling, steps);
    let ref_sigmas: Vec<f32> = t("sigmas").to_vec1().unwrap();
    let sigma_err = sigmas
        .iter()
        .zip(&ref_sigmas)
        .map(|(a, b)| (a - *b as f64).abs())
        .fold(0.0, f64::max);
    println!(
        "sigmas max abs diff {sigma_err:.2e} ({} vs {})",
        sigmas.len(),
        ref_sigmas.len()
    );
    let model_sigmas = SamplerKind::ErSde.model_sigmas(&sigmas, &sampling);

    // DiT, with the recorded noise.
    let started = Instant::now();
    // `E2E_EXACT=1`: f32 activations, candle's Q4_0 x f32 GEMM and f32 attention everywhere.
    let opts = match std::env::var("E2E_EXACT").as_deref() {
        Ok("1") => Krea2Options {
            tuning: semantic_image_local::dit::ops::Tuning {
                gemm_f16: false,
                attn_f16: false,
                ..Default::default()
            },
            ..Default::default()
        },
        _ => Krea2Options::default(),
    };
    let mut dit = Krea2Dit::load(env_path("E2E_DIT"), &device, opts).unwrap();
    let dit_load = started.elapsed();
    let started = Instant::now();
    dit.prepare_guided(&cond, &uncond, &model_sigmas).unwrap();
    let prepare = started.elapsed();
    let eps = t("eps");
    let mut noises = vec![t("noise")];
    for i in 0..eps.dim(0).unwrap() {
        noises.push(eps.get(i).unwrap());
    }
    let mut noise = ReplayNoise::new(noises);
    let x_steps = t("x_steps");
    let d_steps = t("denoised_steps");
    let dc_steps = t("cond_denoised_steps");
    let du_steps = t("uncond_denoised_steps");
    let mut step_times = vec![];
    let mut model = |x: &Tensor, i: usize| {
        let started = Instant::now();
        let s = model_sigmas[i];
        let dc = sampler::flow_denoised(x, &dit.velocity(x, i)?, s)?;
        let du = sampler::flow_denoised(x, &dit.velocity_uncond(x, i)?, s)?;
        // ComfyUI `cfg_function`: uncond + (cond - uncond) * cfg.
        let d = (&du + ((&dc - &du)? * cfg)?)?;
        d.device().synchronize()?;
        step_times.push(started.elapsed().as_secs_f64());
        report(&format!("step {i} x"), diff(x, &x_steps.get(i)?));
        report(
            &format!("step {i} cond denoised"),
            diff(&dc, &dc_steps.get(i)?),
        );
        report(
            &format!("step {i} uncond denoised"),
            diff(&du, &du_steps.get(i)?),
        );
        report(
            &format!("step {i} cfg denoised"),
            diff(&d, &d_steps.get(i)?),
        );
        Ok(d)
    };
    let x0 = noise.sample(t("noise").dims(), &device).unwrap();
    let latent = sampler::sample(
        SamplerKind::ErSde,
        x0,
        &sigmas,
        &sampling,
        &mut model,
        &mut noise,
        &mut |_, _| Ok(()),
    )
    .unwrap();
    drop(model);
    drop(dit);
    device.synchronize().unwrap();

    // The fixture's latent is after Wan21 `process_out`.
    let stats = |v: &[f32]| Tensor::from_slice(v, (1, 16, 1, 1), &cpu).unwrap();
    let out = latent
        .to_device(&cpu)
        .unwrap()
        .broadcast_mul(&stats(&WAN21_LATENT_STD))
        .unwrap()
        .broadcast_add(&stats(&WAN21_LATENT_MEAN))
        .unwrap();
    report("final latent", diff(&out, &t("latent")));

    // VAE.
    let started = Instant::now();
    let src = semantic_image_local::weights::open(env_path("E2E_VAE")).unwrap();
    let vae =
        WanVaeDecoder::load(src.as_ref(), &device, WanVaeOptions::for_device(&device)).unwrap();
    let vae_load = started.elapsed();
    let started = Instant::now();
    let image = vae.decode(&latent).unwrap();
    device.synchronize().unwrap();
    let decode = started.elapsed();
    let ref_image = t("image").permute((0, 3, 1, 2)).unwrap();
    report("image", diff(&image, &ref_image));
    let (_, _, h, w) = image.dims4().unwrap();
    let chw: Vec<f32> = image
        .get(0)
        .unwrap()
        .to_device(&cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let rgb = RgbImage::from_chw_f32(&chw, w as u32, h as u32).unwrap();
    if let Ok(out) = std::env::var("E2E_OUT") {
        if let Some(dir) = std::path::Path::new(&out).parent() {
            std::fs::create_dir_all(dir).unwrap();
        }
        rgb.save_png(&out).unwrap();
        println!("wrote {out}");
    }
    println!(
        "times s: te_load {:.2} te_encode {:.2} dit_load {:.2} prepare {:.2} steps {:?} vae_load {:.2} decode {:.2} total {:.2}",
        te_load.as_secs_f64(),
        te_encode.as_secs_f64(),
        dit_load.as_secs_f64(),
        prepare.as_secs_f64(),
        step_times
            .iter()
            .map(|s| (s * 100.0).round() / 100.0)
            .collect::<Vec<_>>(),
        vae_load.as_secs_f64(),
        decode.as_secs_f64(),
        total.elapsed().as_secs_f64(),
    );
}
