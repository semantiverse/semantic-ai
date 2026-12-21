//! Component parity of the reference path against the ReID ComfyUI oracle
//! (`scripts/reference/image/reid_oracle.py` output): reference pixels, vision features, the
//! 12 conditioning taps (both DeepStack tap conventions), the reference latent, the reference
//! K/V (when the oracle could capture it), one step's velocity, and the end-to-end image from
//! the oracle's own initial noise.
//!
//! ```sh
//! cargo run --release --features metal --example reference_parity -- ORACLE_DIR \
//!     dit=DIT te=TE vae=VAE adapter=ADAPTER vision=VISION [tokenizer=...] [skip=e2e]
//! ```
//!
//! Prints relative L2 error and cosine per comparison. Use the same weights as the oracle
//! (Comfy loading the same Q4_0 GGUF through ComfyUI-GGUF) so that differences are numerics
//! and wiring, not quantization.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use semantic_image_local::dit::{Krea2Dit, Krea2Options};
use semantic_image_local::pipeline::{DenoiseInputs, ReferenceInputs, ReferencePaths};
use semantic_image_local::reference::{Digest, ReferenceImage};
use semantic_image_local::sampler::ReplayNoise;
use semantic_image_local::te::{
    Krea2TeOptions, Krea2TextEncoder, Qwen3VisionTower, VisionLoadOptions,
};
use semantic_image_local::{
    CancelToken, Denoiser, Device, DeviceKind, GenerateRequest, ModelLoader, ModelPaths,
    PipelineOptions, RgbImage, SamplerKind, Scheduler, Tensor, Txt2Img, VisionEncoder,
};

type R<T> = semantic_image_local::Result<T>;

/// Relative L2 error and cosine similarity of `a` against the reference `b` (same numel).
fn compare(label: &str, a: &Tensor, b: &Tensor) -> R<()> {
    let a = a
        .to_device(&Device::Cpu)?
        .to_dtype(candle_core::DType::F32)?
        .flatten_all()?;
    let b = b
        .to_device(&Device::Cpu)?
        .to_dtype(candle_core::DType::F32)?
        .flatten_all()?;
    if a.elem_count() != b.elem_count() {
        println!(
            "{label:<44} SHAPE MISMATCH {} vs {} elements",
            a.elem_count(),
            b.elem_count()
        );
        return Ok(());
    }
    let (a, b): (Vec<f32>, Vec<f32>) = (a.to_vec1()?, b.to_vec1()?);
    let (mut d2, mut b2, mut a2, mut ab) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(&b) {
        let (x, y) = (*x as f64, *y as f64);
        d2 += (x - y) * (x - y);
        b2 += y * y;
        a2 += x * x;
        ab += x * y;
    }
    println!(
        "{label:<44} rel L2 {:.3e}  cos {:.6}  ({} values)",
        (d2 / b2.max(1e-30)).sqrt(),
        ab / (a2.sqrt() * b2.sqrt()).max(1e-30),
        a.len()
    );
    Ok(())
}

fn load(dir: &Path, file: &str) -> HashMap<String, Tensor> {
    let path = dir.join(file);
    match candle_core::safetensors::load(&path, &Device::Cpu) {
        Ok(m) => m,
        Err(e) => {
            println!("({} not available: {e})", path.display());
            HashMap::new()
        }
    }
}

/// The last `rows` rows of a `[1, L, ...]` tensor (Comfy may keep rows we trim, or not).
fn tail_rows(t: &Tensor, rows: usize) -> R<Tensor> {
    let l = t.dim(1)?;
    Ok(t.narrow(1, l.saturating_sub(rows), rows.min(l))?)
}

fn main() -> R<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: ORACLE_DIR key=value..."));
    let kv: HashMap<String, String> = args
        .map(|a| {
            let (k, v) = a.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect();
    let arg = |k: &str| kv.get(k).cloned().unwrap_or_else(|| panic!("missing {k}="));
    let skip: Vec<String> = kv
        .get("skip")
        .map(|s| s.split(',').map(String::from).collect())
        .unwrap_or_default();
    let inputs: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("inputs.json"))?)
            .expect("inputs.json");
    let prompt = inputs["prompt"].as_str().expect("prompt").to_string();
    let device = match cfg!(feature = "metal") {
        true => DeviceKind::Metal.device()?,
        false => DeviceKind::Cpu.device()?,
    };

    // 1. Pixels: the oracle's scaled reference against our preparation (C).
    let image = RgbImage::load(inputs["image"].as_str().expect("image"))?;
    let view = ReferenceImage::from_rgb(image)?;
    let pixels = load(&dir, "pixels.safetensors");
    let v = view.view();
    let ours = Tensor::from_vec(
        v.vae.data.clone(),
        (3, v.vae.height as usize, v.vae.width as usize),
        &Device::Cpu,
    )?;
    if let Some(scaled) = pixels.get("scaled") {
        println!(
            "prepared {}x{}, oracle {:?}",
            v.vae.width,
            v.vae.height,
            scaled.dims()
        );
        compare(
            "pixels (VAE branch, HWC→CHW)",
            &ours,
            &scaled.squeeze(0)?.permute((2, 0, 1))?,
        )?;
    }

    // 2. Vision tower (B), F32 weights on the device.
    let t = Instant::now();
    let tower = Qwen3VisionTower::load(arg("vision"), &VisionLoadOptions::default(), &device)?;
    let features = VisionEncoder::encode(&tower, &v.vision)?;
    drop(tower);
    println!(
        "vision tower: {:.1?}, grid {:?}",
        t.elapsed(),
        features.grid
    );
    let vision = load(&dir, "vision.safetensors");
    let n = features.embeds.dim(0)?;
    for (name, t) in &vision {
        // Match oracle tensors by element count to ours (merger and DeepStack outputs).
        if t.elem_count() == features.embeds.elem_count() {
            compare(&format!("vision embeds vs {name}"), &features.embeds, t)?;
            for (j, d) in features.deepstack.iter().enumerate() {
                compare(&format!("  deepstack {j} vs {name}"), d, t)?;
            }
        }
    }
    println!(
        "({} merged tokens; oracle vision tensors: {:?})",
        n,
        vision.keys().collect::<Vec<_>>()
    );

    // 3. Text encoder with the image span, both DeepStack tap conventions (B).
    let te_opts = Krea2TeOptions {
        tokenizer: kv.get("tokenizer").map(PathBuf::from),
        ..Default::default()
    };
    let mut te = Krea2TextEncoder::load(arg("te"), &te_opts, &Device::Cpu)?;
    let cond_files = load(&dir, "cond.safetensors");
    let mut conds = Vec::new();
    for in_taps in [true, false] {
        te.set_deepstack_in_taps(in_taps);
        let cond = te.encode_with_images(
            &prompt,
            std::slice::from_ref(&features.to_device(&Device::Cpu)?),
        )?;
        if let Some(oracle) = cond_files.get("cond") {
            let rows = cond.context.dim(1)?;
            println!(
                "cond ours {:?}, oracle {:?}",
                cond.context.dims(),
                oracle.dims()
            );
            let o = oracle.reshape((1, oracle.dim(1)?, ()))?;
            let o = tail_rows(&o, rows)?;
            compare(
                &format!("taps (deepstack in taps = {in_taps})"),
                &cond.context,
                &o,
            )?;
            if in_taps {
                // Per tap.
                let taps = cond.context.dim(2)?;
                let o = o.reshape((1, rows, taps, ()))?;
                for k in 0..taps {
                    compare(
                        &format!("  tap {k}"),
                        &cond.context.narrow(2, k, 1)?,
                        &o.narrow(2, k, 1)?,
                    )?;
                }
            }
        }
        conds.push(cond);
    }
    drop(te);
    let cond = conds.swap_remove(0); // Comfy's convention (the shipping default)
    let cond = semantic_image_local::Cond {
        context: cond.context.to_device(&device)?,
    };

    // 4. Reference latent (C + VAE).
    let paths = ModelPaths {
        dit: arg("dit").into(),
        text_encoder: arg("te").into(),
        tokenizer: kv.get("tokenizer").map(PathBuf::from),
        t5_tokenizer: None,
        loras: Vec::new(),
        vae: arg("vae").into(),
        reference: Some(ReferencePaths {
            adapter: arg("adapter").into(),
            adapter_strength: inputs["lora_strength"].as_f64().unwrap_or(1.0) as f32,
            vision: arg("vision").into(),
            recipe: semantic_image_local::reference::REID,
        }),
    };
    let loader = semantic_image_local::Krea2Loader::new(paths.clone())?;
    let opts = PipelineOptions::new(device.clone());
    let latent = {
        let enc = loader.encoder(&opts)?;
        let px = Tensor::from_vec(
            v.vae.data.clone(),
            (1, 3, v.vae.height as usize, v.vae.width as usize),
            &device,
        )?;
        enc.encode(&px)?
    };
    if let Some(o) = cond_files
        .iter()
        .find(|(k, _)| k.starts_with("reference_latents"))
        .map(|(_, t)| t)
    {
        compare("reference latent", &latent, o)?;
    }

    // 5. DiT: reference K/V and the first step's velocity (A).
    let steps = load(&dir, "steps.safetensors");
    let mut dit = Krea2Dit::load(
        &paths.dit,
        &device,
        Krea2Options {
            lora: Some(semantic_image_local::LoraSpec::new(
                arg("adapter"),
                paths.reference.as_ref().unwrap().adapter_strength,
            )),
            ..Default::default()
        },
    )?;
    let t = Instant::now();
    let refkv = std::sync::Arc::new(dit.prefill_reference_kv(std::slice::from_ref(&latent))?);
    println!(
        "prefill: {:.1?}, {} tokens, {:.1} MiB",
        t.elapsed(),
        refkv.tokens(),
        refkv.bytes() as f64 / (1 << 20) as f64
    );
    let oracle_kv = load(&dir, "ref_kv.safetensors");
    if let Some((k0, v0)) = refkv.layer(0) {
        for (name, t) in &oracle_kv {
            if t.elem_count() == k0.elem_count() {
                compare(&format!("layer 0 K vs {name}"), k0, t)?;
                compare(&format!("layer 0 V vs {name}"), v0, t)?;
            }
        }
    }
    if let (Some(x0), Some(s0), Some(d0)) = (
        steps.get("x_0"),
        steps.get("sigma_0"),
        steps.get("denoised_0"),
    ) {
        let sigma = s0.flatten_all()?.to_vec1::<f32>()?[0] as f64;
        let sigmas: Vec<f64> = inputs["sigmas"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
            .unwrap_or_default();
        let mut model_sigmas = sigmas.clone();
        model_sigmas.push(0.0);
        dit.use_reference_kv(Some(refkv.clone()))?;
        dit.prepare(&cond, &model_sigmas)?;
        let x = x0.to_device(&device)?;
        let v_ours = dit.velocity(&x, 0)?;
        // Flow: denoised = x - sigma v.
        let v_oracle = ((x0 - d0)? / sigma)?;
        compare(&format!("velocity at sigma {sigma:.4}"), &v_ours, &v_oracle)?;
        // Without the references, for scale: how far the references move the prediction.
        dit.use_reference_kv(None)?;
        dit.prepare(&cond, &model_sigmas)?;
        compare(
            "  (velocity without references)",
            &dit.velocity(&x, 0)?,
            &v_oracle,
        )?;
    }
    drop(dit);

    // 6. End to end from the oracle's initial noise.
    if !skip.iter().any(|s| s == "e2e")
        && let Some(noise) = steps.get("noise")
    {
        let (w, h) = (
            inputs["size"][0].as_u64().unwrap_or(1024) as u32,
            inputs["size"][1].as_u64().unwrap_or(1024) as u32,
        );
        let req = GenerateRequest {
            prompt: prompt.clone(),
            width: w,
            height: h,
            steps: inputs["steps"].as_u64().unwrap_or(8) as u32,
            cfg: 1.0,
            sampler: SamplerKind::Euler,
            scheduler: Scheduler::Simple,
            shift: Some(1.15),
            terminal: semantic_image_local::TerminalStep::Evaluate,
            ..Default::default()
        };
        let mut pipe = Txt2Img::new(paths, opts)?;
        let refs = ReferenceInputs {
            kv_key: Digest::of(&[b"parity"]),
            kv: None,
            latents: vec![latent],
        };
        let inputs = DenoiseInputs {
            cond: &cond,
            uncond: None,
            init_latent: None,
            mask: None,
            ref_latents: &[],
            references: Some(&refs),
        };
        let t = Instant::now();
        let z = pipe.denoise(
            inputs,
            &req,
            &mut ReplayNoise::new([noise.clone()]),
            &mut |_| {},
            &CancelToken::new(),
        )?;
        let image = pipe.decode(&z, &mut |_| {})?;
        println!("e2e: {:.1?}", t.elapsed());
        let ours = semantic_image_local::pipeline::to_rgb_image(&image)?;
        ours.save_png(dir.join("rust.png"))?;
        if let Ok(oracle) = RgbImage::load(dir.join("result.png")) {
            let (a, b) = (ours.data.iter(), oracle.data.iter());
            let mse = a
                .zip(b)
                .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
                .sum::<f64>()
                / ours.data.len() as f64;
            println!(
                "e2e PSNR vs oracle: {:.2} dB (rust.png beside result.png)",
                10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10()
            );
        }
    }
    Ok(())
}
