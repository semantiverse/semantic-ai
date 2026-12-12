//! MOSS-Image against ComfyUI on real weights (`scripts/reference/image/moss_ref.py` `tokens`,
//! `cond`, `dit` and `vae`; ComfyUI on the CPU in f32 with the int8 ConvRot files). Ignored by
//! default; needs:
//! - `MOSS_FIXTURES`: the directory with `tokens.safetensors`, `cond.safetensors`,
//!   `dit.safetensors` and `vae_<name>.safetensors`;
//! - `MOSS_TE` (`qwen3.5_9b_int8_convrot.safetensors`, converted once into the conversion
//!   cache), `MOSS_TOKENIZER` (the Qwen3.5 `tokenizer.json`);
//! - `MOSS_DIT` (`moss_image_sft_int8_convrot.safetensors`, converted once), optionally
//!   `MOSS_LORA` (the LoRA given to `moss_ref.py dit --lora`);
//! - `MOSS_VAE` (one or more VAE files separated by `:`; the fixture of each is
//!   `vae_<file stem>.safetensors`).
//!
//! `cargo test --release -p semantic-image-local --features metal --test parity_moss -- --ignored --nocapture`

use std::path::{Path, PathBuf};

use candle_core::DType;
use semantic_image_local::convert::{
    ConvertOptions, resolve_diffusion_model, resolve_text_encoder,
};
use semantic_image_local::lora::LoraSpec;
use semantic_image_local::moss::{MossDit, MossDitOptions, MossTeOptions, MossTextEncoder};
use semantic_image_local::test_util::rel_l2;
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{Cond, Denoiser, Device, Tensor};

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set")))
}

fn device() -> Device {
    #[cfg(feature = "metal")]
    return Device::new_metal(0).unwrap();
    #[cfg(not(feature = "metal"))]
    Device::Cpu
}

fn fixture(name: &str) -> SafetensorsWeights {
    SafetensorsWeights::open(env("MOSS_FIXTURES").join(name)).unwrap()
}

fn get(src: &SafetensorsWeights, name: &str) -> Tensor {
    src.tensor(name, &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
}

fn ids(src: &SafetensorsWeights, name: &str) -> Vec<u32> {
    src.tensor(name, &Device::Cpu)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec1::<i64>()
        .unwrap()
        .into_iter()
        .map(|i| i as u32)
        .collect()
}

fn prompts(src: &SafetensorsWeights) -> Vec<String> {
    serde_json::from_str(&src.metadata()["prompts"]).unwrap()
}

fn rel(a: &Tensor, b: &Tensor) -> f32 {
    let a = a
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    rel_l2(&a, b)
}

fn te_opts() -> MossTeOptions {
    MossTeOptions {
        tokenizer: env("MOSS_TOKENIZER"),
        max_prompt_tokens: 100_000,
    }
}

/// The token ids of ComfyUI's `MOSSImageTokenizer` (template included); needs only the
/// tokenizer, so it also runs without the TE when `MOSS_TE` is unset.
#[test]
#[ignore = "needs the Qwen3.5 tokenizer and ComfyUI fixtures"]
fn tokens_match_comfy() {
    let fx = fixture("tokens.safetensors");
    let tok =
        semantic_image_core::tokenizer::Qwen2Tokenizer::from_tokenizer_json(env("MOSS_TOKENIZER"))
            .unwrap();
    for (i, p) in prompts(&fx).iter().enumerate() {
        let ours = tok.encode(&semantic_image_core::prompt::moss_prompt(p));
        assert_eq!(ours, ids(&fx, &format!("p{i}.ids")), "prompt {i}: {p:?}");
    }
}

/// The Qwen3.5-9B last hidden state (Q8_0 GGUF converted from the int8 ConvRot file) vs
/// ComfyUI's f32 run on the int8 weights; also the batched path vs single prompts.
#[test]
#[ignore = "needs real weights and ComfyUI fixtures"]
fn text_encoder() {
    let fx = fixture("cond.safetensors");
    let file = resolve_text_encoder(&env("MOSS_TE"), &ConvertOptions::default()).unwrap();
    let dev = device();
    let t = std::time::Instant::now();
    let te = MossTextEncoder::load(file.path(), &te_opts(), &dev).unwrap();
    eprintln!("TE loaded in {:.1?}", t.elapsed());
    let prompts = prompts(&fx);
    let mut worst = 0f32;
    for (i, p) in prompts.iter().enumerate() {
        let want_ids = ids(&fx, &format!("p{i}.ids"));
        assert_eq!(te.token_ids(p), want_ids, "prompt {i} ids");
        let t = std::time::Instant::now();
        let got = te.hidden(&want_ids).unwrap();
        let err = rel(&got, &get(&fx, &format!("p{i}.cond")));
        eprintln!(
            "prompt {i} ({} tokens): rel L2 {err:.2e} in {:.2?}",
            want_ids.len(),
            t.elapsed()
        );
        worst = worst.max(err);
    }
    // One batch of all prompts (right-padded) gives each prompt's own result.
    let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let batch = te.encode_many(&refs).unwrap();
    for (i, c) in batch.iter().enumerate() {
        let err = rel(&c.context, &get(&fx, &format!("p{i}.cond")));
        eprintln!("batched prompt {i}: rel L2 {err:.2e}");
        worst = worst.max(err);
    }
    // Q8_0 requantization of the int8 weights through 32 layers: measured 1.7–3.1e-2 on the
    // M2 Pro (the Krea 2 Qwen3-VL Q8_0 TE: 1.1–1.5e-2 at its middle-layer taps). What it costs
    // downstream is checked by `te_effect_on_dit`.
    assert!(worst < 4e-2, "worst rel L2 {worst}");
}

/// The DiT conversion: the default (Q8_0), or `MOSS_DIT_QUANT=q4_0|q8_0`.
fn dit_convert() -> ConvertOptions {
    use semantic_image_local::convert::GgmlDType;
    let quant = std::env::var("MOSS_DIT_QUANT")
        .ok()
        .map(|q| match q.as_str() {
            "q4_0" => GgmlDType::Q4_0,
            "q8_0" => GgmlDType::Q8_0,
            other => panic!("MOSS_DIT_QUANT={other}: expected q4_0 or q8_0"),
        });
    ConvertOptions {
        quant,
        ..Default::default()
    }
}

fn sigmas(fx: &SafetensorsWeights) -> Vec<f64> {
    fx.tensor("sigmas", &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// What the text encoder's error costs: the DiT's velocity (default precision) for prompt 0
/// conditioned on our Qwen3.5 output vs on ComfyUI's, both against ComfyUI's velocity.
#[test]
#[ignore = "needs real weights and ComfyUI fixtures"]
fn te_effect_on_dit() {
    let cond_fx = fixture("cond.safetensors");
    let fx = fixture("dit.safetensors");
    let dev = device();
    let ours = {
        let file = resolve_text_encoder(&env("MOSS_TE"), &ConvertOptions::default()).unwrap();
        let te = MossTextEncoder::load(file.path(), &te_opts(), &dev).unwrap();
        te.hidden(&ids(&cond_fx, "p0.ids")).unwrap()
    };
    let file = resolve_diffusion_model(&env("MOSS_DIT"), &dit_convert()).unwrap();
    let x = get(&fx, "x").to_device(&dev).unwrap();
    let sigmas = sigmas(&fx);
    let mut dit = MossDit::load(file.path(), &[], &dev, MossDitOptions::for_device(&dev)).unwrap();
    for (name, context) in [
        (
            "ComfyUI cond",
            get(&cond_fx, "p0.cond").to_device(&dev).unwrap(),
        ),
        ("our cond", ours),
    ] {
        dit.prepare(&Cond { context }, &sigmas).unwrap();
        for (j, sigma) in sigmas.iter().enumerate() {
            let err = rel(&dit.velocity(&x, j).unwrap(), &get(&fx, &format!("v{j}")));
            eprintln!("{name}: sigma {sigma}: velocity rel L2 {err:.2e}");
            assert!(err < 8e-2, "{name} sigma {sigma}: {err}");
        }
    }
}

fn stem(p: &Path) -> String {
    p.file_stem().unwrap().to_string_lossy().into_owned()
}

/// The FLUX.2 VAE (each file of `MOSS_VAE`): decode of a sampler-space latent (BatchNorm
/// denormalization, unpatchify, decoder) and encode of an image, vs ComfyUI's `VAE`.
#[test]
#[ignore = "needs real weights and ComfyUI fixtures"]
fn vae() {
    use semantic_image_local::vae::{Flux2VaeDecoder, Flux2VaeEncoder, Flux2VaeOptions};
    use semantic_image_local::{Decoder, Encoder};
    let dev = device();
    for path in std::env::var("MOSS_VAE")
        .expect("MOSS_VAE is not set")
        .split(':')
        .map(PathBuf::from)
    {
        let fx = fixture(&format!("vae_{}.safetensors", stem(&path)));
        let src = semantic_image_local::weights::open(&path).unwrap();
        let mut errs = vec![];
        for dtype in [DType::F32, DType::F16] {
            if dtype == DType::F16 && !dev.is_metal() {
                continue;
            }
            let opts = Flux2VaeOptions {
                dtype,
                ..Flux2VaeOptions::for_device(&dev)
            };
            let dec = Flux2VaeDecoder::load(src.as_ref(), &dev, opts).unwrap();
            let z = get(&fx, "z").to_device(&dev).unwrap();
            let t = std::time::Instant::now();
            let img = dec.decode(&z).unwrap();
            let dt = t.elapsed();
            let d = rel(&img, &get(&fx, "image"));
            let enc = Flux2VaeEncoder::load(src.as_ref(), &dev, opts).unwrap();
            let x = get(&fx, "enc_in").to_device(&dev).unwrap();
            let e = rel(&enc.encode(&x).unwrap(), &get(&fx, "enc_out"));
            eprintln!(
                "{} {dtype:?}: decode rel L2 {d:.2e} ({dt:.2?}), encode {e:.2e}",
                stem(&path)
            );
            errs.push((dtype, d, e));
        }
        for (dtype, d, e) in errs {
            let tol = match dtype {
                DType::F32 => 1e-3,
                _ => 1e-2,
            };
            assert!(
                d < tol && e < tol,
                "{}: {dtype:?} decode {d} encode {e}",
                stem(&path)
            );
        }
    }
}

/// The DiT (Q8_0 GGUF converted from the int8 ConvRot file) vs ComfyUI's f32 run on the int8
/// weights at 512²: the velocity at three sigmas for prompt 0, the negative branch with block
/// 22 skipped, and (with `MOSS_LORA`) the outputs with the LoRA at strength 1. Runs the
/// default precision (f16 GEMMs and attention on Metal) and f32 activations.
#[test]
#[ignore = "needs real weights and ComfyUI fixtures"]
fn dit() {
    let cond_fx = fixture("cond.safetensors");
    let fx = fixture("dit.safetensors");
    let file = resolve_diffusion_model(&env("MOSS_DIT"), &dit_convert()).unwrap();
    let dev = device();
    let x = get(&fx, "x").to_device(&dev).unwrap();
    let sigmas = sigmas(&fx);
    let cond = |i: usize| Cond {
        context: get(&cond_fx, &format!("p{i}.cond"))
            .to_device(&dev)
            .unwrap(),
    };
    let lora = std::env::var_os("MOSS_LORA").map(|p| vec![LoraSpec::new(p, 1.0)]);
    let mut worst = vec![];
    for (name, opts) in [
        ("default", MossDitOptions::for_device(&dev)),
        ("f32", MossDitOptions::exact()),
    ] {
        let t = std::time::Instant::now();
        let mut dit = MossDit::load(file.path(), &[], &dev, opts).unwrap();
        eprintln!("{name}: loaded in {:.1?}", t.elapsed());
        dit.set_uncond_skip(Some((&[22], (sigmas[0], sigmas[0]))))
            .unwrap();
        dit.prepare_guided(&cond(0), &cond(1), &sigmas).unwrap();
        let (mut w, mut lw) = (0f32, 0f32);
        for (j, sigma) in sigmas.iter().enumerate() {
            let t = std::time::Instant::now();
            let v = dit.velocity(&x, j).unwrap();
            let err = rel(&v, &get(&fx, &format!("v{j}")));
            eprintln!(
                "{name}: sigma {sigma}: rel L2 {err:.2e} ({:.2?})",
                t.elapsed()
            );
            w = w.max(err);
        }
        let vu = dit.velocity_uncond(&x, 0).unwrap();
        let err = rel(&vu, &get(&fx, "vu"));
        eprintln!("{name}: uncond, block 22 skipped: rel L2 {err:.2e}");
        w = w.max(err);
        drop(dit);
        if let Some(lora) = &lora
            && fx.contains("vl0")
        {
            // `MOSS_LORA_MODE=side|merge|dense` (default: the options' `Auto`).
            let mut opts = opts;
            if let Ok(m) = std::env::var("MOSS_LORA_MODE") {
                use semantic_image_local::moss::LoraMode;
                opts.lora = match m.as_str() {
                    "side" => LoraMode::Side,
                    "merge" => LoraMode::Merge,
                    "dense" => LoraMode::MergeDense,
                    other => panic!("MOSS_LORA_MODE={other}"),
                };
            }
            let mut dit = MossDit::load(file.path(), lora, &dev, opts).unwrap();
            dit.prepare(&cond(0), &sigmas).unwrap();
            for (j, sigma) in sigmas.iter().enumerate() {
                let v = dit.velocity(&x, j).unwrap();
                let err = rel(&v, &get(&fx, &format!("vl{j}")));
                // ComfyUI's own LoRA patching (merged, quantized again): informational.
                let comfy = match fx.contains(&format!("vlc{j}")) {
                    true => format!(
                        ", vs ComfyUI's merged LoRA {:.2e}",
                        rel(&v, &get(&fx, &format!("vlc{j}")))
                    ),
                    false => String::new(),
                };
                eprintln!("{name}: LoRA, sigma {sigma}: rel L2 {err:.2e}{comfy}");
                lw = lw.max(err);
            }
        }
        worst.push((name, w, lw));
    }
    // Measured on the M2 Pro (Q8_0 from int8 ConvRot): 6.2e-3 / 2.2e-2 / 2.0e-2 at sigma
    // 0.95 / 0.5 / 0.1, the same in f32, so the error is the Q8_0 requantization (Q4_0:
    // 9e-2 / 3.2e-1 / 3.0e-1). With the 4-step turbo LoRA: 1.1e-1 / 6.6e-2 / 2.3e-2 vs the
    // exact unmerged LoRA; the distilled model amplifies weight perturbations (ComfyUI's own
    // merged-and-requantized LoRA is 7.2e-2 / 4.1e-2 / 1.7e-2 from the exact one).
    for (name, w, lw) in worst {
        assert!(w < 3e-2, "{name}: worst rel L2 {w}");
        assert!(lw < 0.15, "{name}: worst rel L2 with the LoRA {lw}");
    }
}
