//! Anima against ComfyUI on real weights (`scripts/reference/image/anima_ref.py` `cond` and
//! `dit`, CPU f32). Ignored by default; needs:
//! - `ANIMA_FIXTURES`: the directory with `cond.safetensors` and `dit.safetensors`;
//! - `ANIMA_DIT`, `ANIMA_TE`: the checkpoint and `qwen_3_06b_base.safetensors` used for them;
//! - `ANIMA_QWEN_TOKENIZER`, `ANIMA_T5_TOKENIZER`: the two `tokenizer.json` files.
//!
//! `cargo test --release -p semantic-image-local --features metal --test parity_anima -- --ignored --nocapture`

use std::path::PathBuf;
use std::sync::Arc;

use candle_core::DType;
use semantic_image_local::anima::te::{AnimaTeOptions, AnimaTextEncoder};
use semantic_image_local::anima::{AnimaDit, AnimaDitOptions, detect, load::open_prefixed};
use semantic_image_local::te::DenseWeights;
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

fn dit_source() -> Arc<dyn WeightSource> {
    let path = env("ANIMA_DIT");
    let det = detect(open(&path).as_ref()).unwrap();
    Arc::from(open_prefixed(&path, &det.prefix).unwrap())
}

fn open(path: &std::path::Path) -> Box<dyn WeightSource> {
    semantic_image_local::weights::open(path).unwrap()
}

fn get(src: &SafetensorsWeights, name: &str) -> Tensor {
    src.tensor(name, &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
}

#[test]
#[ignore = "needs real weights and ComfyUI fixtures"]
fn text_encoder_and_adapter() {
    let fx = SafetensorsWeights::open(env("ANIMA_FIXTURES").join("cond.safetensors")).unwrap();
    let prompts: Vec<String> = serde_json::from_str(&fx.metadata()["prompts"]).unwrap();
    let opts = AnimaTeOptions {
        tokenizer: env("ANIMA_QWEN_TOKENIZER"),
        t5_tokenizer: env("ANIMA_T5_TOKENIZER"),
        dense_weights: DenseWeights::Keep(DType::F32),
        max_prompt_tokens: 100_000,
    };
    let dev = device();
    let te = AnimaTextEncoder::load(&env("ANIMA_TE"), dit_source(), &opts, &dev).unwrap();
    for (i, p) in prompts.iter().enumerate() {
        let tokens = te.tokenize(p);
        let ids: Vec<i64> = fx
            .tensor(&format!("p{i}.t5_ids"), &Device::Cpu)
            .unwrap()
            .to_vec1()
            .unwrap();
        let ours: Vec<i64> = tokens.t5.iter().map(|&t| t as i64).collect();
        assert_eq!(ours, ids, "T5 ids of prompt {i}");
        let qwen = get(&fx, &format!("p{i}.qwen"));
        let hidden = te
            .qwen_hidden(&tokens.qwen)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        assert_eq!(hidden.dims(), qwen.dims(), "Qwen tokens of prompt {i}");
        let e_te = rel_l2(&hidden, &qwen);
        let ctx = te
            .encode_tokens(&tokens)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let e_ctx = rel_l2(&ctx, &get(&fx, &format!("p{i}.context")));
        println!("prompt {i}: Qwen3 hidden rel L2 {e_te:.2e}, context {e_ctx:.2e}");
        assert!(e_te < 1e-3 && e_ctx < 1e-3);
    }
}

#[test]
#[ignore = "needs real weights and ComfyUI fixtures"]
fn dit() {
    let dir = env("ANIMA_FIXTURES");
    let cond = SafetensorsWeights::open(dir.join("cond.safetensors")).unwrap();
    let fx = SafetensorsWeights::open(dir.join("dit.safetensors")).unwrap();
    let sigmas: Vec<f64> = get(&fx, "sigmas")
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|&s| s as f64)
        .collect();
    let dev = device();
    let x = get(&fx, "x").to_device(&dev).unwrap();
    let c = Cond {
        context: get(&cond, "p0.context"),
    };
    let modes = [
        ("f32", DType::F32, DType::F32, 2e-3),
        ("f16 (default)", DType::F16, DType::F16, 2e-2),
    ];
    for (label, dtype, attn_dtype, tol) in modes {
        let opts = AnimaDitOptions { dtype, attn_dtype };
        let mut dit = AnimaDit::from_source(dit_source(), &dev, opts).unwrap();
        dit.prepare(&c, &sigmas).unwrap();
        for (j, s) in sigmas.iter().enumerate() {
            let t = std::time::Instant::now();
            let v = dit
                .velocity(&x, j)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            let err = rel_l2(&v, &get(&fx, &format!("v{j}")));
            println!("{label}: sigma {s}: rel L2 {err:.2e} ({:.2?})", t.elapsed());
            assert!(err < tol, "{label} sigma {s}: {err}");
        }
    }
}
