//! Anima against ComfyUI's own implementation, on tiny random weights
//! (`data/anima_tiny_ref.py`): the LLM adapter context and the DiT output at two sigmas.
//! The tokenizer comparison (`data/anima_tokens_ref.json`) needs the real tokenizer files:
//! `ANIMA_QWEN_TOKENIZER` (a Qwen `tokenizer.json`) and `ANIMA_T5_TOKENIZER` (T5's).

use std::path::PathBuf;
use std::sync::Arc;

use semantic_image_core::gguf_meta::ModelFamily;
use semantic_image_local::anima::{AnimaDit, AnimaDitOptions, LlmAdapter};
use semantic_image_local::test_util::rel_l2;
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{Cond, DType, Denoiser, Device, Tensor};

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn fixture() -> (Arc<dyn WeightSource>, SafetensorsWeights) {
    let path = data("anima_tiny_ref.safetensors");
    let model = SafetensorsWeights::open(&path)
        .unwrap()
        .with_prefix("model.diffusion_model.");
    (Arc::new(model), SafetensorsWeights::open(&path).unwrap())
}

fn r(src: &SafetensorsWeights, name: &str) -> Tensor {
    src.tensor(&format!("ref.{name}"), &Device::Cpu).unwrap()
}

#[test]
fn detects_the_family() {
    let fam = semantic_image_local::detect_family(&data("anima_tiny_ref.safetensors")).unwrap();
    assert_eq!(fam, ModelFamily::Anima);
}

#[test]
fn tiny_adapter_matches_comfy() {
    let (model, refs) = fixture();
    let adapter = LlmAdapter::load(model, &Device::Cpu).unwrap();
    let ids: Vec<u32> = r(&refs, "ids")
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|&v| v as u32)
        .collect();
    let weights: Vec<f32> = r(&refs, "weights").to_vec1().unwrap();
    let ctx = adapter
        .context(&r(&refs, "source"), &ids, &weights)
        .unwrap();
    let want = r(&refs, "context");
    assert_eq!(ctx.dims(), want.dims());
    let err = rel_l2(&ctx, &want);
    println!("adapter rel L2 {err:.1e}");
    assert!(err < 1e-5, "adapter rel L2 {err}");
}

#[test]
fn tiny_dit_matches_comfy() {
    let (model, refs) = fixture();
    let opts = AnimaDitOptions {
        dtype: DType::F32,
        attn_dtype: DType::F32,
    };
    let mut dit = AnimaDit::from_source(model, &Device::Cpu, opts).unwrap();
    let sigmas: Vec<f64> = (0..2)
        .map(|i| r(&refs, &format!("sigma{i}")).to_vec1::<f32>().unwrap()[0] as f64)
        .collect();
    let cond = Cond {
        context: r(&refs, "context"),
    };
    dit.prepare(&cond, &sigmas).unwrap();
    let x = r(&refs, "x");
    for i in 0..2 {
        let v = dit.velocity(&x, i).unwrap();
        let want = r(&refs, &format!("v{i}"));
        assert_eq!(v.dims(), want.dims());
        let err = rel_l2(&v, &want);
        println!("step {i}: rel L2 {err:.1e}");
        assert!(err < 1e-5, "step {i}: rel L2 {err}");
    }
    // Guidance: the negative branch with the same context gives the same output.
    dit.prepare_guided(&cond, &cond, &sigmas).unwrap();
    let a = dit.velocity(&x, 1).unwrap();
    let b = dit.velocity_uncond(&x, 1).unwrap();
    assert_eq!(rel_l2(&a, &b), 0.0);
}

#[test]
#[ignore = "needs ANIMA_QWEN_TOKENIZER and ANIMA_T5_TOKENIZER"]
fn tokenizer_matches_comfy() {
    use semantic_image_core::prompt::anima_tokenize;
    use semantic_image_core::tokenizer::Qwen2Tokenizer;
    use semantic_image_core::unigram::T5Tokenizer;
    let qwen = Qwen2Tokenizer::from_tokenizer_json(std::env::var("ANIMA_QWEN_TOKENIZER").unwrap())
        .unwrap();
    let t5 =
        T5Tokenizer::from_tokenizer_json(std::env::var("ANIMA_T5_TOKENIZER").unwrap()).unwrap();
    let cases: serde_json::Value =
        serde_json::from_slice(&std::fs::read(data("anima_tokens_ref.json")).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    for c in cases.as_array().unwrap() {
        let prompt = c["prompt"].as_str().unwrap();
        let t = anima_tokenize(prompt, &qwen, &t5);
        assert_eq!(t.qwen, ids(&c["qwen"]), "qwen: {prompt:?}");
        assert_eq!(t.t5, ids(&c["t5"]), "t5: {prompt:?}");
        let w: Vec<f64> = c["t5_weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert_eq!(t.t5_weights.len(), w.len());
        for (a, b) in t.t5_weights.iter().zip(&w) {
            assert!((*a as f64 - b).abs() < 1e-6, "weights: {prompt:?}");
        }
    }
}

/// The fused Metal kernels against ComfyUI: f32 exactly, f16 (the default) approximately.
#[cfg(feature = "metal")]
#[test]
fn tiny_dit_metal_matches_comfy() {
    let dev = Device::new_metal(0).unwrap();
    let (model, refs) = fixture();
    let sigmas: Vec<f64> = (0..2)
        .map(|i| r(&refs, &format!("sigma{i}")).to_vec1::<f32>().unwrap()[0] as f64)
        .collect();
    let cond = Cond {
        context: r(&refs, "context"),
    };
    let x = r(&refs, "x").to_device(&dev).unwrap();
    for (dtype, tol) in [(DType::F32, 1e-4), (DType::F16, 2e-2)] {
        let opts = AnimaDitOptions {
            dtype,
            attn_dtype: dtype,
        };
        let mut dit = AnimaDit::from_source(model.clone(), &dev, opts).unwrap();
        dit.prepare(&cond, &sigmas).unwrap();
        for i in 0..2 {
            let v = dit
                .velocity(&x, i)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            let err = rel_l2(&v, &r(&refs, &format!("v{i}")));
            assert!(err < tol, "{dtype:?} step {i}: rel L2 {err}");
        }
    }
    let adapter = LlmAdapter::load(model, &dev).unwrap();
    let ids: Vec<u32> = r(&refs, "ids")
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|&v| v as u32)
        .collect();
    let weights: Vec<f32> = r(&refs, "weights").to_vec1().unwrap();
    let ctx = adapter
        .context(&r(&refs, "source"), &ids, &weights)
        .unwrap();
    let err = rel_l2(&ctx.to_device(&Device::Cpu).unwrap(), &r(&refs, "context"));
    assert!(err < 1e-4, "adapter on metal: {err}");
}
