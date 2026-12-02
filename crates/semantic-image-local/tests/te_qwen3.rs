//! The Qwen3 text tower against `transformers` (tiny random model, `data/qwen3_tiny_ref.py`),
//! in every weight format it loads from, and the Krea 2 encoder around it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::quantized::{GgmlDType, gguf_file};
use candle_core::{DType, Device, Tensor};
use semantic_image_core::prompt::{KREA2_TEMPLATE_PREFIX_TOKENS, krea2_template_end};
use semantic_image_core::tokenizer::Qwen2Tokenizer;
use semantic_image_local::TextEncoder;
use semantic_image_local::te::{
    DenseWeights, Krea2TeOptions, Krea2TextEncoder, Qwen3LoadOptions, Qwen3Model, Qwen3Naming,
    tokenizer_from_gguf,
};
use semantic_image_local::test_util::{GgufWriter, SafetensorsWriter, randn, rel_l2, tempdir};
use semantic_image_local::weights::{GgufWeights, SafetensorsWeights, WeightSource};

const LAYERS: usize = 3;
const LINEARS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
const NORMS: [&str; 4] = [
    "input_layernorm",
    "post_attention_layernorm",
    "self_attn.q_norm",
    "self_attn.k_norm",
];

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

struct Reference {
    src: SafetensorsWeights,
    ids: Vec<u32>,
    hidden: Vec<Tensor>,
}

fn reference() -> Reference {
    let src = SafetensorsWeights::open(data("qwen3_tiny_ref.safetensors")).unwrap();
    let cpu = Device::Cpu;
    let ids = src
        .tensor("input_ids", &cpu)
        .unwrap()
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1::<u32>()
        .unwrap();
    let hidden = (0..=LAYERS)
        .map(|k| src.tensor(&format!("hidden.{k}"), &cpu).unwrap())
        .collect();
    Reference { src, ids, hidden }
}

fn load(path: &Path, dense: DenseWeights) -> Qwen3Model {
    let opts = Qwen3LoadOptions {
        dense_weights: dense,
        ..Default::default()
    };
    let src: Arc<dyn WeightSource> = Arc::from(semantic_image_local::weights::open(path).unwrap());
    Qwen3Model::load(src, &opts, &Device::Cpu).unwrap()
}

fn compare(model: &Qwen3Model, r: &Reference, tol: f32) {
    let taps: Vec<usize> = (0..=LAYERS).rev().collect();
    let out = model.forward_taps(&r.ids, &taps).unwrap();
    for (k, t) in taps.iter().zip(&out) {
        assert_eq!(t.dims(), [1, r.ids.len(), 64]);
        let err = rel_l2(&t.squeeze(0).unwrap(), &r.hidden[*k]);
        assert!(err < tol, "hidden_states[{k}]: rel L2 {err} >= {tol}");
    }
}

#[test]
fn dense_f32_matches_transformers() {
    let r = reference();
    let model = load(
        &data("qwen3_tiny_ref.safetensors"),
        DenseWeights::Keep(DType::F32),
    );
    assert_eq!(model.config().num_heads, 4);
    assert_eq!(model.config().num_kv_heads, 2);
    assert_eq!(model.config().head_dim, 32);
    assert_eq!(model.num_layers(), LAYERS);
    compare(&model, &r, 1e-5);
}

#[test]
fn q8_0_requantized_matches_transformers() {
    let r = reference();
    let model = load(&data("qwen3_tiny_ref.safetensors"), DenseWeights::default());
    // CPU QMatMul also quantizes the activations to Q8_0.
    compare(&model, &r, 3e-2);
}

/// The fixture's weights as f32, by HF name without the `model.` prefix.
fn weights(r: &Reference) -> Vec<(String, Tensor)> {
    let mut names = vec!["embed_tokens.weight".to_string(), "norm.weight".to_string()];
    for i in 0..LAYERS {
        for p in LINEARS.iter().chain(&NORMS) {
            names.push(format!("layers.{i}.{p}.weight"));
        }
    }
    names
        .into_iter()
        .map(|n| {
            let t = r
                .src
                .tensor_as(&format!("model.{n}"), DType::F32, &Device::Cpu)
                .unwrap();
            (n, t)
        })
        .collect()
}

/// ComfyUI's `qwen3vl_4b_fp8_scaled` layout: F8_E4M3 projections with an F32 scalar
/// `weight_scale` and a `comfy_quant` marker, BF16 everything else.
#[test]
fn comfy_fp8_scaled_layout() {
    let r = reference();
    let dir = tempdir().unwrap();
    let mut fp8 = SafetensorsWriter::new();
    let mut dequant = SafetensorsWriter::new();
    for (name, t) in weights(&r) {
        let full = format!("model.{name}");
        let is_linear = LINEARS
            .iter()
            .any(|l| name.ends_with(&format!("{l}.weight")));
        if is_linear {
            let max = t
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let scale = max / 448.0;
            let raw = (&t / scale as f64)
                .unwrap()
                .to_dtype(DType::F8E4M3)
                .unwrap();
            let back = (raw.to_dtype(DType::F32).unwrap() * scale as f64).unwrap();
            let base = full.strip_suffix(".weight").unwrap();
            let marker = br#"{"format":"float8_e4m3fn"}"#.to_vec();
            let n = marker.len();
            fp8.tensor(&full, raw)
                .tensor(
                    &format!("{full}_scale"),
                    Tensor::new(scale, &Device::Cpu).unwrap(),
                )
                .tensor(
                    &format!("{base}.comfy_quant"),
                    Tensor::from_vec(marker, n, &Device::Cpu).unwrap(),
                );
            dequant.tensor(&full, back);
        } else {
            let bf = t.to_dtype(DType::BF16).unwrap();
            dequant.tensor(&full, bf.to_dtype(DType::F32).unwrap());
            fp8.tensor(&full, bf);
        }
    }
    // A vision tower tensor that must be ignored.
    fp8.tensor("model.visual.blocks.0.attn.qkv.weight", randn(&[96, 32], 1));
    let fp8_path = dir.path().join("fp8.safetensors");
    let dequant_path = dir.path().join("dequant.safetensors");
    fp8.write(&fp8_path).unwrap();
    dequant.write(&dequant_path).unwrap();

    let src = SafetensorsWeights::open(&fp8_path).unwrap();
    assert_eq!(
        Qwen3Naming::detect(&src).unwrap(),
        Qwen3Naming::Hf {
            prefix: "model.".into()
        }
    );
    let a = load(&fp8_path, DenseWeights::Keep(DType::F32));
    let b = load(&dequant_path, DenseWeights::Keep(DType::F32));
    let x = a.forward_taps(&r.ids, &[LAYERS]).unwrap();
    let y = b.forward_taps(&r.ids, &[LAYERS]).unwrap();
    assert!(rel_l2(&x[0], &y[0]) < 1e-6, "{}", rel_l2(&x[0], &y[0]));
    // And fp8 stays close to the original weights.
    compare(&a, &r, 0.1);
    // Default: requantized to Q8_0.
    let q = load(&fp8_path, DenseWeights::default());
    let z = q.forward_taps(&r.ids, &[LAYERS]).unwrap();
    assert!(rel_l2(&z[0], &y[0]) < 2e-2, "{}", rel_l2(&z[0], &y[0]));
}

/// The HF Qwen3-VL layout (`model.language_model.`), BF16.
#[test]
fn hf_language_model_prefix() {
    let r = reference();
    let dir = tempdir().unwrap();
    let mut w = SafetensorsWriter::new();
    for (name, t) in weights(&r) {
        w.tensor(
            &format!("model.language_model.{name}"),
            t.to_dtype(DType::BF16).unwrap(),
        );
    }
    w.tensor("model.visual.merger.norm.weight", randn(&[64], 2));
    let path = dir.path().join("bf16.safetensors");
    w.write(&path).unwrap();
    let model = load(&path, DenseWeights::Keep(DType::F32));
    compare(&model, &r, 2e-2);
}

fn llama_cpp_name(hf: &str) -> String {
    if hf == "embed_tokens.weight" {
        return "token_embd.weight".into();
    }
    if hf == "norm.weight" {
        return "output_norm.weight".into();
    }
    let rest = hf.strip_prefix("layers.").unwrap();
    let (i, part) = rest.split_once('.').unwrap();
    let part = match part {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        other => panic!("{other}"),
    };
    format!("blk.{i}.{part}")
}

/// llama.cpp names, Q8_0 projections and embedding, F32 norms, hyperparameters in the
/// metadata.
#[test]
fn gguf_llama_cpp_q8_0() {
    let r = reference();
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    let mut w = GgufWriter::new();
    w.metadata(
        "general.architecture",
        gguf_file::Value::String("qwen3vl".into()),
    )
    .metadata("qwen3vl.rope.freq_base", gguf_file::Value::F32(5e6))
    .metadata(
        "qwen3vl.attention.layer_norm_rms_epsilon",
        gguf_file::Value::F32(1e-6),
    );
    for (name, t) in weights(&r) {
        let dtype = if t.rank() == 2 {
            GgmlDType::Q8_0
        } else {
            GgmlDType::F32
        };
        w.tensor(&llama_cpp_name(&name), &t, dtype).unwrap();
    }
    w.write(&path).unwrap();

    let src = GgufWeights::open(&path).unwrap();
    assert_eq!(Qwen3Naming::detect(&src).unwrap(), Qwen3Naming::LlamaCpp);
    // Embedding rows read from the file equal the dequantized table's rows.
    let ids = [5u32, 0, 127, 5];
    let rows = src.rows("token_embd.weight", &ids, &Device::Cpu).unwrap();
    let table = src.tensor("token_embd.weight", &Device::Cpu).unwrap();
    let expected = table
        .index_select(&Tensor::new(&ids, &Device::Cpu).unwrap(), 0)
        .unwrap();
    assert_eq!(rel_l2(&rows, &expected), 0.0);
    assert!(src.rows("token_embd.weight", &[128], &Device::Cpu).is_err());

    let model = load(&path, DenseWeights::Keep(DType::F32));
    compare(&model, &r, 2e-2);
}

/// A model with Qwen's vocabulary size, so real token ids embed. Random F16 weights.
fn qwen_vocab_model(dir: &Path, layers: usize) -> PathBuf {
    let path = dir.join("wide.safetensors");
    let mut w = SafetensorsWriter::new();
    let mut seed = 10;
    let mut rnd = |shape: &[usize], scale: f64| {
        seed += 1;
        (randn(shape, seed) * scale)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
    };
    w.tensor("model.embed_tokens.weight", rnd(&[151936, 64], 0.5));
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        w.tensor(&format!("{p}.self_attn.q_proj.weight"), rnd(&[64, 64], 0.1))
            .tensor(&format!("{p}.self_attn.k_proj.weight"), rnd(&[32, 64], 0.1))
            .tensor(&format!("{p}.self_attn.v_proj.weight"), rnd(&[32, 64], 0.1))
            .tensor(&format!("{p}.self_attn.o_proj.weight"), rnd(&[64, 64], 0.1))
            .tensor(&format!("{p}.mlp.gate_proj.weight"), rnd(&[96, 64], 0.1))
            .tensor(&format!("{p}.mlp.up_proj.weight"), rnd(&[96, 64], 0.1))
            .tensor(&format!("{p}.mlp.down_proj.weight"), rnd(&[64, 96], 0.1));
        for n in NORMS {
            let dim = if n.contains("q_norm") || n.contains("k_norm") {
                32
            } else {
                64
            };
            w.tensor(
                &format!("{p}.{n}.weight"),
                (rnd(&[dim], 0.1) + 1.0).unwrap(),
            );
        }
    }
    w.tensor("model.norm.weight", rnd(&[64], 1.0));
    w.write(&path).unwrap();
    path
}

fn trimmed_tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../semantic-image-core/tests/data/qwen2_tokenizer_trimmed.json")
}

#[test]
fn krea2_encoder_strips_the_template() {
    let dir = tempdir().unwrap();
    let path = qwen_vocab_model(dir.path(), 4);
    let tokenizer = Qwen2Tokenizer::from_tokenizer_json(trimmed_tokenizer()).unwrap();
    let model = load(&path, DenseWeights::Keep(DType::F32));
    let taps = vec![2, 4, 0];
    let mut te = Krea2TextEncoder::new(tokenizer, model, taps.clone()).unwrap();

    let ids = te.tokenize("a photo of a cat");
    // From qwen2_tokenizer_golden.json.
    assert_eq!(&ids[34..39], &[64, 6548, 315, 264, 8251]);
    assert_eq!(krea2_template_end(&ids), KREA2_TEMPLATE_PREFIX_TOKENS);
    let cond = te.encode("a photo of a cat").unwrap().context;
    let kept = ids.len() - KREA2_TEMPLATE_PREFIX_TOKENS;
    assert_eq!(cond.dims(), [1, kept, 3, 64]);

    let full = te.model().forward_taps(&ids, &taps).unwrap();
    for (j, t) in full.iter().enumerate() {
        let expected = t.narrow(1, KREA2_TEMPLATE_PREFIX_TOKENS, kept).unwrap();
        let got = cond.narrow(2, j, 1).unwrap().squeeze(2).unwrap();
        assert_eq!(rel_l2(&got, &expected), 0.0);
    }
    // Causal: the kept positions do not depend on the prompt's later tokens, so a longer prompt
    // starting the same way has the same first kept rows.
    let longer = te.encode("a photo of a cat, 4k").unwrap().context;
    let first = |c: &Tensor| c.narrow(1, 0, 5).unwrap();
    assert!(rel_l2(&first(&longer), &first(&cond)) < 1e-6);

    // Prompts over the configured limit are refused before running the model.
    te.set_max_prompt_tokens(20);
    let long = "a ".repeat(21);
    let err = te.encode(&long).unwrap_err();
    assert!(err.to_string().contains("at most 20"), "{err}");
    assert!(te.encode("a photo of a cat").is_ok());
    te.set_max_prompt_tokens(semantic_image_local::te::krea2::DEFAULT_MAX_PROMPT_TOKENS);

    // Taps deeper than the loaded layers are rejected.
    let tokenizer = Qwen2Tokenizer::from_tokenizer_json(trimmed_tokenizer()).unwrap();
    let model = load(&path, DenseWeights::Keep(DType::F32));
    assert!(Krea2TextEncoder::new(tokenizer, model, vec![5]).is_err());
}

#[test]
fn krea2_load_needs_a_tokenizer_for_safetensors() {
    let dir = tempdir().unwrap();
    let path = qwen_vocab_model(dir.path(), 1);
    let err = Krea2TextEncoder::load(&path, &Krea2TeOptions::default(), &Device::Cpu);
    assert!(err.is_err());
    // Taps up to 35 need 35 layers.
    let opts = Krea2TeOptions {
        tokenizer: Some(trimmed_tokenizer()),
        ..Default::default()
    };
    assert!(Krea2TextEncoder::load(&path, &opts, &Device::Cpu).is_err());
}

/// The tokenizer embedded in the real Qwen3-VL-4B GGUF (`QWEN_GGUF`, which may be truncated
/// after the header) against the golden ids.
#[test]
#[ignore = "needs QWEN_GGUF"]
fn gguf_embedded_tokenizer_matches_hf() {
    let path = std::env::var("QWEN_GGUF").expect("QWEN_GGUF");
    let gguf = GgufWeights::open(path).unwrap();
    let tok = tokenizer_from_gguf(gguf.metadata()).unwrap();
    let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../semantic-image-core/tests/data/qwen2_tokenizer_golden.json");
    let golden: serde_json::Value =
        serde_json::from_slice(&std::fs::read(golden).unwrap()).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 30);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(tok.encode(text), ids, "{text:?}");
    }
    assert_eq!(tok.token_id("<|im_start|>"), Some(151644));
    assert_eq!(tok.token_id("<think>"), Some(151667));
}

/// Naming and configuration detection on the real files' headers (`QWEN_GGUF`,
/// `QWEN_SAFETENSORS`: Comfy's fp8_scaled or bf16 file; both may be truncated after the
/// header).
#[test]
#[ignore = "needs QWEN_GGUF and QWEN_SAFETENSORS"]
fn real_headers_detect_qwen3vl_4b() {
    use semantic_image_core::config::qwen3::Qwen3TeConfig;
    let gguf = GgufWeights::open(std::env::var("QWEN_GGUF").unwrap()).unwrap();
    let naming = Qwen3Naming::detect(&gguf).unwrap();
    assert_eq!(naming, Qwen3Naming::LlamaCpp);
    assert_eq!(naming.config(&gguf).unwrap(), Qwen3TeConfig::qwen3vl_4b());

    let st = SafetensorsWeights::open(std::env::var("QWEN_SAFETENSORS").unwrap()).unwrap();
    let naming = Qwen3Naming::detect(&st).unwrap();
    assert!(matches!(&naming, Qwen3Naming::Hf { prefix } if prefix.starts_with("model.")));
    assert_eq!(naming.config(&st).unwrap(), Qwen3TeConfig::qwen3vl_4b());
}

#[test]
fn krea2_encoder_with_reference_images() {
    use semantic_image_core::prompt::{IMAGE_PAD, KREA2_TEMPLATE_PREFIX_TOKENS};
    use semantic_image_local::VisionFeatures;
    let dir = tempdir().unwrap();
    let path = qwen_vocab_model(dir.path(), 4);
    let tokenizer = Qwen2Tokenizer::from_tokenizer_json(trimmed_tokenizer()).unwrap();
    let model = load(&path, DenseWeights::Keep(DType::F32));
    let mut te = Krea2TextEncoder::new(tokenizer, model, vec![1, 2, 4]).unwrap();
    let feat = |h: usize, w: usize, seed: u64| VisionFeatures {
        embeds: randn(&[h * w, 64], seed),
        deepstack: (0..3).map(|j| randn(&[h * w, 64], seed + 10 + j)).collect(),
        grid: (h, w),
    };
    let images = [feat(2, 3, 1), feat(3, 2, 2), feat(1, 1, 3)];
    let prompt = "The same woman, now wearing a red coat, walking through Paris at night.";
    let tokens = te
        .tokenize_with_images(prompt, &[(2, 3), (3, 2), (1, 1)])
        .unwrap();
    assert_eq!(tokens.ids.iter().filter(|&&t| t == IMAGE_PAD).count(), 13);
    assert_eq!(tokens.spans.len(), 3);
    // The first image span starts after the prefix and "Picture 1: <|vision_start|>".
    assert!(tokens.spans[0].start > KREA2_TEMPLATE_PREFIX_TOKENS);
    let p = tokens.positions[tokens.spans[0].start];
    assert_eq!(p, [p[0], p[0], p[0]]);
    assert_eq!(
        tokens.positions[tokens.spans[0].start + 5],
        [p[0], p[0] + 1, p[0] + 2]
    );

    let cond = te.encode_with_images(prompt, &images).unwrap().context;
    let kept = tokens.ids.len() - KREA2_TEMPLATE_PREFIX_TOKENS;
    assert_eq!(cond.dims(), [1, kept, 3, 64]);
    // The image rows of tap 1 (after layer 0, DeepStack 0 added) depend on the features.
    let other = [feat(2, 3, 7), feat(3, 2, 2), feat(1, 1, 3)];
    let cond2 = te.encode_with_images(prompt, &other).unwrap().context;
    assert!(rel_l2(&cond2, &cond) > 1e-3);
    // The text before the first image does not see the images (causal).
    let pre = tokens.spans[0].start - KREA2_TEMPLATE_PREFIX_TOKENS;
    let head = |c: &candle_core::Tensor| c.narrow(1, 0, pre).unwrap();
    assert_eq!(rel_l2(&head(&cond2), &head(&cond)), 0.0);
    // Prompts must not carry their own image markers.
    assert!(te.encode_with_images("<|image_pad|>", &images).is_err());
    // No images: the text-only path.
    let a = te.encode_with_images("a cat", &[]).unwrap().context;
    let b = te.encode("a cat").unwrap().context;
    assert_eq!(rel_l2(&a, &b), 0.0);
}
