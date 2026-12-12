//! MOSS-Image's Qwen3.5 text encoder against `transformers` (tiny random model,
//! `data/qwen35_tiny_ref.py`): dense f32, converted to a Q8_0 GGUF, and from an int8 ConvRot
//! checkpoint. The tokenizer comparison (`data/moss_tokens_ref.json`) needs the real Qwen3.5
//! `tokenizer.json` in `MOSS_TOKENIZER`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use semantic_image_core::tokenizer::Qwen2Tokenizer;
use semantic_image_local::TextEncoder;
use semantic_image_local::convert::{ConvertCache, ConvertOptions, resolve_text_encoder};
use semantic_image_local::moss::{MossTeOptions, MossTextEncoder};
use semantic_image_local::te::qwen35::LayerKind;
use semantic_image_local::te::{DenseWeights, Qwen35LoadOptions, Qwen35Model};
use semantic_image_local::test_util::{rel_l2, tempdir};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};

const PREFIX: &str = "model.language_model.";

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

struct Reference {
    src: SafetensorsWeights,
    ids: Vec<u32>,
}

impl Reference {
    fn open() -> Self {
        let src = SafetensorsWeights::open(data("qwen35_tiny_ref.safetensors")).unwrap();
        let ids = src
            .tensor("input_ids", &Device::Cpu)
            .unwrap()
            .to_dtype(DType::U32)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        Self { src, ids }
    }

    fn get(&self, name: &str) -> Tensor {
        self.src.tensor(name, &Device::Cpu).unwrap()
    }
}

fn exact() -> Qwen35LoadOptions {
    Qwen35LoadOptions {
        dense_weights: DenseWeights::Keep(DType::F32),
        ..Default::default()
    }
}

fn load(path: &Path, opts: &Qwen35LoadOptions) -> Qwen35Model {
    let src: Arc<dyn WeightSource> = Arc::from(semantic_image_local::weights::open(path).unwrap());
    Qwen35Model::load(src, opts, &Device::Cpu).unwrap()
}

fn check(out: &Tensor, expected: &Tensor, tol: f32, what: &str) {
    assert_eq!(out.dims(), [1, expected.dim(0).unwrap(), 64], "{what}");
    let err = rel_l2(&out.squeeze(0).unwrap(), expected);
    eprintln!("{what}: rel L2 {err}");
    assert!(err < tol, "{what}: rel L2 {err} >= {tol}");
}

#[test]
fn config_from_shapes() {
    let model = load(&data("qwen35_tiny_ref.safetensors"), &exact());
    let c = model.config();
    assert_eq!(
        c.layer_kinds,
        [
            LayerKind::Linear,
            LayerKind::Linear,
            LayerKind::Linear,
            LayerKind::Full
        ]
    );
    assert_eq!(
        (c.vocab_size, c.hidden_size, c.intermediate_size),
        (256, 64, 96)
    );
    assert_eq!(
        (c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim),
        (4, 2, 64, 16)
    );
    assert_eq!(
        (
            c.linear_key_heads,
            c.linear_value_heads,
            c.linear_key_dim,
            c.linear_value_dim,
            c.conv_kernel
        ),
        (2, 4, 32, 32, 4)
    );
}

/// Dense f32 against `transformers`' `last_hidden_state`, the truncated stacks against
/// `hidden_states[k]`, and a right-padded batch against single runs.
#[test]
fn f32_matches_transformers() {
    let r = Reference::open();
    let path = data("qwen35_tiny_ref.safetensors");
    let model = load(&path, &exact());
    check(
        &model.forward(&r.ids).unwrap(),
        &r.get("last"),
        1e-5,
        "last",
    );

    for k in [1, 3] {
        let opts = Qwen35LoadOptions {
            max_layers: Some(k),
            ..exact()
        };
        let out = load(&path, &opts).forward_unnormed(&r.ids).unwrap();
        check(
            &out,
            &r.get(&format!("hidden.{k}")),
            1e-5,
            &format!("hidden.{k}"),
        );
    }

    let short = &r.ids[..23];
    let batch = model.forward_batch(&[short, &r.ids, short]).unwrap();
    let single = model.forward(short).unwrap();
    assert!(rel_l2(&batch[0], &single) < 1e-5);
    assert!(rel_l2(&batch[2], &single) < 1e-5);
    check(&batch[1], &r.get("last"), 1e-5, "batched last");
}

/// The safetensors file converted by `resolve_text_encoder` (projections and the embedding
/// at Q8_0, the rest f32), loaded as it is.
///
/// The tolerances are loose because the tiny random model amplifies errors: the Q8_0
/// embedding alone (0.5% rel L2) moves the output by ~7%, and the dense weights quantized to
/// Q8_0 on load by ~5%. A wrong tensor or op gives errors near 1.
#[test]
fn converted_q8_0_gguf() {
    let r = Reference::open();
    let dir = tempdir().unwrap();
    let opts = ConvertOptions {
        quant: None,
        cache: ConvertCache::Dir(dir.path().to_path_buf()),
    };
    let resolved = resolve_text_encoder(&data("qwen35_tiny_ref.safetensors"), &opts).unwrap();
    let gguf = semantic_image_local::weights::open(resolved.path()).unwrap();
    assert!(gguf.is_quantized("layers.0.linear_attn.in_proj_qkv.weight"));
    assert!(gguf.is_quantized("embed_tokens.weight"));
    assert!(!gguf.is_quantized("layers.0.linear_attn.conv1d.weight"));
    let model = load(resolved.path(), &Qwen35LoadOptions::default());
    check(
        &model.forward(&r.ids).unwrap(),
        &r.get("last"),
        0.12,
        "Q8_0 GGUF",
    );
    let one = Qwen35LoadOptions {
        max_layers: Some(1),
        ..Default::default()
    };
    let out = load(resolved.path(), &one)
        .forward_unnormed(&r.ids)
        .unwrap();
    check(&out, &r.get("hidden.1"), 0.04, "Q8_0 GGUF, first layer");
}

/// The tiny model as a ComfyUI int8 ConvRot checkpoint (projections and the embedding int8,
/// group 16), converted to Q8_0.
#[test]
fn converted_int8_convrot() {
    let r = Reference::open();
    let dir = tempdir().unwrap();
    let ckpt = dir.path().join("tiny_int8_convrot.safetensors");
    let mut raw = Raw::default();
    for m in r.src.list() {
        let name = &m.name;
        let t = r.src.tensor(name, &Device::Cpu).unwrap();
        let Some(rel) = name.strip_prefix(PREFIX) else {
            continue;
        };
        let int8 = m.shape.len() == 2
            && (rel == "embed_tokens.weight"
                || (rel.starts_with("layers.")
                    && !rel.contains("in_proj_a")
                    && !rel.contains("in_proj_b")));
        if int8 {
            let (q, s) = int8_convrot(&t.to_dtype(DType::F32).unwrap(), 16);
            let layer = name.strip_suffix(".weight").unwrap();
            raw.add(name, "I8", &m.shape, q)
                .add(
                    &format!("{layer}.weight_scale"),
                    "F32",
                    &[m.shape[0], 1],
                    s.iter().flat_map(|x| x.to_le_bytes()).collect(),
                )
                .json(
                    &format!("{layer}.comfy_quant"),
                    r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 16}"#,
                );
        } else {
            raw.dense(name, &t);
        }
    }
    raw.write(&ckpt);
    let opts = ConvertOptions {
        quant: None,
        cache: ConvertCache::Off,
    };
    let resolved = resolve_text_encoder(&ckpt, &opts).unwrap();
    let model = load(resolved.path(), &Qwen35LoadOptions::default());
    check(
        &model.forward(&r.ids).unwrap(),
        &r.get("last"),
        0.15,
        "int8 ConvRot -> Q8_0",
    );
}

/// The encoder around the model: template, limit, batch.
#[test]
fn encoder_template_and_limit() {
    let Some(tok) = std::env::var_os("MOSS_TOKENIZER") else {
        eprintln!("MOSS_TOKENIZER unset; skipping");
        return;
    };
    // The tiny vocabulary has 256 entries: only the plain ASCII-letter ids fit, so check the
    // template and the limit through `token_ids` and a too-long prompt.
    let opts = MossTeOptions {
        tokenizer: PathBuf::from(tok),
        max_prompt_tokens: 12,
    };
    let mut enc = MossTextEncoder::load_with(
        &data("qwen35_tiny_ref.safetensors"),
        &opts,
        &exact(),
        &Device::Cpu,
    )
    .unwrap();
    let ids = enc.token_ids("a b");
    assert_eq!(ids.len(), 12);
    assert_eq!(&ids[..3], [248045, 846, 198]);
    assert!(enc.encode("a b c d e").is_err());
    // The ids are outside the tiny vocabulary: a clean error, no panic.
    assert!(enc.encode("a").is_err());
}

/// The Qwen3.5 tokenizer and MOSS-Image's template against `transformers`.
#[test]
fn tokenizer_matches_transformers() {
    let Some(path) = std::env::var_os("MOSS_TOKENIZER") else {
        eprintln!("MOSS_TOKENIZER unset; skipping");
        return;
    };
    let tok = Qwen2Tokenizer::from_tokenizer_json(path).unwrap();
    let cases: serde_json::Value =
        serde_json::from_slice(&std::fs::read(data("moss_tokens_ref.json")).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    for c in cases.as_array().unwrap() {
        let prompt = c["prompt"].as_str().unwrap();
        let text = c["text"].as_str().unwrap();
        assert_eq!(tok.encode(prompt), ids(&c["raw_ids"]), "raw: {prompt:?}");
        assert_eq!(tok.encode(text), ids(&c["ids"]), "templated: {prompt:?}");
        // A prompt that is already a template is used as is (ComfyUI); transformers wraps it
        // again.
        if !prompt.starts_with("<|im_start|>") {
            assert_eq!(
                semantic_image_core::prompt::moss_prompt(prompt),
                text,
                "template: {prompt:?}"
            );
        }
    }
}

/// A raw safetensors writer (candle has no I8 tensors).
#[derive(Default)]
struct Raw {
    tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
}

impl Raw {
    fn add(
        &mut self,
        name: &str,
        dtype: &'static str,
        shape: &[usize],
        data: Vec<u8>,
    ) -> &mut Self {
        self.tensors
            .push((name.into(), dtype, shape.to_vec(), data));
        self
    }

    /// A tensor in its own dtype (BF16 or F32).
    fn dense(&mut self, name: &str, t: &Tensor) -> &mut Self {
        let flat = t.flatten_all().unwrap();
        let (dtype, bytes): (_, Vec<u8>) = match t.dtype() {
            DType::BF16 => (
                "BF16",
                flat.to_vec1::<half::bf16>()
                    .unwrap()
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            ),
            _ => (
                "F32",
                flat.to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            ),
        };
        self.add(name, dtype, t.dims(), bytes)
    }

    fn json(&mut self, name: &str, json: &str) -> &mut Self {
        self.add(name, "U8", &[json.len()], json.as_bytes().to_vec())
    }

    fn write(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
        let mut offset = 0;
        for (name, dtype, shape, data) in &self.tensors {
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + data.len()]}),
            );
            offset += data.len();
        }
        let mut h = serde_json::to_vec(&header).unwrap();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        for (_, _, _, data) in &self.tensors {
            out.extend(data);
        }
        std::fs::write(path, out).unwrap();
    }
}

/// The normalized regular Hadamard matrix (`comfy_kitchen._build_hadamard`), `[n, n]`.
fn hadamard(n: usize) -> Tensor {
    let h4 = Tensor::new(
        &[
            [1f32, 1., 1., -1.],
            [1., 1., -1., 1.],
            [1., -1., 1., 1.],
            [-1., 1., 1., 1.],
        ],
        &Device::Cpu,
    )
    .unwrap();
    let mut h = h4.clone();
    let mut size = 4;
    while size < n {
        // kron(h, h4)
        let a = h.unsqueeze(1).unwrap().unsqueeze(3).unwrap();
        let b = h4.unsqueeze(0).unwrap().unsqueeze(2).unwrap();
        h = a
            .broadcast_mul(&b)
            .unwrap()
            .reshape((size * 4, size * 4))
            .unwrap();
        size *= 4;
    }
    (h / (n as f64).sqrt()).unwrap()
}

/// `comfy_kitchen` `quantize_int8_convrot_weight` semantics: rotate `W H^T` per group, then
/// per-row absmax int8. Returns (int8 bytes, row scales [N]).
fn int8_convrot(w: &Tensor, group: usize) -> (Vec<u8>, Vec<f32>) {
    let (n, k) = w.dims2().unwrap();
    let rot = w
        .reshape((n, k / group, group))
        .unwrap()
        .broadcast_matmul(&hadamard(group).t().unwrap())
        .unwrap()
        .reshape((n, k))
        .unwrap();
    let mut q = Vec::new();
    let mut scales = Vec::new();
    for r in rot.to_vec2::<f32>().unwrap() {
        let s = r.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        scales.push(s);
        q.extend(
            r.iter()
                .map(|v| ((v / s).round().clamp(-128.0, 127.0) as i8) as u8),
        );
    }
    (q, scales)
}
