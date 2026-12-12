//! Converting MOSS-Image checkpoints to GGUF: a Comfy-Org style int8 ConvRot file (fused
//! `proj.qkv`, `comfy_quant` metadata, `comfy_attention.config` and `rope.bands`) and an
//! official bf16 file (separate q/k/v) of the tiny fixture (`data/moss_tiny_ref.py`) become
//! GGUFs with the block linears at Q8_0, which load and match the official outputs within the
//! quantization tolerance.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use semantic_image_local::convert::{ConvertCache, ConvertOptions, resolve_diffusion_model};
use semantic_image_local::moss::{MossDit, MossDitOptions};
use semantic_image_local::test_util::{rel_l2, tempdir};
use semantic_image_local::weights::{GgufWeights, SafetensorsWeights, WeightSource};
use semantic_image_local::{Cond, Denoiser};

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

    fn f32(&mut self, name: &str, t: &Tensor) -> &mut Self {
        let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.add(name, "F32", t.dims(), bytes)
    }

    fn bf16(&mut self, name: &str, t: &Tensor) -> &mut Self {
        let v: Vec<half::bf16> = t
            .to_dtype(DType::BF16)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.add(name, "BF16", t.dims(), bytes)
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
        let a = h.unsqueeze(1).unwrap().unsqueeze(3).unwrap(); // [s,1,s,1]
        let b = h4.unsqueeze(0).unwrap().unsqueeze(2).unwrap(); // [1,4,1,4]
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
    let h = hadamard(group);
    let rot = w
        .reshape((n, k / group, group))
        .unwrap()
        .broadcast_matmul(&h.t().unwrap())
        .unwrap()
        .reshape((n, k))
        .unwrap();
    let rows: Vec<Vec<f32>> = rot.to_vec2().unwrap();
    let mut q = Vec::new();
    let mut scales = Vec::new();
    for r in rows {
        let s = r.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        scales.push(s);
        q.extend(
            r.iter()
                .map(|v| ((v / s).round().clamp(-128.0, 127.0) as i8) as u8),
        );
    }
    (q, scales)
}

/// The ConvRot group for the tiny fixture's input widths (64).
const GROUP: usize = 16;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn model_tensors(src: &SafetensorsWeights) -> Vec<(String, Tensor)> {
    let mut names: Vec<String> = src
        .list()
        .into_iter()
        .map(|m| m.name)
        .filter(|n| !n.starts_with("ref.") && !n.starts_with("lora"))
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|n| {
            let t = src.tensor_as(&n, DType::F32, &Device::Cpu).unwrap();
            (n, t)
        })
        .collect()
}

/// The fixture as a Comfy-Org int8 ConvRot file: block linears (`proj.qkv` fused) int8 with
/// per-row scales, everything else bf16, plus the runtime hints the conversion drops.
fn write_int8(src: &SafetensorsWeights, path: &Path) {
    let tensors = model_tensors(src);
    let get = |n: &str| tensors.iter().find(|(k, _)| k == n).unwrap().1.clone();
    let conf = format!(
        r#"{{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": {GROUP}}}"#
    );
    let mut raw = Raw::default();
    let int8 = |raw: &mut Raw, layer: &str, w: &Tensor| {
        let (q, s) = int8_convrot(w, GROUP);
        let (n, k) = w.dims2().unwrap();
        raw.add(&format!("{layer}.weight"), "I8", &[n, k], q)
            .add(
                &format!("{layer}.weight_scale"),
                "F32",
                &[n, 1],
                s.iter().flat_map(|x| x.to_le_bytes()).collect(),
            )
            .json(&format!("{layer}.comfy_quant"), &conf);
    };
    for (name, t) in &tensors {
        if name == "rope.bands" {
            raw.f32(name, t);
        } else if let Some(stem) = name.strip_suffix(".proj.q.weight") {
            let qkv = Tensor::cat(
                &[
                    t.clone(),
                    get(&format!("{stem}.proj.k.weight")),
                    get(&format!("{stem}.proj.v.weight")),
                ],
                0,
            )
            .unwrap();
            int8(&mut raw, &format!("{stem}.proj.qkv"), &qkv);
            raw.json(
                &format!("{stem}.comfy_attention.config"),
                r#"{"attention": "comfy_kitchen_int8"}"#,
            );
        } else if name.ends_with(".proj.k.weight") || name.ends_with(".proj.v.weight") {
        } else if name.starts_with("layers.") && name.contains(".proj.") {
            int8(&mut raw, name.strip_suffix(".weight").unwrap(), t);
        } else {
            raw.bf16(name, t);
        }
    }
    raw.write(path);
}

fn velocity(path: &Path, src: &SafetensorsWeights) -> Tensor {
    let mut dit = MossDit::load(path, &[], &Device::Cpu, MossDitOptions::exact()).unwrap();
    let r = |n: &str| {
        src.tensor_as(&format!("ref.{n}"), DType::F32, &Device::Cpu)
            .unwrap()
    };
    dit.prepare(
        &Cond {
            context: r("context"),
        },
        &[0.93],
    )
    .unwrap();
    dit.velocity(&r("x"), 0).unwrap()
}

#[test]
fn int8_convrot_and_bf16_convert_to_q8_0() {
    let fixture = data("moss_tiny_ref.safetensors");
    let src = Arc::new(SafetensorsWeights::open(&fixture).unwrap());
    let want = src.tensor_as("ref.v0", DType::F32, &Device::Cpu).unwrap();
    let dir = tempdir().unwrap();
    let int8 = dir.path().join("int8.safetensors");
    write_int8(&src, &int8);
    let opts = ConvertOptions {
        quant: None,
        cache: ConvertCache::Off,
    };
    for (what, path, fused, tol) in [
        ("int8 convrot", &int8, true, 1e-2),
        ("official bf16", &fixture, false, 1e-2),
    ] {
        let resolved = resolve_diffusion_model(path, &opts).unwrap();
        assert!(resolved.converted);
        let g = GgufWeights::open(resolved.path()).unwrap();
        let dtype = |n: &str| g.meta(n).map(|m| m.dtype);
        let qkv = match fused {
            true => "layers.0.proj.qkv.weight",
            false => "layers.0.proj.q.weight",
        };
        for n in [
            qkv,
            "layers.2.proj.ffn_up_gate.weight",
            "layers.1.proj.ffn_down.weight",
            "text_embedder.blocks.0.qkv.weight",
            "text_embedder.blocks.1.ffn_gate.weight",
        ] {
            assert_eq!(dtype(n).as_deref(), Some("Q8_0"), "{what}: {n}");
        }
        for n in [
            "text_embedder.proj.weight",
            "video_embedder.weight",
            "shared_block_modulation.weight",
            "layers.0.q_norm.weight",
            "text_embedder.blocks.0.qkv.bias",
        ] {
            assert_eq!(dtype(n).as_deref(), Some("F32"), "{what}: {n}");
        }
        assert!(g.meta("rope.bands").is_none());
        assert!(g.meta("layers.0.comfy_attention.config").is_none());

        let v = velocity(resolved.path(), &src);
        let err = rel_l2(&v, &want);
        println!("{what} -> Q8_0: rel L2 vs official {err:.1e}");
        assert!(err < tol, "{what}: {err}");
    }
}
