//! Converting safetensors Krea 2 checkpoints (bf16, fp8_scaled, int8 ConvRot, nvfp4) to GGUF: dequant
//! against naive references, policy, cache round trip.

use std::path::Path;

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use semantic_image_local::convert::{
    ConvertCache, ConvertOptions, convert_checkpoint, resolve_diffusion_model,
};
use semantic_image_local::test_util::{randn, rel_l2, tempdir};
use semantic_image_local::weights::{GgufWeights, SafetensorsWeights, WeightSource};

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

/// The naive dequant: `(Q * s) @ H^T` per group (comfy_kitchen `dequantize_int8_convrot_weight`).
fn int8_convrot_dequant(q: &[u8], s: &[f32], n: usize, k: usize, group: usize) -> Tensor {
    let v: Vec<f32> = q
        .iter()
        .enumerate()
        .map(|(i, &b)| b as i8 as f32 * s[i / k])
        .collect();
    let t = Tensor::from_vec(v, (n, k / group, group), &Device::Cpu).unwrap();
    t.broadcast_matmul(&hadamard(group).t().unwrap())
        .unwrap()
        .reshape((n, k))
        .unwrap()
}

fn gguf_f32(src: &GgufWeights, name: &str) -> Tensor {
    src.tensor_as(name, DType::F32, &Device::Cpu).unwrap()
}

#[test]
fn int8_convrot_dequant_matches_comfy_kitchen() {
    let dir = tempdir().unwrap();
    let (n, k) = (48, 512);
    let w = randn(&[n, k], 1);
    let (q, s) = int8_convrot(&w, 256);
    let (q64, s64) = int8_convrot(&randn(&[16, 64], 2), 64);
    let conf = r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#;
    let conf64 = r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 64}"#;
    let scale_bytes = |s: &[f32]| s.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut raw = Raw::default();
    raw.add("blocks.0.attn.wq.weight", "I8", &[n, k], q.clone())
        .add(
            "blocks.0.attn.wq.weight_scale",
            "F32",
            &[n, 1],
            scale_bytes(&s),
        )
        .json("blocks.0.attn.wq.comfy_quant", conf)
        .add("first.weight", "I8", &[16, 64], q64.clone())
        .add("first.weight_scale", "F32", &[16, 1], scale_bytes(&s64))
        .json("first.comfy_quant", conf64)
        .bf16("first.bias", &randn(&[16], 3));
    let path = dir.path().join("int8.safetensors");
    raw.write(&path);

    let src = SafetensorsWeights::open(&path).unwrap();
    let out = dir.path().join("out.gguf");
    let stats = convert_checkpoint(&src, "", &out, GgmlDType::F32).unwrap();
    assert_eq!(stats.tensors, 3);
    let g = GgufWeights::open(&out).unwrap();
    assert_eq!(g.list().len(), 3);

    let expected = int8_convrot_dequant(&q, &s, n, k, 256);
    let got = gguf_f32(&g, "blocks.0.attn.wq.weight");
    assert!(
        rel_l2(&got, &expected) < 1e-6,
        "{}",
        rel_l2(&got, &expected)
    );
    // And the dequantized weight is the original up to int8 rounding.
    assert!(rel_l2(&got, &w) < 1e-2, "{}", rel_l2(&got, &w));
    let got64 = gguf_f32(&g, "first.weight");
    let exp64 = int8_convrot_dequant(&q64, &s64, 16, 64, 64);
    assert!(rel_l2(&got64, &exp64) < 1e-6);
    assert_eq!(g.meta("first.bias").unwrap().dtype, "F32");

    // Default Q4_0: block linears quantized exactly like the f32 dequant, others stay f32.
    let out = dir.path().join("q4.gguf");
    convert_checkpoint(&src, "", &out, GgmlDType::Q4_0).unwrap();
    let g = GgufWeights::open(&out).unwrap();
    assert_eq!(g.meta("blocks.0.attn.wq.weight").unwrap().dtype, "Q4_0");
    assert_eq!(g.meta("first.weight").unwrap().dtype, "F32");
    let mut raw_q = Vec::new();
    g.read_raw("blocks.0.attn.wq.weight", &mut raw_q).unwrap();
    let reference = QTensor::quantize(&expected, GgmlDType::Q4_0).unwrap();
    let ref_bytes = reference.data().unwrap();
    // Same quantizer on (nearly) the same f32 input: identical but for rare rounding ties.
    let same = raw_q
        .iter()
        .zip(ref_bytes.iter())
        .filter(|(a, b)| a == b)
        .count();
    assert!(same as f64 > 0.999 * raw_q.len() as f64);
}

#[test]
fn fp8_scaled_and_bf16() {
    let dir = tempdir().unwrap();
    let w = randn(&[64, 96], 4);
    let scale = 0.0123f32;
    let f8 = (&w / scale as f64)
        .unwrap()
        .to_dtype(DType::F8E4M3)
        .unwrap();
    let f8_bytes: Vec<u8> = {
        let t = f8.flatten_all().unwrap();
        // F8E4M3 is one byte per element: reinterpret through a raw buffer copy.
        let v = t.to_dtype(DType::F32).unwrap();
        let back = v.to_dtype(DType::F8E4M3).unwrap();
        assert_eq!(rel_l2(&back.to_dtype(DType::F32).unwrap(), &v), 0.0);
        let mut bytes = Vec::new();
        let path = dir.path().join("tmp.safetensors");
        let mut writer = semantic_image_local::test_util::SafetensorsWriter::new();
        writer.tensor("x", back);
        writer.write(&path).unwrap();
        let st = SafetensorsWeights::open(&path).unwrap();
        bytes.extend_from_slice(st.raw_bytes("x").unwrap());
        bytes
    };
    let mut raw = Raw::default();
    raw.add(
        "model.diffusion_model.blocks.0.mlp.up.weight",
        "F8_E4M3",
        &[64, 96],
        f8_bytes,
    )
    .add(
        "model.diffusion_model.blocks.0.mlp.up.weight_scale",
        "F32",
        &[],
        scale.to_le_bytes().to_vec(),
    )
    .json(
        "model.diffusion_model.blocks.0.mlp.up.comfy_quant",
        r#"{"format": "float8_e4m3fn"}"#,
    )
    .bf16("model.diffusion_model.blocks.0.mlp.down.weight", &w)
    .f32(
        "model.diffusion_model.blocks.0.prenorm.scale",
        &randn(&[96], 5),
    )
    .f32("other.weight", &randn(&[4], 6));
    let path = dir.path().join("mixed.safetensors");
    raw.write(&path);

    let src = SafetensorsWeights::open(&path).unwrap();
    let out = dir.path().join("out.gguf");
    convert_checkpoint(&src, "model.diffusion_model.", &out, GgmlDType::F32).unwrap();
    let g = GgufWeights::open(&out).unwrap();
    // Only the prefixed tensors, prefix stripped.
    assert_eq!(g.list().len(), 3);
    let expected = (f8.to_dtype(DType::F32).unwrap() * scale as f64).unwrap();
    assert_eq!(
        rel_l2(&gguf_f32(&g, "blocks.0.mlp.up.weight"), &expected),
        0.0
    );
    let bf = w
        .to_dtype(DType::BF16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    assert_eq!(rel_l2(&gguf_f32(&g, "blocks.0.mlp.down.weight"), &bf), 0.0);

    // Unsupported formats are refused.
    let mut raw = Raw::default();
    raw.add("blocks.0.w.weight", "U8", &[4, 32], vec![0; 128])
        .json("blocks.0.w.comfy_quant", r#"{"format": "mxfp8"}"#);
    raw.write(&path);
    let src = SafetensorsWeights::open(&path).unwrap();
    assert!(convert_checkpoint(&src, "", &out, GgmlDType::Q4_0).is_err());
}

/// A tiny checkpoint with the Krea 2 marker tensors, under Comfy's prefix.
fn tiny_krea2(path: &Path) {
    let p = "model.diffusion_model.";
    let mut raw = Raw::default();
    let (q, s) = int8_convrot(&randn(&[64, 256], 7), 256);
    raw.bf16(
        &format!("{p}txtfusion.projector.weight"),
        &randn(&[1, 12], 8),
    )
    .bf16(&format!("{p}first.weight"), &randn(&[64, 64], 9))
    .bf16(&format!("{p}tproj.1.weight"), &randn(&[96, 64], 10))
    .add(&format!("{p}blocks.0.attn.wq.weight"), "I8", &[64, 256], q)
    .add(
        &format!("{p}blocks.0.attn.wq.weight_scale"),
        "F32",
        &[64, 1],
        s.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
    .json(
        &format!("{p}blocks.0.attn.wq.comfy_quant"),
        r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#,
    );
    raw.write(path);
}

#[test]
fn cache_round_trip() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny krea2.safetensors");
    tiny_krea2(&path);
    let cache = dir.path().join("cache");
    let opts = ConvertOptions {
        cache: ConvertCache::Dir(cache.clone()),
        ..Default::default()
    };
    let a = resolve_diffusion_model(&path, &opts).unwrap();
    assert!(a.converted);
    assert!(a.path().starts_with(&cache));
    let name = a.path().file_name().unwrap().to_str().unwrap().to_string();
    assert!(
        name.starts_with("tiny_krea2.") && name.ends_with(".q4_0.gguf"),
        "{name}"
    );
    // The converted file is a Krea 2 GGUF without prefix.
    let g = GgufWeights::open(a.path()).unwrap();
    let det = semantic_image_local::dit::detect(&g).unwrap();
    assert_eq!(det.prefix, "");
    assert_eq!(g.meta("blocks.0.attn.wq.weight").unwrap().dtype, "Q4_0");

    // Cache hit.
    let b = resolve_diffusion_model(&path, &opts).unwrap();
    assert!(!b.converted);
    assert_eq!(a.path(), b.path());
    // Another quantization is another file.
    let q8 = ConvertOptions {
        quant: Some(GgmlDType::Q8_0),
        ..opts.clone()
    };
    let c = resolve_diffusion_model(&path, &q8).unwrap();
    assert!(c.converted && c.path() != a.path());
    assert_eq!(
        GgufWeights::open(c.path())
            .unwrap()
            .meta("blocks.0.attn.wq.weight")
            .unwrap()
            .dtype,
        "Q8_0"
    );
    // A changed source is converted again.
    std::thread::sleep(std::time::Duration::from_millis(20));
    tiny_krea2(&path);
    let d = resolve_diffusion_model(&path, &opts).unwrap();
    assert!(d.converted);

    // GGUF files pass through.
    let e = resolve_diffusion_model(a.path(), &opts).unwrap();
    assert!(!e.converted && e.path() == a.path());

    // Opt-out: a temporary file, deleted on drop.
    let off = ConvertOptions {
        cache: ConvertCache::Off,
        ..Default::default()
    };
    let t = resolve_diffusion_model(&path, &off).unwrap();
    let tmp = t.path().to_path_buf();
    assert!(tmp.is_file() && !tmp.starts_with(&cache));
    drop(t);
    assert!(!tmp.exists());

    // Not a diffusion model.
    let other = dir.path().join("other.safetensors");
    let mut raw = Raw::default();
    raw.f32("x.weight", &randn(&[4, 4], 1));
    raw.write(&other);
    assert!(resolve_diffusion_model(&other, &opts).is_err());
}

/// A tiny Krea 2 DiT (the `dit_krea2.rs` config) as an int8 ConvRot checkpoint, plus the same
/// weights dequantized in an F32 GGUF; the converted model must run like the reference.
#[test]
fn converted_int8_convrot_dit_runs_like_dense() {
    use semantic_image_local::Cond;
    use semantic_image_local::dit::{Krea2Dit, Krea2Options};
    use semantic_image_local::test_util::GgufWriter;
    const F: usize = 256;
    const HD: usize = 128;
    const MLP: usize = 768;
    const TXT: usize = 128;
    const TXT_MLP: usize = 384;
    const C: usize = 16;

    let dir = tempdir().unwrap();
    let mut raw = Raw::default();
    let mut dense = GgufWriter::new();
    let mut seed = 500;
    let p = "model.diffusion_model.";
    let mut add = |name: &str, shape: &[usize], scale: f64, int8: Option<usize>| {
        seed += 1;
        let t = (randn(shape, seed) * scale).unwrap();
        match int8 {
            Some(group) => {
                let (q, s) = int8_convrot(&t, group);
                let (n, k) = t.dims2().unwrap();
                let deq = int8_convrot_dequant(&q, &s, n, k, group);
                dense.tensor(name, &deq, GgmlDType::F32).unwrap();
                let layer = name.strip_suffix(".weight").unwrap();
                raw.add(&format!("{p}{name}"), "I8", shape, q)
                    .add(
                        &format!("{p}{layer}.weight_scale"),
                        "F32",
                        &[n, 1],
                        s.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    )
                    .json(
                        &format!("{p}{layer}.comfy_quant"),
                        &format!(
                            r#"{{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": {group}}}"#
                        ),
                    );
            }
            None => {
                let bf = t
                    .to_dtype(DType::BF16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                dense.tensor(name, &bf, GgmlDType::F32).unwrap();
                raw.bf16(&format!("{p}{name}"), &t);
            }
        }
    };
    let lin = |i: usize| 1.0 / (i as f64).sqrt();
    let blocks: [(String, usize, usize, usize, usize, usize); 6] = [
        ("blocks.0".into(), F, 2, 1, MLP, 256),
        ("blocks.1".into(), F, 2, 1, MLP, 256),
        (
            "txtfusion.layerwise_blocks.0".into(),
            TXT,
            1,
            1,
            TXT_MLP,
            64,
        ),
        (
            "txtfusion.layerwise_blocks.1".into(),
            TXT,
            1,
            1,
            TXT_MLP,
            64,
        ),
        ("txtfusion.refiner_blocks.0".into(), TXT, 1, 1, TXT_MLP, 64),
        ("txtfusion.refiner_blocks.1".into(), TXT, 1, 1, TXT_MLP, 64),
    ];
    for (b, dim, heads, kv, hid, g) in &blocks {
        let a = format!("{b}.attn");
        add(
            &format!("{a}.wq.weight"),
            &[heads * HD, *dim],
            lin(*dim),
            Some(*g),
        );
        add(
            &format!("{a}.wk.weight"),
            &[kv * HD, *dim],
            lin(*dim),
            Some(*g),
        );
        add(
            &format!("{a}.wv.weight"),
            &[kv * HD, *dim],
            lin(*dim),
            Some(*g),
        );
        add(
            &format!("{a}.gate.weight"),
            &[*dim, *dim],
            lin(*dim),
            Some(*g),
        );
        add(
            &format!("{a}.wo.weight"),
            &[*dim, *dim],
            lin(*dim),
            Some(*g),
        );
        add(&format!("{a}.qknorm.qnorm.scale"), &[HD], 0.2, None);
        add(&format!("{a}.qknorm.knorm.scale"), &[HD], 0.2, None);
        add(
            &format!("{b}.mlp.gate.weight"),
            &[*hid, *dim],
            lin(*dim),
            Some(*g),
        );
        add(
            &format!("{b}.mlp.up.weight"),
            &[*hid, *dim],
            lin(*dim),
            Some(*g),
        );
        add(
            &format!("{b}.mlp.down.weight"),
            &[*dim, *hid],
            lin(*hid),
            Some(*g),
        );
        add(&format!("{b}.prenorm.scale"), &[*dim], 0.2, None);
        add(&format!("{b}.postnorm.scale"), &[*dim], 0.2, None);
        if b.starts_with("blocks.") {
            add(&format!("{b}.mod.lin"), &[6 * F], 0.2, None);
        }
    }
    add("txtfusion.projector.weight", &[1, 3], 0.5, None);
    add("txtmlp.0.scale", &[TXT], 0.2, None);
    add("txtmlp.1.weight", &[F, TXT], lin(TXT), Some(64));
    add("txtmlp.1.bias", &[F], 0.1, None);
    add("txtmlp.3.weight", &[F, F], lin(F), Some(256));
    add("txtmlp.3.bias", &[F], 0.1, None);
    add("first.weight", &[F, C * 4], lin(C * 4), Some(64));
    add("first.bias", &[F], 0.1, None);
    add("tmlp.0.weight", &[F, 256], lin(256), Some(256));
    add("tmlp.0.bias", &[F], 0.1, None);
    add("tmlp.2.weight", &[F, F], lin(F), Some(256));
    add("tmlp.2.bias", &[F], 0.1, None);
    add("tproj.1.weight", &[6 * F, F], 0.3 * lin(F), Some(256));
    add("tproj.1.bias", &[6 * F], 0.1, None);
    add("last.norm.scale", &[F], 0.2, None);
    add("last.modulation.lin", &[2, F], 0.2, None);
    add("last.linear.weight", &[C * 4, F], lin(F), Some(256));
    add("last.linear.bias", &[C * 4], 0.1, None);
    let ckpt = dir.path().join("tiny_int8_convrot.safetensors");
    raw.write(&ckpt);
    let reference = dir.path().join("reference.gguf");
    dense.write(&reference).unwrap();

    let cond = Cond {
        context: randn(&[1, 5, 3, TXT], 1),
    };
    let x = randn(&[1, C, 6, 8], 2);
    let run = |path: &Path| {
        let mut dit = Krea2Dit::load(path, &Device::Cpu, Krea2Options::default()).unwrap();
        dit.forward(&x, 0.6, &cond).unwrap()
    };
    let expected = run(&reference);
    for (quant, tol) in [
        (GgmlDType::F32, 1e-5),
        (GgmlDType::Q8_0, 2e-2),
        (GgmlDType::Q4_0, 5e-2),
    ] {
        let opts = ConvertOptions {
            quant: Some(quant),
            cache: ConvertCache::Dir(dir.path().join("cache")),
        };
        let resolved = resolve_diffusion_model(&ckpt, &opts).unwrap();
        let err = rel_l2(&run(resolved.path()), &expected);
        assert!(err < tol, "{quant:?}: rel L2 {err}");
    }
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The F8_E4M3 value of every byte, decoded by candle.
fn fp8_values() -> Vec<f32> {
    let bytes: Vec<u8> = (0..=255).collect();
    Tensor::from_raw_buffer(&bytes, DType::F8E4M3, &[256], &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// The byte whose value is nearest to `v` (finite, non-negative).
fn nearest(values: &[f32], v: f32, candidates: impl Iterator<Item = usize>) -> usize {
    candidates
        .filter(|&i| values[i].is_finite())
        .min_by(|&a, &b| (values[a] - v).abs().total_cmp(&(values[b] - v).abs()))
        .unwrap()
}

/// `comfy_kitchen` `to_blocked` on a `[rows, cols]` matrix, written as its torch ops:
/// pad to `[128 * rb, 4 * cb]`, `view(rb, 128, cb, 4).permute(0, 2, 1, 3)`,
/// `reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)`.
fn to_blocked(m: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let (rb, cb) = (rows.div_ceil(128), cols.div_ceil(4));
    let mut padded = vec![0f32; rb * 128 * cb * 4];
    for r in 0..rows {
        for c in 0..cols {
            padded[r * cb * 4 + c] = m[r * cols + c] as f32;
        }
    }
    let t = Tensor::from_vec(padded, (rb, 128, cb, 4), &Device::Cpu).unwrap();
    let t = t.permute((0, 2, 1, 3)).unwrap().contiguous().unwrap();
    let t = t.reshape(((), 4, 32, 4)).unwrap();
    let t = t.transpose(1, 2).unwrap().contiguous().unwrap();
    let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
    v.into_iter().map(|x| x as u8).collect()
}

/// `comfy_kitchen` `quantize_nvfp4` (round to nearest): returns the packed codes (high nibble
/// first), the swizzled F8_E4M3 block scales and the dequantized weight
/// (`e2m1 * fp8(block) * global`, `dequantize_nvfp4`).
fn nvfp4_quantize(w: &Tensor, global: f32) -> (Vec<u8>, Vec<u8>, Tensor) {
    let (n, k) = w.dims2().unwrap();
    let fp8 = fp8_values();
    let rows: Vec<Vec<f32>> = w.to_vec2().unwrap();
    let (mut codes, mut scales, mut deq) = (vec![], vec![], vec![]);
    for row in &rows {
        for block in row.chunks(16) {
            let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            let b = nearest(&fp8, (amax / 6.0 / global).min(448.0), 0..128);
            scales.push(b as u8);
            let total = fp8[b] * global;
            for &x in block {
                let c = nearest(&E2M1, (x / total).clamp(-6.0, 6.0), 0..16);
                codes.push(c as u8);
                deq.push(E2M1[c] * (fp8[b] * global));
            }
        }
    }
    let packed = codes.chunks(2).map(|p| (p[0] << 4) | p[1]).collect();
    let blocked = to_blocked(&scales, n, k / 16);
    let deq = Tensor::from_vec(deq, (n, k), &Device::Cpu).unwrap();
    (packed, blocked, deq)
}

#[test]
fn nvfp4_dequant_matches_comfy_kitchen() {
    let dir = tempdir().unwrap();
    // 160 rows: two 128-row tiles; 96 columns: 6 blocks, padded to 8 in the scale layout.
    let (n, k) = (160, 96);
    let w = randn(&[n, k], 11);
    let global = 0.0021f32;
    let (packed, blocked, expected) = nvfp4_quantize(&w, global);
    assert_eq!(blocked.len(), 256 * 8);
    let conf = r#"{"format": "nvfp4"}"#;
    let mut raw = Raw::default();
    raw.add("blocks.0.attn.wq.weight", "U8", &[n, k / 2], packed.clone())
        .add(
            "blocks.0.attn.wq.weight_scale",
            "F8_E4M3",
            &[256, 8],
            blocked.clone(),
        )
        .add(
            "blocks.0.attn.wq.weight_scale_2",
            "F32",
            &[],
            global.to_le_bytes().to_vec(),
        )
        .add(
            "blocks.0.attn.wq.input_scale",
            "F32",
            &[],
            1f32.to_le_bytes().to_vec(),
        )
        .json("blocks.0.attn.wq.comfy_quant", conf)
        .bf16("blocks.0.attn.wq.bias", &randn(&[n], 12));
    let path = dir.path().join("nvfp4.safetensors");
    raw.write(&path);

    let src = SafetensorsWeights::open(&path).unwrap();
    let out = dir.path().join("out.gguf");
    let stats = convert_checkpoint(&src, "", &out, GgmlDType::F32).unwrap();
    assert_eq!(stats.tensors, 2);
    let g = GgufWeights::open(&out).unwrap();
    let got = gguf_f32(&g, "blocks.0.attn.wq.weight");
    assert_eq!(got.dims(), &[n, k]);
    assert_eq!(rel_l2(&got, &expected), 0.0);
    // fp4 with fp8 block scales: within ~10% of the original.
    assert!(rel_l2(&got, &w) < 0.12, "{}", rel_l2(&got, &w));

    // Q4_0 output: the same quantizer on the same f32 rows.
    let out = dir.path().join("q4.gguf");
    convert_checkpoint(&src, "", &out, GgmlDType::Q4_0).unwrap();
    let g = GgufWeights::open(&out).unwrap();
    assert_eq!(g.meta("blocks.0.attn.wq.weight").unwrap().dtype, "Q4_0");
    let mut raw_q = Vec::new();
    g.read_raw("blocks.0.attn.wq.weight", &mut raw_q).unwrap();
    let reference = QTensor::quantize(&expected, GgmlDType::Q4_0).unwrap();
    assert_eq!(raw_q, reference.data().unwrap().to_vec());

    // Missing scales, the wrong scale layout and pre-quant scales are refused.
    let refuse = |raw: &Raw| {
        raw.write(&path);
        let src = SafetensorsWeights::open(&path).unwrap();
        assert!(convert_checkpoint(&src, "", &out, GgmlDType::Q4_0).is_err());
    };
    let base = |raw: &mut Raw| {
        raw.add("blocks.0.attn.wq.weight", "U8", &[n, k / 2], packed.clone())
            .json("blocks.0.attn.wq.comfy_quant", conf);
    };
    let mut r = Raw::default();
    base(&mut r);
    refuse(r.add(
        "blocks.0.attn.wq.weight_scale",
        "F8_E4M3",
        &[256, 8],
        blocked.clone(),
    ));
    let mut r = Raw::default();
    base(&mut r);
    refuse(
        r.add(
            "blocks.0.attn.wq.weight_scale",
            "F8_E4M3",
            &[n, 6],
            vec![56; n * 6],
        )
        .add(
            "blocks.0.attn.wq.weight_scale_2",
            "F32",
            &[],
            global.to_le_bytes().to_vec(),
        ),
    );
    let mut r = Raw::default();
    base(&mut r);
    refuse(
        r.add(
            "blocks.0.attn.wq.weight_scale",
            "F8_E4M3",
            &[256, 8],
            blocked.clone(),
        )
        .add(
            "blocks.0.attn.wq.weight_scale_2",
            "F32",
            &[],
            global.to_le_bytes().to_vec(),
        )
        .f32("blocks.0.attn.wq.pre_quant_scale", &randn(&[k], 13)),
    );
}
