//! The MOSS-Image DiT against the official `MOSSImageTransformer`, on tiny random weights
//! (`data/moss_tiny_ref.py`): the velocity at three sigmas with the official (separate q/k/v)
//! and the Comfy-Org (fused `proj.qkv`, prefixed) layouts, the MLP weight-slab tiling, the
//! guided pair with a skipped block in the negative branch, and two stacked unmerged LoRAs.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use semantic_image_local::lora::LoraSpec;
use semantic_image_local::moss::{LoraMode, MossDit, MossDitOptions};
use semantic_image_local::test_util::{SafetensorsWriter, TempDir, rel_l2, tempdir};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{Cond, DType, Denoiser, Device, Tensor};

const SIGMAS: [f64; 3] = [0.93, 0.5, 0.12];

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn fixture() -> Arc<SafetensorsWeights> {
    Arc::new(SafetensorsWeights::open(data("moss_tiny_ref.safetensors")).unwrap())
}

fn r(src: &SafetensorsWeights, name: &str) -> Tensor {
    src.tensor_as(&format!("ref.{name}"), DType::F32, &Device::Cpu)
        .unwrap()
}

fn cond(src: &SafetensorsWeights, name: &str) -> Cond {
    Cond {
        context: r(src, name),
    }
}

/// The model tensors of the fixture (no `ref.`/`lora*.` entries).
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
            let t = src.tensor(&n, &Device::Cpu).unwrap();
            (n, t)
        })
        .collect()
}

/// The fixture repacked like the Comfy-Org files (fused `proj.qkv`), with a name prefix.
fn write_fused(src: &SafetensorsWeights, path: &Path, prefix: &str) {
    let tensors = model_tensors(src);
    let get = |n: &str| tensors.iter().find(|(k, _)| k == n).unwrap().1.clone();
    let mut w = SafetensorsWriter::new();
    for (name, t) in &tensors {
        if let Some(stem) = name.strip_suffix(".proj.q.weight") {
            let qkv = Tensor::cat(
                &[
                    t.clone(),
                    get(&format!("{stem}.proj.k.weight")),
                    get(&format!("{stem}.proj.v.weight")),
                ],
                0,
            )
            .unwrap();
            w.tensor(&format!("{prefix}{stem}.proj.qkv.weight"), qkv);
        } else if !name.ends_with(".proj.k.weight") && !name.ends_with(".proj.v.weight") {
            w.tensor(&format!("{prefix}{name}"), t.clone());
        }
    }
    w.write(path).unwrap();
}

/// The fixture's LoRAs as files: (kohya, PEFT) with their strengths.
fn write_loras(src: &SafetensorsWeights, dir: &TempDir) -> Vec<LoraSpec> {
    let strengths: Vec<f32> = r(src, "lora_strengths").to_vec1().unwrap();
    ["lora1.", "lora2."]
        .iter()
        .zip(strengths)
        .map(|(tag, s)| {
            let mut w = SafetensorsWriter::new();
            for m in src.list() {
                if let Some(key) = m.name.strip_prefix(tag) {
                    w.tensor(key, src.tensor(&m.name, &Device::Cpu).unwrap());
                }
            }
            let path = dir.path().join(format!("{}safetensors", tag));
            w.write(&path).unwrap();
            LoraSpec::new(path, s)
        })
        .collect()
}

fn check_steps(dit: &mut MossDit, src: &SafetensorsWeights, tol: f32, what: &str) {
    dit.prepare(&cond(src, "context"), &SIGMAS).unwrap();
    let x = r(src, "x");
    for i in 0..SIGMAS.len() {
        let v = dit.velocity(&x, i).unwrap();
        let want = r(src, &format!("v{i}"));
        assert_eq!(v.dims(), want.dims());
        let err = rel_l2(&v, &want);
        println!("{what} step {i}: rel L2 {err:.1e}");
        assert!(err < tol, "{what} step {i}: rel L2 {err}");
    }
}

#[test]
fn tiny_dit_matches_official() {
    let src = fixture();
    let mut dit =
        MossDit::from_source(src.clone(), &[], &Device::Cpu, MossDitOptions::exact()).unwrap();
    let cfg = dit.config();
    assert_eq!(
        (
            cfg.dim,
            cfg.num_heads,
            cfg.head_dim,
            cfg.num_layers,
            cfg.ffn_dim
        ),
        (64, 2, 32, 3, 64)
    );
    assert!(!cfg.fused_qkv);
    check_steps(&mut dit, &src, 1e-5, "official layout");
}

#[test]
fn fused_qkv_prefixed_and_slabbed_mlp_match_official() {
    let src = fixture();
    let dir = tempdir().unwrap();
    let path = dir.path().join("fused.safetensors");
    write_fused(&src, &path, "model.diffusion_model.");
    let mut dit = MossDit::load(&path, &[], &Device::Cpu, MossDitOptions::exact()).unwrap();
    assert!(dit.config().fused_qkv);
    check_steps(&mut dit, &src, 1e-5, "fused qkv");

    // MLP tiled by weight slabs (dense weights) over several token passes.
    let opts = MossDitOptions {
        mlp_slabs: true,
        mlp_slab_rows: 24,
        mlp_chunk: 20,
        ..MossDitOptions::exact()
    };
    let mut dit = MossDit::load(&path, &[], &Device::Cpu, opts).unwrap();
    check_steps(&mut dit, &src, 1e-5, "slabbed mlp");
    let opts = MossDitOptions {
        mlp_chunk: 13,
        ..MossDitOptions::exact()
    };
    let mut dit = MossDit::load(&path, &[], &Device::Cpu, opts).unwrap();
    check_steps(&mut dit, &src, 1e-5, "chunked mlp");
}

#[test]
fn guided_pair_with_uncond_skip() {
    let src = fixture();
    let mut dit =
        MossDit::from_source(src.clone(), &[], &Device::Cpu, MossDitOptions::exact()).unwrap();
    assert!(dit.set_uncond_skip(Some((&[3], (0.0, 1.0)))).is_err());
    dit.set_uncond_skip(Some((&[1], (0.4, 0.6)))).unwrap();
    dit.prepare_guided(&cond(&src, "context"), &cond(&src, "neg_context"), &SIGMAS)
        .unwrap();
    let x = r(&src, "x");
    let v = dit.velocity(&x, 1).unwrap();
    assert!(rel_l2(&v, &r(&src, "v1")) < 1e-5);
    let u = dit.velocity_uncond(&x, 1).unwrap();
    let err = rel_l2(&u, &r(&src, "v_uncond_skip"));
    println!("uncond with block 1 skipped: rel L2 {err:.1e}");
    assert!(err < 1e-5, "uncond skip: {err}");

    // Outside the sigma range nothing is skipped; without skip the same holds.
    let u0 = dit.velocity_uncond(&x, 0).unwrap();
    dit.set_uncond_skip(None).unwrap();
    let u0_plain = dit.velocity_uncond(&x, 0).unwrap();
    assert_eq!(rel_l2(&u0, &u0_plain), 0.0);
    let u1_plain = dit.velocity_uncond(&x, 1).unwrap();
    assert!(rel_l2(&u1_plain, &r(&src, "v_uncond_skip")) > 1e-3);
    // velocity_uncond needs prepare_guided.
    dit.prepare(&cond(&src, "context"), &SIGMAS).unwrap();
    assert!(dit.velocity_uncond(&x, 0).is_err());
}

#[test]
fn stacked_loras_match_merged_weights() {
    let src = fixture();
    let dir = tempdir().unwrap();
    let loras = write_loras(&src, &dir);
    let fused = dir.path().join("fused.safetensors");
    write_fused(&src, &fused, "");
    let x = r(&src, "x");
    let want = r(&src, "v_lora");
    let slabbed = MossDitOptions {
        mlp_slabs: true,
        mlp_slab_rows: 24,
        mlp_chunk: 20,
        ..MossDitOptions::exact()
    };
    for (what, path, opts) in [
        ("separate qkv", None, MossDitOptions::exact()),
        ("fused qkv", Some(&fused), MossDitOptions::exact()),
        ("fused qkv, slabbed mlp", Some(&fused), slabbed),
    ]
    .into_iter()
    .flat_map(|c| [LoraMode::Side, LoraMode::Merge, LoraMode::MergeDense].map(move |m| (c, m)))
    .map(|((what, path, opts), lora)| {
        (
            format!("{what}, {lora:?}"),
            path,
            MossDitOptions { lora, ..opts },
        )
    }) {
        let mut dit = match path {
            None => MossDit::from_source(src.clone(), &loras, &Device::Cpu, opts),
            Some(p) => MossDit::load(p, &loras, &Device::Cpu, opts),
        }
        .unwrap();
        dit.prepare(&cond(&src, "context"), &SIGMAS).unwrap();
        let v = dit.velocity(&x, 0).unwrap();
        let err = rel_l2(&v, &want);
        println!("LoRAs, {what}: rel L2 {err:.1e}");
        assert!(err < 1e-5, "{what}: {err}");
    }

    // A LoRA matching nothing is an error.
    let none = dir.path().join("none.safetensors");
    let mut w = SafetensorsWriter::new();
    w.tensor(
        "diffusion_model.nothing.lora_down.weight",
        Tensor::zeros((2, 64), DType::F32, &Device::Cpu).unwrap(),
    )
    .tensor(
        "diffusion_model.nothing.lora_up.weight",
        Tensor::zeros((64, 2), DType::F32, &Device::Cpu).unwrap(),
    );
    w.write(&none).unwrap();
    let err = MossDit::from_source(
        src.clone(),
        &[LoraSpec::new(&none, 1.0)],
        &Device::Cpu,
        MossDitOptions::exact(),
    );
    assert!(err.is_err());
}

#[test]
fn timestep_embedding_layout() {
    let e = semantic_image_local::moss::dit::timestep_embedding(&[0.5], 8);
    // t = 500: [cos(500 f_i), sin(500 f_i)] with f_i = 10000^(-i/4).
    assert!((e[0] - 500f64.cos() as f32).abs() < 1e-6);
    assert!((e[4] - 500f64.sin() as f32).abs() < 1e-6);
    assert!((e[1] - (500.0 * 0.1f64).cos() as f32).abs() < 1e-6);
}

/// LoRAs merged into Q8_0 and Q4_0 weights (dequantize, add, requantize) against the side path
/// on the same weights and against the official merged model.
#[test]
fn merged_loras_on_quantized_weights_match_side_path() {
    use candle_core::quantized::GgmlDType;
    use semantic_image_local::convert::{ConvertCache, ConvertOptions, resolve_diffusion_model};
    let src = fixture();
    let dir = tempdir().unwrap();
    let loras = write_loras(&src, &dir);
    let fused = dir.path().join("fused.safetensors");
    write_fused(&src, &fused, "");
    let x = r(&src, "x");
    let want = r(&src, "v_lora");
    for (q, tol_side, tol_ref) in [(GgmlDType::Q8_0, 5e-3, 1e-2), (GgmlDType::Q4_0, 1e-1, 2e-1)] {
        let g = resolve_diffusion_model(
            &fused,
            &ConvertOptions {
                quant: Some(q),
                cache: ConvertCache::Off,
            },
        )
        .unwrap();
        let run = |lora: LoraMode| {
            let opts = MossDitOptions {
                lora,
                ..MossDitOptions::exact()
            };
            let mut dit = MossDit::load(g.path(), &loras, &Device::Cpu, opts).unwrap();
            dit.prepare(&cond(&src, "context"), &SIGMAS).unwrap();
            dit.velocity(&x, 0).unwrap()
        };
        let (side, merged) = (run(LoraMode::Side), run(LoraMode::Merge));
        let (e_sm, e_side, e_merged) = (
            rel_l2(&merged, &side),
            rel_l2(&side, &want),
            rel_l2(&merged, &want),
        );
        println!(
            "{q:?}: merged vs side {e_sm:.1e}; vs official merged: side {e_side:.1e}, merged {e_merged:.1e}"
        );
        assert!(e_sm < tol_side, "{q:?} merged vs side: {e_sm}");
        assert!(e_merged < tol_ref, "{q:?} merged vs official: {e_merged}");
    }
}

/// Q8_0 and Q4_0 weights unpacked to f16 on Metal against candle's dequantization, through
/// [`DitLinear`]'s forward and slabs.
#[cfg(feature = "metal")]
#[test]
fn q8_0_and_q4_0_f16_unpack_match_dequantize() {
    use candle_core::quantized::GgmlDType;
    use semantic_image_local::dit::load::{DitLinear, linear_rows};
    use semantic_image_local::test_util::{GgufWriter, randn};
    use semantic_image_local::weights::GgufWeights;
    let metal = Device::new_metal(0).unwrap();
    let dir = tempdir().unwrap();
    for q in [GgmlDType::Q8_0, GgmlDType::Q4_0] {
        let path = dir.path().join("w.gguf");
        let w = randn(&[96, 256], 1);
        let w2 = randn(&[32, 256], 2);
        let mut g = GgufWriter::new();
        g.tensor("a.weight", &w, q).unwrap();
        g.tensor("b.weight", &w2, q).unwrap();
        g.write(&path).unwrap();
        let src = GgufWeights::open(&path).unwrap();
        let dense = Tensor::cat(
            &[
                src.tensor("a.weight", &Device::Cpu).unwrap(),
                src.tensor("b.weight", &Device::Cpu).unwrap(),
            ],
            0,
        )
        .unwrap();
        let lin = linear_rows(&src, &["a", "b"], None, true, &metal).unwrap();
        match q {
            GgmlDType::Q8_0 => assert!(matches!(lin, DitLinear::Q8F16 { .. })),
            _ => assert!(matches!(lin, DitLinear::Q4F16 { .. })),
        }
        let slab = lin
            .weight_slab(90, 20)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let err = rel_l2(&slab, &dense.narrow(0, 90, 20).unwrap());
        assert!(err < 1e-3, "{q:?} slab: {err}");
        let x = randn(&[1, 7, 256], 3);
        let y = lin
            .forward(&x.to_device(&metal).unwrap())
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let want = x.broadcast_matmul(&dense.t().unwrap()).unwrap();
        let err = rel_l2(&y, &want);
        println!("{q:?} f16 unpack GEMM vs dequantized: {err:.1e}");
        assert!(err < 2e-3, "{q:?}: {err}");
    }
}

/// The tiny model on Metal against the official outputs: exact options (f32, the fused f32
/// kernels), the default fast path (f16 GEMM and attention, f16 LoRA side paths) and a Q8_0
/// GGUF through the f16-unpack GEMMs, with and without LoRAs, cond and uncond.
#[cfg(feature = "metal")]
#[test]
fn tiny_dit_metal_matches_official() {
    use semantic_image_local::convert::{ConvertCache, ConvertOptions, resolve_diffusion_model};
    let metal = Device::new_metal(0).unwrap();
    let src = fixture();
    let dir = tempdir().unwrap();
    let loras = write_loras(&src, &dir);
    let fused = dir.path().join("fused.safetensors");
    write_fused(&src, &fused, "");
    let q8 = resolve_diffusion_model(
        &fused,
        &ConvertOptions {
            quant: None,
            cache: ConvertCache::Off,
        },
    )
    .unwrap();
    let x = r(&src, "x").to_device(&metal).unwrap();
    let fast = MossDitOptions {
        mlp_slab_rows: 24,
        mlp_chunk: 20,
        // The tiny random weights have qk-norm products up to ~4; force f16 attention.
        attn_f16_max_qk: 1e3,
        ..MossDitOptions::for_device(&metal)
    };
    for (what, path, opts, tol) in [
        ("exact", &fused, MossDitOptions::exact(), 1e-4),
        ("f16", &fused, fast, 1e-2),
        ("q8_0 f16", &q8.path().to_path_buf(), fast, 2e-2),
    ] {
        for (with_lora, mode) in [
            (false, LoraMode::Auto),
            (true, LoraMode::Side),
            (true, LoraMode::Merge),
            (true, LoraMode::MergeDense),
        ] {
            let l: &[LoraSpec] = if with_lora { &loras } else { &[] };
            let opts = MossDitOptions { lora: mode, ..opts };
            let mut dit = MossDit::load(path, l, &metal, opts).unwrap();
            dit.set_uncond_skip(Some((&[1], (0.4, 0.6)))).unwrap();
            dit.prepare_guided(&cond(&src, "context"), &cond(&src, "neg_context"), &SIGMAS)
                .unwrap();
            let v = dit
                .velocity(&x, 0)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            let want = r(&src, if with_lora { "v_lora" } else { "v0" });
            let err = rel_l2(&v, &want);
            println!("metal {what}, lora {with_lora} {mode:?}: rel L2 {err:.1e}");
            assert!(err < tol, "{what} lora {with_lora} {mode:?}: {err}");
            if !with_lora {
                let u = dit
                    .velocity_uncond(&x, 1)
                    .unwrap()
                    .to_device(&Device::Cpu)
                    .unwrap();
                let err = rel_l2(&u, &r(&src, "v_uncond_skip"));
                println!("metal {what} uncond skip: rel L2 {err:.1e}");
                assert!(err < tol, "{what} uncond: {err}");
            }
        }
    }
}

/// The in-place merge kernels (dithered requantization) against their CPU twin
/// `moss::merge::merged_blocks`, on a view with a start offset (rows before it untouched).
/// Identical but for rare float ties.
#[cfg(feature = "metal")]
#[test]
fn merge_kernels_match_cpu_requantization() {
    use candle_core::quantized::{GgmlDType, QTensor};
    use semantic_image_local::moss::merge::merged_blocks;
    use semantic_image_local::test_util::randn;
    let metal = Device::new_metal(0).unwrap();
    let (n, k) = (48, 256);
    for (q, q8) in [(GgmlDType::Q8_0, true), (GgmlDType::Q4_0, false)] {
        let w = QTensor::quantize(&randn(&[n, k], 1), q).unwrap();
        let delta = (randn(&[n, k], 2) * 0.01)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let bytes = w.data().unwrap().to_vec();
        let raw = Tensor::from_vec(bytes.clone(), bytes.len(), &metal).unwrap();
        let row_bytes = bytes.len() / n;
        let view = raw.narrow(0, 8 * row_bytes, (n - 8) * row_bytes).unwrap();
        let d = delta.narrow(0, 8, n - 8).unwrap();
        let first = (8 * k / 32) as u32;
        semantic_image_local::moss::metal::merge_quant(
            &view,
            &d.to_device(&metal).unwrap(),
            q8,
            first,
        )
        .unwrap();
        let got: Vec<u8> = raw.to_device(&Device::Cpu).unwrap().to_vec1().unwrap();
        let want = merged_blocks(&bytes[8 * row_bytes..], &d, q8, first).unwrap();
        assert_eq!(
            got[..8 * row_bytes],
            bytes[..8 * row_bytes],
            "{q:?}: rows before"
        );
        let got = &got[8 * row_bytes..];
        let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        println!(
            "{q:?} merge kernel: {same} of {} bytes as the CPU",
            want.len()
        );
        assert!(same as f64 > 0.999 * want.len() as f64, "{q:?}: {same}");
    }
}
