//! LoRA merge vs side path at the real MOSS-Image layer shapes (one block: dim 3072, ffn 8192,
//! fused `proj.qkv`, Q8_0), with a rank-128 kohya LoRA on separate q/k/v/o/ffn_up_gate/ffn_down
//! whose update is 0.5% of the weights (about a quarter of a Q8_0 step: small, like a distilled
//! LoRA's per-weight update on trained weights with outlier-heavy blocks).
//!
//! Per linear (q, k, v rows of qkv, o, ffn_up_gate, ffn_down) it reports:
//! - side: the output `x (W + dW)^T` of the base linear plus its side path against the exact
//!   one, relative to the LoRA's effect `x dW^T`;
//! - merge: the merged weight against `W + dW` relative to `|dW|`, and the fraction of `dW`
//!   the merge retains (`<W' - W, dW> / |dW|^2`, 1 when unbiased).
//!
//! `cargo test --release -p semantic-image-local --test moss_merge -- --nocapture` (Linux CPU);
//! with `--features metal` the Metal variant runs the real Metal settings (f16-unpacked Q8_0,
//! slab-interleaved `ffn_up_gate`).

use std::path::Path;

use candle_core::quantized::GgmlDType;
use semantic_image_core::config::moss::MossConfig;
use semantic_image_local::dit::load::{DitLinear, linear_rows, slab_rows};
use semantic_image_local::lora::LoraSpec;
use semantic_image_local::moss::lora::{MossLoras, SideLinear};
use semantic_image_local::moss::merge::{MergeTo, merge};
use semantic_image_local::test_util::{GgufWriter, SafetensorsWriter, randn, tempdir};
use semantic_image_local::weights::{GgufWeights, Linear};
use semantic_image_local::{DType, Device, Tensor};

const D: usize = 3072;
const F: usize = 8192;
const R: usize = 128;
/// `|dW| / |W|`.
const REL: f64 = 0.005;

fn cfg() -> MossConfig {
    MossConfig {
        dim: D,
        ffn_dim: F,
        num_heads: D / 128,
        head_dim: 128,
        num_layers: 1,
        text_dim: 4096,
        text_blocks: 0,
        freq_dim: 256,
        latent_channels: 128,
        rope_base: 10000.0,
        eps: 1e-6,
        fused_qkv: true,
    }
}

/// The block's weights (Q8_0 GGUF) and a LoRA on separate q/k/v/o/ffn targets.
fn write_files(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let gguf = dir.join("block.gguf");
    let mut g = GgufWriter::new();
    for (i, (name, n, k)) in [
        ("qkv", 3 * D, D),
        ("o", D, D),
        ("ffn_up_gate", 2 * F, D),
        ("ffn_down", D, F),
    ]
    .into_iter()
    .enumerate()
    {
        let w = (randn(&[n, k], 10 + i as u64) / (k as f64).sqrt()).unwrap();
        g.tensor(&format!("layers.0.proj.{name}.weight"), &w, GgmlDType::Q8_0)
            .unwrap();
    }
    g.write(&gguf).unwrap();
    let lora = dir.join("lora.safetensors");
    let mut l = SafetensorsWriter::new();
    for (i, (name, n, k)) in [
        ("q", D, D),
        ("k", D, D),
        ("v", D, D),
        ("o", D, D),
        ("ffn_up_gate", 2 * F, D),
        ("ffn_down", D, F),
    ]
    .into_iter()
    .enumerate()
    {
        let p = format!("diffusion_model.layers.0.proj.{name}");
        // dW = alpha / R * B A with A, B ~ N(0, 1): std REL / sqrt(k), like W's REL.
        let alpha = (REL * (R as f64).sqrt() / (k as f64).sqrt()) as f32;
        l.tensor(
            &format!("{p}.lora_down.weight"),
            randn(&[R, k], 100 + i as u64),
        )
        .tensor(
            &format!("{p}.lora_up.weight"),
            randn(&[n, R], 200 + i as u64),
        )
        .tensor(
            &format!("{p}.alpha"),
            Tensor::new(alpha, &Device::Cpu).unwrap(),
        );
    }
    l.write(&lora).unwrap();
    (gguf, lora)
}

/// The f32 weight `[n, k]` of a linear, in its stored row order, on the CPU.
fn weight(l: &DitLinear) -> Tensor {
    let w = match l {
        DitLinear::Candle(Linear::Dense(w, _)) => w.clone(),
        DitLinear::Candle(Linear::Quant(q, _)) => match q {
            candle_core::quantized::QMatMul::QTensor(t) => t.dequantize(&Device::Cpu).unwrap(),
            candle_core::quantized::QMatMul::Tensor(t)
            | candle_core::quantized::QMatMul::TensorF16(t) => t.clone(),
        },
        _ => {
            let (n, _) = l.dims().unwrap();
            l.weight_slab(0, n).unwrap()
        }
    };
    w.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
}

fn norm(t: &Tensor) -> f64 {
    t.sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap() as f64
}

/// `(stored weight name, LoRA parts, reported row ranges)`.
type Case = (
    &'static str,
    Vec<(String, usize)>,
    Vec<(&'static str, usize, usize)>,
);

fn cases() -> Vec<Case> {
    let p = |n: &str| format!("layers.0.proj.{n}");
    vec![
        (
            "qkv",
            vec![(p("q"), 0), (p("k"), D), (p("v"), 2 * D), (p("qkv"), 0)],
            vec![("q", 0, D), ("k", D, D), ("v", 2 * D, D)],
        ),
        ("o", vec![(p("o"), 0)], vec![("o", 0, D)]),
        (
            "ffn_up_gate",
            vec![(p("ffn_up_gate"), 0)],
            vec![("up_gate", 0, 2 * F)],
        ),
        ("ffn_down", vec![(p("ffn_down"), 0)], vec![("down", 0, D)]),
    ]
}

/// The slab interleave of `ffn_up_gate` the model uses on Metal.
fn slab_perm() -> Vec<usize> {
    let s = (slab_rows(D) / 2).clamp(1, F);
    (0..F)
        .step_by(s)
        .flat_map(|j| {
            let rows = s.min(F - j);
            (j..j + rows).chain(F + j..F + j + rows)
        })
        .collect()
}

/// Per-linear results: `(name, side output error, merged weight error, retained fraction)`,
/// all relative to the LoRA's effect.
fn run(device: &Device, gemm_f16: bool, dtype: DType, to: MergeTo) -> Vec<(String, f64, f64, f64)> {
    let dir = tempdir().unwrap();
    let (gguf, lora) = write_files(dir.path());
    let src = GgufWeights::open(&gguf).unwrap();
    let loras = MossLoras::load(&[LoraSpec::new(&lora, 1.0)], &cfg()).unwrap();
    let x = randn(&[64, D], 7);
    let xf = randn(&[64, F], 8);
    let mut out = Vec::new();
    for (name, parts, report) in cases() {
        let wname = format!("layers.0.proj.{name}");
        let parts_ref: Vec<(&str, usize)> = parts.iter().map(|(t, s)| (t.as_str(), *s)).collect();
        let side_of = |dt: DType, dev: &Device| -> SideLinear {
            loras.side(&parts_ref, dt, dev).unwrap().unwrap()
        };
        // Exact: the stored base weight plus the f32 update.
        let base = linear_rows(&src, &[&wname], None, false, &Device::Cpu).unwrap();
        let w0 = weight(&base);
        let (n, k) = w0.dims2().unwrap();
        let dw = side_of(DType::F32, &Device::Cpu)
            .weight_delta(0, n)
            .unwrap()
            .unwrap();
        let x = if k == D { &x } else { &xf };

        // The side path on the device, on top of the exact base output (the base GEMM's own
        // rounding, e.g. the CPU's Q8_0 activations, would swamp the small update).
        let side = side_of(dtype, device);
        let xd = x.to_device(device).unwrap().to_dtype(dtype).unwrap();
        let zero = Tensor::zeros((x.dim(0).unwrap(), n), dtype, device).unwrap();
        let s_out = side.add(&xd, zero).unwrap();
        let y0 = x.matmul(&w0.t().unwrap()).unwrap();
        let y = (y0
            + s_out
                .to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap())
        .unwrap();
        let y_ref = x.matmul(&(&w0 + &dw).unwrap().t().unwrap()).unwrap();
        let effect = x.matmul(&dw.t().unwrap()).unwrap();

        // Merge, in the stored row order the model uses (slab interleave on Metal).
        let perm = (name == "ffn_up_gate").then(slab_perm);
        let lin = linear_rows(&src, &[&wname], perm.as_deref(), gemm_f16, device).unwrap();
        let merged = merge(lin, &side, perm.as_deref(), to).unwrap();
        let mut wm = weight(&merged);
        if let Some(p) = &perm {
            let mut inv = vec![0u32; p.len()];
            for (i, &o) in p.iter().enumerate() {
                inv[o] = i as u32;
            }
            wm = wm
                .index_select(&Tensor::new(inv, &Device::Cpu).unwrap(), 0)
                .unwrap();
        }
        for (label, start, rows) in report {
            let rs = |t: &Tensor| t.narrow(1, start, rows).unwrap();
            let e_side = (norm(&(rs(&y) - rs(&y_ref)).unwrap()) / norm(&rs(&effect))).sqrt();
            let d = dw.narrow(0, start, rows).unwrap();
            let got =
                (wm.narrow(0, start, rows).unwrap() - w0.narrow(0, start, rows).unwrap()).unwrap();
            let e_merge = (norm(&(&got - &d).unwrap()) / norm(&d)).sqrt();
            let retained = (&got * &d)
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap() as f64
                / norm(&d);
            println!(
                "{label:>8}: side output error {e_side:.3}, merged weight error {e_merge:.3}, \
                 update retained {retained:.3}  (relative to the LoRA's effect)"
            );
            out.push((label.to_string(), e_side, e_merge, retained));
        }
    }
    out
}

fn check(results: &[(String, f64, f64, f64)], side_tol: f64, merge_tol: f64) {
    for (name, e_side, e_merge, retained) in results {
        assert!(*e_side < side_tol, "{name}: side error {e_side}");
        assert!(
            *e_merge < merge_tol,
            "{name}: merged weight error {e_merge}"
        );
        assert!(
            (retained - 1.0).abs() < 0.05,
            "{name}: the merge retains {retained} of the update"
        );
    }
}

#[test]
fn real_shape_merge_matches_side_cpu() {
    println!("CPU, Q8_0, requantized merge:");
    let r = run(&Device::Cpu, false, DType::F32, MergeTo::Stored);
    // A requantized merge adds one Q8_0 rounding of (unbiased) noise: ~1.4 |dW| at 0.5% of W.
    // Nearest rounding, the bug this guards against, retains only ~0.63 of the update here.
    check(&r, 1e-3, 1.6);
    println!("CPU, Q8_0, dense merge:");
    let r = run(&Device::Cpu, false, DType::F32, MergeTo::Dense);
    check(&r, 1e-3, 1e-4);
}

/// The decisive Mac check of the merge at real shapes with the Metal settings.
#[cfg(feature = "metal")]
#[test]
fn real_shape_merge_matches_side_metal() {
    let metal = Device::new_metal(0).unwrap();
    println!("Metal, Q8_0 f16-unpacked, requantized merge:");
    let r = run(&metal, true, DType::F16, MergeTo::Stored);
    check(&r, 5e-2, 1.6);
    println!("Metal, Q8_0 f16-unpacked, dense f16 merge:");
    let r = run(&metal, true, DType::F16, MergeTo::Dense);
    // f16 rounding of W: ~0.05 |dW| at 0.5% of W.
    check(&r, 5e-2, 0.1);
}
