//! Krea 2 DiT parity with the ComfyUI fixture `dit.safetensors` (`scripts/reference/image`).
//!
//! ```text
//! PARITY_FIXTURES=~/semantic-ref/fixtures KREA2_DIT=.../model.gguf PARITY_DEVICE=metal \
//!   cargo test -p semantic-image-local --release --features metal --test parity_dit -- --ignored --nocapture
//! ```
//!
//! - `PARITY_DEVICE`: `cpu` (default) or `metal`.
//! - `PARITY_DIT_CONFIGS`: comma-separated subset of `q4-f32,q4f16-f32,q4f16-f16` (Metal
//!   default: all three; CPU: `q4-f32`). Also: `chunks` (token-chunked MLP), and the
//!   diagnostics `attn32`, `attn16`.
//! - `PARITY_DIT_FULL=0`: only the 2-block variant.
//!
//! The fixture is one forward at 256² (21 text + 256 image tokens, σ = 0.7) in f32 on the CPU
//! with ComfyUI-GGUF's dequantized Q4_0 weights (f16-rounded scales).

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use semantic_image_local::dit::ops::Tuning;
use semantic_image_local::dit::{Krea2Dit, Krea2Options};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{Cond, DeviceKind};

fn fixtures() -> PathBuf {
    PathBuf::from(std::env::var("PARITY_FIXTURES").expect("PARITY_FIXTURES"))
}

fn device() -> Device {
    let kind: DeviceKind = std::env::var("PARITY_DEVICE")
        .unwrap_or_else(|_| "cpu".into())
        .parse()
        .unwrap();
    kind.device().unwrap()
}

fn f64_flat(t: &Tensor) -> Tensor {
    t.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
}

fn rel_l2(a: &Tensor, b: &Tensor) -> f64 {
    let (a, b) = (f64_flat(a), f64_flat(b));
    let d = (&a - &b).unwrap().sqr().unwrap().sum_all().unwrap();
    let n = b.sqr().unwrap().sum_all().unwrap();
    (d.to_scalar::<f64>().unwrap() / n.to_scalar::<f64>().unwrap()).sqrt()
}

fn max_abs(t: &Tensor) -> f64 {
    f64_flat(t)
        .abs()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f64>()
        .unwrap()
}

fn configs(dev: &Device) -> Vec<(&'static str, Krea2Options)> {
    let q4 = Tuning {
        gemm_f16: false,
        attn_f16: false,
        ..Tuning::default()
    };
    let fast = Tuning {
        gemm_f16: true,
        attn_f16: true,
        attn_f16_max_qk: 16.0,
        ..Tuning::default()
    };
    let all = [
        ("q4-f32", DType::F32, q4),
        ("q4f16-f32", DType::F32, fast),
        ("q4f16-f16", DType::F16, fast),
        // The token-chunked MLP the slab tiling replaced (same arithmetic).
        (
            "chunks",
            DType::F32,
            Tuning {
                mlp_slabs: false,
                mlp_chunk: 512,
                ..fast
            },
        ),
        // Diagnostics: attention all f32 / all f16.
        (
            "attn32",
            DType::F32,
            Tuning {
                attn_f16: false,
                ..fast
            },
        ),
        (
            "attn16",
            DType::F32,
            Tuning {
                attn_f16_max_qk: f32::INFINITY,
                ..fast
            },
        ),
    ];
    let wanted = std::env::var("PARITY_DIT_CONFIGS").unwrap_or_else(|_| {
        match dev.is_metal() {
            true => "q4-f32,q4f16-f32,q4f16-f16",
            false => "q4-f32",
        }
        .into()
    });
    all.into_iter()
        .filter(|(n, ..)| wanted.split(',').any(|w| w == *n))
        .map(|(n, dtype, tuning)| {
            (
                n,
                Krea2Options {
                    dtype,
                    tuning,
                    ..Default::default()
                },
            )
        })
        .collect()
}

/// Our tap vs the fixture entry; `last` keeps only the image tokens on our side.
fn reference(fx: &SafetensorsWeights, name: &str, prefix: &str) -> Option<Tensor> {
    let key = format!("{prefix}{name}");
    if !fx.contains(&key) {
        return None;
    }
    let t = fx.tensor(&key, &Device::Cpu).unwrap();
    Some(match name {
        "last" => {
            let txt = t.dim(1).unwrap() - 256;
            t.narrow(1, txt, 256).unwrap()
        }
        _ => t,
    })
}

fn run(
    name: &str,
    opts: Krea2Options,
    fx: &SafetensorsWeights,
    prefix: &str,
    max_layers: Option<usize>,
) -> Vec<(String, f64)> {
    let dev = device();
    let path = std::env::var("KREA2_DIT").expect("KREA2_DIT");
    let t0 = Instant::now();
    let mut dit = Krea2Dit::load(&path, &dev, Krea2Options { max_layers, ..opts }).unwrap();
    let load = t0.elapsed();
    let x = fx.tensor("x", &Device::Cpu).unwrap();
    let sigma = fx
        .tensor("sigma", &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f64>()
        .unwrap()[0];
    let cond = Cond {
        context: fx.tensor("context_in", &Device::Cpu).unwrap(),
    };
    dit.record_taps(true);
    let t1 = Instant::now();
    let out = dit.forward(&x, sigma, &cond).unwrap();
    dev.synchronize().unwrap();
    let fwd = t1.elapsed();
    let taps = dit.take_taps();
    drop(dit);
    dev.synchronize().unwrap();
    if dev.is_metal() {
        // macOS returns freed Metal memory to the system a few seconds after the buffers
        // are released; loading the next 7 GB model at once can hit a GPU OOM on 16 GB.
        std::thread::sleep(std::time::Duration::from_secs(8));
    }
    println!(
        "{name}{}: load {:.1} s, prepare+forward {:.2} s",
        if prefix.is_empty() { "" } else { " (2 blocks)" },
        load.as_secs_f64(),
        fwd.as_secs_f64()
    );
    let mut errs = Vec::new();
    for (tap, t) in taps.iter().chain([&("out".to_string(), out)]) {
        let Some(r) = reference(fx, tap, prefix) else {
            continue;
        };
        if errs.iter().any(|(n, _): &(String, f64)| n == tap) {
            continue;
        }
        let e = rel_l2(t, &r);
        println!(
            "  {tap:<22} rel_l2 {e:.2e}   max|ours| {:.3e}  max|ref| {:.3e}",
            max_abs(t),
            max_abs(&r)
        );
        errs.push((tap.clone(), e));
    }
    errs
}

#[test]
#[ignore = "needs PARITY_FIXTURES and KREA2_DIT"]
fn dit_matches_comfy() {
    let fx = SafetensorsWeights::open(fixtures().join("dit.safetensors")).unwrap();
    for (name, opts) in configs(&device()) {
        // The sliced 2-block variant first (cheap), then the full model.
        let l2 = run(name, opts.clone(), &fx, "l2.", Some(2));
        if std::env::var("PARITY_DIT_FULL").is_ok_and(|v| v == "0") {
            continue;
        }
        let full = run(name, opts, &fx, "", None);
        let get = |errs: &[(String, f64)], n: &str| {
            errs.iter()
                .find(|(k, _)| k == n)
                .unwrap_or_else(|| panic!("tap {n} missing"))
                .1
        };
        // Q4_0 dequant differs from ComfyUI-GGUF only by f16 scale rounding; f16 paths add
        // f16 rounding of the GEMM outputs/activations.
        let tol = match name {
            "q4-f32" => 1e-3,
            "attn16" => 1.0,
            "attn32" | "chunks" => 5e-3,
            _ => 5e-3,
        };
        for n in ["context", "t", "tvec", "img_in"] {
            assert!(get(&full, n) < 5e-3, "{name} {n}: {}", get(&full, n));
        }
        assert!(get(&l2, "out") < tol, "{name} l2.out: {}", get(&l2, "out"));
        assert!(get(&full, "out") < tol, "{name} out: {}", get(&full, "out"));
    }
}
