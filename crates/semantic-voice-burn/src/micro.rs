//! Micro-benchmarks of the 1-row product, for the evaluation (not API).

use std::time::Instant;

use burn::tensor::{Device, Distribution, Tensor};

use crate::kernels::{self, LinearWeight};

/// Seconds of CPU time (all threads) of the process.
fn cpu_seconds() -> f64 {
    let t = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let fields: Vec<&str> = t
        .rsplit(')')
        .next()
        .unwrap_or("")
        .split_whitespace()
        .collect();
    let ticks: f64 = fields.get(11).and_then(|v| v.parse().ok()).unwrap_or(0.0)
        + fields.get(12).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    ticks / 100.0
}

/// `[1, k] · [n, k]ᵀ` on flex, per call: (name, wall µs, CPU µs) for burn's f32 matmul, the
/// f32 kernel, burn's own quantized matmul, and the int8 kernel.
pub fn one_row_products(n: usize, k: usize, iters: usize) -> Vec<(&'static str, f64, f64)> {
    let device = Device::flex();
    let w = Tensor::<2>::random([n, k], Distribution::Normal(0.0, 0.02), &device);
    let x = Tensor::<3>::random([1, 1, k], Distribution::Normal(0.0, 1.0), &device);
    let q = crate::nn::quantize_q8(w.clone());
    let wt = Tensor::<2>::from_data(w.clone().transpose().into_data(), &device);
    let mut out = Vec::new();
    let mut bench = |name, f: &mut dyn FnMut()| {
        for _ in 0..3 {
            f();
        }
        let (t, c) = (Instant::now(), cpu_seconds());
        for _ in 0..iters {
            f();
        }
        out.push((
            name,
            t.elapsed().as_secs_f64() * 1e6 / iters as f64,
            (cpu_seconds() - c) * 1e6 / iters as f64,
        ));
    };
    bench("burn f32 matmul ([k, n] contiguous)", &mut || {
        let y = x.clone().matmul(wt.clone().unsqueeze());
        let _ = kernels::host(y);
    });
    let dense = LinearWeight::Dense(w.clone());
    bench("f32 kernel", &mut || {
        let _ = kernels::host(kernels::linear(x.clone(), &dense, None));
    });
    bench("burn quantized matmul (flex)", &mut || {
        let y = x.clone().matmul(q.clone().transpose().unsqueeze());
        let _ = kernels::host(y);
    });
    let quantized = LinearWeight::quantized(q.clone());
    bench("int8 kernel on burn's quantized tensor", &mut || {
        let _ = kernels::host(kernels::linear(x.clone(), &quantized, None));
    });
    out
}
