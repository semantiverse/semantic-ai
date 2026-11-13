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

/// The 1-row product on any device: (name, wall µs, CPU µs), each synchronized by reading
/// the result back.
pub fn one_row_products_on(
    device: &Device,
    n: usize,
    k: usize,
    iters: usize,
) -> Vec<(&'static str, f64, f64)> {
    let w = Tensor::<2>::random([n, k], Distribution::Normal(0.0, 0.02), device);
    let x = Tensor::<2>::random([1, k], Distribution::Normal(0.0, 1.0), device);
    let wt = Tensor::<2>::from_data(w.clone().transpose().into_data(), device);
    let q = crate::nn::quantize_q8(w.clone());
    let qt = wt.clone().quantize_dynamic(&crate::nn::q8_scheme());
    let mut out = Vec::new();
    let mut bench = |name, f: &mut dyn FnMut() -> Tensor<2>| {
        for _ in 0..3 {
            kernels::host(f());
        }
        let (t, c) = (Instant::now(), cpu_seconds());
        for _ in 0..iters {
            kernels::host(f());
        }
        out.push((
            name,
            t.elapsed().as_secs_f64() * 1e6 / iters as f64,
            (cpu_seconds() - c) * 1e6 / iters as f64,
        ));
    };
    bench("f32 x · wᵀ (transposed view)", &mut || {
        x.clone().matmul(w.clone().transpose())
    });
    bench("f32 x · wt ([k, n] contiguous)", &mut || {
        x.clone().matmul(wt.clone())
    });
    bench("q8 x · qᵀ (blocks along k, transposed)", &mut || {
        x.clone().matmul(q.clone().transpose())
    });
    bench("q8 x · qt ([k, n], blocks along n)", &mut || {
        x.clone().matmul(qt.clone())
    });
    bench("read back only", &mut || x.clone());
    out
}

/// Per-op overhead: wall µs per op of a chain of `ops` small element-wise ops on `[1, 2048]`,
/// read back once, and of one tiny op read back each time (a synchronization).
pub fn op_overhead(device: &Device, ops: usize) -> (f64, f64, f64) {
    let x = Tensor::<2>::random([1, 2048], Distribution::Normal(0.0, 1.0), device);
    let chain = || {
        let mut y = x.clone();
        for _ in 0..ops {
            y = y.mul_scalar(1.0001);
        }
        kernels::host(y);
    };
    chain();
    let (t, c) = (Instant::now(), cpu_seconds());
    for _ in 0..5 {
        chain();
    }
    let per_op = t.elapsed().as_secs_f64() * 1e6 / (5 * ops) as f64;
    let per_op_cpu = (cpu_seconds() - c) * 1e6 / (5 * ops) as f64;
    let t = Instant::now();
    for _ in 0..100 {
        kernels::host(x.clone().mul_scalar(2.0));
    }
    let sync = t.elapsed().as_secs_f64() * 1e6 / 100.0;
    (per_op, per_op_cpu, sync)
}

/// Wall and CPU seconds of waiting for a long queue of GPU work (100 matmuls of 1024²), to see
/// whether waiting for the device spins.
pub fn wait_cost(device: &Device) -> (f64, f64) {
    let a = Tensor::<2>::random([1024, 1024], Distribution::Normal(0.0, 1.0), device);
    kernels::host(a.clone().matmul(a.clone()).narrow(0, 0, 1));
    let (t, c) = (Instant::now(), cpu_seconds());
    let mut y = a.clone();
    for _ in 0..100 {
        y = y.clone().matmul(a.clone()).mul_scalar(1e-3);
    }
    kernels::host(y.narrow(0, 0, 1));
    (t.elapsed().as_secs_f64(), cpu_seconds() - c)
}
