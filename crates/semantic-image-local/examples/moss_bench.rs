//! Step timing of the MOSS-Image DiT on a real (converted) GGUF, with random latents and a
//! random text context: ms per step and per block, without and with a LoRA.
//!
//! `cargo run --release --features metal --example moss_bench -- <dit.gguf> [size] [blocks] [lora.safetensors[@strength]] [text_len]`
//!
//! - `size`: `1024` (square) or `WxH` in pixels (default 1024); the latent is `size / 16`.
//! - `blocks`: how many of the blocks to load and run (default all); the per-step time for all
//!   blocks is extrapolated.
//! - `text_len`: prompt tokens (default 128).
//!
//! Environment overrides of [`MossDitOptions`]: `SEMANTIC_MOSS_ATTN_F16_MAX_QK=<x>`
//! (0: all attention f32), `SEMANTIC_MOSS_MLP_CHUNK=<tokens>`, `SEMANTIC_MOSS_MLP_SLABS=0|1`,
//! `SEMANTIC_MOSS_GEMM=f16|q` (f16-unpacked or candle's quantized GEMM),
//! `SEMANTIC_MOSS_LORA=auto|merge|dense|side` (LoRA merged into the weights at load,
//! requantized or as dense f16, or side paths; `both` runs merge and side, `all` all three).

use std::path::{Path, PathBuf};
use std::time::Instant;

use semantic_image_local::lora::LoraSpec;
use semantic_image_local::moss::{LoraMode, MossDit, MossDitOptions};
use semantic_image_local::test_util::randn;
use semantic_image_local::{Cond, Denoiser, Device, Result, Tensor};

fn options(device: &Device, blocks: Option<usize>) -> MossDitOptions {
    let var = |n: &str| std::env::var(n).ok();
    let mut o = MossDitOptions::for_device(device);
    o.max_layers = blocks;
    if let Some(v) = var("SEMANTIC_MOSS_ATTN_F16_MAX_QK").and_then(|v| v.parse().ok()) {
        o.attn_f16_max_qk = v;
    }
    if let Some(v) = var("SEMANTIC_MOSS_MLP_CHUNK").and_then(|v| v.parse().ok()) {
        o.mlp_chunk = v;
    }
    if let Some(v) = var("SEMANTIC_MOSS_MLP_SLABS") {
        o.mlp_slabs = v == "1";
    }
    if let Some(v) = var("SEMANTIC_MOSS_GEMM") {
        o.gemm_f16 = v != "q";
    }
    o.lora = lora_mode(var("SEMANTIC_MOSS_LORA").as_deref().unwrap_or("auto"));
    o
}

fn lora_mode(v: &str) -> LoraMode {
    match v {
        "merge" => LoraMode::Merge,
        "dense" => LoraMode::MergeDense,
        "side" => LoraMode::Side,
        _ => LoraMode::Auto,
    }
}

/// The Metal allocation and the process's peak resident size.
fn memory(device: &Device) -> String {
    #[allow(unused_mut)]
    let mut out = String::new();
    #[cfg(feature = "metal")]
    if let Device::Metal(m) = device {
        let gb = m.device().current_allocated_size() as f64 / 1e9;
        out = format!("metal allocated {gb:.2} GB, ");
    }
    let _ = device;
    // SAFETY: getrusage fills the struct it is given.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    // Bytes on macOS, KiB on Linux.
    let scale = if cfg!(target_os = "macos") { 1e9 } else { 1e6 };
    format!("{out}peak RSS {:.2} GB", ru.ru_maxrss as f64 / scale)
}

/// Loads the DiT and returns (seconds per step, blocks).
fn run(
    path: &Path,
    loras: &[LoraSpec],
    device: &Device,
    opts: MossDitOptions,
    (h, w, t): (usize, usize, usize),
) -> Result<(f64, usize)> {
    let t0 = Instant::now();
    let mut dit = MossDit::load(path, loras, device, opts)?;
    // The merge kernels run asynchronously: include them in the load time.
    device.synchronize()?;
    let blocks = dit.config().num_layers;
    println!(
        "  loaded {blocks} blocks in {:.2} s ({} with f32 attention), {}",
        t0.elapsed().as_secs_f64(),
        semantic_image_local::moss::dit::bench::f32_attention_blocks(&dit),
        memory(device)
    );
    let td = dit.config().text_dim;
    let cond = Cond {
        context: randn(&[1, t, td], 1),
    };
    let t0 = Instant::now();
    dit.prepare(&cond, &[0.9, 0.5])?;
    println!("  prepare {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let x = randn(&[1, 128, h, w], 2).to_device(device)?;
    let step = |i: usize| -> Result<Tensor> {
        let v = dit.velocity(&x, i)?;
        device.synchronize()?;
        Ok(v)
    };
    let t0 = Instant::now();
    step(0)?;
    println!("  first step {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let iters = 3;
    let t0 = Instant::now();
    for i in 0..iters {
        step(i % 2)?;
    }
    Ok((t0.elapsed().as_secs_f64() / iters as f64, blocks))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().map(PathBuf::from) else {
        eprintln!(
            "usage: moss_bench <dit.gguf> [size|WxH] [blocks] [lora.safetensors[@strength]] [text_len]"
        );
        std::process::exit(2);
    };
    let (wp, hp) = match args.get(1).map(String::as_str) {
        Some(s) if s.contains('x') => {
            let (w, h) = s.split_once('x').expect("checked");
            (w.parse().expect("width"), h.parse().expect("height"))
        }
        Some(s) => {
            let v: usize = s.parse().expect("size");
            (v, v)
        }
        None => (1024, 1024),
    };
    let blocks: Option<usize> = args.get(2).and_then(|b| b.parse().ok()).filter(|&b| b > 0);
    let lora = args.get(3).filter(|l| !l.is_empty() && *l != "-").map(|l| {
        match l
            .rsplit_once('@')
            .and_then(|(p, s)| Some((p, s.parse().ok()?)))
        {
            Some((p, s)) => LoraSpec::new(p, s),
            None => LoraSpec::new(l, 1.0),
        }
    });
    let t: usize = args.get(4).and_then(|t| t.parse().ok()).unwrap_or(128);
    #[cfg(feature = "metal")]
    let device = Device::new_metal(0)?;
    #[cfg(not(feature = "metal"))]
    let device = Device::Cpu;
    let (h, w) = (hp / 16, wp / 16);
    let opts = options(&device, blocks);
    println!(
        "MOSS DiT {}: {wp}x{hp} ({} image + {t} text tokens), {opts:?}",
        path.display(),
        h * w
    );
    const FULL: usize = 42;
    let report = |what: &str, s: f64, n: usize| {
        let per = s / n as f64;
        println!(
            "{what}: {:.0} ms per step of {n} blocks, {:.1} ms per block, ~{:.2} s per {FULL}-block step",
            s * 1e3,
            per * 1e3,
            per * FULL as f64
        );
        per
    };
    let (s, n) = run(&path, &[], &device, opts, (h, w, t))?;
    let base = report("base", s, n);
    if let Some(l) = lora {
        println!("with LoRA {}@{}", l.path.display(), l.strength);
        let modes = match std::env::var("SEMANTIC_MOSS_LORA").as_deref() {
            Ok("both") => vec![LoraMode::Merge, LoraMode::Side],
            Ok("all") => vec![LoraMode::Merge, LoraMode::MergeDense, LoraMode::Side],
            _ => vec![opts.lora],
        };
        for mode in modes {
            let o = MossDitOptions { lora: mode, ..opts };
            let (s, n) = run(&path, std::slice::from_ref(&l), &device, o, (h, w, t))?;
            let per = report(&format!("lora {mode:?}"), s, n);
            println!("LoRA {mode:?} overhead {:+.1}%", (per / base - 1.0) * 100.0);
        }
    }
    Ok(())
}
