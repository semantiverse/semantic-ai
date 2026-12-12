//! Full Krea 2 DiT on real weights: load, prepare and step times, and Metal memory per stage.
//!
//! `cargo run --release --features metal --example dit_run -- <model.gguf> [steps] [latent side] [f32|f16]`
//!
//! The conditioning is `te.safetensors:p0.cond` from `$PARITY_FIXTURES` if set, else random.
//! `DIT_RUN_LORA=<file>` attaches an unmerged LoRA at strength 1; `DIT_RUN_REFS=<n>` prefills
//! n random isolated reference views (`DIT_RUN_REF_SIDE` latent side, default 48 = 384² px)
//! and denoises against the cached reference K/V.

use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use semantic_image_local::dit::ops::{self, Tuning};
use semantic_image_local::dit::{Krea2Dit, Krea2Options};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{Cond, Denoiser, Result};

/// [`Tuning`] defaults overridden from the environment: `SEMANTIC_DIT_MLP_CHUNK=<tokens>`,
/// `SEMANTIC_DIT_MLP_SLABS=0|1`,
/// `SEMANTIC_DIT_ATTN_F16=0|1`, `SEMANTIC_DIT_ATTN_F16_MAX_QK=<x>`, `SEMANTIC_DIT_GEMM=q4|f16`.
fn tuning_from_env() -> Tuning {
    let var = |n: &str| std::env::var(n).ok();
    let mut t = Tuning::default();
    if let Some(v) = var("SEMANTIC_DIT_MLP_CHUNK").and_then(|v| v.parse().ok()) {
        t.mlp_chunk = v;
    }
    if let Some(v) = var("SEMANTIC_DIT_ATTN_F16") {
        t.attn_f16 = v == "1";
    }
    if let Some(v) = var("SEMANTIC_DIT_ATTN_F16_MAX_QK").and_then(|v| v.parse().ok()) {
        t.attn_f16_max_qk = v;
    }
    if let Some(v) = var("SEMANTIC_DIT_MLP_SLABS") {
        t.mlp_slabs = v == "1";
    }
    if let Some(v) = var("SEMANTIC_DIT_GEMM") {
        t.gemm_f16 = v != "q4";
    }
    t
}

fn allocated(dev: &Device) -> String {
    #[cfg(feature = "metal")]
    if let Device::Metal(m) = dev {
        return format!(
            "{:.2} GB metal allocated",
            m.device().current_allocated_size() as f64 / 1e9
        );
    }
    let _ = dev;
    String::new()
}

/// The process footprint (macOS `footprint`), with its largest categories.
fn footprint(label: &str) {
    let out = std::process::Command::new("footprint")
        .arg(std::process::id().to_string())
        .output();
    if let Ok(out) = out {
        let text = String::from_utf8_lossy(&out.stdout);
        let total = text
            .lines()
            .find_map(|l| l.split("Footprint: ").nth(1))
            .unwrap_or("?");
        let cats: Vec<String> = text
            .lines()
            .skip_while(|l| !l.contains("Category"))
            .skip(2)
            .take(4)
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        println!("  footprint {label}: {total}  [{}]", cats.join(" | "));
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("model path");
    if std::env::var("DIT_RUN_LOAD_ONLY").is_ok() {
        let dev = Device::new_metal(0)?;
        footprint("start");
        let opts = Krea2Options {
            tuning: tuning_from_env(),
            ..Default::default()
        };
        let dit = Krea2Dit::load(path, &dev, opts)?;
        footprint("after load");
        drop(dit);
        dev.synchronize()?;
        footprint("after drop");
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
            }
            // SAFETY: a libmalloc call with the documented "all zones" null argument.
            let freed = unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
            println!("  malloc_zone_pressure_relief freed {} MB", freed >> 20);
            footprint("after pressure relief");
        }
        return Ok(());
    }
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let side: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let dtype = match args.get(4).map(String::as_str) {
        Some("f16") => DType::F16,
        _ => DType::F32,
    };
    let dev = if cfg!(feature = "metal") {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };

    let t = Instant::now();
    let opts = Krea2Options {
        dtype,
        tuning: tuning_from_env(),
        lora: std::env::var("DIT_RUN_LORA")
            .ok()
            .map(|p| semantic_image_local::lora::LoraSpec::new(p, 1.0)),
        ..Default::default()
    };
    println!(
        "tuning {:?}, activations {dtype:?}, lora {:?}",
        opts.tuning, opts.lora
    );
    let mut dit = Krea2Dit::load(path, &dev, opts)?;
    footprint("after load");
    dev.synchronize()?;
    println!(
        "load: {:.1} s  {}",
        t.elapsed().as_secs_f64(),
        allocated(&dev)
    );

    let context = match std::env::var("PARITY_FIXTURES") {
        Ok(dir) => SafetensorsWeights::open(format!("{dir}/te.safetensors"))?
            .tensor("p0.cond", &Device::Cpu)?,
        Err(_) => Tensor::randn(0f32, 1.0, (1, 21, 12, 2560), &Device::Cpu)?,
    };
    if std::env::var("DIT_RUN_PREP_ONLY").is_ok() {
        let c = dit.encode_context(&context)?;
        dev.synchronize()?;
        footprint("after encode_context");
        drop(c);
        dit.prepare(
            &Cond {
                context: context.clone(),
            },
            &[1.0, 0.5],
        )?;
        footprint("after prepare");
        return Ok(());
    }
    if std::env::var("DIT_RUN_PREFILL_MEM").is_ok() {
        // Where the Metal allocation after a reference prefill comes from.
        let refs = vec![Tensor::randn(0f32, 1.0, (1, 16, 48, 48), &dev)?];
        let wait = |label: &str| -> Result<()> {
            dev.synchronize()?;
            println!("{label}: {}", allocated(&dev));
            std::thread::sleep(std::time::Duration::from_secs(6));
            println!("{label}, 6 s later: {}", allocated(&dev));
            Ok(())
        };
        wait("before the prefill")?;
        let x = Tensor::randn(0f32, 1.0, (1, 576, 6144), &dev)?;
        drop(x);
        wait("after a 14 MB scratch tensor")?;
        let mb = |b: usize| b as f64 / 1e6;
        // Uncompacted (the K/V in pooled scratch buffers), then compacted (the default).
        let kv = dit.prefill_reference_kv_uncompacted(&refs)?;
        println!(
            "uncompacted cache {:.1} MB, holds {:.1} MB of metal buffers",
            mb(kv.bytes()),
            mb(kv.held_bytes())
        );
        wait("after the uncompacted prefill (cache alive)")?;
        drop(kv);
        wait("after dropping the uncompacted cache")?;
        let kv = dit.prefill_reference_kv(&refs)?;
        println!(
            "compacted cache {:.1} MB, holds {:.1} MB of metal buffers",
            mb(kv.bytes()),
            mb(kv.held_bytes())
        );
        wait("after the compacted prefill (cache alive)")?;
        drop(kv);
        wait("after dropping the compacted cache")?;
        return Ok(());
    }
    if let Ok(lora_path) = std::env::var("DIT_RUN_AB_LORA") {
        return ab(&mut dit, &dev, &context, &lora_path, steps, side);
    }
    let nrefs: usize = std::env::var("DIT_RUN_REFS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if nrefs > 0 {
        let rs: usize = std::env::var("DIT_RUN_REF_SIDE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(48);
        let refs = (0..nrefs)
            .map(|_| Tensor::randn(0f32, 1.0, (1, 16, rs, rs), &dev))
            .collect::<candle_core::Result<Vec<_>>>()?;
        // The pre-fix behaviour, for A/B memory measurements.
        let uncompacted = std::env::var("DIT_RUN_REF_UNCOMPACTED").is_ok();
        for round in 0..2 {
            let t = Instant::now();
            let kv = if uncompacted {
                dit.prefill_reference_kv_uncompacted(&refs)?
            } else {
                dit.prefill_reference_kv(&refs)?
            };
            dev.synchronize()?;
            println!(
                "ref prefill {round} ({nrefs} views, {} tokens{}): {:.2} s, cache {:.1} MB, \
                 holds {:.1} MB of metal buffers  {}",
                kv.tokens(),
                if uncompacted { ", uncompacted" } else { "" },
                t.elapsed().as_secs_f64(),
                kv.bytes() as f64 / 1e6,
                kv.held_bytes() as f64 / 1e6,
                allocated(&dev)
            );
            if round == 1 {
                dit.use_reference_kv(Some(std::sync::Arc::new(kv)))?;
            }
        }
        footprint("after ref prefill");
        std::thread::sleep(std::time::Duration::from_secs(6));
        println!("6 s after the ref prefill: {}", allocated(&dev));
    }
    let sigmas: Vec<f64> = (0..=steps).map(|i| 1.0 - i as f64 / steps as f64).collect();
    let t = Instant::now();
    dit.prepare(&Cond { context }, &sigmas[..steps])?;
    dev.synchronize()?;
    println!(
        "prepare: {:.2} s  {}",
        t.elapsed().as_secs_f64(),
        allocated(&dev)
    );

    footprint("after prepare");
    ops::MEMTRACE.store(
        std::env::var("SEMANTIC_DIT_MEMTRACE").is_ok(),
        std::sync::atomic::Ordering::Relaxed,
    );
    let mut x = Tensor::randn(0f32, 1.0, (1, 16, side, side), &dev)?;
    // Samples the Metal allocated size during the steps (allocation happens when work is
    // enqueued, so this sees the step's peak).
    let peak = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    #[cfg(feature = "metal")]
    let sampler = {
        let (peak, stop, dev) = (peak.clone(), stop.clone(), dev.clone());
        std::thread::spawn(move || {
            use std::sync::atomic::Ordering::Relaxed;
            if let Device::Metal(m) = &dev {
                while !stop.load(Relaxed) {
                    peak.fetch_max(m.device().current_allocated_size(), Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
        })
    };
    for i in 0..steps {
        let t = Instant::now();
        let v = dit.velocity(&x, i)?;
        x = (&x - (v * (sigmas[i] - sigmas[i + 1]))?)?;
        dev.synchronize()?;
        println!(
            "step {i}: {:.2} s  {}",
            t.elapsed().as_secs_f64(),
            allocated(&dev)
        );
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    #[cfg(feature = "metal")]
    sampler.join().ok();
    println!(
        "peak metal allocated during steps: {:.2} GB",
        peak.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
    );
    footprint("after steps");
    let stats = x.flatten_all()?.to_dtype(DType::F32)?.abs()?.max(0)?;
    println!("max|x| {}", stats.to_scalar::<f32>()?);
    drop(x);
    dev.synchronize()?;
    println!("after steps + sync (DiT kept): {}", allocated(&dev));
    drop(dit);
    dev.synchronize()?;
    println!("after dropping the DiT + sync: {}", allocated(&dev));
    footprint("after dropping the DiT");
    std::thread::sleep(std::time::Duration::from_secs(5));
    footprint("5 s later");
    Ok(())
}

/// Interleaved one-step timings in one process (the same thermal state for every variant):
/// no LoRA, the LoRA, the LoRA with 1 and 3 cached 384² references; `rounds` rounds.
fn ab(
    dit: &mut Krea2Dit,
    dev: &Device,
    context: &Tensor,
    lora_path: &str,
    rounds: usize,
    side: usize,
) -> Result<()> {
    use std::sync::Arc;
    let lora = Arc::new(dit.load_lora(lora_path, None)?);
    let refs = (0..3)
        .map(|_| Tensor::randn(0f32, 1.0, (1, 16, 48, 48), dev))
        .collect::<candle_core::Result<Vec<_>>>()?;
    let x = Tensor::randn(0f32, 1.0, (1, 16, side, side), dev)?;
    let cond = Cond {
        context: context.clone(),
    };
    if std::env::var("DIT_RUN_AB_SPLIT").is_ok() {
        // Which targets cost the time: the LoRA restricted to subsets of its updates.
        let subset = |f: &dyn Fn(&str) -> bool| {
            let mut l = (*lora).clone();
            l.pairs.retain(|k, _| f(k));
            Arc::new(l)
        };
        let subsets: [(&str, Arc<_>); 5] = [
            (
                "attn qkvg",
                subset(&|k| k.contains(".attn.") && !k.ends_with(".wo")),
            ),
            ("attn wo", subset(&|k| k.ends_with("attn.wo"))),
            (
                "mlp gate/up",
                subset(&|k| k.ends_with("mlp.gate") || k.ends_with("mlp.up")),
            ),
            ("mlp down", subset(&|k| k.ends_with("mlp.down"))),
            ("all", lora.clone()),
        ];
        for round in 0..rounds {
            let mut order: Vec<(&str, Option<Arc<_>>)> = [("none", None)]
                .into_iter()
                .chain(subsets.iter().map(|(n, l)| (*n, Some(l.clone()))))
                .collect();
            if std::env::var("DIT_RUN_AB_REVERSE").is_ok() {
                order.reverse();
            }
            for (name, l) in order {
                dit.set_lora(l.map(|l| (l, 1.0)))?;
                dit.prepare(&cond, &[0.9])?;
                dev.synchronize()?;
                let t = Instant::now();
                drop(dit.velocity(&x, 0)?);
                dev.synchronize()?;
                println!(
                    "round {round} {name:<12} {:.2} s",
                    t.elapsed().as_secs_f64()
                );
            }
        }
        return Ok(());
    }
    dit.set_lora(Some((lora.clone(), 1.0)))?;
    let t = Instant::now();
    let kv1 = Arc::new(dit.prefill_reference_kv(&refs[..1])?);
    dev.synchronize()?;
    println!("prefill 1 ref: {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let kv3 = Arc::new(dit.prefill_reference_kv(&refs)?);
    dev.synchronize()?;
    println!("prefill 3 refs: {:.2} s", t.elapsed().as_secs_f64());
    let variants: [(&str, bool, Option<&Arc<_>>); 4] = [
        ("base", false, None),
        ("lora", true, None),
        ("lora+1ref", true, Some(&kv1)),
        ("lora+3refs", true, Some(&kv3)),
    ];
    for round in 0..rounds {
        for (name, with_lora, kv) in variants {
            dit.set_lora(with_lora.then(|| (lora.clone(), 1.0)))?;
            dit.use_reference_kv(kv.cloned())?;
            dit.prepare(&cond, &[0.9])?;
            dev.synchronize()?;
            let t = Instant::now();
            let v = dit.velocity(&x, 0)?;
            dev.synchronize()?;
            drop(v);
            println!(
                "round {round} {name:<11} {:.2} s  {}",
                t.elapsed().as_secs_f64(),
                allocated(dev)
            );
        }
    }
    Ok(())
}
