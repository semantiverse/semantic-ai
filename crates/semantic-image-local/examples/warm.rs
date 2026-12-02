//! Warm-request latency of `Txt2Img` with a model-residency policy, the way a server runs it:
//! one pipeline, `RUNS` separate `generate` calls.
//!
//! ```sh
//! cargo run --release --features metal --example warm -- \
//!     DIT TE TOKENIZER VAE KEEP(none|te|models|all) TE_CPU(0|1) SIZE STEPS RUNS "prompt"
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use semantic_image_local::{
    CancelToken, DeviceKind, GenerateRequest, KeepLoaded, ModelPaths, PipelineOptions, Progress,
    Txt2Img,
};

fn main() -> semantic_image_local::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        a.len() == 10,
        "usage: DIT TE TOKENIZER VAE KEEP TE_CPU SIZE STEPS RUNS PROMPT"
    );
    let tokenizer = (a[2] != "-").then(|| PathBuf::from(&a[2]));
    let paths = ModelPaths {
        dit: a[0].clone().into(),
        text_encoder: a[1].clone().into(),
        tokenizer,
        t5_tokenizer: None,
        loras: Vec::new(),
        vae: a[3].clone().into(),
        reference: None,
    };
    let device = if cfg!(feature = "metal") {
        DeviceKind::Metal.device()?
    } else {
        DeviceKind::Cpu.device()?
    };
    let mut opts = PipelineOptions::new(device);
    opts.keep_loaded = match a[4].as_str() {
        "none" => KeepLoaded::None,
        "te" => KeepLoaded::TextEncoder,
        "models" => KeepLoaded::Models,
        _ => KeepLoaded::All,
    };
    if a[5] == "1" {
        opts.text_encoder_device = Some(semantic_image_local::Device::Cpu);
    }
    if std::env::var("TE_Q4K").is_ok() {
        opts.text_encoder_weights = semantic_image_local::te::DenseWeights::Quantize(
            candle_core::quantized::GgmlDType::Q4K,
        );
    }
    let size: u32 = a[6].parse().unwrap();
    let req = GenerateRequest {
        prompt: a[9].clone(),
        width: size,
        height: size,
        steps: a[7].parse().unwrap(),
        seed: 1,
        ..Default::default()
    };
    let runs: usize = a[8].parse().unwrap();
    let sync_device = opts.device.clone();
    let mut pipe = Txt2Img::new(paths, opts)?;
    // The process footprint (what macOS counts against memory), sampled every 50 ms; `peak`
    // is reset at each stage.
    let peak = Arc::new(AtomicU64::new(0));
    {
        let peak = peak.clone();
        std::thread::spawn(move || {
            loop {
                peak.fetch_max(footprint(), Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(50));
            }
        });
    }
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    for run in 0..runs {
        let started = Instant::now();
        let mut last = Instant::now();
        let mut stages: Vec<(String, f64, f64)> = vec![];
        let mut label = "start".to_string();
        let mut progress = |p: Progress| {
            // Attribute queued GPU work to the stage that queued it.
            let _ = sync_device.synchronize();
            let now = Instant::now();
            let stage_peak = peak.swap(footprint(), Ordering::Relaxed);
            stages.push((label.clone(), (now - last).as_secs_f64(), gb(stage_peak)));
            last = now;
            label = match p {
                Progress::Loading { stage } => format!("load {stage:?}"),
                Progress::Step { i, .. } => format!("step {i}"),
                other => format!("{other:?}")
                    .split([' ', '{'])
                    .next()
                    .unwrap_or("")
                    .to_string(),
            };
        };
        let image = pipe.generate(&req, &mut progress, &CancelToken::new())?;
        let total = started.elapsed().as_secs_f64();
        let stages: Vec<String> = stages
            .iter()
            .skip(1)
            .map(|(l, s, p)| format!("{l}={s:.2}s/{p:.1}G"))
            .collect();
        println!(
            "run {run}: total {total:.2}s  now {:.1}G [{}]",
            gb(footprint()),
            stages.join(" ")
        );
        image.save_png(format!("warm-{run}.png"))?;
    }
    Ok(())
}

/// `phys_footprint` of this process.
#[cfg(target_os = "macos")]
fn footprint() -> u64 {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let r = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as i32,
            libc::RUSAGE_INFO_V4,
            &mut info as *mut _ as *mut libc::rusage_info_t,
        )
    };
    if r == 0 { info.ri_phys_footprint } else { 0 }
}

#[cfg(not(target_os = "macos"))]
fn footprint() -> u64 {
    0
}
