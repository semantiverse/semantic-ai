//! cfg 1 vs cfg > 1 (with a negative prompt) through the full pipeline at the quality preset:
//! per-stage wall time (GPU work synchronized per stage) and peak process footprint.
//!
//! ```sh
//! cargo run --release --features metal --example cfg_run -- DIT TE TOKENIZER VAE STEPS CFGS
//! ```
//! `CFGS` is comma-separated, e.g. `1,5`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use semantic_image_local::{
    CancelToken, DeviceKind, GenerateRequest, ModelPaths, PipelineOptions, Progress, Txt2Img,
};

fn main() -> semantic_image_local::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(a.len() == 6, "usage: DIT TE TOKENIZER VAE STEPS CFGS");
    let paths = ModelPaths {
        dit: a[0].clone().into(),
        text_encoder: a[1].clone().into(),
        tokenizer: (a[2] != "-").then(|| PathBuf::from(&a[2])),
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
    let sync = device.clone();
    let mut pipe = Txt2Img::new(paths, PipelineOptions::new(device))?;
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
    for cfg in a[5].split(',') {
        let cfg: f32 = cfg.parse().expect("cfg");
        let req = GenerateRequest {
            prompt:
                "A casual smartphone photo of a red fox sitting in a snowy forest, natural light"
                    .into(),
            negative: (cfg != 1.0).then(|| "blurry, low quality, watermark, text".to_string()),
            cfg,
            steps: a[4].parse().expect("steps"),
            seed: 1550003098,
            ..Default::default()
        };
        let started = Instant::now();
        let mut last = Instant::now();
        let mut label = "start".to_string();
        let mut stages: Vec<String> = vec![];
        let mut progress = |p: Progress| {
            let _ = sync.synchronize();
            let now = Instant::now();
            let stage_peak = peak.swap(footprint(), Ordering::Relaxed);
            stages.push(format!(
                "{label}={:.2}s/{:.1}G",
                (now - last).as_secs_f64(),
                gb(stage_peak)
            ));
            last = now;
            label = match p {
                Progress::Loading { stage } => format!("load-{stage:?}"),
                Progress::Step { i, .. } => format!("step{i}"),
                other => format!("{other:?}")
                    .split([' ', '{'])
                    .next()
                    .unwrap_or("")
                    .to_string(),
            };
        };
        pipe.generate(&req, &mut progress, &CancelToken::new())?;
        println!(
            "cfg {cfg}: total {:.1}s, peak {:.2}G [{}]",
            started.elapsed().as_secs_f64(),
            gb(peak.load(Ordering::Relaxed)),
            stages[1..].join(" ")
        );
        std::thread::sleep(Duration::from_secs(8));
    }
    Ok(())
}

/// `phys_footprint` of this process.
#[cfg(target_os = "macos")]
fn footprint() -> u64 {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `proc_pid_rusage` fills the struct for this process's pid.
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
