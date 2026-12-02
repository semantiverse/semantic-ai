//! Back-to-back generations in one process (as the server runs them), logging per run the
//! wall time, the Metal allocated size, the process footprint and the system swap: finds
//! leaks or slowdowns across requests.
//!
//! ```sh
//! cargo run --release --features metal --example soak -- DIT TE TOKENIZER VAE RUNS STEPS CAPTURE(0|1)
//! ```
//! `CAPTURE=1` also records and decodes the terminal-step alternative each run (the
//! `skip_ab` pattern).

use std::path::PathBuf;
use std::time::Instant;

/// As the CLI: large host buffers are unmapped when freed (see `ReturningAllocator`).
#[cfg(target_os = "macos")]
#[global_allocator]
static ALLOC: semantic_image_local::memory::ReturningAllocator =
    semantic_image_local::memory::ReturningAllocator;

use semantic_image_local::{
    CancelToken, Device, DeviceKind, GenerateRequest, ModelPaths, PipelineOptions, Txt2Img,
};

fn main() -> semantic_image_local::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        a.len() == 7,
        "usage: DIT TE TOKENIZER VAE RUNS STEPS CAPTURE"
    );
    let paths = ModelPaths {
        dit: a[0].clone().into(),
        text_encoder: a[1].clone().into(),
        tokenizer: (a[2] != "-").then(|| PathBuf::from(&a[2])),
        t5_tokenizer: None,
        loras: Vec::new(),
        vae: a[3].clone().into(),
        reference: None,
    };
    let runs: usize = a[4].parse().expect("runs");
    let steps: u32 = a[5].parse().expect("steps");
    let capture = a[6] == "1";
    let device = if cfg!(feature = "metal") {
        DeviceKind::Metal.device()?
    } else {
        DeviceKind::Cpu.device()?
    };
    let dev = device.clone();
    let mut pipe = Txt2Img::new(paths, PipelineOptions::new(device))?;
    let cancel = CancelToken::new();
    for run in 0..runs {
        let req = GenerateRequest {
            prompt: format!(
                "A casual smartphone photo of a red fox sitting in a snowy forest, natural light, \
                 photo {run}"
            ),
            seed: run as u64,
            steps,
            capture_terminal: capture,
            ..Default::default()
        };
        let t = Instant::now();
        pipe.generate(&req, &mut |_| {}, &cancel)?;
        let generate = t.elapsed().as_secs_f64();
        if capture {
            for c in pipe.take_terminal_captures() {
                pipe.decode(&c.input, &mut |_| {})?;
            }
        }
        dev.synchronize()?;
        let busy = footprint();
        // As the server does after each job: drop what is not kept, empty the buffer pool,
        // return freed memory. The idle footprint should be under ~1.5 GB.
        pipe.release_idle();
        std::thread::sleep(std::time::Duration::from_secs(2));
        let idle = footprint();
        println!(
            "run {run}: idle footprint {:.2} GB (after the job {:.2} GB) {}",
            idle as f64 / 1e9,
            busy as f64 / 1e9,
            if idle < 1_500_000_000 {
                "OK"
            } else {
                "OVER 1.5 GB"
            }
        );
        println!(
            "run {run}: generate {generate:.1} s, total {:.1} s | metal allocated {:.2} GB | footprint {:.2} GB | {}",
            t.elapsed().as_secs_f64(),
            allocated(&dev),
            footprint() as f64 / (1u64 << 30) as f64,
            swap()
        );
    }
    Ok(())
}

fn allocated(dev: &Device) -> f64 {
    #[cfg(feature = "metal")]
    if let Device::Metal(m) = dev {
        return m.device().current_allocated_size() as f64 / 1e9;
    }
    let _ = dev;
    0.0
}

fn swap() -> String {
    std::process::Command::new("sysctl")
        .arg("vm.swapusage")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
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
