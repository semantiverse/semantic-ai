//! Reference-mode runs on real weights (Mac validation): end-to-end images with per-stage time
//! and memory, and an identity A/B sheet.
//!
//! ```sh
//! # One image per reference set, with a stage table (time, footprint, Metal allocated):
//! cargo run --release --features metal --example reference_run -- run \
//!     dit=DIT te=TE vae=VAE adapter=ADAPTER vision=VISION out=OUT_DIR \
//!     ref=face.png [ref=side.png ref=body.png] [prompt="..."] [seed=1] [steps=8] [repeat=2]
//! # Identity A/B: per scene and seed, without references (plain model) and with them, as a
//! # contact sheet per seed (columns: references | no-ref scene 1 | ref scene 1 | ...):
//! cargo run --release --features metal --example reference_run -- sheet \
//!     dit=... te=... vae=... adapter=... vision=... out=OUT_DIR ref=face.png [seeds=1,2]
//! ```
//!
//! `repeat=2` runs the same request twice in one process: the second run hits the reference
//! cache (no VAE / vision / prefill), which shows cold versus warm cost.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

mod ab_common;
use ab_common::{contact_sheet, save};

use semantic_image_local::memory::{MemoryStatus, footprint_bytes, gb};
use semantic_image_local::pipeline::ReferencePaths;
use semantic_image_local::reference::ReferenceImage;
use semantic_image_local::{
    CancelToken, Device, DeviceKind, GenerateRequest, ModelPaths, PipelineOptions, Progress,
    RgbImage, SamplerKind, Scheduler, Txt2Img,
};

/// Scenes of the identity sheet: profile/action, close-up, full body, an outfit change.
const SCENES: [&str; 4] = [
    "The same person jogging along a beach at sunset, seen in profile, motion, casual photo",
    "A close-up portrait of the same person laughing in a cafe, soft window light",
    "A full-body photo of the same person standing on a city street at night, neon signs",
    "The same person wearing a red winter coat and a knit hat in a snowy forest",
];

struct Args(HashMap<String, Vec<String>>);

impl Args {
    fn parse() -> (String, Self) {
        let mut it = std::env::args().skip(1);
        let mode = it.next().unwrap_or_default();
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        for a in it {
            let (k, v) = a.split_once('=').expect("arguments are key=value");
            map.entry(k.to_string()).or_default().push(v.to_string());
        }
        (mode, Self(map))
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).and_then(|v| v.last()).map(String::as_str)
    }
    fn req(&self, k: &str) -> &str {
        self.get(k).unwrap_or_else(|| panic!("missing {k}=..."))
    }
    fn all(&self, k: &str) -> Vec<String> {
        self.0.get(k).cloned().unwrap_or_default()
    }
}

/// Samples the footprint every 50 ms; `take()` returns the peak since the last call.
struct PeakSampler {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
}

impl PeakSampler {
    fn start() -> Self {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (p, s) = (peak.clone(), stop.clone());
        std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                p.fetch_max(footprint_bytes().unwrap_or(0), Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        Self { peak, stop }
    }
    fn take(&self) -> u64 {
        self.peak
            .swap(footprint_bytes().unwrap_or(0), Ordering::Relaxed)
    }
}

impl Drop for PeakSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn paths(a: &Args, with_refs: bool) -> ModelPaths {
    ModelPaths {
        dit: a.req("dit").into(),
        text_encoder: a.req("te").into(),
        tokenizer: a.get("tokenizer").map(PathBuf::from),
        t5_tokenizer: None,
        loras: Vec::new(),
        vae: a.req("vae").into(),
        reference: with_refs.then(|| ReferencePaths {
            adapter: a.req("adapter").into(),
            adapter_strength: a
                .get("strength")
                .map_or(1.0, |s| s.parse().expect("strength")),
            vision: a.req("vision").into(),
            recipe: semantic_image_local::reference::REID,
        }),
    }
}

fn request(a: &Args, prompt: &str, seed: u64, refs: Vec<ReferenceImage>) -> GenerateRequest {
    GenerateRequest {
        prompt: prompt.into(),
        steps: a.get("steps").map_or(8, |s| s.parse().expect("steps")),
        cfg: 1.0,
        seed,
        sampler: SamplerKind::Euler,
        scheduler: Scheduler::Simple,
        shift: Some(1.15),
        references: refs,
        ..Default::default()
    }
}

fn load_refs(a: &Args) -> Vec<ReferenceImage> {
    a.all("ref")
        .iter()
        .map(|p| {
            let image = RgbImage::load(p).expect("reading a reference");
            ReferenceImage::from_rgb(image).expect("preparing a reference")
        })
        .collect()
}

/// Generates with a stage table: each progress phase's wall time, the footprint at its end
/// and the peak during it.
fn run_with_table(
    pipe: &mut Txt2Img,
    req: &GenerateRequest,
    device: &Device,
    label: &str,
) -> semantic_image_local::Result<RgbImage> {
    let sampler = PeakSampler::start();
    let mut rows: Vec<(String, f64, u64, u64)> = Vec::new();
    let mut current: Option<(String, Instant)> = None;
    let t0 = Instant::now();
    let close = |current: &mut Option<(String, Instant)>, rows: &mut Vec<_>| {
        if let Some((name, at)) = current.take() {
            rows.push((
                name,
                at.elapsed().as_secs_f64(),
                footprint_bytes().unwrap_or(0),
                sampler.take(),
            ));
        }
    };
    let image = pipe.generate(
        req,
        &mut |p| {
            let name = match p {
                Progress::Step { i, .. } if i > 0 => return,
                Progress::Step { n, .. } => format!("{n} steps"),
                Progress::Image { .. } | Progress::DecodingTile { .. } => return,
                Progress::Done => {
                    close(&mut current, &mut rows);
                    return;
                }
                other => format!("{other:?}"),
            };
            close(&mut current, &mut rows);
            current = Some((name, Instant::now()));
        },
        &CancelToken::new(),
    )?;
    let total = t0.elapsed().as_secs_f64();
    println!("--- {label}: {total:.1} s");
    println!(
        "{:<48} {:>8} {:>12} {:>10}",
        "stage", "seconds", "footprint", "peak"
    );
    for (name, s, fp, peak) in &rows {
        println!(
            "{name:<48} {s:>8.2} {:>10.2} GB {:>7.2} GB",
            gb(*fp),
            gb(*peak)
        );
    }
    let m = MemoryStatus::now(device);
    println!(
        "after: footprint {:.2} GB, Metal allocated {:.2} GB, {:.1} GB free, pressure {:?}",
        gb(m.footprint.unwrap_or(0)),
        gb(m.metal_allocated.unwrap_or(0)),
        gb(m.available.unwrap_or(0)),
        m.pressure_name()
    );
    Ok(image)
}

fn device() -> semantic_image_local::Result<Device> {
    match cfg!(feature = "metal") {
        true => DeviceKind::Metal.device(),
        false => DeviceKind::Cpu.device(),
    }
}

fn main() -> semantic_image_local::Result<()> {
    let (mode, a) = Args::parse();
    let out = PathBuf::from(a.req("out"));
    std::fs::create_dir_all(&out)?;
    let device = device()?;
    let mut opts = PipelineOptions::new(device.clone());
    opts.memory_headroom = Some(semantic_image_local::pipeline::DEFAULT_MEMORY_HEADROOM);
    let refs = load_refs(&a);
    assert!(!refs.is_empty(), "give at least one ref=IMAGE");
    for (i, r) in refs.iter().enumerate() {
        println!("reference {}: prepared {:?}", i + 1, r.size());
        save(
            &r.view().vae.to_rgb()?,
            &out.join(format!("ref-{}.png", i + 1)),
        )?;
    }
    match mode.as_str() {
        "run" => {
            let prompt = a.get("prompt").unwrap_or(SCENES[3]);
            let seed = a.get("seed").map_or(1, |s| s.parse().expect("seed"));
            let repeat: usize = a.get("repeat").map_or(1, |s| s.parse().expect("repeat"));
            let mut pipe = Txt2Img::new(paths(&a, true), opts)?;
            for k in 0..repeat {
                let label = format!("{} view(s), run {}", refs.len(), k + 1);
                let image = run_with_table(
                    &mut pipe,
                    &request(&a, prompt, seed, refs.clone()),
                    &device,
                    &label,
                )?;
                save(
                    &image,
                    &out.join(format!("refs{}-seed{seed}-run{}.png", refs.len(), k + 1)),
                )?;
                pipe.release_idle();
            }
        }
        "sheet" => {
            let seeds: Vec<u64> = a
                .get("seeds")
                .unwrap_or("1,2")
                .split(',')
                .map(|s| s.parse().expect("seed"))
                .collect();
            // Without references: the plain checkpoint (no adapter), same prompts and noise.
            let mut images: HashMap<(bool, usize, u64), RgbImage> = HashMap::new();
            for with_refs in [false, true] {
                let mut pipe = Txt2Img::new(paths(&a, with_refs), opts.clone())?;
                for (si, scene) in SCENES.iter().enumerate() {
                    for &seed in &seeds {
                        let r = if with_refs { refs.clone() } else { Vec::new() };
                        let label = format!(
                            "{} scene {} seed {seed}",
                            if with_refs { "ref" } else { "no-ref" },
                            si + 1
                        );
                        let image = run_with_table(
                            &mut pipe,
                            &request(&a, scene, seed, r),
                            &device,
                            &label,
                        )?;
                        save(
                            &image,
                            &out.join(format!(
                                "{}-scene{}-seed{seed}.png",
                                if with_refs { "ref" } else { "noref" },
                                si + 1
                            )),
                        )?;
                        images.insert((with_refs, si, seed), image);
                    }
                }
                drop(pipe);
            }
            for &seed in &seeds {
                let mut row: Vec<RgbImage> = refs
                    .iter()
                    .map(|r| r.view().vae.to_rgb())
                    .collect::<Result<_, _>>()?;
                for si in 0..SCENES.len() {
                    row.push(images[&(false, si, seed)].clone());
                    row.push(images[&(true, si, seed)].clone());
                }
                let path = out.join(format!("sheet-seed{seed}.png"));
                save(&contact_sheet(&row, 384)?, &path)?;
                println!("sheet: {}", path.display());
            }
        }
        _ => panic!("usage: reference_run run|sheet key=value..."),
    }
    Ok(())
}
