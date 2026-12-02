//! A/B of step caching (first-block cache) at the quality preset: per prompt and seed, the
//! baseline (threshold 0: never reuses, only measures the first-block changes) and each
//! threshold; PNGs per variant, PSNR/SSIM against the baseline, steps reused, time, and a
//! contact sheet per prompt and seed (all variants side by side, in the order listed).
//!
//! ```sh
//! cargo run --release --features metal --example cache_ab -- DIT TE TOKENIZER VAE OUT_DIR \
//!     [THRESHOLDS=0.35,0.45,0.6] [SEEDS=1550003098,7] [PROMPTS=0,1,2,3,4,5]
//! ```

use std::path::PathBuf;
use std::time::Instant;

mod ab_common;
use ab_common::{contact_sheet, list, psnr, save, ssim, wired_gb};

use semantic_image_local::{
    CancelToken, DeviceKind, GenerateRequest, ModelPaths, PipelineOptions, RgbImage, StepCache,
    Txt2Img,
};

const PROMPTS: [&str; 6] = [
    "A casual smartphone photo of a red fox sitting in a snowy forest, natural light",
    "Close-up portrait of a young woman with freckles and natural skin texture, soft window \
     light, shallow depth of field",
    "Casual smartphone photo of an elderly man's hands repairing an old pocket watch on a \
     wooden workbench",
    "A street photo of a hand-painted shop sign reading \"FRESH BREAD DAILY\" above a bakery \
     window",
    "Wide landscape photo of a mountain lake at sunrise, mist over the water, pine forest",
    "A casual smartphone photo of two friends laughing at a cafe table, afternoon light",
];

fn main() -> semantic_image_local::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        a.len() >= 5,
        "usage: DIT TE TOKENIZER VAE OUT_DIR [THRESHOLDS] [SEEDS] [PROMPTS]"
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
    let out = PathBuf::from(&a[4]);
    let thresholds: Vec<f32> = list(a.get(5), "0.35,0.45,0.6");
    let seeds: Vec<u64> = list(a.get(6), "1550003098,7");
    let prompts: Vec<usize> = list(a.get(7), "0,1,2,3,4,5");
    let device = if cfg!(feature = "metal") {
        DeviceKind::Metal.device()?
    } else {
        DeviceKind::Cpu.device()?
    };
    let mut pipe = Txt2Img::new(paths, PipelineOptions::new(device))?;
    let cancel = CancelToken::new();
    println!("prompt seed threshold | time s | reused steps | psnr dB | ssim | changes | wired");
    for &pi in &prompts {
        for &seed in &seeds {
            let mut sheet = Vec::new();
            let mut baseline: Option<RgbImage> = None;
            // Threshold 0 first: the baseline (no reuse, with the changes measured).
            for threshold in std::iter::once(0.0).chain(thresholds.iter().copied()) {
                let req = GenerateRequest {
                    prompt: PROMPTS[pi].to_string(),
                    seed,
                    cache: Some(StepCache::with_threshold(threshold)),
                    ..Default::default()
                };
                let wired = wired_gb();
                let t = Instant::now();
                let img = pipe.generate(&req, &mut |_| {}, &cancel)?;
                let secs = t.elapsed().as_secs_f64();
                let dir = match threshold {
                    0.0 => "off".to_string(),
                    t => format!("{t}"),
                };
                save(&img, &out.join(&dir).join(format!("p{pi}_s{seed}.png")))?;
                let (p, s) = match &baseline {
                    Some(b) => (psnr(&img, b), ssim(&img, b)),
                    None => (f64::INFINITY, 1.0),
                };
                let changes: Vec<String> = pipe
                    .last_step_cache_changes()
                    .iter()
                    .map(|(i, c)| format!("{i}:{c:.3}"))
                    .collect();
                println!(
                    "p{pi} {seed} {dir:>4} | {secs:6.1} | {:?} | {p:6.2} | {s:.4} | {} | wired at start {wired:.1} GB",
                    pipe.last_skipped_steps(),
                    changes.join(" ")
                );
                if baseline.is_none() {
                    baseline = Some(img.clone());
                }
                sheet.push(img);
            }
            save(
                &contact_sheet(&sheet, 512)?,
                &out.join("sheets").join(format!("p{pi}_s{seed}.png")),
            )?;
        }
    }
    Ok(())
}
