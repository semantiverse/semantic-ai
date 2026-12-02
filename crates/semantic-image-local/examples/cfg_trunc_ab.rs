//! A/B of guidance truncation (`GenerateRequest::cfg_until`): per prompt and seed, guidance
//! on every step against guidance only in the first fractions of the steps; PNGs, PSNR/SSIM
//! against full guidance, time, and a contact sheet per prompt and seed (full guidance, then
//! each fraction, left to right).
//!
//! ```sh
//! cargo run --release --features metal --example cfg_trunc_ab -- DIT TE TOKENIZER VAE OUT_DIR \
//!     [CFG=1.1] [FRACTIONS=0.5,0.3] [SEEDS=42] [PROMPTS=0,1,2] [STEPS=8] [SAMPLER=euler]
//! ```
//! The scheduler follows the sampler (`euler` → simple, `er_sde` → normal), as in the presets.

use std::path::PathBuf;
use std::time::Instant;

mod ab_common;
use ab_common::{contact_sheet, list, psnr, save, ssim, wired_gb};

use semantic_image_local::{
    CancelToken, DeviceKind, GenerateRequest, ModelPaths, PipelineOptions, SamplerKind, Scheduler,
    Txt2Img,
};

const PROMPTS: [&str; 4] = [
    "A casual smartphone photo of a young woman laughing in a kitchen, morning light, natural \
     skin texture",
    "Amateur photo of an old fisherman mending a net on a pier, overcast, detailed hands",
    "A casual smartphone photo of a red fox sitting in a snowy forest, natural light",
    "Street photo of a bakery window with a hand-painted sign reading \"FRESH BREAD\"",
];
const NEGATIVE: &str = "blurry, low quality, deformed, watermark, text";

fn main() -> semantic_image_local::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        a.len() >= 5,
        "usage: DIT TE TOKENIZER VAE OUT_DIR [CFG] [FRACTIONS] [SEEDS] [PROMPTS] [STEPS] [SAMPLER]"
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
    let cfg: f32 = a.get(5).map_or(1.1, |s| s.parse().expect("cfg"));
    let fractions: Vec<f32> = list(a.get(6), "0.5,0.3");
    let seeds: Vec<u64> = list(a.get(7), "42");
    let prompts: Vec<usize> = list(a.get(8), "0,1,2");
    let steps: u32 = a.get(9).map_or(8, |s| s.parse().expect("steps"));
    let sampler: SamplerKind = a.get(10).map_or("euler", |s| s.as_str()).parse()?;
    let scheduler = match sampler {
        SamplerKind::Euler => Scheduler::Simple,
        _ => Scheduler::Normal,
    };
    let device = if cfg!(feature = "metal") {
        DeviceKind::Metal.device()?
    } else {
        DeviceKind::Cpu.device()?
    };
    let mut pipe = Txt2Img::new(paths, PipelineOptions::new(device))?;
    let cancel = CancelToken::new();
    println!(
        "cfg {cfg}, {steps} steps {sampler}/{scheduler}, negative {NEGATIVE:?}\n\
         prompt seed cfg_until | time s | psnr dB | ssim | wired"
    );
    for &pi in &prompts {
        for &seed in &seeds {
            let mut sheet = Vec::new();
            let mut full = None;
            for until in std::iter::once(None).chain(fractions.iter().map(|&f| Some(f))) {
                let req = GenerateRequest {
                    prompt: PROMPTS[pi].to_string(),
                    negative: Some(NEGATIVE.to_string()),
                    seed,
                    steps,
                    cfg,
                    sampler,
                    scheduler,
                    cfg_until: until,
                    ..Default::default()
                };
                let wired = wired_gb();
                let t = Instant::now();
                let img = pipe.generate(&req, &mut |_| {}, &cancel)?;
                let secs = t.elapsed().as_secs_f64();
                let dir = until.map_or("full".to_string(), |f| format!("until-{f}"));
                save(&img, &out.join(&dir).join(format!("p{pi}_s{seed}.png")))?;
                let (p, s) = match &full {
                    Some(f) => (psnr(&img, f), ssim(&img, f)),
                    None => (f64::INFINITY, 1.0),
                };
                println!("p{pi} {seed} {dir:>10} | {secs:6.1} | {p:6.2} | {s:.4} | {wired:.1} GB");
                if full.is_none() {
                    full = Some(img.clone());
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
