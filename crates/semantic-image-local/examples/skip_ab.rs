//! A/B of the terminal ER-SDE step (`GenerateRequest::terminal`): one full quality-preset
//! trajectory per prompt and seed, decoding the evaluated result (A), the last step's input
//! `x*` (B, `TerminalStep::Skip`) and `x* - sigma v_prev` (C,
//! `TerminalStep::PreviousVelocity`), with PSNR and max pixel difference against A.
//!
//! ```sh
//! cargo run --release --features metal --example skip_ab -- DIT TE TOKENIZER VAE OUT_DIR [SEEDS]
//! ```

use std::path::{Path, PathBuf};
use std::time::Instant;

use semantic_image_local::{
    CancelToken, DeviceKind, GenerateRequest, ModelPaths, PipelineOptions, RgbImage, Tensor,
    Txt2Img,
};

/// Prompts covering skin, hair, lettering, fabric patterns and a dark gradient.
const PROMPTS: [&str; 4] = [
    "A casual smartphone photo of a red fox sitting in a snowy forest, natural light",
    "Close-up portrait of an elderly fisherman with weathered skin, grey stubble and wet hair, \
     overcast harbor light",
    "A hand-painted shop sign reading \"BAKERY & CAFE, OPEN DAILY 7-19\" above a window \
     display of pastries, street photo",
    "A woman in a houndstooth wool coat walking at dusk past a dimly lit brick wall, deep \
     shadows, smooth night sky gradient",
];

fn to_rgb(t: &Tensor) -> semantic_image_local::Result<RgbImage> {
    let (_, _, h, w) = t.dims4()?;
    let chw: Vec<f32> = t
        .to_device(&semantic_image_local::Device::Cpu)?
        .to_dtype(semantic_image_local::DType::F32)?
        .flatten_all()?
        .to_vec1()?;
    Ok(RgbImage::from_chw_f32(&chw, w as u32, h as u32)?)
}

/// `(psnr dB, max abs diff)` of two 8-bit images.
fn compare(a: &RgbImage, b: &RgbImage) -> (f64, u8) {
    let mut se = 0f64;
    let mut max = 0u8;
    for (x, y) in a.data.iter().zip(&b.data) {
        let d = x.abs_diff(*y);
        max = max.max(d);
        se += (d as f64).powi(2);
    }
    let mse = se / a.data.len() as f64;
    let psnr = match mse {
        0.0 => f64::INFINITY,
        m => 10.0 * (255.0f64 * 255.0 / m).log10(),
    };
    (psnr, max)
}

fn save(img: &RgbImage, path: &Path) -> semantic_image_local::Result<()> {
    img.write_png(std::fs::File::create(path)?)?;
    Ok(())
}

fn main() -> semantic_image_local::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        a.len() >= 5,
        "usage: DIT TE TOKENIZER VAE OUT_DIR [SEEDS, comma-separated]"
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
    std::fs::create_dir_all(&out)?;
    let seeds: Vec<u64> = a
        .get(5)
        .map_or("1550003098,7".into(), |s| s.clone())
        .split(',')
        .map(|s| s.parse().expect("seed"))
        .collect();
    let device = if cfg!(feature = "metal") {
        DeviceKind::Metal.device()?
    } else {
        DeviceKind::Cpu.device()?
    };
    let mut pipe = Txt2Img::new(paths, PipelineOptions::new(device))?;
    let cancel = CancelToken::new();
    println!("prompt seed | B=skip: psnr dB, max | C=prev-velocity: psnr dB, max | time");
    for (pi, prompt) in PROMPTS.iter().enumerate() {
        for &seed in &seeds {
            let req = GenerateRequest {
                prompt: prompt.to_string(),
                seed,
                capture_terminal: true,
                ..Default::default()
            };
            let t = Instant::now();
            let evaluated = pipe.generate(&req, &mut |_| {}, &cancel)?;
            let elapsed = t.elapsed();
            let capture = pipe
                .take_terminal_captures()
                .pop()
                .expect("one terminal capture");
            let skip = to_rgb(&pipe.decode(&capture.input, &mut |_| {})?)?;
            let prev = match &capture.previous_velocity {
                Some(l) => Some(to_rgb(&pipe.decode(l, &mut |_| {})?)?),
                None => None,
            };
            let stem = format!("p{pi}_s{seed}");
            save(&evaluated, &out.join(format!("{stem}_a_evaluated.png")))?;
            save(&skip, &out.join(format!("{stem}_b_skip.png")))?;
            let (pb, mb) = compare(&skip, &evaluated);
            let c = match &prev {
                Some(img) => {
                    save(img, &out.join(format!("{stem}_c_prev_velocity.png")))?;
                    let (p, m) = compare(img, &evaluated);
                    format!("{p:6.2}, {m:3}")
                }
                None => "-".into(),
            };
            println!(
                "p{pi} {seed} | {pb:6.2}, {mb:3} | {c} | {:.1} s (sigma_last {:.6})",
                elapsed.as_secs_f64(),
                capture.sigma
            );
        }
    }
    Ok(())
}
