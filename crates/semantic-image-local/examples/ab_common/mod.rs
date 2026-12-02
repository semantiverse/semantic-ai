//! Helpers shared by the A/B examples: image metrics, contact sheets, argument lists.

#![allow(dead_code)]

use std::path::Path;

use semantic_image_local::RgbImage;

pub fn psnr(a: &RgbImage, b: &RgbImage) -> f64 {
    let se: f64 = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum();
    let mse = se / a.data.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

/// Mean SSIM on luma over 8x8 windows (no Gaussian weighting).
pub fn ssim(a: &RgbImage, b: &RgbImage) -> f64 {
    let (w, h) = (a.width as usize, a.height as usize);
    let luma = |img: &RgbImage, x: usize, y: usize| {
        let i = 3 * (y * w + x);
        0.299 * img.data[i] as f64 + 0.587 * img.data[i + 1] as f64 + 0.114 * img.data[i + 2] as f64
    };
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let mut total = 0.0;
    let mut n = 0usize;
    for by in (0..h.saturating_sub(7)).step_by(8) {
        for bx in (0..w.saturating_sub(7)).step_by(8) {
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for y in by..by + 8 {
                for x in bx..bx + 8 {
                    let (p, q) = (luma(a, x, y), luma(b, x, y));
                    sa += p;
                    sb += q;
                    saa += p * p;
                    sbb += q * q;
                    sab += p * q;
                }
            }
            let k = 64.0;
            let (ma, mb) = (sa / k, sb / k);
            let (va, vb, cov) = (saa / k - ma * ma, sbb / k - mb * mb, sab / k - ma * mb);
            total += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            n += 1;
        }
    }
    total / n.max(1) as f64
}

/// The images side by side, each scaled to `side` pixels square.
pub fn contact_sheet(images: &[RgbImage], side: u32) -> semantic_image_local::Result<RgbImage> {
    let scaled: Vec<RgbImage> = images.iter().map(|i| i.resize_exact(side, side)).collect();
    let w = side as usize * scaled.len();
    let mut data = vec![0u8; w * side as usize * 3];
    for (k, img) in scaled.iter().enumerate() {
        for y in 0..side as usize {
            let src = &img.data[y * side as usize * 3..(y + 1) * side as usize * 3];
            let dst = (y * w + k * side as usize) * 3;
            data[dst..dst + src.len()].copy_from_slice(src);
        }
    }
    Ok(RgbImage::new(w as u32, side, data)?)
}

pub fn list<T: std::str::FromStr>(arg: Option<&String>, default: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    arg.map_or(default, |s| s.as_str())
        .split(',')
        .map(|s| s.parse().expect("list value"))
        .collect()
}

/// Wired memory in GB (`vm_stat`, 16 KiB pages), to correlate slowdowns.
pub fn wired_gb() -> f64 {
    let out = std::process::Command::new("vm_stat").output();
    out.ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .find(|l| l.starts_with("Pages wired down"))
                .and_then(|l| l.split(':').nth(1))
                .and_then(|v| v.trim().trim_end_matches('.').parse::<f64>().ok())
        })
        .map_or(-1.0, |pages| pages * 16384.0 / 1e9)
}

pub fn save(img: &RgbImage, path: &Path) -> semantic_image_local::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    img.write_png(std::fs::File::create(path)?)?;
    Ok(())
}
