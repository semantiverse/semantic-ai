//! CPU pixel ops: fit-cover (init images), reference sizing, and the resizes of ComfyUI's
//! `ImageScale*` nodes (our filters: pixels may differ slightly from ComfyUI's).

use candle_core::{Device, Tensor};
use semantic_image_core::image_io::RgbImage;
use semantic_image_core::workflow::ops::{MaskFit, PixelOp, ResizeMethod};

use crate::sampler::{self, LatentUpscale};
use crate::{Error, Result};

/// An image as `[1, 3, H, W]` f32 in `[0, 1]` on the CPU, center-cropped to the aspect of
/// `width x height` and resized to it: box-averaged by the largest integer factor that keeps it
/// at least the target size (so downscaling does not alias), then bicubic.
pub fn fit_cover(image: &RgbImage, width: usize, height: usize) -> Result<Tensor> {
    let (iw, ih) = (image.width as usize, image.height as usize);
    if iw == 0 || ih == 0 {
        return Err(Error::invalid_input("empty input image"));
    }
    // The largest centered crop with the target aspect.
    let (cw, ch) = match iw * height > ih * width {
        true => (((ih * width) as f64 / height as f64).round() as usize, ih),
        false => (iw, ((iw * height) as f64 / width as f64).round() as usize),
    };
    let (cw, ch) = (cw.clamp(1, iw), ch.clamp(1, ih));
    let (x0, y0) = ((iw - cw) / 2, (ih - ch) / 2);
    let k = (cw / width).min(ch / height).max(1);
    let (bw, bh) = (cw / k, ch / k);
    let (x0, y0) = (x0 + (cw - bw * k) / 2, y0 + (ch - bh * k) / 2);
    let mut chw = vec![0f32; 3 * bw * bh];
    let scale = 1.0 / (255.0 * (k * k) as f32);
    for y in 0..bh {
        for x in 0..bw {
            let mut sum = [0u32; 3];
            for dy in 0..k {
                let row = (y0 + y * k + dy) * iw + x0 + x * k;
                let (pixels, _) = image.data[row * 3..(row + k) * 3].as_chunks::<3>();
                for p in pixels {
                    for c in 0..3 {
                        sum[c] += p[c] as u32;
                    }
                }
            }
            for c in 0..3 {
                chw[(c * bh + y) * bw + x] = sum[c] as f32 * scale;
            }
        }
    }
    let t = Tensor::from_vec(chw, (1, 3, bh, bw), &Device::Cpu)?;
    Ok(sampler::upscale_latent(&t, height, width, LatentUpscale::Bicubic)?.clamp(0f32, 1f32)?)
}

/// An inpainting mask as `[1, 1, H, W]` f32 in `[0, 1]` on the CPU (1 = repaint): one channel
/// of `image`, fit-covered exactly like an init image of the same size (so the two stay
/// aligned), then blurred by `fit.blur` pixels.
pub fn fit_mask(image: &RgbImage, fit: &MaskFit) -> Result<Tensor> {
    let (w, h) = (fit.width as usize, fit.height as usize);
    let rgb = fit_cover(image, w, h)?;
    let mut m: Vec<f32> = rgb
        .narrow(1, fit.channel as usize, 1)?
        .flatten_all()?
        .to_vec1()?;
    blur_plane(&mut m, w, h, fit.blur as f32 / 2.0);
    Ok(Tensor::from_vec(m, (1, 1, h, w), &Device::Cpu)?)
}

/// A separable Gaussian blur of a `w x h` plane (edges clamped); `sigma` in pixels.
pub(crate) fn blur_plane(m: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.0 {
        return;
    }
    let r = (3.0 * sigma).ceil() as isize;
    let mut k: Vec<f32> = (-r..=r)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    let mut tmp = vec![0f32; m.len()];
    let clamp = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = k
                .iter()
                .enumerate()
                .map(|(j, kj)| kj * m[y * w + clamp(x as isize + j as isize - r, w)])
                .sum();
        }
    }
    for y in 0..h {
        for x in 0..w {
            m[y * w + x] = k
                .iter()
                .enumerate()
                .map(|(j, kj)| kj * tmp[clamp(y as isize + j as isize - r, h) * w + x])
                .sum();
        }
    }
}

/// `ImageCompositeMasked` at (0, 0): `source * mask + destination * (1 - mask)`, with
/// `destination` the fit init pixels (`[1, 3, H, W]` in `[0, 1]`) and `mask` `[1, 1, H, W]`,
/// so that where the mask is 0 the result is exactly the init image.
pub fn composite(source: &RgbImage, destination: &Tensor, mask: &Tensor) -> Result<RgbImage> {
    let (_, _, h, w) = destination.dims4()?;
    let (_, _, mh, mw) = mask.dims4()?;
    if (source.width as usize, source.height as usize) != (w, h) || (mw, mh) != (w, h) {
        return Err(Error::invalid_input(format!(
            "the inpainting composite needs one size: image {}x{}, init image {w}x{h}, mask \
             {mw}x{mh}",
            source.width, source.height
        )));
    }
    let dst: Vec<f32> = destination.flatten_all()?.to_vec1()?;
    let m: Vec<f32> = mask.flatten_all()?.to_vec1()?;
    let mut data = Vec::with_capacity(w * h * 3);
    for (i, p) in source.data.as_chunks::<3>().0.iter().enumerate() {
        let a = m[i].clamp(0.0, 1.0);
        for c in 0..3 {
            let d = dst[c * w * h + i] * 255.0;
            let v = p[c] as f32 * a + d * (1.0 - a);
            data.push(v.round().clamp(0.0, 255.0) as u8);
        }
    }
    Ok(RgbImage::new(w as u32, h as u32, data)?)
}

/// `SIMaskFill`: `image` (`[1, 3, H, W]` pixels in `[0, 1]`) with its masked area (mask at
/// least 0.5) painted black, as 8-bit RGB.
pub fn fill_mask(image: &Tensor, mask: &Tensor) -> Result<RgbImage> {
    let (_, _, h, w) = image.dims4()?;
    let (_, _, mh, mw) = mask.dims4()?;
    if (mw, mh) != (w, h) {
        return Err(Error::invalid_input(format!(
            "the mask ({mw}x{mh}) must have the image's size ({w}x{h})"
        )));
    }
    let px: Vec<f32> = image.flatten_all()?.to_vec1()?;
    let m: Vec<f32> = mask.flatten_all()?.to_vec1()?;
    let mut data = Vec::with_capacity(w * h * 3);
    for (i, &mi) in m.iter().enumerate() {
        for c in 0..3 {
            let v = if mi >= 0.5 {
                0.0
            } else {
                px[c * w * h + i] * 255.0
            };
            data.push(v.round().clamp(0.0, 255.0) as u8);
        }
    }
    Ok(RgbImage::new(w as u32, h as u32, data)?)
}

/// The size of a reference image: its own, scaled down (never up) to at most `budget` pixels,
/// rounded to multiples of `multiple`.
pub fn ref_size(width: u32, height: u32, budget: usize, multiple: usize) -> (usize, usize) {
    let (w, h) = (width as f64, height as f64);
    let scale = (budget as f64 / (w * h)).sqrt().min(1.0);
    let round = |v: f64| (((v * scale) / multiple as f64).round() as usize).max(1) * multiple;
    (round(w), round(h))
}

/// An 8-bit image as `[1, 3, H, W]` f32 in `[0, 1]` on the CPU.
pub fn to_pixels(image: &RgbImage) -> Result<Tensor> {
    let (w, h) = (image.width as usize, image.height as usize);
    let mut chw = vec![0f32; 3 * w * h];
    for (i, p) in image.data.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            chw[c * w * h + i] = p[c] as f32 / 255.0;
        }
    }
    Ok(Tensor::from_vec(chw, (1, 3, h, w), &Device::Cpu)?)
}

/// What a pixel op produces.
pub enum PixelOut {
    Rgb(RgbImage),
    Pixels(Tensor),
}

/// Runs a pixel op on an RGB image. `multiple` is the latent format's size multiple (for
/// reference sizing).
pub fn apply(op: &PixelOp, image: &RgbImage, multiple: usize) -> Result<PixelOut> {
    Ok(match *op {
        PixelOp::FitCover { width, height } => {
            PixelOut::Pixels(fit_cover(image, width as usize, height as usize)?)
        }
        PixelOp::FitReference { max_pixels, count } => {
            let budget = max_pixels as usize / count.max(1) as usize;
            let (w, h) = ref_size(image.width, image.height, budget, multiple);
            PixelOut::Pixels(fit_cover(image, w, h)?)
        }
        PixelOp::Scale {
            width,
            height,
            method,
            crop,
        } => {
            let src = match crop {
                true => center_crop(image, width, height),
                false => image.clone(),
            };
            PixelOut::Rgb(resize(&src, width, height, method))
        }
        PixelOp::ScaleBy { factor, method } => {
            let w = ((image.width as f64 * factor).round() as u32).max(1);
            let h = ((image.height as f64 * factor).round() as u32).max(1);
            PixelOut::Rgb(resize(image, w, h, method))
        }
        PixelOp::ScaleToTotal {
            megapixels,
            method,
            steps,
        } => {
            // ComfyUI: scale = sqrt(total / (w·h)), sides rounded to `resolution_steps`.
            let total = megapixels * 1024.0 * 1024.0;
            let scale = (total / (image.width as f64 * image.height as f64)).sqrt();
            let s = steps.max(1) as f64;
            let w = (((image.width as f64 * scale) / s).round() * s).max(s) as u32;
            let h = (((image.height as f64 * scale) / s).round() * s).max(s) as u32;
            PixelOut::Rgb(resize(image, w, h, method))
        }
    })
}

/// The largest centered crop of `image` with the aspect of `width x height`.
fn center_crop(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    let (iw, ih) = (image.width as u64, image.height as u64);
    let (cw, ch) = match iw * height as u64 > ih * width as u64 {
        true => ((ih * width as u64 / height as u64).max(1), ih),
        false => (iw, (iw * height as u64 / width as u64).max(1)),
    };
    let (x0, y0) = ((iw - cw) / 2, (ih - ch) / 2);
    let mut data = Vec::with_capacity((cw * ch * 3) as usize);
    for y in y0..y0 + ch {
        let row = ((y * iw + x0) * 3) as usize;
        data.extend_from_slice(&image.data[row..row + (cw * 3) as usize]);
    }
    RgbImage {
        width: cw as u32,
        height: ch as u32,
        data,
    }
}

fn kernel(method: ResizeMethod) -> (f64, fn(f64) -> f64) {
    fn tri(x: f64) -> f64 {
        (1.0 - x.abs()).max(0.0)
    }
    fn cubic(x: f64) -> f64 {
        // Keys, a = -0.75 (torch / PIL-like).
        let a = -0.75;
        let x = x.abs();
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
        } else {
            0.0
        }
    }
    fn lanczos(x: f64) -> f64 {
        let x = x.abs();
        if x < 1e-12 {
            1.0
        } else if x < 3.0 {
            let px = std::f64::consts::PI * x;
            3.0 * px.sin() * (px / 3.0).sin() / (px * px)
        } else {
            0.0
        }
    }
    fn boxk(x: f64) -> f64 {
        if (-0.5..0.5).contains(&x) { 1.0 } else { 0.0 }
    }
    match method {
        ResizeMethod::Bilinear => (1.0, tri),
        ResizeMethod::Bicubic => (2.0, cubic),
        ResizeMethod::Lanczos => (3.0, lanczos),
        ResizeMethod::Area | ResizeMethod::Nearest => (0.5, boxk),
    }
}

/// Resamples one axis: `src` has `n` samples of `stride` channels-interleaved lines.
fn weights(src: usize, dst: usize, method: ResizeMethod) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f64 / dst as f64;
    let (support, k) = kernel(method);
    let filter_scale = scale.max(1.0);
    let support = support * filter_scale;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            if method == ResizeMethod::Nearest {
                let j = (center.floor() as usize).min(src - 1);
                return (j, vec![1.0]);
            }
            let lo = ((center - support).floor().max(0.0)) as usize;
            let hi = ((center + support).ceil() as usize).min(src);
            let mut w: Vec<f64> = (lo..hi)
                .map(|j| k((j as f64 + 0.5 - center) / filter_scale))
                .collect();
            let sum: f64 = w.iter().sum();
            if sum.abs() > 1e-12 {
                for v in &mut w {
                    *v /= sum;
                }
            } else {
                w = vec![0.0; hi - lo];
                let j = (center.floor() as usize).clamp(lo, hi - 1);
                w[j - lo] = 1.0;
            }
            (lo, w.into_iter().map(|v| v as f32).collect())
        })
        .collect()
}

/// Resizes an 8-bit RGB image.
pub fn resize(image: &RgbImage, width: u32, height: u32, method: ResizeMethod) -> RgbImage {
    let (sw, sh) = (image.width as usize, image.height as usize);
    let (dw, dh) = (width.max(1) as usize, height.max(1) as usize);
    if (sw, sh) == (dw, dh) {
        return image.clone();
    }
    let wx = weights(sw, dw, method);
    let wy = weights(sh, dh, method);
    // Horizontal pass to f32.
    let mut tmp = vec![0f32; sh * dw * 3];
    for y in 0..sh {
        let row = &image.data[y * sw * 3..(y + 1) * sw * 3];
        for (x, (lo, w)) in wx.iter().enumerate() {
            let mut acc = [0f32; 3];
            for (k, &wk) in w.iter().enumerate() {
                let p = (lo + k) * 3;
                for c in 0..3 {
                    acc[c] += wk * row[p + c] as f32;
                }
            }
            tmp[(y * dw + x) * 3..(y * dw + x) * 3 + 3].copy_from_slice(&acc);
        }
    }
    let mut data = vec![0u8; dh * dw * 3];
    for (y, (lo, w)) in wy.iter().enumerate() {
        for x in 0..dw {
            let mut acc = [0f32; 3];
            for (k, &wk) in w.iter().enumerate() {
                let p = ((lo + k) * dw + x) * 3;
                for c in 0..3 {
                    acc[c] += wk * tmp[p + c];
                }
            }
            for c in 0..3 {
                data[(y * dw + x) * 3 + c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage {
        width: dw as u32,
        height: dh as u32,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resizes_keep_flat_colors_and_sizes() {
        let img = RgbImage::new(10, 6, [200u8, 100, 50].repeat(60)).unwrap();
        for m in [
            ResizeMethod::Nearest,
            ResizeMethod::Bilinear,
            ResizeMethod::Bicubic,
            ResizeMethod::Area,
            ResizeMethod::Lanczos,
        ] {
            for (w, h) in [(5, 3), (23, 17), (10, 6)] {
                let r = resize(&img, w, h, m);
                assert_eq!((r.width, r.height), (w, h));
                assert!(r.data.chunks(3).all(|p| p == [200, 100, 50]), "{m:?}");
            }
        }
        let c = center_crop(&img, 1, 1);
        assert_eq!((c.width, c.height), (6, 6));
        let out = apply(
            &PixelOp::ScaleToTotal {
                megapixels: 0.140625,
                method: ResizeMethod::Area,
                steps: 16,
            },
            &RgbImage::new(1000, 1000, vec![0; 3_000_000]).unwrap(),
            16,
        )
        .unwrap();
        let PixelOut::Rgb(out) = out else { panic!() };
        assert_eq!((out.width, out.height), (384, 384));
    }

    #[test]
    fn masks_fit_blur_and_composite() {
        // A 32x16 mask, white on the right half; fit to 16x8 like an init image.
        let mut data = vec![0u8; 32 * 16 * 3];
        for y in 0..16 {
            for x in 16..32 {
                data[(y * 32 + x) * 3..(y * 32 + x) * 3 + 3].copy_from_slice(&[255, 0, 0]);
            }
        }
        let img = RgbImage::new(32, 16, data).unwrap();
        let fit = |channel, blur| MaskFit {
            channel,
            width: 16,
            height: 8,
            blur,
        };
        let m: Vec<f32> = fit_mask(&img, &fit(0, 0))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_eq!(m.len(), 16 * 8);
        assert!(m[0] < 1e-3 && (m[15] - 1.0).abs() < 1e-3);
        // Green is empty.
        let g = fit_mask(&img, &fit(1, 0)).unwrap();
        assert!(g.max_all().unwrap().to_scalar::<f32>().unwrap() < 1e-3);
        // A blur softens the edge but keeps the far ends.
        let b: Vec<f32> = fit_mask(&img, &fit(0, 4))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert!(b[7] > 0.05 && b[8] < 0.95);
        assert!(b[0] < 0.01 && b[15] > 0.99);

        // The composite is the destination where the mask is 0 and the source where it is 1.
        let mask = fit_mask(&img, &fit(0, 0)).unwrap();
        let dst = to_pixels(&RgbImage::new(16, 8, [10u8, 20, 30].repeat(128)).unwrap()).unwrap();
        let src = RgbImage::new(16, 8, [200u8, 100, 50].repeat(128)).unwrap();
        let out = composite(&src, &dst, &mask).unwrap();
        assert_eq!(&out.data[..3], &[10, 20, 30]);
        assert_eq!(&out.data[15 * 3..16 * 3], &[200, 100, 50]);
        assert!(
            composite(
                &src,
                &dst,
                &fit_mask(
                    &img,
                    &MaskFit {
                        width: 8,
                        height: 4,
                        ..fit(0, 0)
                    }
                )
                .unwrap()
            )
            .is_err()
        );
    }
}
