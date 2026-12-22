//! Inpainting at the input image's own size, or around the mask at the model's resolution
//! ("crop and stitch"): the request runs on a region of the image (the whole image, or the
//! mask's surroundings) resized to a generation size, and every output is resized back and
//! blended into the original image through the mask ([`Stitch`]). The unmasked pixels are the
//! original's, at its size.

use semantic_image_core::image_io::RgbImage;

use crate::{Error, Result};

/// Which part of the image is generated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InpaintArea {
    /// The whole image at its own size (multiples of 16, at most `max_side`).
    #[default]
    Image,
    /// A region around the mask at the model's native resolution: as much of the image as
    /// that resolution holds at full detail (the native pixel count, 1:1, the image's shape,
    /// centered on the mask), so the model sees the most context; more detail for small areas
    /// of large images, and less to compute.
    Mask,
}

impl InpaintArea {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "image" => Some(Self::Image),
            "mask" => Some(Self::Mask),
            _ => None,
        }
    }
}

/// Where the outputs of a request go: resized to `rect` and blended into `canvas` through
/// `mask` (the canvas's size; white = repaint), its edge blurred by `blur` canvas pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct Stitch {
    pub canvas: RgbImage,
    pub mask: RgbImage,
    /// x, y, width, height in the canvas.
    pub rect: (u32, u32, u32, u32),
    pub blur: u32,
}

/// The request's inputs for an inpainting area.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// The init image and mask at the generation size.
    pub init: RgbImage,
    pub mask: RgbImage,
    pub width: u32,
    pub height: u32,
    /// The mask blur at the generation size.
    pub blur: u32,
    pub stitch: Stitch,
}

/// The least context around the mask's box on each side (area [`InpaintArea::Mask`]): this
/// fraction of the box's extent, at least [`MIN_CONTEXT`] pixels. It matters only for masks
/// too large for the native region (otherwise the region is larger anyway).
const CONTEXT: f64 = 0.25;
const MIN_CONTEXT: u32 = 64;
/// The most elongated region (long side / short side).
const MAX_ASPECT: f64 = 2.5;

/// Prepares `image` and `mask` (same size; white = repaint, red channel) for `area`.
/// `native_pixels` is the model's resolution (width × height of its default size), for the
/// mask area; `max_side` bounds the generation size.
pub fn prepare(
    image: &RgbImage,
    mask: &RgbImage,
    blur: u32,
    area: InpaintArea,
    native_pixels: u64,
    max_side: u32,
) -> Result<Prepared> {
    let (w, h) = (image.width, image.height);
    if (mask.width, mask.height) != (w, h) {
        return Err(Error::invalid_input(format!(
            "the mask ({}x{}) must have the image's size ({w}x{h})",
            mask.width, mask.height
        )));
    }
    let rect = match area {
        InpaintArea::Image => (0, 0, w, h),
        InpaintArea::Mask => {
            let b = bbox(mask)
                .ok_or_else(|| Error::invalid_input("the mask selects nothing to repaint"))?;
            region(b, w, h, native_pixels as f64)
        }
    };
    let (rw, rh) = (rect.2 as f64, rect.3 as f64);
    // The generation size: the region's own (image area) or scaled to the model's
    // resolution (mask area), within max_side, in multiples of 16.
    let mut scale = match area {
        InpaintArea::Image => 1.0,
        InpaintArea::Mask => (native_pixels as f64 / (rw * rh)).sqrt(),
    };
    scale = scale.min(max_side as f64 / rw.max(rh));
    let snap = |v: f64| (((v / 16.0).round() as u32).max(1) * 16).min(max_side / 16 * 16);
    let (gw, gh) = (snap(rw * scale), snap(rh * scale));
    let crop = |img: &RgbImage| crop(img, rect);
    let (init, small_mask) = (crop(image), crop(mask));
    let resize = |img: RgbImage| match (img.width, img.height) == (gw, gh) {
        true => img,
        false => img.resize_exact(gw, gh),
    };
    // The blur is given in output pixels: the original's for the stitch.
    let blur_gen = ((blur as f64) * gw as f64 / rw).round() as u32;
    Ok(Prepared {
        init: resize(init),
        mask: resize(small_mask),
        width: gw,
        height: gh,
        blur: blur_gen.min(256),
        stitch: Stitch {
            canvas: image.clone(),
            mask: mask.clone(),
            rect,
            blur,
        },
    })
}

/// The bounding box (x0, y0, x1, y1 exclusive) of the mask's repainted pixels (red ≥ 128).
fn bbox(mask: &RgbImage) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = (mask.width, mask.height);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            if mask.data[((y * w + x) * 3) as usize] >= 128 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1, y1))
}

/// The region of area [`InpaintArea::Mask`]: `native` pixels (the most context at 1:1) in the
/// image's shape (at most [`MAX_ASPECT`] elongated), grown to hold the mask's box with
/// [`CONTEXT`], inside the image (area moved to the other side where an edge cuts it),
/// centered on the mask.
fn region(b: (u32, u32, u32, u32), w: u32, h: u32, native: f64) -> (u32, u32, u32, u32) {
    let (fw, fh) = (w as f64, h as f64);
    let (bw, bh) = ((b.2 - b.0) as f64, (b.3 - b.1) as f64);
    let pad = |v: f64| (v * CONTEXT).max(MIN_CONTEXT as f64);
    let (need_w, need_h) = (bw + 2.0 * pad(bw), bh + 2.0 * pad(bh));
    let aspect = (fw / fh).clamp(1.0 / MAX_ASPECT, MAX_ASPECT);
    let mut rw = (native * aspect).sqrt().max(need_w);
    let mut rh = (native / aspect).sqrt().max(need_h);
    if rw > fw {
        rw = fw;
        rh = rh.max(native / rw);
    }
    if rh > fh {
        rh = fh;
        rw = rw.max(native / rh).min(fw);
    }
    let rw = (rw.round() as u32).clamp(1, w);
    let rh = (rh.min(fh).round() as u32).clamp(1, h);
    // Centered on the mask, shifted to stay inside the image.
    let cx = (b.0 + b.2) as f64 / 2.0;
    let cy = (b.1 + b.3) as f64 / 2.0;
    let x = ((cx - rw as f64 / 2.0).round().max(0.0) as u32).min(w - rw);
    let y = ((cy - rh as f64 / 2.0).round().max(0.0) as u32).min(h - rh);
    (x, y, rw, rh)
}

fn crop(img: &RgbImage, (x, y, w, h): (u32, u32, u32, u32)) -> RgbImage {
    if (x, y, w, h) == (0, 0, img.width, img.height) {
        return img.clone();
    }
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for row in y..y + h {
        let start = ((row * img.width + x) * 3) as usize;
        data.extend_from_slice(&img.data[start..start + (w * 3) as usize]);
    }
    RgbImage::new(w, h, data).expect("a crop of a valid image")
}

impl Stitch {
    /// `output` (the generation size) blended into the canvas: resized to the region and
    /// pasted through the blurred mask; the rest of the canvas is unchanged.
    pub fn apply(&self, output: &RgbImage) -> RgbImage {
        let (x, y, rw, rh) = self.rect;
        let patch = match (output.width, output.height) == (rw, rh) {
            true => output.clone(),
            false => output.resize_exact(rw, rh),
        };
        let mut m: Vec<f32> = crop(&self.mask, self.rect)
            .data
            .iter()
            .step_by(3)
            .map(|&v| v as f32 / 255.0)
            .collect();
        crate::exec::ops::pixel::blur_plane(
            &mut m,
            rw as usize,
            rh as usize,
            self.blur as f32 / 2.0,
        );
        let mut out = self.canvas.clone();
        let cw = self.canvas.width;
        for j in 0..rh {
            for i in 0..rw {
                let a = m[(j * rw + i) as usize].clamp(0.0, 1.0);
                if a <= 0.0 {
                    continue;
                }
                let src = ((j * rw + i) * 3) as usize;
                let dst = (((y + j) * cw + x + i) * 3) as usize;
                for c in 0..3 {
                    let v = patch.data[src + c] as f32 * a + out.data[dst + c] as f32 * (1.0 - a);
                    out.data[dst + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> RgbImage {
        let mut data = vec![];
        for y in 0..h {
            for x in 0..w {
                data.extend(f(x, y));
            }
        }
        RgbImage::new(w, h, data).unwrap()
    }

    #[test]
    fn image_area_keeps_the_size_and_unmasked_pixels() {
        let img = image(1000, 750, |x, y| [(x % 256) as u8, (y % 256) as u8, 7]);
        let mask = image(1000, 750, |x, _| if x >= 500 { [255; 3] } else { [0; 3] });
        let p = prepare(&img, &mask, 0, InpaintArea::Image, 1 << 20, 2048).unwrap();
        // Multiples of 16 near the image's own size.
        assert_eq!((p.width, p.height), (1008, 752));
        assert_eq!((p.init.width, p.mask.height), (1008, 752));
        let white = image(1008, 752, |_, _| [255; 3]);
        let out = p.stitch.apply(&white);
        assert_eq!((out.width, out.height), (1000, 750));
        for y in [0, 300, 749] {
            let row = (y * 1000 * 3) as usize;
            // Left half: the original exactly; right half: the output.
            assert_eq!(out.data[row..row + 1500], img.data[row..row + 1500]);
            assert!(out.data[row + 1503..row + 3000].iter().all(|&v| v == 255));
        }
    }

    #[test]
    fn mask_area_crops_around_the_mask_at_native_size() {
        let img = image(2000, 1500, |x, y| [(x % 256) as u8, (y % 256) as u8, 7]);
        // A 100x100 area near the right edge.
        let inside = |x: u32, y: u32| (1850..1950).contains(&x) && (700..800).contains(&y);
        let mask = image(
            2000,
            1500,
            |x, y| if inside(x, y) { [255; 3] } else { [0; 3] },
        );
        let p = prepare(&img, &mask, 8, InpaintArea::Mask, 1024 * 1024, 2048).unwrap();
        let (x, y, w, h) = p.stitch.rect;
        // As much context as the native resolution holds at 1:1: about 1 MP in the image's
        // 4:3 shape, holding the mask, inside the image (shifted from the right edge).
        let area = w as f64 * h as f64;
        assert!((area / (1024.0 * 1024.0) - 1.0).abs() < 0.01, "{w}x{h}");
        assert!(((w as f64 / h as f64) - 4.0 / 3.0).abs() < 0.01, "{w}x{h}");
        assert_eq!(x + w, 2000);
        assert!(x <= 1850 - 64 && y <= 700 - 64 && y + h >= 800 + 64);
        // Generated at about 1:1 (multiples of 16), the blur as given.
        assert!(
            (p.width as f64 / w as f64 - 1.0).abs() < 0.02,
            "{}x{}",
            p.width,
            p.height
        );
        assert_eq!(p.blur, 8);
        let out = p.stitch.apply(&image(p.width, p.height, |_, _| [255; 3]));
        assert_eq!((out.width, out.height), (2000, 1500));
        // Far from the mask: unchanged; inside: the output.
        let at = |img: &RgbImage, x: u32, y: u32| {
            let i = ((y * 2000 + x) * 3) as usize;
            img.data[i..i + 3].to_vec()
        };
        assert_eq!(at(&out, 10, 10), at(&img, 10, 10));
        assert_eq!(at(&out, 1700, 750), at(&img, 1700, 750));
        assert_eq!(at(&out, 1900, 750), vec![255; 3]);
        // A mask larger than the native region: its box with context, scaled down.
        let big = |x: u32, y: u32| (200..1700).contains(&x) && (100..1300).contains(&y);
        let mask = image(2000, 1500, |x, y| if big(x, y) { [255; 3] } else { [0; 3] });
        let p = prepare(&img, &mask, 8, InpaintArea::Mask, 1024 * 1024, 2048).unwrap();
        let (x, y, w, h) = p.stitch.rect;
        assert!(x <= 200 - 64 && x + w >= 1700 + 64 && y <= 100 - 64 && y + h >= 1300 + 64);
        let px = p.width as f64 * p.height as f64;
        assert!(
            (px / (1024.0 * 1024.0) - 1.0).abs() < 0.05,
            "{}x{}",
            p.width,
            p.height
        );
        // An image smaller than the native region: all of it.
        let small = image(800, 600, |x, y| [(x % 256) as u8, (y % 256) as u8, 7]);
        let mask = image(
            800,
            600,
            |x, y| if x < 50 && y < 50 { [255; 3] } else { [0; 3] },
        );
        let p = prepare(&small, &mask, 8, InpaintArea::Mask, 1024 * 1024, 2048).unwrap();
        assert_eq!(p.stitch.rect, (0, 0, 800, 600));
        // An empty mask is refused.
        let empty = image(2000, 1500, |_, _| [0; 3]);
        assert!(prepare(&img, &empty, 0, InpaintArea::Mask, 1 << 20, 2048).is_err());
    }
}
