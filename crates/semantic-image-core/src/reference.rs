//! Reference image preprocessing for character references (REFERENCE_PLAN.md, package C).
//!
//! The shipping recipe reproduces the ReID ComfyUI workflow
//! (`yijunwang2/krea2-reid@da2d32b`, `workflow/krea2_reid_comfyui.json`):
//!
//! 1. `LoadImage`: decode, apply the EXIF orientation, convert to RGB, `v / 255` in f32.
//!    Comfy drops alpha (`convert("RGB")`); we composite onto a background by default, see
//!    [`AlphaMode`]. An explicit crop (in oriented pixels) is applied here, never an automatic
//!    one.
//! 2. `ImageScaleToTotalPixels(area, 0.140625 MP, resolution_steps 16)`: scale to about 384²
//!    pixels keeping the aspect ratio, each side `round_half_even(side * s / 16) * 16`, with
//!    `torch.nn.functional.interpolate(mode="area")` (adaptive average pooling).
//! 3. `TextEncodeKrea2OstrisEdit` (ostris/ComfyUI-Krea2-Ostris-Edit@7756566):
//!    - VAE branch: `_fit_area(1024², snap 16)`, a no-op after step 2, so the VAE sees the
//!      step-2 pixels; the encoder maps `[0, 1]` to `[-1, 1]` itself.
//!    - Vision branch: `_fit_area(384², snap 1)` (area downscale only when over the budget),
//!      then Comfy's `process_qwen2vl_images(patch 16, mean = std = 0.5)`: bilinear
//!      (align_corners false, no antialias) to `round_half_even(side / 32) * 32`, then
//!      `(v - 0.5) / 0.5`.
//!
//! Everything here is plain f32 arithmetic in a fixed order, so a view's pixels are a pure
//! function of its [`PreparedView::digest`].

use std::io::Cursor;

use sha2::{Digest, Sha256};

use crate::image_io::RgbImage;
use crate::{Error, Result};

/// Bumped whenever the preprocessing output for a given input could change.
pub const RECIPE_VERSION: &str = "krea2-reid-comfy-v1";

/// What to do with an alpha channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
    /// Composite onto this RGB background (straight alpha, `c a + bg (1 - a)`, rounded).
    Composite([u8; 3]),
    /// Keep the stored color and ignore alpha, like Comfy's `LoadImage` (for parity).
    Drop,
}

impl Default for AlphaMode {
    /// White.
    fn default() -> Self {
        Self::Composite([255, 255, 255])
    }
}

/// Input validation limits, checked from the header before the pixels are decoded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefLimits {
    /// Largest accepted source, in pixels.
    pub max_pixels: u64,
    /// Largest accepted source side.
    pub max_side: u32,
    /// Smallest accepted side of the (cropped) source; smaller images would be upscaled from
    /// almost nothing.
    pub min_side: u32,
    /// Largest accepted `long side / short side` of the (cropped) source. Rounding to the
    /// recipe's grid distorts extreme aspect ratios, and they leave too few pixels for a face.
    pub max_aspect: f64,
}

impl Default for RefLimits {
    /// 64 MP, 16384 px per side, at least 64 px per side, aspect up to 4:1.
    fn default() -> Self {
        Self {
            max_pixels: 64 << 20,
            max_side: 16384,
            min_side: 64,
            max_aspect: 4.0,
        }
    }
}

/// An explicit crop in pixels of the oriented source. It must lie inside the image; it is
/// never clamped or adjusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The preprocessing parameters. [`RefRecipe::default`] is the ReID Comfy recipe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefRecipe {
    /// Target area of the shared resize, in pixels (0.140625 × 1024² = 384²).
    pub total_pixels: f64,
    /// Only downscale to [`Self::total_pixels`] (the Ostris node's `_fit_area` of its VAE
    /// branch) instead of scaling to it (`ImageScaleToTotalPixels`).
    pub downscale_only: bool,
    /// Side multiple of the shared resize (16: VAE factor 8 × DiT patch 2).
    pub snap: u32,
    /// Area budget of the vision branch before its grid snap (384²); only downscales.
    pub vision_max_pixels: f64,
    /// Vision grid multiple: patch 16 × spatial merge 2.
    pub vision_factor: u32,
    /// Vision patch size (the grid is `side / patch`).
    pub vision_patch: u32,
    /// Per-channel normalisation of the vision pixels, `(v - mean) / std`.
    pub vision_mean: [f32; 3],
    pub vision_std: [f32; 3],
}

impl Default for RefRecipe {
    fn default() -> Self {
        Self {
            total_pixels: 0.140625 * 1024.0 * 1024.0,
            downscale_only: false,
            snap: 16,
            vision_max_pixels: 384.0 * 384.0,
            vision_factor: 32,
            vision_patch: 16,
            vision_mean: [0.5; 3],
            vision_std: [0.5; 3],
        }
    }
}

impl RefRecipe {
    /// The generic Ostris edit node (`TextEncodeKrea2OstrisEdit`): the VAE branch fit to at
    /// most 1024² (downscale only, sides multiples of 16), the vision branch to 384².
    pub fn ostris_edit() -> Self {
        Self {
            total_pixels: 1024.0 * 1024.0,
            downscale_only: true,
            ..Self::default()
        }
    }

    fn hash_into(&self, h: &mut Sha256) {
        h.update(self.total_pixels.to_le_bytes());
        if self.downscale_only {
            h.update(b"downscale-only");
        }
        h.update(self.snap.to_le_bytes());
        h.update(self.vision_max_pixels.to_le_bytes());
        h.update(self.vision_factor.to_le_bytes());
        h.update(self.vision_patch.to_le_bytes());
        for v in self.vision_mean.iter().chain(&self.vision_std) {
            h.update(v.to_le_bytes());
        }
    }
}

/// A decoded source image: oriented, alpha resolved, 8-bit RGB. Its digest covers exactly
/// these canonical pixels.
#[derive(Debug, Clone)]
pub struct SourceImage {
    pub image: RgbImage,
    /// SHA-256 of `"rgb8" | width | height | pixels`.
    pub digest: [u8; 32],
}

impl SourceImage {
    /// Decodes a PNG or JPEG with its EXIF orientation applied. The size is checked against
    /// `limits` from the header, and the decoder's allocation is capped, before any pixel
    /// buffer is allocated.
    pub fn decode(bytes: &[u8], limits: &RefLimits, alpha: AlphaMode) -> Result<Self> {
        use image::ImageDecoder;
        let img_err = |e: image::ImageError| Error::Image(format!("cannot decode image: {e}"));
        let reader = image::ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(Error::Io)?;
        let mut decoder = reader.into_decoder().map_err(img_err)?;
        let (w, h) = decoder.dimensions();
        check_source_size(w, h, limits)?;
        let mut caps = image::Limits::default();
        caps.max_image_width = Some(limits.max_side);
        caps.max_image_height = Some(limits.max_side);
        // RGBA16 is the widest decoded format.
        caps.max_alloc = Some(limits.max_pixels.saturating_mul(8).saturating_add(1 << 20));
        decoder.set_limits(caps).map_err(img_err)?;
        let orientation = decoder.orientation().map_err(img_err)?;
        let mut image = image::DynamicImage::from_decoder(decoder).map_err(img_err)?;
        image.apply_orientation(orientation);
        let rgb = match (image.color().has_alpha(), alpha) {
            (true, AlphaMode::Composite(bg)) => composite(&image.into_rgba8(), bg),
            _ => image.into_rgb8(),
        };
        let (width, height) = rgb.dimensions();
        Ok(Self::from_rgb(RgbImage::new(
            width,
            height,
            rgb.into_raw(),
        )?))
    }

    /// Wraps already decoded, oriented RGB pixels.
    pub fn from_rgb(image: RgbImage) -> Self {
        let mut h = Sha256::new();
        h.update(b"rgb8");
        h.update(image.width.to_le_bytes());
        h.update(image.height.to_le_bytes());
        h.update(&image.data);
        Self {
            digest: h.finalize().into(),
            image,
        }
    }
}

fn check_source_size(w: u32, h: u32, limits: &RefLimits) -> Result<()> {
    if w == 0 || h == 0 {
        return Err(Error::invalid_input("the reference image is empty"));
    }
    if w > limits.max_side || h > limits.max_side || w as u64 * h as u64 > limits.max_pixels {
        return Err(Error::invalid_input(format!(
            "the reference image is {w}x{h}, larger than the limit of {} pixels \
             ({} per side)",
            limits.max_pixels, limits.max_side
        )));
    }
    Ok(())
}

/// Straight-alpha compositing in f32, rounded to 8 bits.
fn composite(rgba: &image::RgbaImage, bg: [u8; 3]) -> image::RgbImage {
    let (w, h) = rgba.dimensions();
    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
    for px in rgba.as_raw().as_chunks::<4>().0 {
        let a = px[3] as f32 / 255.0;
        for c in 0..3 {
            let v = px[c] as f32 * a + bg[c] as f32 * (1.0 - a);
            out.push(v.round().clamp(0.0, 255.0) as u8);
        }
    }
    image::RgbImage::from_raw(w, h, out).expect("the size matches the data")
}

/// Planar f32 pixels `[3, height, width]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanarImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl PlanarImage {
    /// `v / 255` of 8-bit RGB, like Comfy's `LoadImage`.
    pub fn from_rgb(image: &RgbImage) -> Self {
        let plane = image.width as usize * image.height as usize;
        let mut data = vec![0f32; 3 * plane];
        for (i, px) in image.data.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                data[c * plane + i] = px[c] as f32 / 255.0;
            }
        }
        Self {
            width: image.width,
            height: image.height,
            data,
        }
    }

    fn plane(&self, c: usize) -> &[f32] {
        let n = self.width as usize * self.height as usize;
        &self.data[c * n..(c + 1) * n]
    }

    fn crop(&self, r: CropRect) -> Self {
        let (w, h) = (r.width as usize, r.height as usize);
        let mut data = Vec::with_capacity(3 * w * h);
        for c in 0..3 {
            let p = self.plane(c);
            for y in 0..h {
                let row = (r.y as usize + y) * self.width as usize + r.x as usize;
                data.extend_from_slice(&p[row..row + w]);
            }
        }
        Self {
            width: r.width,
            height: r.height,
            data,
        }
    }

    /// `torch.nn.functional.interpolate(mode="area")`, i.e. adaptive average pooling: output
    /// `o` averages inputs `[floor(o in / out), ceil((o + 1) in / out))`, summed row by row in
    /// f32 and divided by the window height, then width.
    pub fn resize_area(&self, width: u32, height: u32) -> Self {
        let (iw, ih) = (self.width as usize, self.height as usize);
        let (ow, oh) = (width as usize, height as usize);
        let start =
            |o: usize, out: usize, inp: usize| ((o * inp) as f32 / out as f32).floor() as usize;
        let end = |o: usize, out: usize, inp: usize| {
            (((o + 1) * inp) as f32 / out as f32).ceil() as usize
        };
        let mut data = Vec::with_capacity(3 * ow * oh);
        for c in 0..3 {
            let p = self.plane(c);
            for oy in 0..oh {
                let (y0, y1) = (start(oy, oh, ih), end(oy, oh, ih));
                for ox in 0..ow {
                    let (x0, x1) = (start(ox, ow, iw), end(ox, ow, iw));
                    let mut sum = 0f32;
                    for y in y0..y1 {
                        for v in &p[y * iw + x0..y * iw + x1] {
                            sum += v;
                        }
                    }
                    data.push(sum / (y1 - y0) as f32 / (x1 - x0) as f32);
                }
            }
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// `torch.nn.functional.interpolate(mode="bilinear", align_corners=False)` without
    /// antialiasing. The same size is the identity.
    pub fn resize_bilinear(&self, width: u32, height: u32) -> Self {
        if (width, height) == (self.width, self.height) {
            return self.clone();
        }
        let (iw, ih) = (self.width as usize, self.height as usize);
        let (ow, oh) = (width as usize, height as usize);
        // (index, next index, weight of next) per output coordinate.
        let taps = |out: usize, inp: usize| -> Vec<(usize, usize, f32)> {
            let scale = inp as f32 / out as f32;
            (0..out)
                .map(|o| {
                    let src = (scale * (o as f32 + 0.5) - 0.5).max(0.0);
                    let i0 = (src as usize).min(inp - 1);
                    let i1 = if i0 < inp - 1 { i0 + 1 } else { i0 };
                    (i0, i1, src - i0 as f32)
                })
                .collect()
        };
        let (ty, tx) = (taps(oh, ih), taps(ow, iw));
        let mut data = Vec::with_capacity(3 * ow * oh);
        for c in 0..3 {
            let p = self.plane(c);
            for &(y0, y1, ly) in &ty {
                for &(x0, x1, lx) in &tx {
                    let top = p[y0 * iw + x0] * (1.0 - lx) + p[y0 * iw + x1] * lx;
                    let bot = p[y1 * iw + x0] * (1.0 - lx) + p[y1 * iw + x1] * lx;
                    data.push(top * (1.0 - ly) + bot * ly);
                }
            }
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// The pixels as 8-bit RGB (`clip(255 v)` truncated), for showing the user what is used.
    pub fn to_rgb(&self) -> Result<RgbImage> {
        RgbImage::from_chw_f32(&self.data, self.width, self.height)
    }
}

/// The vision branch input of one view.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionPixels {
    /// Normalised pixels `[3, height, width]` (`(v - mean) / std`, `[-1, 1]` for Qwen3-VL).
    pub pixels: PlanarImage,
    /// Patch grid (`height / patch`, `width / patch`); both are even (merge 2).
    pub grid_h: u32,
    pub grid_w: u32,
}

impl VisionPixels {
    /// Merged visual tokens: `grid_h * grid_w / 4`.
    pub fn merged_tokens(&self) -> usize {
        self.grid_h as usize * self.grid_w as usize / 4
    }
}

/// One reference view, ready for both conditioning branches.
#[derive(Debug, Clone)]
pub struct PreparedView {
    /// The VAE input `[3, H, W]` in `[0, 1]`, sides multiples of 16 (the encoder maps it to
    /// `[-1, 1]`). `to_rgb` of this is what to show the user.
    pub vae: PlanarImage,
    pub vision: VisionPixels,
    /// The explicit crop applied to the source, if any.
    pub crop: Option<CropRect>,
    pub source_digest: [u8; 32],
    /// Cache key of the prepared pixels: SHA-256 of the recipe version and parameters, the
    /// source digest and the crop.
    pub digest: [u8; 32],
}

impl PreparedView {
    /// Latent grid of the VAE encoding: `(H / 8, W / 8)`.
    pub fn latent_hw(&self) -> (usize, usize) {
        (self.vae.height as usize / 8, self.vae.width as usize / 8)
    }

    /// DiT reference tokens (2x2 patches of the latent).
    pub fn dit_tokens(&self) -> usize {
        let (h, w) = self.latent_hw();
        h * w / 4
    }
}

/// Python's `round` for the non-negative values here: half to even.
fn round_py(v: f64) -> f64 {
    v.round_ties_even()
}

/// The shared resize's output size (`ImageScaleToTotalPixels`).
pub fn scaled_size(width: u32, height: u32, recipe: &RefRecipe) -> (u32, u32) {
    let scale = (recipe.total_pixels / (width as f64 * height as f64)).sqrt();
    let step = recipe.snap as f64;
    let w = round_py(width as f64 * scale / step) * step;
    let h = round_py(height as f64 * scale / step) * step;
    (w as u32, h as u32)
}

/// The Ostris node's `_fit_area`: downscale only, sides rounded to `snap`, at least `snap`.
fn fit_area(width: u32, height: u32, max_pixels: f64, snap: u32) -> (u32, u32) {
    let scale = (max_pixels / (width as f64 * height as f64))
        .sqrt()
        .min(1.0);
    let s = snap as f64;
    let w = (round_py(width as f64 * scale / s) * s).max(s);
    let h = (round_py(height as f64 * scale / s) * s).max(s);
    (w as u32, h as u32)
}

/// Comfy's `process_qwen2vl_images` grid size for an image of `width x height` (no limit
/// applies at these sizes; the min/max pixel clamps are reproduced for completeness).
fn vision_size(width: u32, height: u32, factor: u32) -> (u32, u32) {
    let f = factor as f64;
    let (w, h) = (width as f64, height as f64);
    let mut wb = round_py(w / f) * f;
    let mut hb = round_py(h / f) * f;
    let (min_pixels, max_pixels) = (3136.0, 12845056.0);
    if hb * wb > max_pixels {
        let beta = (h * w / max_pixels).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < min_pixels {
        let beta = (min_pixels / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    (wb as u32, hb as u32)
}

/// Prepares one view of `source` with an optional explicit crop.
///
/// Fails (never adjusts) on a crop outside the image, a (cropped) side below
/// `limits.min_side`, an aspect ratio beyond `limits.max_aspect`, or a degenerate grid.
pub fn prepare_view(
    source: &SourceImage,
    crop: Option<CropRect>,
    recipe: &RefRecipe,
    limits: &RefLimits,
) -> Result<PreparedView> {
    let (sw, sh) = (source.image.width, source.image.height);
    check_source_size(sw, sh, limits)?;
    let (w, h) = match crop {
        None => (sw, sh),
        Some(r) => {
            let inside = r.width > 0
                && r.height > 0
                && r.x as u64 + r.width as u64 <= sw as u64
                && r.y as u64 + r.height as u64 <= sh as u64;
            if !inside {
                return Err(Error::invalid_input(format!(
                    "crop {}x{}+{}+{} is not inside the {sw}x{sh} image",
                    r.width, r.height, r.x, r.y
                )));
            }
            (r.width, r.height)
        }
    };
    if w.min(h) < limits.min_side {
        return Err(Error::invalid_input(format!(
            "the reference is {w}x{h}; each side needs at least {} pixels",
            limits.min_side
        )));
    }
    let aspect = w.max(h) as f64 / w.min(h) as f64;
    if aspect > limits.max_aspect {
        return Err(Error::invalid_input(format!(
            "the reference is {w}x{h} (aspect {aspect:.2}); at most {}:1 is accepted, crop it",
            limits.max_aspect
        )));
    }

    let mut px = PlanarImage::from_rgb(&source.image);
    if let Some(r) = crop {
        px = px.crop(r);
    }
    let (vw, vh) = match recipe.downscale_only {
        true => fit_area(w, h, recipe.total_pixels, recipe.snap),
        false => scaled_size(w, h, recipe),
    };
    if vw < recipe.snap || vh < recipe.snap {
        return Err(Error::invalid_input(format!(
            "the reference {w}x{h} scales to nothing"
        )));
    }
    let vae = px.resize_area(vw, vh);

    // Vision branch: area downscale only if over budget, then the grid snap.
    let (fw, fh) = fit_area(vw, vh, recipe.vision_max_pixels, 1);
    let fitted = match (fw, fh) == (vw, vh) {
        true => vae.clone(),
        false => vae.resize_area(fw, fh),
    };
    let (gw, gh) = vision_size(fw, fh, recipe.vision_factor);
    let mut vis = fitted.resize_bilinear(gw, gh);
    let plane = gw as usize * gh as usize;
    for c in 0..3 {
        let (m, s) = (recipe.vision_mean[c], recipe.vision_std[c]);
        for v in &mut vis.data[c * plane..(c + 1) * plane] {
            *v = (*v - m) / s;
        }
    }
    let vision = VisionPixels {
        pixels: vis,
        grid_h: gh / recipe.vision_patch,
        grid_w: gw / recipe.vision_patch,
    };

    let mut hsh = Sha256::new();
    hsh.update(RECIPE_VERSION.as_bytes());
    recipe.hash_into(&mut hsh);
    hsh.update(source.digest);
    match crop {
        None => hsh.update([0u8]),
        Some(r) => {
            hsh.update([1u8]);
            for v in [r.x, r.y, r.width, r.height] {
                hsh.update(v.to_le_bytes());
            }
        }
    }
    Ok(PreparedView {
        vae,
        vision,
        crop,
        source_digest: source.digest,
        digest: hsh.finalize().into(),
    })
}

/// Lowercase hex of a digest, for logs and cache keys.
pub fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> RgbImage {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&f(x, y));
            }
        }
        RgbImage::new(w, h, data).unwrap()
    }

    #[test]
    fn sizes_follow_comfy() {
        let r = RefRecipe::default();
        assert_eq!(r.total_pixels, 147456.0);
        assert_eq!(scaled_size(1000, 1000, &r), (384, 384));
        assert_eq!(scaled_size(900, 1600, &r), (288, 512));
        assert_eq!(scaled_size(600, 900, &r), (320, 464));
        // Upscales small inputs too, like the node.
        assert_eq!(scaled_size(100, 100, &r), (384, 384));
        // Half-to-even: 432 / 32 = 13.5 -> 14, 336 / 32 = 10.5 -> 10.
        assert_eq!(vision_size(432, 336, 32), (448, 320));
        assert_eq!(fit_area(320, 464, 147456.0, 1), (319, 462));
        assert_eq!(fit_area(384, 384, 147456.0, 1), (384, 384));
        assert_eq!(round_py(2.5), 2.0);
        assert_eq!(round_py(3.5), 4.0);
    }

    #[test]
    fn area_and_bilinear_resize() {
        let img = PlanarImage {
            width: 4,
            height: 2,
            data: (0..24).map(|v| v as f32).collect(),
        };
        // 2x2 windows (integer factor): plain means.
        let a = img.resize_area(2, 1);
        assert_eq!(a.data, [2.5, 4.5, 10.5, 12.5, 18.5, 20.5]);
        // 4 -> 3 columns: windows [0,2), [1,3), [2,4).
        let a = img.resize_area(3, 2);
        assert_eq!(&a.data[..3], &[0.5, 1.5, 2.5]);
        assert_eq!(img.resize_bilinear(4, 2), img);
        // 2x upsample of one row [0, 2]: align_corners=False taps.
        let row = PlanarImage {
            width: 2,
            height: 1,
            data: vec![0.0, 2.0, 0.0, 2.0, 0.0, 2.0],
        };
        let b = row.resize_bilinear(4, 1);
        assert_eq!(&b.data[..4], &[0.0, 0.5, 1.5, 2.0]);
    }

    #[test]
    fn prepare_square_and_mixed() {
        let r = RefRecipe::default();
        let l = RefLimits::default();
        let src = SourceImage::from_rgb(solid(1000, 1000, |x, _| [(x % 256) as u8, 128, 7]));
        let v = prepare_view(&src, None, &r, &l).unwrap();
        assert_eq!((v.vae.width, v.vae.height), (384, 384));
        assert_eq!(v.latent_hw(), (48, 48));
        assert_eq!(v.dit_tokens(), 576);
        assert_eq!((v.vision.grid_h, v.vision.grid_w), (24, 24));
        assert_eq!(v.vision.merged_tokens(), 144);
        // The vision pixels are the VAE pixels normalised to [-1, 1].
        let p = 384 * 384;
        assert!((v.vision.pixels.data[p + 5] - (v.vae.data[p + 5] * 2.0 - 1.0)).abs() < 1e-6);
        assert!((v.vae.data[p] - 128.0 / 255.0).abs() < 1e-6);

        let src = SourceImage::from_rgb(solid(600, 900, |x, y| [x as u8, y as u8, 0]));
        let v = prepare_view(&src, None, &r, &l).unwrap();
        assert_eq!((v.vae.width, v.vae.height), (320, 464));
        assert_eq!((v.vision.pixels.width, v.vision.pixels.height), (320, 448));
        assert_eq!((v.vision.grid_w, v.vision.grid_h), (20, 28));
        assert_eq!(v.latent_hw(), (58, 40));
        assert!(
            v.vision
                .pixels
                .data
                .iter()
                .all(|v| (-1.0..=1.0).contains(v))
        );
    }

    #[test]
    fn crop_validation_and_digests() {
        let r = RefRecipe::default();
        let l = RefLimits::default();
        let src = SourceImage::from_rgb(solid(800, 600, |x, y| [x as u8, y as u8, 3]));
        let crop = CropRect {
            x: 100,
            y: 50,
            width: 400,
            height: 500,
        };
        let a = prepare_view(&src, Some(crop), &r, &l).unwrap();
        let b = prepare_view(&src, Some(crop), &r, &l).unwrap();
        assert_eq!(a.digest, b.digest);
        assert_eq!(a.vae.data, b.vae.data);
        let full = prepare_view(&src, None, &r, &l).unwrap();
        assert_ne!(full.digest, a.digest);
        assert_eq!(full.source_digest, a.source_digest);
        // The crop's top-left pixel is source (100, 50) before resizing: the area window of
        // output (0, 0) starts there.
        let other = SourceImage::from_rgb(solid(800, 600, |x, y| [x as u8, y as u8, 4]));
        assert_ne!(other.digest, src.digest);

        let bad = |c| prepare_view(&src, Some(c), &r, &l).is_err();
        assert!(bad(CropRect {
            x: 500,
            y: 0,
            width: 400,
            height: 100
        }));
        assert!(bad(CropRect {
            x: 0,
            y: 0,
            width: 0,
            height: 100
        }));
        assert!(bad(CropRect {
            x: 0,
            y: 0,
            width: 40,
            height: 100
        })); // below min_side
        assert!(bad(CropRect {
            x: 0,
            y: 0,
            width: 800,
            height: 100
        })); // aspect 8
        let tiny = SourceImage::from_rgb(solid(10, 10, |_, _| [0, 0, 0]));
        assert!(prepare_view(&tiny, None, &r, &l).is_err());
    }

    /// A JPEG with an EXIF APP1 segment carrying `orientation`.
    fn jpeg_with_orientation(img: &RgbImage, orientation: u16) -> Vec<u8> {
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95)
            .encode(
                &img.data,
                img.width,
                img.height,
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();
        let mut tiff = b"II*\0\x08\0\0\0\x01\0".to_vec();
        tiff.extend_from_slice(&0x0112u16.to_le_bytes());
        tiff.extend_from_slice(&3u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&orientation.to_le_bytes());
        tiff.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let mut out = jpeg[..2].to_vec();
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app1);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    #[test]
    fn decode_orientation_alpha_and_limits() {
        use image::ImageEncoder;
        // Left half red, right half blue, 64x32; orientation 6 rotates 90° clockwise: 32x64
        // with red on top.
        let img = solid(
            64,
            32,
            |x, _| if x < 32 { [255, 0, 0] } else { [0, 0, 255] },
        );
        let bytes = jpeg_with_orientation(&img, 6);
        let src = SourceImage::decode(&bytes, &RefLimits::default(), AlphaMode::default()).unwrap();
        assert_eq!((src.image.width, src.image.height), (32, 64));
        let px = |x: u32, y: u32| &src.image.data[((y * 32 + x) * 3) as usize..][..3];
        assert!(px(16, 8)[0] > 200 && px(16, 8)[2] < 60, "{:?}", px(16, 8));
        assert!(
            px(16, 56)[2] > 200 && px(16, 56)[0] < 60,
            "{:?}",
            px(16, 56)
        );
        let plain = SourceImage::decode(
            &jpeg_with_orientation(&img, 1),
            &RefLimits::default(),
            AlphaMode::default(),
        )
        .unwrap();
        assert_eq!((plain.image.width, plain.image.height), (64, 32));

        // RGBA: half transparent red over white, and with alpha dropped.
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(
                &[255, 0, 0, 128, 0, 0, 0, 0],
                2,
                1,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        let white = SourceImage::decode(&png, &RefLimits::default(), AlphaMode::default()).unwrap();
        assert_eq!(white.image.data, [255, 127, 127, 255, 255, 255]);
        let dropped = SourceImage::decode(&png, &RefLimits::default(), AlphaMode::Drop).unwrap();
        assert_eq!(dropped.image.data, [255, 0, 0, 0, 0, 0]);

        // Too many pixels: rejected from the header.
        let limits = RefLimits {
            max_pixels: 1000,
            ..RefLimits::default()
        };
        let err = SourceImage::decode(&bytes, &limits, AlphaMode::default()).unwrap_err();
        assert!(err.to_string().contains("larger than the limit"), "{err}");
        assert!(SourceImage::decode(b"nope", &limits, AlphaMode::default()).is_err());
    }
}
