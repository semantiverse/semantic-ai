//! Input images: decoding with size limits and EXIF orientation.

use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use semantic_image_local::RgbImage;

/// The largest input image side, in pixels.
pub const MAX_SIDE: u32 = 8192;

/// Decodes a PNG, JPEG or WebP image to RGB, rotated/flipped upright per its EXIF orientation.
/// Images over [`MAX_SIDE`] or `max_pixels` are refused before their pixels are decoded; images
/// over `keep_pixels` are downscaled (Lanczos 3, aspect kept) to about that many pixels, so a
/// large photo neither stays in memory at full size nor aliases in the pipeline's resize.
pub fn decode_image(bytes: &[u8], max_pixels: u64, keep_pixels: u64) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("reading the image")?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(max_pixels.saturating_mul(4).max(1 << 20));
    reader.limits(limits);
    if reader.format().is_none() {
        bail!("unsupported image format (expected PNG, JPEG or WebP)");
    }
    let mut decoder = reader.into_decoder().context("decoding the image")?;
    let (w, h) = decoder.dimensions();
    if w as u64 * h as u64 > max_pixels {
        bail!("the image is {w}x{h}, more than {max_pixels} pixels");
    }
    let orientation = decoder
        .orientation()
        .context("reading the EXIF orientation")?;
    let mut image = DynamicImage::from_decoder(decoder).context("decoding the image")?;
    image.apply_orientation(orientation);
    let (w, h) = (image.width() as u64, image.height() as u64);
    if w * h > keep_pixels.max(1) {
        let scale = (keep_pixels as f64 / (w * h) as f64).sqrt();
        let (nw, nh) = (
            ((w as f64 * scale).round() as u32).max(1),
            ((h as f64 * scale).round() as u32).max(1),
        );
        image = image.resize_exact(nw, nh, image::imageops::FilterType::Lanczos3);
    }
    let image = image.into_rgb8();
    let (w, h) = image.dimensions();
    Ok(RgbImage::new(w, h, image.into_raw())?)
}

/// Decodes an inpainting mask for an init image of `width x height` (as decoded) to a gray
/// image of that size, white = repaint. With transparency (any alpha below 255) the mask is
/// `1 - alpha`, as OpenAI's edits API and ComfyUI's mask editor make it (transparent =
/// repaint); an opaque image is read by its brightness (white = repaint). The mask must have
/// the image's aspect ratio (it is usually the image's size); it is resized to the image.
pub fn decode_mask(bytes: &[u8], max_pixels: u64, width: u32, height: u32) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("reading the mask")?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(max_pixels.saturating_mul(4).max(1 << 20));
    reader.limits(limits);
    if reader.format().is_none() {
        bail!("unsupported mask format (expected PNG, JPEG or WebP)");
    }
    let mut decoder = reader.into_decoder().context("decoding the mask")?;
    let (w, h) = decoder.dimensions();
    if w as u64 * h as u64 > max_pixels {
        bail!("the mask is {w}x{h}, more than {max_pixels} pixels");
    }
    let orientation = decoder
        .orientation()
        .context("reading the EXIF orientation")?;
    let mut image = DynamicImage::from_decoder(decoder).context("decoding the mask")?;
    image.apply_orientation(orientation);
    let (mw, mh) = (image.width(), image.height());
    let aspect = |a: u32, b: u32| a as f64 / b.max(1) as f64;
    if (aspect(mw, mh) / aspect(width, height) - 1.0).abs() > 0.02 {
        bail!("the mask is {mw}x{mh}, the image {width}x{height}: they must have one aspect ratio");
    }
    let rgba = image.into_rgba8();
    let transparent = rgba.pixels().any(|p| p[3] < 255);
    let gray = image::GrayImage::from_fn(mw, mh, |x, y| {
        let p = rgba.get_pixel(x, y);
        image::Luma([match transparent {
            true => 255 - p[3],
            false => ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000) as u8,
        }])
    });
    let gray = match (mw, mh) == (width, height) {
        true => gray,
        false => {
            image::imageops::resize(&gray, width, height, image::imageops::FilterType::Triangle)
        }
    };
    let data = gray
        .into_raw()
        .into_iter()
        .flat_map(|v| [v, v, v])
        .collect();
    Ok(RgbImage::new(width, height, data)?)
}

/// [`decode_image`] of a file: up to 64 megapixels, kept at up to 4 (2048²).
pub fn load_image(path: &Path) -> Result<RgbImage> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode_image(&bytes, 64 << 20, 2048 * 2048)
        .with_context(|| format!("decoding {}", path.display()))
}

/// Decodes a reference image and prepares it for the reference recipe at once: EXIF
/// orientation, alpha dropped (as ComfyUI's `LoadImage` and the ReID pipeline do), the optional
/// crop, then the recipe's area resize. Only the prepared view (~3.5 MB) is kept, not the
/// decoded source. Fails on images over `max_pixels` (checked from the header), a crop outside
/// the image, a side below 64 px or an aspect ratio beyond 4:1.
pub fn decode_reference(
    bytes: &[u8],
    max_pixels: u64,
    crop: Option<semantic_image_local::reference::CropRect>,
) -> Result<semantic_image_local::reference::ReferenceImage> {
    use semantic_image_core::reference::{AlphaMode, RefLimits, SourceImage};
    let limits = RefLimits {
        max_pixels,
        max_side: MAX_SIDE,
        ..Default::default()
    };
    let source = SourceImage::decode(bytes, &limits, AlphaMode::Drop)?;
    Ok(semantic_image_local::reference::ReferenceImage::new(
        source, crop,
    )?)
}

/// `x,y,width,height` in pixels of the (oriented) image.
pub fn parse_crop(s: &str) -> Result<semantic_image_local::reference::CropRect> {
    let v: Vec<u32> = s
        .split(',')
        .map(|p| p.trim().parse::<u32>())
        .collect::<Result<_, _>>()
        .map_err(|_| anyhow::anyhow!("invalid crop {s:?}; expected x,y,width,height"))?;
    match v[..] {
        [x, y, width, height] if width > 0 && height > 0 => {
            Ok(semantic_image_local::reference::CropRect {
                x,
                y,
                width,
                height,
            })
        }
        _ => bail!("invalid crop {s:?}; expected x,y,width,height"),
    }
}

/// [`decode_reference`] of a file, up to 64 megapixels.
pub fn load_reference(
    path: &Path,
    crop: Option<semantic_image_local::reference::CropRect>,
) -> Result<semantic_image_local::reference::ReferenceImage> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode_reference(&bytes, 64 << 20, crop)
        .with_context(|| format!("reference image {}", path.display()))
}

#[cfg(test)]
pub mod tests {
    use image::ImageEncoder;
    use image::codecs::png::PngEncoder;

    use super::*;

    /// A PNG of `w x h` RGB pixels, with an EXIF orientation if given.
    pub fn png(
        w: u32,
        h: u32,
        pixel: impl Fn(u32, u32) -> [u8; 3],
        orientation: Option<u16>,
    ) -> Vec<u8> {
        let mut data = vec![];
        for y in 0..h {
            for x in 0..w {
                data.extend(pixel(x, y));
            }
        }
        let mut out = vec![];
        let mut encoder = PngEncoder::new(&mut out);
        if let Some(o) = orientation {
            // A big-endian TIFF header with one IFD entry: Orientation (0x0112), SHORT, 1.
            let mut exif = b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01".to_vec();
            exif.extend(o.to_be_bytes());
            exif.extend([0, 0, 0, 0, 0, 0]);
            encoder.set_exif_metadata(exif).unwrap();
        }
        encoder
            .write_image(&data, w, h, image::ExtendedColorType::Rgb8)
            .unwrap();
        out
    }

    #[test]
    fn masks_from_alpha_or_brightness() {
        let rgba = |w: u32, h: u32, alpha: &dyn Fn(u32) -> u8| {
            let mut data = vec![];
            for _ in 0..h {
                for x in 0..w {
                    data.extend([0, 0, 0, alpha(x)]);
                }
            }
            let mut out = vec![];
            PngEncoder::new(&mut out)
                .write_image(&data, w, h, image::ExtendedColorType::Rgba8)
                .unwrap();
            out
        };
        // Transparent (right half) = repaint, as OpenAI masks.
        let m = decode_mask(
            &rgba(4, 2, &|x| if x >= 2 { 0 } else { 255 }),
            1 << 20,
            4,
            2,
        )
        .unwrap();
        assert_eq!(
            &m.data[..12],
            &[0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255]
        );
        // An opaque black-and-white mask (as a canvas exports it, RGBA): white = repaint.
        let bw = png(4, 2, |x, _| if x == 0 { [255; 3] } else { [0; 3] }, None);
        let m = decode_mask(&bw, 1 << 20, 4, 2).unwrap();
        assert_eq!(&m.data[..6], &[255, 255, 255, 0, 0, 0]);
        // Resized to the (downscaled) image; another aspect ratio is refused.
        let m = decode_mask(&rgba(8, 4, &|_| 0), 1 << 20, 4, 2).unwrap();
        assert!(m.data.iter().all(|&v| v == 255) && m.width == 4);
        assert!(decode_mask(&bw, 1 << 20, 4, 4).is_err());
    }

    #[test]
    fn exif_orientation_and_limits() {
        // 2x1: red, blue. Orientation 6 = rotate 90° clockwise to display: red on top.
        let red_blue = |x: u32, _| if x == 0 { [255, 0, 0] } else { [0, 0, 255] };
        let plain = decode_image(&png(2, 1, red_blue, None), 1 << 20, 1 << 20).unwrap();
        assert_eq!((plain.width, plain.height), (2, 1));
        let rotated = decode_image(&png(2, 1, red_blue, Some(6)), 1 << 20, 1 << 20).unwrap();
        assert_eq!((rotated.width, rotated.height), (1, 2));
        assert_eq!(&rotated.data, &[255, 0, 0, 0, 0, 255]);

        assert!(decode_image(&png(64, 64, |_, _| [0; 3], None), 1000, 1000).is_err());
        assert!(decode_image(b"not an image", 1 << 20, 1 << 20).is_err());

        // Downscaled on decode to about `keep_pixels`, aspect kept; a fine checkerboard
        // becomes grey rather than aliasing.
        let board = |x: u32, y: u32| {
            if (x + y).is_multiple_of(2) {
                [255; 3]
            } else {
                [0; 3]
            }
        };
        let small = decode_image(&png(400, 200, board, None), 1 << 20, 100 * 50).unwrap();
        assert_eq!((small.width, small.height), (100, 50));
        let mean = small.data.iter().map(|&v| v as f64).sum::<f64>() / small.data.len() as f64;
        assert!((mean - 127.5).abs() < 8.0, "{mean}");
        let max_dev = small.data[300..]
            .iter()
            .map(|&v| (v as i32 - 128).abs())
            .max()
            .unwrap();
        assert!(max_dev < 40, "{max_dev}");
    }
}
