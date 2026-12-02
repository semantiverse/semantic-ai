//! Image input and output: PNG/JPEG decoding, resizing, f32 CHW in [0, 1] to and from 8-bit
//! RGB, and PNG encoding. Pure Rust (the `image` and `png` crates).

use std::io::Write;
use std::path::Path;

use crate::{Error, Result};

/// An 8-bit RGB image, rows top to bottom, pixels interleaved (`HWC`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    /// `height * width * 3` bytes.
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self> {
        let expected = width as usize * height as usize * 3;
        if data.len() != expected {
            return Err(Error::invalid_input(format!(
                "RGB image {width}x{height} needs {expected} bytes, got {}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Converts planar f32 `[3, height, width]` data in `[0, 1]` like Comfy's `SaveImage`:
    /// `clip(255 v, 0, 255)` truncated to `u8`. NaN becomes 0.
    pub fn from_chw_f32(chw: &[f32], width: u32, height: u32) -> Result<Self> {
        let plane = width as usize * height as usize;
        if chw.len() != 3 * plane {
            return Err(Error::invalid_input(format!(
                "CHW image {width}x{height} needs {} values, got {}",
                3 * plane,
                chw.len()
            )));
        }
        let mut data = Vec::with_capacity(3 * plane);
        for i in 0..plane {
            for c in 0..3 {
                // `as u8` saturates and maps NaN to 0.
                data.push((chw[c * plane + i] * 255.0) as u8);
            }
        }
        Self::new(width, height, data)
    }

    /// Decodes a PNG or JPEG (detected from the content). Alpha is dropped and other color
    /// types are converted to 8-bit RGB, like Comfy's `LoadImage` (`convert("RGB")`).
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let image = image::load_from_memory(bytes)
            .map_err(|e| Error::Image(format!("cannot decode image: {e}")))?;
        Ok(Self::from_image(image.into_rgb8()))
    }

    /// Reads and decodes a PNG or JPEG file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        Self::decode(&bytes).map_err(|e| Error::Image(format!("{}: {e}", path.display())))
    }

    fn from_image(image: image::RgbImage) -> Self {
        let (width, height) = image.dimensions();
        Self {
            width,
            height,
            data: image.into_raw(),
        }
    }

    fn to_image(&self) -> image::RgbImage {
        image::RgbImage::from_raw(self.width, self.height, self.data.clone())
            .expect("the size matches the data")
    }

    /// Resamples to exactly `width x height` (Lanczos3), ignoring the aspect ratio.
    pub fn resize_exact(&self, width: u32, height: u32) -> Self {
        if (width, height) == (self.width, self.height) {
            return self.clone();
        }
        let image = self.to_image();
        Self::from_image(image::imageops::resize(
            &image,
            width.max(1),
            height.max(1),
            image::imageops::FilterType::Lanczos3,
        ))
    }

    /// Scales (Lanczos3) to cover `width x height` keeping the aspect ratio, then crops the
    /// center, like Comfy's `common_upscale(..., crop="center")`.
    pub fn resize_cover(&self, width: u32, height: u32) -> Self {
        let (sw, sh) = (self.width.max(1) as u64, self.height.max(1) as u64);
        let (tw, th) = (width.max(1) as u64, height.max(1) as u64);
        // Crop the source to the target aspect first, then resize.
        let (cw, ch) = if sw * th > tw * sh {
            ((tw * sh).div_ceil(th).min(sw), sh)
        } else {
            (sw, (th * sw).div_ceil(tw).min(sh))
        };
        let (x, y) = ((sw - cw) / 2, (sh - ch) / 2);
        let cropped =
            image::imageops::crop_imm(&self.to_image(), x as u32, y as u32, cw as u32, ch as u32)
                .to_image();
        Self::from_image(cropped).resize_exact(width, height)
    }

    /// The size with about `pixels` pixels and this image's aspect ratio, each side rounded to
    /// a multiple of `multiple` (at least one multiple). For scaling reference images.
    pub fn size_for_pixels(&self, pixels: u64, multiple: u32) -> (u32, u32) {
        let m = multiple.max(1) as f64;
        let aspect = self.width.max(1) as f64 / self.height.max(1) as f64;
        let h = (pixels as f64 / aspect).sqrt();
        let w = h * aspect;
        let round = |v: f64| ((v / m).round().max(1.0) * m) as u32;
        (round(w), round(h))
    }

    /// Planar f32 `[3, height, width]` in `[0, 1]` (`v / 255`).
    pub fn to_chw_f32(&self) -> Vec<f32> {
        let plane = self.width as usize * self.height as usize;
        let mut out = vec![0f32; 3 * plane];
        for (i, px) in self.data.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                out[c * plane + i] = px[c] as f32 / 255.0;
            }
        }
        out
    }

    /// Encodes the image as PNG.
    pub fn write_png(&self, writer: impl Write) -> Result<()> {
        let mut encoder = png::Encoder::new(writer, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(png_error)?;
        writer.write_image_data(&self.data).map_err(png_error)?;
        writer.finish().map_err(png_error)
    }

    /// The PNG encoding in memory.
    pub fn to_png(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_png(&mut out)?;
        Ok(out)
    }

    /// Writes the image to a PNG file.
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = std::fs::File::create(path)?;
        self.write_png(std::io::BufWriter::new(file))
    }
}

fn png_error(e: png::EncodingError) -> Error {
    match e {
        png::EncodingError::IoError(e) => Error::Io(e),
        e => Error::Image(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chw_to_rgb_truncates_and_clamps() {
        // 2x1 image: pixel 0 = (0, 0.5, 1), pixel 1 = (-1, 2, NaN).
        let chw = [0.0, -1.0, 0.5, 2.0, 1.0, f32::NAN];
        let img = RgbImage::from_chw_f32(&chw, 2, 1).unwrap();
        assert_eq!(img.data, [0, 127, 255, 0, 255, 0]);
        assert!(RgbImage::from_chw_f32(&chw, 3, 1).is_err());
    }

    #[test]
    fn decode_resize_and_chw() {
        // 6x4 gradient through PNG and JPEG.
        let data: Vec<u8> = (0..6 * 4 * 3).map(|i| (i * 3) as u8).collect();
        let img = RgbImage::new(6, 4, data).unwrap();
        let png = img.to_png().unwrap();
        assert_eq!(RgbImage::decode(&png).unwrap(), img);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95)
            .encode(&img.data, 6, 4, image::ExtendedColorType::Rgb8)
            .unwrap();
        let back = RgbImage::decode(&jpeg).unwrap();
        assert_eq!((back.width, back.height), (6, 4));
        assert!(RgbImage::decode(b"not an image").is_err());

        let chw = img.to_chw_f32();
        assert_eq!(chw[0], 0.0);
        assert_eq!(chw[24], 3.0 / 255.0); // green of pixel 0
        assert_eq!(RgbImage::from_chw_f32(&chw, 6, 4).unwrap().data.len(), 72);

        let r = img.resize_exact(12, 8);
        assert_eq!((r.width, r.height, r.data.len()), (12, 8, 288));
        // Wide source to a square: the center 4x4 is kept.
        let c = img.resize_cover(4, 4);
        assert_eq!((c.width, c.height), (4, 4));
        assert_eq!(&c.data[..3], &img.data[3..6]);
        let c = img.resize_cover(2, 4);
        assert_eq!((c.width, c.height), (2, 4));

        let big = RgbImage::new(1600, 900, vec![0; 1600 * 900 * 3]).unwrap();
        let (w, h) = big.size_for_pixels(1 << 20, 16);
        assert_eq!((w % 16, h % 16), (0, 0));
        assert!((w * h) as f64 / (1 << 20) as f64 - 1.0 < 0.05);
        assert!(((w as f64 / h as f64) - 16.0 / 9.0).abs() < 0.03);
    }

    #[test]
    fn png_round_trip() {
        let data: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 7) as u8).collect();
        let img = RgbImage::new(4, 3, data.clone()).unwrap();
        let bytes = img.to_png().unwrap();
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (4, 3));
        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(&buf[..info.buffer_size()], &data[..]);
    }
}
