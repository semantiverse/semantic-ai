//! The Wan 2.1 VAE decoder against ComfyUI (`scripts/reference/image/wan_vae_ref.py`).
//!
//! `tests/data/wan_vae_tiny.safetensors` is a random dim=2 VAE with its reference decode; the
//! real-weight tests are ignored and need
//!
//!   PARITY_FIXTURES=<dir with wan_vae_real.safetensors and qwen_image_vae.safetensors>
//!   cargo test --release -p semantic-image-local --test wan_vae -- --ignored

use std::path::{Path, PathBuf};

use semantic_image_local::test_util::rel_l2;
use semantic_image_local::vae::{Tiling, WanVaeDecoder, WanVaeOptions};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{DType, Decoder, Device, Error, Tensor};

const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/wan_vae_tiny.safetensors"
);

fn options(dtype: DType, tiling: Tiling) -> WanVaeOptions {
    WanVaeOptions {
        dtype,
        tiling,
        ..WanVaeOptions::for_device(&Device::Cpu)
    }
}

fn fixture(src: &SafetensorsWeights, name: &str) -> Tensor {
    src.tensor_as(name, DType::F32, &Device::Cpu).unwrap()
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

fn psnr(a: &Tensor, b: &Tensor) -> f32 {
    let mse = (a - b)
        .unwrap()
        .sqr()
        .unwrap()
        .mean_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    -10.0 * mse.log10()
}

#[test]
fn tiny_matches_comfy() {
    let src = SafetensorsWeights::open(TINY).unwrap();
    let latent = fixture(&src, "latent");
    let image = fixture(&src, "image");
    let dev = Device::Cpu;

    let vae = WanVaeDecoder::load(&src, &dev, options(DType::F32, Tiling::Off)).unwrap();
    assert_eq!(vae.config().dim, 2);
    assert_eq!(vae.latent_format().downscale, 8);
    let y = vae.decode(&latent).unwrap();
    assert_eq!(y.dims(), [1, 3, 48, 40]);
    assert!(max_abs(&y, &image) < 1e-5, "{}", max_abs(&y, &image));

    // Every 3x3 conv in bands of one row gives the same result.
    let banded = WanVaeOptions {
        conv_chunk: 1,
        ..options(DType::F32, Tiling::Off)
    };
    let vae_banded = WanVaeDecoder::load(&src, &dev, banded).unwrap();
    let yb = vae_banded.decode(&latent).unwrap();
    assert!(max_abs(&yb, &y) < 1e-5);

    // f16 compute. The random dim=2 net is less benign than the real one (f16 max abs
    // there: 3.5e-3).
    let vae16 = WanVaeDecoder::load(&src, &dev, options(DType::F16, Tiling::Off)).unwrap();
    let y16 = vae16.decode(&latent).unwrap();
    assert_eq!(y16.dtype(), DType::F32);
    assert!(max_abs(&y16, &image) < 3e-2, "{}", max_abs(&y16, &image));
    assert!(rel_l2(&y16, &image) < 5e-3, "{}", rel_l2(&y16, &image));

    // A batch of two decodes each item on its own.
    let batch = Tensor::cat(&[&latent, &(&latent * 0.5).unwrap()], 0).unwrap();
    let yy = vae.decode(&batch).unwrap();
    assert!(max_abs(&yy.narrow(0, 0, 1).unwrap(), &y) < 1e-6);
}

#[test]
fn tiny_tiled_vs_one_shot() {
    let src = SafetensorsWeights::open(TINY).unwrap();
    let latent = fixture(&src, "latent");
    let dev = Device::Cpu;
    let one_shot = WanVaeDecoder::load(&src, &dev, options(DType::F32, Tiling::Off))
        .unwrap()
        .decode(&latent)
        .unwrap();

    // Tiles covering the latent decode it in one pass.
    let big = Tiling::Tiles {
        tile: 8,
        overlap: 2,
    };
    let vae = WanVaeDecoder::load(&src, &dev, options(DType::F32, big)).unwrap();
    assert_eq!(vae.plan_tiles(6, 5), None);
    assert_eq!(rel_l2(&vae.decode(&latent).unwrap(), &one_shot), 0.0);

    // 4x4 tiles overlapping by 2 (2x2 tiles over 6x5): the attention and the zero padding
    // at tile borders differ, so the result is close but not equal.
    let small = Tiling::Tiles {
        tile: 4,
        overlap: 2,
    };
    let vae = WanVaeDecoder::load(&src, &dev, options(DType::F32, small)).unwrap();
    let mut calls = Vec::new();
    let tiled = vae
        .decode_with(&latent, &mut |i, n| {
            calls.push((i, n));
            Ok(())
        })
        .unwrap();
    assert_eq!(calls, [(0, 4), (1, 4), (2, 4), (3, 4)]);
    assert_eq!(tiled.dims(), one_shot.dims());
    let err = rel_l2(&tiled, &one_shot);
    assert!(err > 0.0 && err < 0.1, "{err}");

    // Cancellation from the tile callback.
    let result = vae.decode_with(&latent, &mut |i, _| match i {
        2 => Err(Error::Cancelled),
        _ => Ok(()),
    });
    assert!(matches!(result, Err(Error::Cancelled)));
}

#[test]
fn auto_tiling_plan() {
    let src = SafetensorsWeights::open(TINY).unwrap();
    let dev = Device::Cpu;
    let budget = |memory_budget| WanVaeOptions {
        memory_budget,
        ..options(DType::F16, Tiling::Auto)
    };
    let vae = WanVaeDecoder::load(&src, &dev, budget(1 << 30)).unwrap();
    assert_eq!(vae.plan_tiles(128, 128), None);
    let vae = WanVaeDecoder::load(&src, &dev, budget(64 << 20)).unwrap();
    let (tile, overlap) = vae.plan_tiles(128, 128).unwrap();
    assert!((32..128).contains(&tile) && overlap == 8, "{tile}");

    // The real config: 1024x1024 decodes in one pass within the default 3 GiB in f16, and in
    // f32; 2048x2048 is tiled.
    let wan21 = semantic_image_core::config::wan::WanVaeConfig::wan21();
    let est = |n, dtype| semantic_image_local::vae::wan::estimate_decode_bytes(&wan21, n, n, dtype);
    assert!(est(128, DType::F16) < 2 << 30);
    assert!(est(128, DType::F32) < 3 << 30);
    assert!(est(256, DType::F16) > 3 << 30);
}

fn real_paths() -> Option<(PathBuf, PathBuf)> {
    let dir = PathBuf::from(std::env::var_os("PARITY_FIXTURES")?);
    let weights = std::env::var_os("WAN_VAE")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("qwen_image_vae.safetensors"));
    Some((dir.join("wan_vae_real.safetensors"), weights))
}

fn device() -> Device {
    match std::env::var("PARITY_DEVICE").as_deref() {
        Ok("metal") => Device::new_metal(0).unwrap(),
        Ok("cuda") => Device::new_cuda(0).unwrap(),
        _ => Device::Cpu,
    }
}

fn real(dtype: DType, tiling: Tiling) -> Option<(SafetensorsWeights, WanVaeDecoder)> {
    let Some((fixtures, weights)) = real_paths() else {
        eprintln!("PARITY_FIXTURES not set, skipping");
        return None;
    };
    let src = SafetensorsWeights::open(Path::new(&fixtures)).unwrap();
    let weights = semantic_image_local::weights::open(weights).unwrap();
    let dev = device();
    let opts = WanVaeOptions {
        dtype,
        tiling,
        ..WanVaeOptions::for_device(&dev)
    };
    let vae = WanVaeDecoder::load(weights.as_ref(), &dev, opts).unwrap();
    assert_eq!(
        vae.config(),
        &semantic_image_core::config::wan::WanVaeConfig::wan21()
    );
    Some((src, vae))
}

fn decode(vae: &WanVaeDecoder, latent: &Tensor) -> Tensor {
    let t = std::time::Instant::now();
    let y = vae
        .decode(&latent.to_device(vae.device()).unwrap())
        .unwrap();
    let y = y.to_device(&Device::Cpu).unwrap();
    eprintln!("decode {:?} in {:?}", latent.dims(), t.elapsed());
    y
}

#[test]
#[ignore = "needs PARITY_FIXTURES with the real VAE"]
fn real_256_f32() {
    let Some((fx, vae)) = real(DType::F32, Tiling::Off) else {
        return;
    };
    let y = decode(&vae, &fixture(&fx, "latent_256"));
    let image = fixture(&fx, "image_256");
    eprintln!(
        "f32 max abs {} psnr {}",
        max_abs(&y, &image),
        psnr(&y, &image)
    );
    assert!(max_abs(&y, &image) < 1e-3);
}

#[test]
#[ignore = "needs PARITY_FIXTURES with the real VAE"]
fn real_256_f16() {
    let Some((fx, vae)) = real(DType::F16, Tiling::Off) else {
        return;
    };
    let y = decode(&vae, &fixture(&fx, "latent_256"));
    let image = fixture(&fx, "image_256");
    eprintln!(
        "f16 max abs {} psnr {}",
        max_abs(&y, &image),
        psnr(&y, &image)
    );
    assert!(max_abs(&y, &image) < 1e-2);
    assert!(psnr(&y, &image) > 50.0);
}

#[test]
#[ignore = "needs PARITY_FIXTURES with the real VAE"]
fn real_512_tiled() {
    let tiles = Tiling::Tiles {
        tile: 32,
        overlap: 8,
    };
    let Some((fx, vae)) = real(DType::F32, tiles) else {
        return;
    };
    let latent = fixture(&fx, "latent_512");
    let image = fixture(&fx, "image_512");
    let y = decode(&vae, &latent);
    let p = psnr(&y, &image);
    eprintln!("tiled 512 psnr {p} max abs {}", max_abs(&y, &image));
    assert!(p > 40.0, "{p}");
}

#[test]
#[ignore = "needs PARITY_FIXTURES with the real VAE"]
fn real_512_one_shot() {
    let Some((fx, vae)) = real(DType::F32, Tiling::Off) else {
        return;
    };
    let y = decode(&vae, &fixture(&fx, "latent_512"));
    let image = fixture(&fx, "image_512");
    eprintln!("one-shot 512 max abs {}", max_abs(&y, &image));
    assert!(max_abs(&y, &image) < 1e-3);
}

/// Timing of a 1024x1024 decode with the device defaults (f16 on Metal, automatic tiling);
/// needs only the weights (`WAN_VAE`, or `qwen_image_vae.safetensors` in `PARITY_FIXTURES`).
#[test]
#[ignore = "needs the real VAE"]
fn real_1024_timing() {
    let Some((_, weights)) = real_paths() else {
        eprintln!("PARITY_FIXTURES not set, skipping");
        return;
    };
    let dev = device();
    let mut opts = WanVaeOptions::for_device(&dev);
    // `VAE_DTYPE=f32` overrides the device default.
    if std::env::var("VAE_DTYPE").as_deref() == Ok("f32") {
        opts.dtype = DType::F32;
    }
    let weights = semantic_image_local::weights::open(weights).unwrap();
    let vae = WanVaeDecoder::load(weights.as_ref(), &dev, opts).unwrap();
    eprintln!("{opts:?}, tiles {:?}", vae.plan_tiles(128, 128));
    let latent = semantic_image_local::test_util::randn(&[1, 16, 128, 128], 1);
    for _ in 0..2 {
        let y = decode(&vae, &latent);
        assert_eq!(y.dims(), [1, 3, 1024, 1024]);
        let mean = y.mean_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(mean.is_finite());
    }
}

#[test]
fn tiny_encoder_matches_comfy() {
    use semantic_image_local::vae::WanVaeEncoder;
    let src = SafetensorsWeights::open(TINY).unwrap();
    let image = fixture(&src, "enc_image");
    let expected = fixture(&src, "enc_latent");
    let dev = Device::Cpu;

    let enc = WanVaeEncoder::load(&src, &dev, options(DType::F32, Tiling::Off)).unwrap();
    // 52x41 is center-cropped to 48x40.
    let z = enc.encode(&image).unwrap();
    assert_eq!(z.dims(), [1, 16, 6, 5]);
    assert!(max_abs(&z, &expected) < 1e-4, "{}", max_abs(&z, &expected));

    // Banded convs (including the stride-2 ones), and f16.
    let banded = WanVaeOptions {
        conv_chunk: 1,
        ..options(DType::F32, Tiling::Off)
    };
    let zb = WanVaeEncoder::load(&src, &dev, banded)
        .unwrap()
        .encode(&image)
        .unwrap();
    assert!(max_abs(&zb, &z) < 1e-5);
    let z16 = WanVaeEncoder::load(&src, &dev, options(DType::F16, Tiling::Off))
        .unwrap()
        .encode(&image)
        .unwrap();
    assert!(
        rel_l2(&z16, &expected) < 1e-2,
        "{}",
        rel_l2(&z16, &expected)
    );

    // Tiles: covering tiles are exact, smaller ones close.
    let tiles = |tile, overlap| options(DType::F32, Tiling::Tiles { tile, overlap });
    let one = WanVaeEncoder::load(&src, &dev, tiles(8, 2)).unwrap();
    assert_eq!(rel_l2(&one.encode(&image).unwrap(), &z), 0.0);
    let small = WanVaeEncoder::load(&src, &dev, tiles(4, 2)).unwrap();
    let mut n = 0;
    let zt = small
        .encode_with(&image, &mut |_, total| {
            n = total;
            Ok(())
        })
        .unwrap();
    assert_eq!(n, 4);
    let err = rel_l2(&zt, &z);
    assert!(err > 0.0 && err < 0.5, "{err}");

    // Encode -> decode round trip of the shapes, through an RgbImage.
    let rgb = semantic_image_core::image_io::RgbImage::new(40, 24, vec![128; 40 * 24 * 3]).unwrap();
    let z = enc.encode_image(&rgb).unwrap();
    assert_eq!(z.dims(), [1, 16, 3, 5]);
    let dec = WanVaeDecoder::load(&src, &dev, options(DType::F32, Tiling::Off)).unwrap();
    assert_eq!(dec.decode(&z).unwrap().dims(), [1, 3, 24, 40]);
    assert!(
        enc.encode(&Tensor::zeros((1, 3, 4, 4), DType::F32, &dev).unwrap())
            .is_err()
    );
}

fn real_encoder(
    dtype: DType,
    tiling: Tiling,
) -> Option<(SafetensorsWeights, semantic_image_local::vae::WanVaeEncoder)> {
    let (fixtures, weights) = real_paths()?;
    let src = SafetensorsWeights::open(Path::new(&fixtures)).unwrap();
    let weights = semantic_image_local::weights::open(weights).unwrap();
    let dev = device();
    let opts = WanVaeOptions {
        dtype,
        tiling,
        ..WanVaeOptions::for_device(&dev)
    };
    let enc = semantic_image_local::vae::WanVaeEncoder::load(weights.as_ref(), &dev, opts).unwrap();
    Some((src, enc))
}

fn encode_check(dtype: DType, tiling: Tiling, px: usize, max_rel: f32) {
    let Some((fx, enc)) = real_encoder(dtype, tiling) else {
        eprintln!("PARITY_FIXTURES not set, skipping");
        return;
    };
    let image = fixture(&fx, &format!("image_{px}"));
    let expected = fixture(&fx, &format!("enc_latent_{px}"));
    let t = std::time::Instant::now();
    let z = enc
        .encode(&image.to_device(enc.device()).unwrap())
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
    let err = rel_l2(&z, &expected);
    eprintln!(
        "encode {px} {dtype:?} {tiling:?} in {:?}: rel l2 {err}, max abs {}",
        t.elapsed(),
        max_abs(&z, &expected)
    );
    assert!(err < max_rel, "{err}");
}

#[test]
#[ignore = "needs PARITY_FIXTURES with the real VAE"]
fn real_encode_256() {
    encode_check(DType::F32, Tiling::Off, 256, 1e-4);
    encode_check(DType::F16, Tiling::Off, 256, 1e-2);
}

#[test]
#[ignore = "needs PARITY_FIXTURES with the real VAE"]
fn real_encode_512_tiled() {
    let tiles = Tiling::Tiles {
        tile: 32,
        overlap: 8,
    };
    encode_check(DType::F32, tiles, 512, 5e-2);
}

fn print_profile(what: &str, profile: &semantic_image_local::vae::Profile) {
    let prof = &profile.layers;
    let total: std::time::Duration = prof.iter().map(|(_, d)| *d).sum();
    let mut by_label: Vec<(String, std::time::Duration, usize)> = Vec::new();
    for (label, d) in prof {
        match by_label.iter_mut().find(|(l, ..)| l == label) {
            Some(e) => {
                e.1 += *d;
                e.2 += 1;
            }
            None => by_label.push((label.clone(), *d, 1)),
        }
    }
    by_label.sort_by_key(|a| std::cmp::Reverse(a.1));
    eprintln!(
        "{what} profile, total {total:?}, peak device memory {:?} MB:",
        profile.peak_device_bytes.map(|b| b >> 20)
    );
    for (label, d, n) in by_label {
        eprintln!("  {:>9.1} ms  {n:>2}x  {label}", d.as_secs_f64() * 1e3);
    }
}

/// Per-layer profile and timing of a 1024x1024 decode and encode with the device defaults
/// (`VAE_DTYPE=f32` overrides the dtype). Needs only the weights.
#[test]
#[ignore = "needs the real VAE"]
fn real_1024_profile() {
    use semantic_image_local::vae::WanVaeEncoder;
    let Some((_, weights)) = real_paths() else {
        eprintln!("PARITY_FIXTURES not set, skipping");
        return;
    };
    let dev = device();
    let mut opts = WanVaeOptions::for_device(&dev);
    if std::env::var("VAE_DTYPE").as_deref() == Ok("f32") {
        opts.dtype = DType::F32;
    }
    let weights = semantic_image_local::weights::open(weights).unwrap();
    let vae = WanVaeDecoder::load(weights.as_ref(), &dev, opts).unwrap();
    let latent = semantic_image_local::test_util::randn(&[1, 16, 128, 128], 1)
        .to_device(&dev)
        .unwrap();
    let image = vae.decode(&latent).unwrap();
    print_profile("decode 1024", &vae.profile(&latent).unwrap());
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let y = vae.decode(&latent).unwrap();
        y.mean_all().unwrap().to_scalar::<f32>().unwrap();
        eprintln!("decode 1024 {:?}: {:?}", opts.dtype, t.elapsed());
    }
    drop(vae);
    let enc = WanVaeEncoder::load(weights.as_ref(), &dev, opts).unwrap();
    enc.encode(&image).unwrap();
    print_profile("encode 1024", &enc.profile(&image).unwrap());
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let z = enc.encode(&image).unwrap();
        z.mean_all().unwrap().to_scalar::<f32>().unwrap();
        eprintln!("encode 1024 {:?}: {:?}", opts.dtype, t.elapsed());
    }
}
