//! The FLUX.2 VAE against diffusers' `AutoencoderKLFlux2`.
//!
//! `tests/data/flux2_vae_tiny_ref.safetensors` (from `flux2_vae_tiny_ref.py`) holds a tiny
//! random VAE in both key layouts (`diffusers.*`, `ldm.*`) with the decode and encode of the
//! MOSS pipeline (`ref.*`). The real-weight test is ignored and needs
//!
//!   FLUX2_VAE=<flux2-vae_small.safetensors or flux2-vae.safetensors, comma-separated>
//!   [PARITY_DEVICE=metal] cargo test --release -p semantic-image-local --test flux2_vae \
//!       -- --ignored --nocapture

use semantic_image_local::model::LatentFormat;
use semantic_image_local::test_util::{randn, rel_l2};
use semantic_image_local::vae::{Flux2VaeDecoder, Flux2VaeEncoder, Flux2VaeOptions};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};
use semantic_image_local::{DType, Decoder, Device, Encoder, Error, Tensor};

const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/flux2_vae_tiny_ref.safetensors"
);

/// The fixture's key layouts.
const LAYOUTS: [&str; 2] = ["diffusers.", "ldm."];

fn weights(prefix: &str) -> SafetensorsWeights {
    SafetensorsWeights::open(TINY).unwrap().with_prefix(prefix)
}

fn fixture(name: &str) -> Tensor {
    weights("ref.")
        .tensor_as(name, DType::F32, &Device::Cpu)
        .unwrap()
}

/// The fixture's `norm_num_groups` is 4.
fn options(device: &Device, dtype: DType, tile: Option<usize>) -> Flux2VaeOptions {
    Flux2VaeOptions {
        dtype,
        tile,
        groups: 4,
        ..Flux2VaeOptions::for_device(device)
    }
}

fn decoder(layout: &str, opts: Flux2VaeOptions) -> Flux2VaeDecoder {
    Flux2VaeDecoder::load(&weights(layout), &Device::Cpu, opts).unwrap()
}

fn encoder(layout: &str, opts: Flux2VaeOptions) -> Flux2VaeEncoder {
    Flux2VaeEncoder::load(&weights(layout), &Device::Cpu, opts).unwrap()
}

#[test]
fn tiny_decode_matches_diffusers() {
    let cpu = Device::Cpu;
    let latent = fixture("latent");
    let image = fixture("image");
    let mut outputs = vec![];
    for layout in LAYOUTS {
        let vae = decoder(layout, options(&cpu, DType::F32, None));
        assert_eq!(
            vae.latent_format(),
            LatentFormat {
                channels: 128,
                downscale: 16
            }
        );
        assert_eq!(vae.widths(), [16, 16, 8, 8], "{layout}");
        assert_eq!(vae.plan_tiles(3, 4), None);
        let y = vae.decode(&latent).unwrap();
        assert_eq!(y.dims(), [1, 3, 48, 64]);
        assert_eq!(y.dtype(), DType::F32);
        let err = rel_l2(&y, &image);
        assert!(err < 1e-5, "{layout}: {err}");
        outputs.push(y);
    }
    // The ldm names give the same network.
    assert_eq!(rel_l2(&outputs[1], &outputs[0]), 0.0);

    // Every candle 3x3 conv in bands of one row.
    let banded = Flux2VaeOptions {
        conv_chunk: 1,
        ..options(&cpu, DType::F32, None)
    };
    let yb = decoder("diffusers.", banded).decode(&latent).unwrap();
    assert!(rel_l2(&yb, &outputs[0]) < 1e-6);

    // f16 compute (CPU candle ops).
    let y16 = decoder("diffusers.", options(&cpu, DType::F16, None))
        .decode(&latent)
        .unwrap();
    assert_eq!(y16.dtype(), DType::F32);
    let err = rel_l2(&y16, &image);
    assert!(err < 5e-3, "f16: {err}");

    // A batch decodes each item on its own.
    let vae = decoder("diffusers.", options(&cpu, DType::F32, None));
    let batch = Tensor::cat(&[&latent, &(&latent * 0.5).unwrap()], 0).unwrap();
    let yy = vae.decode(&batch).unwrap();
    assert_eq!(yy.dims(), [2, 3, 48, 64]);
    assert!(rel_l2(&yy.narrow(0, 0, 1).unwrap(), &outputs[0]) < 1e-6);
    let second = vae.decode(&(&latent * 0.5).unwrap()).unwrap();
    assert!(rel_l2(&yy.narrow(0, 1, 1).unwrap(), &second) < 1e-6);

    // The wrong channel count is an error.
    assert!(vae.decode(&latent.narrow(1, 0, 64).unwrap()).is_err());
}

#[test]
fn tiny_encode_matches_diffusers() {
    let cpu = Device::Cpu;
    let input = fixture("input");
    let expected = fixture("encoded");
    let mut outputs = vec![];
    for layout in LAYOUTS {
        let vae = encoder(layout, options(&cpu, DType::F32, None));
        let z = vae.encode(&input).unwrap();
        assert_eq!(z.dims(), [1, 128, 3, 4]);
        let err = rel_l2(&z, &expected);
        assert!(err < 1e-5, "{layout}: {err}");
        outputs.push(z);
    }
    assert_eq!(rel_l2(&outputs[1], &outputs[0]), 0.0);

    // A size that is not a multiple of 16 is center-cropped: the fixture placed at the crop
    // offset ((51 % 16) / 2, (69 % 16) / 2) = (1, 2) of a larger image encodes the same.
    let big = randn(&[1, 3, 51, 69], 7).affine(0.1, 0.5).unwrap();
    let big = big
        .slice_assign(&[0..1, 0..3, 1..49, 2..66], &input)
        .unwrap();
    let vae = encoder("diffusers.", options(&cpu, DType::F32, None));
    let z = vae.encode(&big).unwrap();
    assert!(rel_l2(&z, &outputs[0]) < 1e-6);

    // Too small an image is an error.
    assert!(vae.encode(&input.narrow(2, 0, 8).unwrap()).is_err());
}

#[test]
fn tiny_tiled_decode() {
    let cpu = Device::Cpu;
    // [1, 128, 8, 6]: 16 x 12 unpatchified latents, a 128 x 96 image.
    let latent = randn(&[1, 128, 8, 6], 3);
    let whole = decoder("diffusers.", options(&cpu, DType::F32, None))
        .decode(&latent)
        .unwrap();

    // A tile covering the latent decodes in one pass.
    let vae = decoder("diffusers.", options(&cpu, DType::F32, Some(128)));
    assert_eq!(vae.plan_tiles(8, 6), None);
    assert_eq!(rel_l2(&vae.decode(&latent).unwrap(), &whole), 0.0);

    // 64-pixel tiles (8 latents) overlapping by 2 latents: 3 x 2 tiles over 16 x 12.
    let vae = decoder("diffusers.", options(&cpu, DType::F32, Some(64)));
    assert_eq!(vae.plan_tiles(8, 6), Some((8, 2)));
    let mut calls = vec![];
    let tiled = vae
        .decode_with(&latent, &mut |done, total| {
            calls.push((done, total));
            Ok(())
        })
        .unwrap();
    assert_eq!(calls, (0..6).map(|i| (i, 6)).collect::<Vec<_>>());
    assert_eq!(tiled.dims(), whole.dims());
    // GroupNorm statistics and the attention differ per tile: close, not equal (a misplaced
    // tile would be ~1). Bigger tiles come closer.
    let err = rel_l2(&tiled, &whole);
    let bigger = decoder("diffusers.", options(&cpu, DType::F32, Some(96)))
        .decode(&latent)
        .unwrap();
    let err_bigger = rel_l2(&bigger, &whole);
    eprintln!("tiled vs whole: rel L2 {err} (64 px tiles), {err_bigger} (96 px)");
    assert!(err > 0.0 && err < 0.3, "{err}");
    assert!(err_bigger < err, "{err_bigger} vs {err}");

    // A batch of two calls back 12 times; an error from the callback stops the decode.
    let batch = Tensor::cat(&[&latent, &latent], 0).unwrap();
    let mut n = 0;
    vae.decode_with(&batch, &mut |_, total| {
        assert_eq!(total, 12);
        n += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(n, 12);
    let mut n = 0;
    let r = vae.decode_with(&batch, &mut |done, _| {
        n += 1;
        if done == 2 {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    });
    assert!(matches!(r, Err(Error::Cancelled)));
    assert_eq!(n, 3);

    // The automatic plan tiles when the estimate exceeds the budget.
    let tight = Flux2VaeOptions {
        memory_budget: 1 << 20,
        ..options(&cpu, DType::F32, None)
    };
    let vae = decoder("diffusers.", tight);
    assert!(vae.estimate_bytes(64, 64, DType::F16) > 1 << 20);
    assert!(vae.plan_tiles(64, 64).is_some());
}

#[test]
fn tiny_tiled_encode() {
    let cpu = Device::Cpu;
    let input = fixture("input");
    let whole = encoder("diffusers.", options(&cpu, DType::F32, None))
        .encode(&input)
        .unwrap();
    // 32-pixel tiles (4 latents) overlapping by 1 over 6 x 8 latents: 2 x 3 tiles.
    let vae = encoder("diffusers.", options(&cpu, DType::F32, Some(32)));
    assert_eq!(vae.plan_tiles(6, 8), Some((4, 1)));
    let mut tiles = 0;
    let z = vae
        .encode_with(&input, &mut |_, total| {
            assert_eq!(total, 6);
            tiles += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(tiles, 6);
    assert_eq!(z.dims(), whole.dims());
    let err = rel_l2(&z, &whole);
    eprintln!("tiled vs whole encode: rel L2 {err}");
    assert!(err > 0.0 && err < 0.6, "{err}");
}

/// Metal against the CPU (f32 reference): the implicit-GEMM convs, phase upsampling, the
/// fused GroupNorm kernels, in f32 and f16, one pass and tiled.
#[cfg(feature = "metal")]
#[test]
fn metal_matches_cpu() {
    let dev = Device::new_metal(0).unwrap();
    let latent = fixture("latent");
    let image = fixture("image");
    let input = fixture("input");
    let encoded = fixture("encoded");
    for layout in LAYOUTS {
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::F16, 1e-2)] {
            let opts = options(&dev, dtype, None);
            let dec = Flux2VaeDecoder::load(&weights(layout), &dev, opts).unwrap();
            let y = dec
                .decode(&latent.to_device(&dev).unwrap())
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            let err = rel_l2(&y, &image);
            eprintln!("{layout} {dtype:?} decode: {err}");
            assert!(err < tol, "{layout} {dtype:?} decode: {err}");

            let enc = Flux2VaeEncoder::load(&weights(layout), &dev, opts).unwrap();
            let z = enc
                .encode(&input.to_device(&dev).unwrap())
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            let err = rel_l2(&z, &encoded);
            eprintln!("{layout} {dtype:?} encode: {err}");
            assert!(err < tol, "{layout} {dtype:?} encode: {err}");
        }
    }
    // Tiled, against the CPU's tiled decode.
    let latent = randn(&[1, 128, 8, 6], 3);
    let cpu = decoder("diffusers.", options(&Device::Cpu, DType::F32, Some(64)))
        .decode(&latent)
        .unwrap();
    let opts = options(&dev, DType::F16, Some(64));
    let y = Flux2VaeDecoder::load(&weights("diffusers."), &dev, opts)
        .unwrap()
        .decode(&latent.to_device(&dev).unwrap())
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
    let err = rel_l2(&y, &cpu);
    assert!(err < 1e-2, "tiled f16: {err}");
}

fn device() -> Device {
    match std::env::var("PARITY_DEVICE").as_deref() {
        Ok("metal") => Device::new_metal(0).unwrap(),
        _ => Device::Cpu,
    }
}

/// A smooth 256 x 256 test image: gradients and a disc.
fn test_image() -> Tensor {
    let n = 256;
    let mut data = vec![0f32; 3 * n * n];
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (x as f32 / n as f32, y as f32 / n as f32);
            let disc = ((fx - 0.6).powi(2) + (fy - 0.4).powi(2) < 0.04) as u8 as f32;
            let px = [0.2 + 0.6 * fx, 0.3 + 0.5 * fy, 0.8 - 0.5 * disc - 0.2 * fx];
            for (c, v) in px.into_iter().enumerate() {
                data[(c * n + y) * n + x] = v;
            }
        }
    }
    Tensor::from_vec(data, (1, 3, n, n), &Device::Cpu).unwrap()
}

/// Real weights: encode then decode a smooth image and check the reconstruction, which
/// needs the BN statistics, the patchify order, both networks and the key layout to be right.
#[test]
#[ignore = "needs FLUX2_VAE with the real VAE file(s)"]
fn real_round_trip() {
    let Ok(paths) = std::env::var("FLUX2_VAE") else {
        eprintln!("FLUX2_VAE not set, skipping");
        return;
    };
    let dev = device();
    let image = test_image();
    for path in paths.split(',') {
        let src = semantic_image_local::weights::open(path).unwrap();
        let opts = Flux2VaeOptions::for_device(&dev);
        let enc = Flux2VaeEncoder::load(src.as_ref(), &dev, opts).unwrap();
        let dec = Flux2VaeDecoder::load(src.as_ref(), &dev, opts).unwrap();
        let t = std::time::Instant::now();
        let z = enc.encode(&image.to_device(&dev).unwrap()).unwrap();
        let y = dec.decode(&z).unwrap().to_device(&Device::Cpu).unwrap();
        let mse = (&y - &image)
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let psnr = -10.0 * mse.log10();
        let zs = z.flatten_all().unwrap();
        let std = zs
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
            .sqrt();
        eprintln!(
            "{path}: decoder {:?}, latent rms {std:.3}, round trip PSNR {psnr:.1} dB in {:?}",
            dec.widths(),
            t.elapsed()
        );
        // The normalized latent has roughly unit scale.
        assert!(std > 0.3 && std < 3.0, "{std}");
        assert!(psnr > 28.0, "{psnr}");
    }
}
