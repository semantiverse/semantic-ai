//! Reference views through the VAE encoder, with the tiny random Wan VAE of `wan_vae.rs`.

use semantic_image_core::image_io::RgbImage;
use semantic_image_core::reference::{CropRect, RefLimits, RefRecipe, SourceImage, prepare_view};
use semantic_image_local::vae::reference::{
    encode_reference, latent_cache_key, pack_latent_tokens,
};
use semantic_image_local::vae::{Tiling, WanVaeEncoder, WanVaeOptions};
use semantic_image_local::weights::SafetensorsWeights;
use semantic_image_local::{DType, Device, Tensor};

const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/wan_vae_tiny.safetensors"
);

fn encoder(dtype: DType) -> WanVaeEncoder {
    let src = SafetensorsWeights::open(TINY).unwrap();
    let opts = WanVaeOptions {
        dtype,
        tiling: Tiling::Off,
        ..WanVaeOptions::for_device(&Device::Cpu)
    };
    WanVaeEncoder::load(&src, &Device::Cpu, opts).unwrap()
}

fn source(w: u32, h: u32) -> SourceImage {
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[
                (x * 7 % 256) as u8,
                (y * 3 % 256) as u8,
                ((x + y) % 256) as u8,
            ]);
        }
    }
    SourceImage::from_rgb(RgbImage::new(w, h, data).unwrap())
}

#[test]
fn encodes_views_deterministically() {
    let enc = encoder(DType::F32);
    let (r, l) = (RefRecipe::default(), RefLimits::default());

    // Square: [1, 16, 48, 48], 576 DiT tokens of 64 features.
    let view = prepare_view(&source(500, 500), None, &r, &l).unwrap();
    let z = encode_reference(&enc, &view).unwrap();
    assert_eq!(z.dims(), [1, 16, 48, 48]);
    assert_eq!(z.dtype(), DType::F32);
    let again = encode_reference(&enc, &view).unwrap();
    let diff = (&z - &again).unwrap().abs().unwrap().max_all().unwrap();
    assert_eq!(diff.to_scalar::<f32>().unwrap(), 0.0);
    // The normalisation is applied once, by the encoder: identical to a direct encode.
    let px = Tensor::from_slice(&view.vae.data, (1, 3, 384, 384), &Device::Cpu).unwrap();
    let direct = enc.encode(&px).unwrap();
    let d = (&z - &direct).unwrap().abs().unwrap().max_all().unwrap();
    assert_eq!(d.to_scalar::<f32>().unwrap(), 0.0);
    let tokens = pack_latent_tokens(&z).unwrap();
    assert_eq!(tokens.dims(), [1, view.dit_tokens(), 64]);

    // Portrait with a crop: per-view sizes.
    let crop = CropRect {
        x: 40,
        y: 0,
        width: 300,
        height: 600,
    };
    let tall = prepare_view(&source(400, 600), Some(crop), &r, &l).unwrap();
    let zt = encode_reference(&enc, &tall).unwrap();
    let (lh, lw) = tall.latent_hw();
    assert_eq!(zt.dims(), [1, 16, lh, lw]);
    assert!(lh > lw);

    // Cache keys: per view and per encoder setting.
    let k = latent_cache_key(&view, "vae-a", &enc);
    assert_eq!(k, latent_cache_key(&view, "vae-a", &enc));
    assert_ne!(k, latent_cache_key(&tall, "vae-a", &enc));
    assert_ne!(k, latent_cache_key(&view, "vae-b", &enc));
    assert_ne!(k, latent_cache_key(&view, "vae-a", &encoder(DType::F16)));
}

#[test]
fn packs_tokens_in_channel_dy_dx_order() {
    // latent[c, y, x] = 100 c + 10 y + x on a 2x4 grid: token 1 is the patch at (0, 1).
    let data: Vec<f32> = (0..2)
        .flat_map(|c| (0..2).flat_map(move |y| (0..4).map(move |x| (100 * c + 10 * y + x) as f32)))
        .collect();
    let z = Tensor::from_vec(data, (1, 2, 2, 4), &Device::Cpu).unwrap();
    let t = pack_latent_tokens(&z).unwrap();
    assert_eq!(t.dims(), [1, 2, 8]);
    let tok1: Vec<f32> = t.get(0).unwrap().get(1).unwrap().to_vec1().unwrap();
    assert_eq!(tok1, [2.0, 3.0, 12.0, 13.0, 102.0, 103.0, 112.0, 113.0]);
    assert!(
        pack_latent_tokens(&Tensor::zeros((1, 16, 3, 4), DType::F32, &Device::Cpu).unwrap())
            .is_err()
    );
}
