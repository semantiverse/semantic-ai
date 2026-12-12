//! Times the FLUX.2 VAE decoder (and optionally the encoder):
//!
//! ```sh
//! cargo run --release --features metal -p semantic-image-local --example flux2_vae_bench -- \
//!     VAE.safetensors [WIDTH] [HEIGHT] [RUNS] [TILE_PX]
//! ```
//!
//! Loads the decoder (f16 on Metal), decodes a seeded random latent of `WIDTH x HEIGHT`
//! pixels (default 1024 x 1024) once as warm-up and `RUNS` (default 3) timed times, and
//! prints the load time, the decode ms per run, the tile plan, the estimate and the Metal
//! allocation. With `PROFILE=1` it also prints a per-layer profile of one pass (the device is
//! synchronized after every layer), with `ENCODE=1` it times the encoder on the decoded image,
//! and with `OUT=path.png` it writes the decoded image. Run it under `/usr/bin/time -l` for
//! the peak footprint.

use std::time::Instant;

use semantic_image_local::test_util::randn;
use semantic_image_local::vae::{Flux2VaeDecoder, Flux2VaeEncoder, Flux2VaeOptions};
use semantic_image_local::{DType, Decoder, Device, Encoder, RgbImage};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: flux2_vae_bench VAE.safetensors [WIDTH] [HEIGHT] [RUNS] [TILE_PX]");
        std::process::exit(2);
    }
    let arg = |i: usize, default: usize| -> Result<usize, std::num::ParseIntError> {
        args.get(i).map_or(Ok(default), |a| a.parse())
    };
    let (width, height, runs) = (arg(1, 1024)?, arg(2, 1024)?, arg(3, 3)?);
    let device = if cfg!(feature = "metal") {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };
    let mut opts = Flux2VaeOptions::for_device(&device);
    if let Some(tile) = args.get(4) {
        opts.tile = Some(tile.parse()?);
    }
    let src = semantic_image_local::weights::open(&args[0])?;
    let t = Instant::now();
    let dec = Flux2VaeDecoder::load(src.as_ref(), &device, opts)?;
    device.synchronize()?;
    let (h, w) = (height / 16, width / 16);
    println!(
        "decoder {:?} ({:?}), loaded in {:.2?}; {}x{}: plan {:?}, estimate {:.2} GB",
        dec.widths(),
        opts.dtype,
        t.elapsed(),
        w * 16,
        h * 16,
        dec.plan_tiles(h, w),
        dec.estimate_bytes(h, w, opts.dtype) as f64 / 1e9,
    );
    let latent = randn(&[1, 128, h, w], 1).to_device(&device)?;
    let mut image = dec.decode(&latent)?;
    device.synchronize()?;
    let mut times = vec![];
    for _ in 0..runs {
        let t = Instant::now();
        image = dec.decode(&latent)?;
        device.synchronize()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let gb = |b: Option<u64>| b.map_or(f64::NAN, |b| b as f64 / 1e9);
    let status = semantic_image_local::memory::MemoryStatus::now(&device);
    println!(
        "decode ms: {} (min {:.0}); footprint {:.2} GB, Metal allocated {:.2} GB",
        times
            .iter()
            .map(|t| format!("{t:.0}"))
            .collect::<Vec<_>>()
            .join(" "),
        times.iter().cloned().fold(f64::INFINITY, f64::min),
        gb(status.footprint),
        gb(status.metal_allocated),
    );
    if std::env::var("PROFILE").is_ok() {
        let p = dec.profile(&latent)?;
        let total: f64 = p.layers.iter().map(|(_, d)| d.as_secs_f64()).sum();
        for (label, d) in &p.layers {
            println!("  {:8.1} ms  {label}", d.as_secs_f64() * 1e3);
        }
        println!(
            "profile total {:.0} ms, peak device {:.2} GB",
            total * 1e3,
            gb(p.peak_device_bytes.map(|b| b as u64))
        );
    }
    if let Ok(path) = std::env::var("OUT") {
        let chw = image
            .to_device(&Device::Cpu)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        let (iw, ih) = ((w * 16) as u32, (h * 16) as u32);
        RgbImage::from_chw_f32(&chw.flatten_all()?.to_vec1()?, iw, ih)?.save_png(&path)?;
    }
    if std::env::var("ENCODE").is_ok() {
        drop(dec);
        let enc = Flux2VaeEncoder::load(src.as_ref(), &device, opts)?;
        enc.encode(&image)?;
        device.synchronize()?;
        let t = Instant::now();
        let z = enc.encode(&image)?;
        device.synchronize()?;
        println!(
            "encode {:?} in {:.0} ms",
            z.dims(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok(())
}
