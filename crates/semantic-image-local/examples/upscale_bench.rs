//! Times an upscaler on an image and writes the result:
//!
//! ```sh
//! cargo run --release --features metal -p semantic-image-local --example upscale_bench -- \
//!     WEIGHTS INPUT.png FACTOR OUTPUT.png [RUNS] [TILE]
//! ```
//!
//! Loads the upscaler (f16 on Metal), runs one warm-up and `RUNS` (default 3) timed passes,
//! and prints the load time, the time per pass, the tile layout and the process footprint and
//! Metal allocation at the end. Run it under `/usr/bin/time -l` for the peak footprint. With
//! `PARITY_REF=ref.safetensors` (`scripts/reference/image/upscale_ref.py real`), it also runs
//! one f32 pass of the reference's input and compares it with the reference output.

use std::time::Instant;

use semantic_image_local::upscale::{Upscaler, UpscalerOptions, upscale_rgb};
use semantic_image_local::{DType, Device, RgbImage, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: upscale_bench WEIGHTS INPUT.png FACTOR OUTPUT.png [RUNS] [TILE]");
        std::process::exit(2);
    }
    let factor: usize = args[2].parse()?;
    let runs: usize = args.get(4).map_or(Ok(3), |r| r.parse())?;
    let device = if cfg!(feature = "metal") {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };
    let mut opts = UpscalerOptions::for_device(&device);
    if let Some(tile) = args.get(5) {
        opts.tile = Some(tile.parse()?);
    }
    let t = Instant::now();
    let up = Upscaler::load(args[0].as_ref(), &device, opts)?;
    device.synchronize()?;
    let load = t.elapsed();
    let image = RgbImage::load(&args[1])?;
    let tiles = up.tile_count(image.height as usize, image.width as usize);
    println!(
        "{:?}: loaded in {load:.2?}; {}x{} -> {}x, tile {} ({tiles} tiles)",
        up.arch(),
        image.width,
        image.height,
        factor,
        up.tile_size()
    );
    let mut out = upscale_rgb(&up, &image, factor, &mut |_, _| Ok(()))?;
    let mut times = vec![];
    for _ in 0..runs {
        let t = Instant::now();
        out = upscale_rgb(&up, &image, factor, &mut |_, _| Ok(()))?;
        times.push(t.elapsed().as_secs_f64());
    }
    out.save_png(&args[3])?;
    let gb = |b: Option<u64>| b.map_or(f64::NAN, |b| b as f64 / 1e9);
    let status = semantic_image_local::memory::MemoryStatus::now(&device);
    println!(
        "{}x{}: {} s per pass (min {:.3}), footprint {:.2} GB, Metal allocated {:.2} GB",
        out.width,
        out.height,
        times
            .iter()
            .map(|t| format!("{t:.3}"))
            .collect::<Vec<_>>()
            .join(" "),
        times.iter().cloned().fold(f64::INFINITY, f64::min),
        gb(status.footprint),
        gb(status.metal_allocated),
    );
    if let Ok(path) = std::env::var("PARITY_REF") {
        let r = candle_core::safetensors::load(&path, &Device::Cpu)?;
        let opts32 = UpscalerOptions {
            dtype: DType::F32,
            tile: Some(4096),
            ..UpscalerOptions::for_device(&device)
        };
        let up32 = Upscaler::load(args[0].as_ref(), &device, opts32)?;
        let y = up32.forward(&r["x"])?.to_device(&Device::Cpu)?;
        let rel = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
            let d = (a - b)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
            Ok((d / b.sqr()?.sum_all()?.to_scalar::<f32>()?).sqrt())
        };
        println!("f32 vs reference: rel L2 {:.2e}", rel(&y, &r["y"])?);
        let up16 = Upscaler::load(
            args[0].as_ref(),
            &device,
            UpscalerOptions::for_device(&device),
        )?;
        let y16 = up16
            .forward(&r["x"])?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        println!(
            "{:?} vs reference: rel L2 {:.2e}",
            UpscalerOptions::for_device(&device).dtype,
            rel(&y16, &r["y"])?
        );
    }
    Ok(())
}
