//! The upscalers against spandrel (ComfyUI's upscale-model loader) on tiny random networks
//! with the official Real-ESRGAN key names. Fixture: `tests/data/upscale_tiny.safetensors`,
//! from `scripts/reference/image/upscale_ref.py tiny` (torch 2.15, spandrel 0.4.2, f32 CPU).

use std::collections::HashMap;

use semantic_image_local::upscale::{Arch, Upscaler, UpscalerOptions};
use semantic_image_local::{DType, Device, Tensor};

fn fixture() -> HashMap<String, Tensor> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/upscale_tiny.safetensors"
    );
    candle_core::safetensors::load(path, &Device::Cpu).unwrap()
}

fn rel_l2(a: &Tensor, b: &Tensor) -> f32 {
    let d = (a - b)
        .unwrap()
        .sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    let n = b
        .sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    (d / n).sqrt()
}

fn case(all: &HashMap<String, Tensor>, name: &str) -> (HashMap<String, Tensor>, Tensor, Tensor) {
    let prefix = format!("{name}.w.");
    let weights = all
        .iter()
        .filter_map(|(k, v)| Some((k.strip_prefix(&prefix)?.to_string(), v.clone())))
        .collect();
    (
        weights,
        all[&format!("{name}.x")].clone(),
        all[&format!("{name}.y")].clone(),
    )
}

fn devices() -> Vec<(Device, DType, f32)> {
    #[allow(unused_mut)]
    let mut d = vec![(Device::Cpu, DType::F32, 1e-5)];
    #[cfg(feature = "metal")]
    if let Ok(m) = Device::new_metal(0) {
        d.push((m.clone(), DType::F32, 1e-5));
        d.push((m, DType::F16, 5e-3));
    }
    d
}

#[test]
fn matches_spandrel() {
    let all = fixture();
    for (name, scale) in [("rrdb_x4", 4), ("rrdb_x2", 2), ("compact_x4", 4)] {
        let (weights, x, y) = case(&all, name);
        for (device, dtype, tol) in devices() {
            let opts = UpscalerOptions {
                dtype,
                ..UpscalerOptions::for_device(&device)
            };
            let up = Upscaler::from_tensors(weights.clone(), &device, opts).unwrap();
            assert_eq!(up.scale(), scale, "{name}");
            assert!(matches!(
                (name, up.arch()),
                ("compact_x4", Arch::Compact { .. }) | ("rrdb_x4" | "rrdb_x2", Arch::Rrdb { .. })
            ));
            // The raw network output.
            let out = up
                .forward(&x)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            let err = rel_l2(&out, &y);
            assert!(err < tol, "{name} {device:?} {dtype:?}: rel L2 {err}");
            // Through the tiled path (clamped), small tiles: close to the reference.
            let tiled = Upscaler::from_tensors(
                weights.clone(),
                &device,
                UpscalerOptions {
                    tile: Some(8),
                    pad: 8,
                    ..opts
                },
            )
            .unwrap();
            let t = tiled.upscale(&x, scale, &mut |_, _| Ok(())).unwrap();
            let err = rel_l2(&t, &y.clamp(0f32, 1f32).unwrap());
            assert!(
                err < 0.05,
                "{name} tiled {device:?} {dtype:?}: rel L2 {err}"
            );
        }
    }
}

/// The official `.pth` releases read like the safetensors conversions (real weights; run on the
/// test Mac): `UPSCALE_PTH_PAIRS="a.pth=a.safetensors,b.pth=b.safetensors" cargo test --release
/// -p semantic-image-local --test parity_upscale -- --ignored`.
#[test]
#[ignore = "needs the real upscaler files"]
fn pth_reads_like_safetensors() {
    let pairs = std::env::var("UPSCALE_PTH_PAIRS").expect("UPSCALE_PTH_PAIRS");
    for pair in pairs.split(',') {
        let (pth, st) = pair.split_once('=').unwrap();
        let a = semantic_image_local::upscale::read_tensors(pth.as_ref()).unwrap();
        let b = semantic_image_local::upscale::read_tensors(st.as_ref()).unwrap();
        assert_eq!(a.len(), b.len(), "{pth}");
        for (k, v) in &b {
            let d = (&a[k] - v)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert_eq!(d, 0.0, "{pth} {k}");
        }
        assert_eq!(
            semantic_image_local::upscale::detect(pth.as_ref()).unwrap(),
            semantic_image_local::upscale::detect(st.as_ref()).unwrap()
        );
        println!("{pth}: {} tensors identical", a.len());
    }
}
