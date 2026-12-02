//! The schedulers and samplers against a ComfyUI reference run (`tests/data/sampler_ref.json`,
//! written by `tests/data/sampler_ref.py`): `normal_scheduler`, `simple_scheduler`,
//! `sample_er_sde` with injected noise and `sample_euler`, on a mock flow model, in f64.

use semantic_image_core::schedule::{FluxSampling, Scheduler};
use semantic_image_local::sampler::{ReplayNoise, SamplerKind, flow_denoised, sample};
use semantic_image_local::{DType, Device, Result, Tensor};
use serde_json::Value;

fn fixture() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/sampler_ref.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn tensor(v: &Value, shape: &[usize]) -> Tensor {
    Tensor::from_vec(floats(v), shape, &Device::Cpu).unwrap()
}

fn max_abs_diff(a: &Tensor, b: &[f64]) -> f64 {
    let a: Vec<f64> = a.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn schedules_match_comfy() {
    let f = fixture();
    let sampling = FluxSampling::new(f["shift"].as_f64().unwrap());
    for (name, expected) in f["schedules"].as_object().unwrap() {
        let (kind, steps) = name.split_once('_').unwrap();
        let scheduler: Scheduler = kind.parse().unwrap();
        let sigmas = scheduler.sigmas(&sampling, steps.parse().unwrap());
        let expected = floats(expected);
        assert_eq!(sigmas.len(), expected.len(), "{name}");
        for (a, b) in sigmas.iter().zip(&expected) {
            // ComfyUI computes the schedules in f32.
            assert!((a - b).abs() < 1e-6, "{name}: {sigmas:?} vs {expected:?}");
        }
    }
}

#[test]
fn samplers_match_comfy() {
    let f = fixture();
    let sampling = FluxSampling::new(f["shift"].as_f64().unwrap());
    let shape: Vec<usize> = f["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    let x0 = tensor(&f["x0"], &shape);
    let pattern = tensor(&f["pattern"], &shape);
    assert_eq!(x0.dtype(), DType::F64);

    for (name, run) in f["runs"].as_object().unwrap() {
        let sigmas = floats(&run["sigmas"]);
        for kind in [SamplerKind::ErSde, SamplerKind::Euler] {
            let model_sigmas = kind.model_sigmas(&sigmas, &sampling);
            if kind == SamplerKind::ErSde {
                let expected = floats(&run["er_sde_model_sigmas"]);
                for (a, b) in model_sigmas.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() < 1e-12,
                        "{name}: {model_sigmas:?} vs {expected:?}"
                    );
                }
            }
            let mut called = vec![];
            // The mock velocity of the reference script: v = 0.3 x + sigma + pattern.
            let mut model = |x: &Tensor, i: usize| -> Result<Tensor> {
                let sigma = model_sigmas[i];
                called.push(sigma);
                let v = ((x * 0.3)? + sigma)?.add(&pattern)?;
                flow_denoised(x, &v, sigma)
            };
            let eps = run["eps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| tensor(e, &shape));
            let mut noise = ReplayNoise::new(eps);
            let out = sample(
                kind,
                x0.clone(),
                &sigmas,
                &sampling,
                &mut model,
                &mut noise,
                &mut |_, _| Ok(()),
            )
            .unwrap();
            let key = match kind {
                SamplerKind::ErSde => "er_sde",
                SamplerKind::Euler => "euler",
            };
            let diff = max_abs_diff(&out, &floats(&run[key]));
            // Both sides run in f64, except ComfyUI's ER-SDE integrals: `point_indice` is f32
            // and torch's promotion keeps 0-dim f64 operands from widening it, so they are f32
            // sums there (about 2e-8 here).
            assert!(diff < 1e-7, "{name} {key}: max abs diff {diff}");
            assert_eq!(called.len(), sigmas.len() - 1);
        }
    }
}
