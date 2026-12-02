//! The terminal-step options of the samplers: skipping the last model call reproduces the
//! evaluated trajectory up to the last step's input and differs from it by exactly
//! `sigma_last * v*`.

use semantic_image_core::schedule::{FluxSampling, Scheduler};
use semantic_image_local::sampler::{
    SamplerKind, SeededNoise, TerminalCapture, TerminalStep, flow_denoised, sample_with,
};
use semantic_image_local::{DType, Device, Tensor};

fn rel(a: &Tensor, b: &Tensor) -> f64 {
    let d = (a - b).unwrap().sqr().unwrap().sum_all().unwrap();
    let n = b.sqr().unwrap().sum_all().unwrap();
    (d.to_scalar::<f64>().unwrap() / n.to_scalar::<f64>().unwrap()).sqrt()
}

#[test]
fn terminal_step_options() {
    let sampling = FluxSampling::new(1.15);
    let sigmas = Scheduler::Normal.sigmas(&sampling, 6);
    let x0 = Tensor::randn(0f64, 1.0, (1, 4, 3, 3), &Device::Cpu).unwrap();
    let target = Tensor::randn(0f64, 1.0, (1, 4, 3, 3), &Device::Cpu).unwrap();
    for kind in [SamplerKind::ErSde, SamplerKind::Euler] {
        let model_sigmas = kind.model_sigmas(&sigmas, &sampling);
        let run = |terminal: TerminalStep, capture: Option<&mut Option<TerminalCapture>>| {
            let mut calls = 0;
            // A mock flow model: v = (x - target) / sigma + 0.3 tanh(x).
            let mut model = |x: &Tensor, i: usize| {
                calls += 1;
                let s = model_sigmas[i];
                let v = (((x - &target)? / s)? + (x.tanh()? * 0.3)?)?;
                flow_denoised(x, &v, s)
            };
            let mut noise = SeededNoise::new(7);
            let x = sample_with(
                kind,
                terminal,
                capture,
                x0.clone(),
                &sigmas,
                &sampling,
                &mut model,
                &mut noise,
                &mut |_, _| Ok(()),
            )
            .unwrap();
            (x, calls)
        };
        let mut capture = None;
        let (full, n_full) = run(TerminalStep::Evaluate, Some(&mut capture));
        let capture = capture.expect("captured");
        let (skip, n_skip) = run(TerminalStep::Skip, None);
        let (prev, _) = run(TerminalStep::PreviousVelocity, None);
        assert_eq!(n_skip + 1, n_full, "{kind}");
        // The skipped trajectory is the evaluated one up to the last step's input.
        assert!(rel(&skip, &capture.input) < 1e-12, "{kind}");
        let pv = capture.previous_velocity.as_ref().unwrap();
        assert!(rel(&prev, pv) < 1e-12, "{kind}");
        // full = x* - sigma v*, with v* from the mock model at x*.
        let s = capture.sigma;
        let v = (((&capture.input - &target).unwrap() / s).unwrap()
            + (capture.input.tanh().unwrap() * 0.3).unwrap())
        .unwrap();
        let expected = (&capture.input - (v * s).unwrap()).unwrap();
        assert!(rel(&full, &expected) < 1e-12, "{kind}");
        assert_eq!(full.dtype(), DType::F64);
        assert!(s < 0.01, "{kind}: last sigma {s}");
    }
}
