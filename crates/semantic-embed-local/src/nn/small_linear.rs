//! CPU projections for short sequences, using checkpoint weights in place.

use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};

use candle_core::{CpuStorage, CustomOp2, DType, Error, Layout, Shape, Tensor};
use candle_nn::Linear;
use rayon::prelude::*;

pub(super) fn forward(layer: &Linear, x: &Tensor) -> Result<Option<Tensor>, Error> {
    let weights = layer.weight();
    let (outputs, inputs) = weights.dims2()?;
    // Restrict the direct dot products to wide layers with few token rows.
    // Packing pays off as row count grows.
    if !x.device().is_cpu()
        || !weights.device().is_cpu()
        || x.dtype() != DType::F32
        || weights.dtype() != DType::F32
        || !x.is_contiguous()
        || !weights.is_contiguous()
        || inputs < 256
        || outputs < 256
        || !inputs.is_multiple_of(8)
        || x.dims().last() != Some(&inputs)
        || !(1..=24).contains(&(x.elem_count() / inputs))
        || !is_x86_feature_detected!("avx2")
        || !is_x86_feature_detected!("fma")
        // Four-worker runs did not benefit from this path.
        || rayon::current_num_threads() < 8
    {
        return Ok(None);
    }

    let x_2d = x.reshape(((), inputs))?;
    let result = x_2d.apply_op2_no_bwd(weights, &SmallLinear)?.t()?;
    let mut shape = x.dims().to_vec();
    *shape
        .last_mut()
        .expect("projection input has a feature axis") = outputs;
    let result = result.contiguous()?.reshape(shape)?;
    match layer.bias() {
        Some(bias) => Ok(Some(result.broadcast_add(bias)?)),
        None => Ok(Some(result)),
    }
}

struct SmallLinear;

impl CustomOp2 for SmallLinear {
    fn name(&self) -> &'static str {
        "short-sequence-linear-f32"
    }

    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        x_layout: &Layout,
        weights: &CpuStorage,
        weight_layout: &Layout,
    ) -> Result<(CpuStorage, Shape), Error> {
        let (rows, inputs) = x_layout.shape().dims2()?;
        let (outputs, weight_inputs) = weight_layout.shape().dims2()?;
        assert_eq!(weight_inputs, inputs);
        assert!(inputs.is_multiple_of(8));
        let x = values(x, x_layout)?;
        let weights = values(weights, weight_layout)?;
        // Partition by output channel so each worker can read its weights
        // sequentially and reuse them across rows without packing.
        let mut result = vec![0.0; outputs * rows];
        let project = |(out, weights): (&mut [f32], &[f32])| {
            for (out, weight) in out.chunks_exact_mut(rows).zip(weights.chunks_exact(inputs)) {
                let (groups, tail) = out.as_chunks_mut::<4>();
                let x_blocks = x.chunks_exact(4 * inputs);
                let x_tail = x_blocks.remainder();
                for (out, x) in groups.iter_mut().zip(x_blocks) {
                    // SAFETY: forward checks AVX2 + FMA and width divisible by eight.
                    *out = unsafe { dot::<4>(x, weight) };
                }
                for (out, x) in tail.iter_mut().zip(x_tail.chunks_exact(inputs)) {
                    // SAFETY: same feature and length checks as above.
                    *out = unsafe { dot::<1>(x, weight) }[0];
                }
            }
        };
        const CHANNELS_PER_TASK: usize = 16;
        result
            .par_chunks_mut(CHANNELS_PER_TASK * rows)
            .zip(weights.par_chunks(CHANNELS_PER_TASK * inputs))
            .for_each(project);
        Ok((CpuStorage::F32(result), Shape::from((outputs, rows))))
    }
}

fn values<'a>(storage: &'a CpuStorage, layout: &Layout) -> Result<&'a [f32], Error> {
    let (start, end) = layout
        .contiguous_offsets()
        .ok_or(Error::RequiresContiguous { op: "small-linear" })?;
    Ok(&storage.as_slice::<f32>()?[start..end])
}

/// Computes one dot product for each input row against the supplied weight row.
///
/// # Safety
/// The CPU must support AVX2 and FMA. The weight width must be divisible by
/// eight, and `x` must hold `ROWS` complete contiguous rows of that width.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot<const ROWS: usize>(x: &[f32], weight: &[f32]) -> [f32; ROWS] {
    let inputs = weight.len();
    let mut accum = [_mm256_setzero_ps(); ROWS];
    for offset in (0..inputs).step_by(8) {
        // SAFETY: the caller passes complete rows with input width divisible by eight.
        unsafe {
            let w = _mm256_loadu_ps(weight.as_ptr().add(offset));
            for (row, acc) in accum.iter_mut().enumerate() {
                let v = _mm256_loadu_ps(x.as_ptr().add(row * inputs + offset));
                *acc = _mm256_fmadd_ps(v, w, *acc);
            }
        }
    }
    accum.map(|acc| {
        let mut lanes = [0.0; 8];
        // SAFETY: lanes has room for all eight f32 values.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        lanes.into_iter().sum()
    })
}

#[cfg(test)]
mod tests {
    use candle_core::Device;
    use candle_nn::Module;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn short_projection_matches_candle_across_shapes() -> Result<(), Error> {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return Ok(());
        }
        let device = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(42);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        for inputs in [256, 264, 768, 3072] {
            for outputs in [256, 264, 1000] {
                let weights = (0..(outputs + 1) * inputs)
                    .map(|_| rng.random_range(-0.1f32..0.1))
                    .collect();
                let weights = Tensor::from_vec(weights, (outputs + 1, inputs), &device)?
                    .narrow(0, 1, outputs)?;
                let bias = (0..outputs)
                    .map(|_| rng.random_range(-0.1f32..0.1))
                    .collect();
                let bias = Tensor::from_vec(bias, outputs, &device)?;
                let linear = Linear::new(weights, Some(bias));
                for rows in 1..=24 {
                    let x = (0..rows * inputs)
                        .map(|_| rng.random_range(-1f32..1.))
                        .collect();
                    let x = Tensor::from_vec(x, (1, rows, inputs), &device)?;
                    let expected = linear.forward(&x)?;
                    let actual = pool.install(|| forward(&linear, &x))?.unwrap();
                    let delta = (expected - actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert!(
                        delta < 1e-4,
                        "{rows} × {inputs} × {outputs}: max error {delta}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn short_projection_defers_unsupported_inputs_to_candle() -> Result<(), Error> {
        let device = Device::Cpu;
        let weights = Tensor::ones((256, 256), DType::F32, &device)?;
        let linear = Linear::new(weights, None);
        let pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        };
        let wide = pool(8);
        let normal = Tensor::ones((2, 256), DType::F32, &device)?;
        assert!(pool(4).install(|| forward(&linear, &normal))?.is_none());
        for x in [
            Tensor::ones((25, 256), DType::F32, &device)?,
            Tensor::ones((256, 2), DType::F32, &device)?.t()?,
            normal.to_dtype(DType::F64)?,
        ] {
            assert!(wide.install(|| forward(&linear, &x))?.is_none());
        }
        Ok(())
    }
}
