//! The fused GroupNorm(+SiLU) of the FLUX.2 VAE on Metal.
//!
//! candle needs about ten passes for a GroupNorm in f32 statistics (convert, mean, subtract,
//! square, mean, sqrt, divide, two broadcast affines, SiLU, convert back) and a full-size f32
//! copy of a half-precision input. Here it is three dispatches and two full passes:
//! - `gn_partial`: each threadgroup reduces one chunk of one group (a group is contiguous in
//!   NCHW) to `(count, mean, M2)`, reading the chunk twice (the second read mostly hits the
//!   cache), so the variance never cancels catastrophically;
//! - `gn_finalize`: one thread per `(n, c)` combines its group's chunks (Chan et al.) and
//!   folds `gamma` and `beta` into a per-channel affine `y = a x + b` (f32 `[N, C, 2]`);
//! - `gn_apply`: `y = a x + b`, then SiLU if asked, four elements per thread where `H W` is
//!   a multiple of 4.
//!
//! Off Metal (or for other dtypes) [`group_norm`] returns `None` and the caller uses candle
//! ops in f32.

use candle_core::{DType, Tensor};

use crate::Result;

/// `GroupNorm(groups, eps)` with `gamma`, `beta` (f32 `[C]`), then SiLU if `silu`, over
/// `x [N, C, H, W]` (F16 or F32, on Metal). `None` where the kernels do not apply.
pub(super) fn group_norm(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    groups: usize,
    eps: f32,
    silu: bool,
) -> Result<Option<Tensor>> {
    if !(x.device().is_metal()
        && matches!(x.dtype(), DType::F16 | DType::F32)
        && x.rank() == 4
        && gamma.dtype() == DType::F32
        && beta.dtype() == DType::F32)
    {
        return Ok(None);
    }
    #[cfg(feature = "metal")]
    {
        let x = x.contiguous()?;
        let ab = x.apply_op3_no_bwd(
            &gamma.contiguous()?,
            &beta.contiguous()?,
            &metal::Stats { groups, eps },
        )?;
        return Ok(Some(x.apply_op2_no_bwd(&ab, &metal::Apply { silu })?));
    }
    #[cfg(not(feature = "metal"))]
    {
        let _ = (groups, eps, silu);
        Ok(None)
    }
}

#[cfg(feature = "metal")]
mod metal {
    use candle_core::backend::BackendStorage;
    use candle_core::{CpuStorage, CustomOp2, CustomOp3, DType, Layout, MetalStorage, Shape};
    use candle_metal_kernels::metal::ComputePipeline;
    use objc2_metal::MTLSize;

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

float block_sum(float v, threadgroup float *partial, uint lane, uint sg, uint tpg) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) partial[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float r = 0.0f;
  if (sg == 0) {
    r = lane < (tpg + 31) / 32 ? partial[lane] : 0.0f;
    r = simd_sum(r);
    if (lane == 0) partial[0] = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return partial[0];
}

// Threadgroup (part, group) reduces elements [part * chunk, min(len, (part + 1) * chunk)) of
// group `group` (contiguous, `len` elements) to (count, mean, M2) at part_out[(group * parts
// + part) * 3].
template <typename T>
kernel void gn_partial(
    device const T *x [[buffer(0)]], device float *part_out [[buffer(1)]],
    constant uint &len [[buffer(2)]], constant uint &chunk [[buffer(3)]],
    constant uint &parts [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  // MSL: the position attributes of one kernel must share a vector type.
  const uint tid = tid2.x, tpg = tpg2.x;
  threadgroup float partial[32];
  const uint start = tg.x * chunk;
  const uint end = min(start + chunk, len);
  device const T *g = x + (ulong)tg.y * len;
  float acc = 0.0f;
  for (uint i = start + tid; i < end; i += tpg) acc += float(g[i]);
  const float cnt = end > start ? float(end - start) : 0.0f;
  const float mean = block_sum(acc, partial, lane, sg, tpg) / max(cnt, 1.0f);
  acc = 0.0f;
  for (uint i = start + tid; i < end; i += tpg) {
    float d = float(g[i]) - mean;
    acc += d * d;
  }
  const float m2 = block_sum(acc, partial, lane, sg, tpg);
  if (tid == 0) {
    device float *o = part_out + ((ulong)tg.y * parts + tg.x) * 3;
    o[0] = cnt;
    o[1] = mean;
    o[2] = m2;
  }
}
template [[host_name("gn_partial_float")]] kernel decltype(gn_partial<float>) gn_partial<float>;
template [[host_name("gn_partial_half")]] kernel decltype(gn_partial<half>) gn_partial<half>;

// One thread per (n, c): combines the parts of its group and writes the affine (a, b).
kernel void gn_finalize(
    device const float *part_in [[buffer(0)]], device const float *gamma [[buffer(1)]],
    device const float *beta [[buffer(2)]], device float2 *ab [[buffer(3)]],
    constant uint &c [[buffer(4)]], constant uint &cg [[buffer(5)]],
    constant uint &parts [[buffer(6)]], constant uint &total [[buffer(7)]],
    constant float &eps [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const uint n = gid / c;
  const uint ch = gid - n * c;
  const uint group = n * (c / cg) + ch / cg;
  device const float *p = part_in + (ulong)group * parts * 3;
  float cnt = 0.0f, mean = 0.0f, m2 = 0.0f;
  for (uint i = 0; i < parts; i++) {
    const float nb = p[3 * i];
    if (nb == 0.0f) continue;
    const float nab = cnt + nb;
    const float d = p[3 * i + 1] - mean;
    mean += d * (nb / nab);
    m2 += p[3 * i + 2] + d * d * (cnt * nb / nab);
    cnt = nab;
  }
  const float a = gamma[ch] * rsqrt(m2 / max(cnt, 1.0f) + eps);
  ab[gid] = float2(a, beta[ch] - mean * a);
}

// y = a x + b (then SiLU), one element per thread.
template <typename T>
kernel void gn_apply(
    device const T *x [[buffer(0)]], device const float2 *ab [[buffer(1)]],
    device T *y [[buffer(2)]], constant uint &hw [[buffer(3)]],
    constant uint &total [[buffer(4)]], constant uint &silu [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const float2 s = ab[gid / hw];
  float v = float(x[gid]) * s.x + s.y;
  if (silu) v = v / (1.0f + exp(-v));
  y[gid] = T(v);
}
template [[host_name("gn_apply_float")]] kernel decltype(gn_apply<float>) gn_apply<float>;
template [[host_name("gn_apply_half")]] kernel decltype(gn_apply<half>) gn_apply<half>;

// The same, four elements per thread (hw % 4 == 0, so all four share a channel).
template <typename T, typename T4>
kernel void gn_apply4(
    device const T4 *x [[buffer(0)]], device const float2 *ab [[buffer(1)]],
    device T4 *y [[buffer(2)]], constant uint &hw [[buffer(3)]],
    constant uint &total [[buffer(4)]], constant uint &silu [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= total / 4) return;
  const float2 s = ab[(gid * 4) / hw];
  float4 v = float4(x[gid]) * s.x + s.y;
  if (silu) v = v / (1.0f + exp(-v));
  y[gid] = T4(v);
}
template [[host_name("gn_apply4_float")]] kernel decltype(gn_apply4<float, float4>) gn_apply4<float, float4>;
template [[host_name("gn_apply4_half")]] kernel decltype(gn_apply4<half, half4>) gn_apply4<half, half4>;
"#;

    /// Elements per `gn_partial` chunk (about), and the most chunks per group.
    const CHUNK: usize = 8192;
    const MAX_PARTS: usize = 256;

    fn pipeline(
        dev: &candle_core::MetalDevice,
        name: &str,
    ) -> candle_core::Result<ComputePipeline> {
        static KERNELS: crate::metal_util::KernelLibrary =
            crate::metal_util::KernelLibrary::new(SOURCE);
        KERNELS.pipeline(dev, name)
    }

    fn suffix(dt: DType) -> candle_core::Result<&'static str> {
        match dt {
            DType::F32 => Ok("float"),
            DType::F16 => Ok("half"),
            dt => candle_core::bail!("flux2 group norm: unsupported dtype {dt:?}"),
        }
    }

    fn offset(l: &Layout, dt: DType) -> candle_core::Result<usize> {
        if !l.is_contiguous() {
            candle_core::bail!("flux2 group norm needs contiguous inputs");
        }
        Ok(l.start_offset() * dt.size_in_bytes())
    }

    fn size(n: usize) -> MTLSize {
        MTLSize {
            width: n,
            height: 1,
            depth: 1,
        }
    }

    /// A power of two threadgroup width up to `want`, within the pipeline's limit.
    fn threads(p: &ComputePipeline, want: usize) -> usize {
        let max = p.max_total_threads_per_threadgroup().max(32);
        1 << want.min(max).max(32).ilog2()
    }

    /// The per-channel affine `[N, C, 2]` (f32) of the group norm of `x` with `gamma`, `beta`.
    pub(super) struct Stats {
        pub groups: usize,
        pub eps: f32,
    }

    impl CustomOp3 for Stats {
        fn name(&self) -> &'static str {
            "flux2-gn-stats"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> candle_core::Result<(CpuStorage, Shape)> {
            candle_core::bail!("flux2-gn-stats runs on Metal only")
        }

        fn metal_fwd(
            &self,
            x: &MetalStorage,
            xl: &Layout,
            g: &MetalStorage,
            gl: &Layout,
            b: &MetalStorage,
            bl: &Layout,
        ) -> candle_core::Result<(MetalStorage, Shape)> {
            let dt = x.dtype();
            let (n, c, h, w) = xl.shape().dims4()?;
            let groups = self.groups;
            if groups == 0 || !c.is_multiple_of(groups) {
                candle_core::bail!("flux2-gn-stats: {c} channels in {groups} groups");
            }
            if g.dtype() != DType::F32
                || b.dtype() != DType::F32
                || gl.shape().elem_count() != c
                || bl.shape().elem_count() != c
            {
                candle_core::bail!("flux2-gn-stats: gamma and beta must be f32 [{c}]");
            }
            let cg = c / groups;
            let len = cg * h * w;
            if n * c * h * w > u32::MAX as usize {
                candle_core::bail!("flux2-gn-stats: tensor too large");
            }
            let parts = len.div_ceil(CHUNK).clamp(1, MAX_PARTS);
            let chunk = len.div_ceil(parts);
            let dev = x.device();
            let partials =
                dev.new_buffer(n * groups * parts * 3, DType::F32, "flux2-gn-partial")?;
            {
                let p = pipeline(dev, &format!("gn_partial_{}", suffix(dt)?))?;
                let enc = dev.command_encoder()?;
                let e = enc.as_ref();
                e.set_compute_pipeline_state(&p);
                e.set_input_buffer(0, Some(x.buffer()), offset(xl, dt)?);
                e.set_output_buffer(1, Some(&partials), 0);
                e.set_bytes(2, &(len as u32));
                e.set_bytes(3, &(chunk as u32));
                e.set_bytes(4, &(parts as u32));
                e.dispatch_thread_groups(
                    MTLSize {
                        width: parts,
                        height: n * groups,
                        depth: 1,
                    },
                    size(threads(&p, 256)),
                );
            }
            let total = n * c;
            let ab = dev.new_buffer(total * 2, DType::F32, "flux2-gn-affine")?;
            {
                let p = pipeline(dev, "gn_finalize")?;
                let enc = dev.command_encoder()?;
                let e = enc.as_ref();
                e.set_compute_pipeline_state(&p);
                e.set_input_buffer(0, Some(&partials), 0);
                e.set_input_buffer(1, Some(g.buffer()), offset(gl, DType::F32)?);
                e.set_input_buffer(2, Some(b.buffer()), offset(bl, DType::F32)?);
                e.set_output_buffer(3, Some(&ab), 0);
                e.set_bytes(4, &(c as u32));
                e.set_bytes(5, &(cg as u32));
                e.set_bytes(6, &(parts as u32));
                e.set_bytes(7, &(total as u32));
                e.set_bytes(8, &self.eps);
                let t = threads(&p, 256);
                e.dispatch_thread_groups(size(total.div_ceil(t)), size(t));
            }
            Ok((
                MetalStorage::new(ab, dev.clone(), total * 2, DType::F32),
                Shape::from((n, c, 2)),
            ))
        }
    }

    /// `x * a + b` per channel from [`Stats`], then SiLU if `silu`.
    pub(super) struct Apply {
        pub silu: bool,
    }

    impl CustomOp2 for Apply {
        fn name(&self) -> &'static str {
            "flux2-gn-apply"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> candle_core::Result<(CpuStorage, Shape)> {
            candle_core::bail!("flux2-gn-apply runs on Metal only")
        }

        fn metal_fwd(
            &self,
            x: &MetalStorage,
            xl: &Layout,
            ab: &MetalStorage,
            abl: &Layout,
        ) -> candle_core::Result<(MetalStorage, Shape)> {
            let dt = x.dtype();
            let (n, c, h, w) = xl.shape().dims4()?;
            let hw = h * w;
            let total = n * c * hw;
            if ab.dtype() != DType::F32 || abl.shape().elem_count() != n * c * 2 {
                candle_core::bail!("flux2-gn-apply: affine {:?}", abl.shape());
            }
            let dev = x.device();
            let vec4 = hw.is_multiple_of(4) && xl.start_offset().is_multiple_of(4);
            let name = match vec4 {
                true => format!("gn_apply4_{}", suffix(dt)?),
                false => format!("gn_apply_{}", suffix(dt)?),
            };
            let p = pipeline(dev, &name)?;
            let out = dev.new_buffer(total, dt, "flux2-gn-apply")?;
            let enc = dev.command_encoder()?;
            let e = enc.as_ref();
            e.set_compute_pipeline_state(&p);
            e.set_input_buffer(0, Some(x.buffer()), offset(xl, dt)?);
            e.set_input_buffer(1, Some(ab.buffer()), offset(abl, DType::F32)?);
            e.set_output_buffer(2, Some(&out), 0);
            e.set_bytes(3, &(hw as u32));
            e.set_bytes(4, &(total as u32));
            e.set_bytes(5, &(self.silu as u32));
            let threads_needed = if vec4 { total / 4 } else { total };
            let t = threads(&p, 256);
            e.dispatch_thread_groups(size(threads_needed.div_ceil(t)), size(t));
            Ok((
                MetalStorage::new(out, dev.clone(), total, dt),
                xl.shape().clone(),
            ))
        }
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};

    /// The candle-ops path in f32.
    fn reference(x: &Tensor, gamma: &Tensor, beta: &Tensor, groups: usize, silu: bool) -> Tensor {
        let (n, c, h, w) = x.dims4().unwrap();
        let xg = x.reshape((n, groups, (c / groups) * h * w)).unwrap();
        let mean = xg.mean_keepdim(2).unwrap();
        let xc = xg.broadcast_sub(&mean).unwrap();
        let var = xc.sqr().unwrap().mean_keepdim(2).unwrap();
        let y = xc
            .broadcast_div(&(var + 1e-6).unwrap().sqrt().unwrap())
            .unwrap()
            .reshape((n, c, h, w))
            .unwrap()
            .broadcast_mul(&gamma.reshape((1, c, 1, 1)).unwrap())
            .unwrap()
            .broadcast_add(&beta.reshape((1, c, 1, 1)).unwrap())
            .unwrap();
        if silu { y.silu().unwrap() } else { y }
    }

    #[test]
    fn metal_group_norm_matches_tensor_ops() {
        let dev = candle_core::Device::new_metal(0).unwrap();
        // Large means relative to the spread (variance cancellation), odd and vec4 sizes, and
        // a group long enough to be split into many chunks.
        for (shape, groups) in [
            ([2, 12, 5, 3], 4),
            ([1, 64, 40, 36], 32),
            ([1, 96, 128, 128], 32),
        ] {
            let x = randn(&shape, 1).affine(3.0, 40.0).unwrap();
            let c = shape[1];
            let gamma = randn(&[c], 2);
            let beta = randn(&[c], 3);
            for silu in [false, true] {
                for dt in [DType::F32, DType::F16] {
                    // The reference sees the same (rounded) input.
                    let xr = x.to_dtype(dt).unwrap().to_dtype(DType::F32).unwrap();
                    let expected = reference(&xr, &gamma, &beta, groups, silu);
                    let xd = x.to_dtype(dt).unwrap().to_device(&dev).unwrap();
                    let y = group_norm(
                        &xd,
                        &gamma.to_device(&dev).unwrap(),
                        &beta.to_device(&dev).unwrap(),
                        groups,
                        1e-6,
                        silu,
                    )
                    .unwrap()
                    .unwrap();
                    assert_eq!(y.dtype(), dt);
                    let err = rel_l2(&y.to_device(&candle_core::Device::Cpu).unwrap(), &expected);
                    let tol = if dt == DType::F32 { 1e-5 } else { 2e-3 };
                    assert!(err < tol, "{shape:?} {dt:?} silu={silu}: {err}");
                }
            }
        }
    }
}
