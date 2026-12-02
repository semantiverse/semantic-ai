//! Fused Metal kernels of the Anima DiT: the LayerNorm modulation (f32 residual in, f16 out),
//! the gated residual add (f32 residual, f16 branch, in place), splitting a fused projection
//! into heads with RMSNorm and half-split rope (out `[1, H, L, D]` for SDPA), the inverse
//! head merge, and an in-place exact (erf) GELU.
//!
//! All require contiguous inputs (start offsets are fine) and accumulate in f32.

use candle_core::backend::BackendStorage;
use candle_core::{
    CustomOp1, CustomOp3, DType, InplaceOp1, InplaceOp3, Layout, MetalStorage, Shape, Tensor,
};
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

// out = layer_norm(x) * (1 + scale) + shift over rows of `cols` (no affine; cols % 4 == 0).
template <typename U, typename U4>
kernel void ln_modulate(
    device const float *x [[buffer(0)]], device const float *scale [[buffer(1)]],
    device const float *shift [[buffer(2)]], device U *out [[buffer(3)]],
    constant uint &cols [[buffer(4)]], constant float &eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[32];
  const uint c4 = cols / 4;
  device const float4 *xr = (device const float4 *)(x + (ulong)row * cols);
  float acc = 0.0f;
  for (uint c = tid; c < c4; c += tpg) {
    float4 v = xr[c];
    acc += v.x + v.y + v.z + v.w;
  }
  const float mean = block_sum(acc, partial, lane, sg, tpg) / float(cols);
  acc = 0.0f;
  for (uint c = tid; c < c4; c += tpg) {
    float4 v = xr[c] - mean;
    acc += dot(v, v);
  }
  const float inv = rsqrt(block_sum(acc, partial, lane, sg, tpg) / float(cols) + eps);
  device const float4 *s4 = (device const float4 *)scale;
  device const float4 *b4 = (device const float4 *)shift;
  device U4 *o = (device U4 *)(out + (ulong)row * cols);
  for (uint c = tid; c < c4; c += tpg) {
    o[c] = U4((xr[c] - mean) * inv * (1.0f + s4[c]) + b4[c]);
  }
}
template [[host_name("ln_modulate_float")]] kernel decltype(ln_modulate<float, float4>) ln_modulate<float, float4>;
template [[host_name("ln_modulate_half")]] kernel decltype(ln_modulate<half, half4>) ln_modulate<half, half4>;

// x[i] += y[i] * gate[i % cols]   (x, gate f32; y T; counts in float4s)
template <typename T, typename T4>
kernel void add_gated(
    device float *x [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const T *y [[buffer(2)]], constant uint &cols4 [[buffer(3)]],
    constant uint &n4 [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  float4 g = ((device const float4 *)gate)[i % cols4];
  ((device float4 *)x)[i] += float4(((device const T4 *)y)[i]) * g;
}
template [[host_name("add_gated_float")]] kernel decltype(add_gated<float, float4>) add_gated<float, float4>;
template [[host_name("add_gated_half")]] kernel decltype(add_gated<half, half4>) add_gated<half, half4>;

// One (token, head) row per simdgroup: src[l, off + h * D .. + D] (row stride `stride`),
// optionally RMS-normalized with weight `w` (f32 [D]) and rotated by the half-split rope
// (f32 cos/sin [L, D/2]); written to out[h, l, :].
template <typename T, typename U>
kernel void to_heads(
    device const T *src [[buffer(0)]], device const float *w [[buffer(1)]],
    device const float *cs [[buffer(2)]], device const float *sn [[buffer(3)]],
    device U *out [[buffer(4)]], constant uint &D [[buffer(5)]], constant uint &H [[buffer(6)]],
    constant uint &L [[buffer(7)]], constant uint &stride [[buffer(8)]],
    constant float &eps [[buffer(9)]], constant uint &flags [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  const uint row = tg * sgs + sg;
  if (row >= L * H) return;
  const uint l = row / H, h = row % H;
  device const T *xr = src + (ulong)l * stride + h * D;
  device U *o = out + ((ulong)h * L + l) * D;
  float inv = 1.0f;
  if (flags & 1) {
    float acc = 0.0f;
    for (uint j = lane; j < D; j += 32) {
      float v = float(xr[j]);
      acc += v * v;
    }
    inv = rsqrt(simd_sum(acc) / float(D) + eps);
  }
  const uint hd = D / 2;
  for (uint j = lane; j < hd; j += 32) {
    float a = float(xr[j]) * inv, b = float(xr[j + hd]) * inv;
    if (flags & 1) {
      a *= w[j];
      b *= w[j + hd];
    }
    if (flags & 2) {
      float c = cs[l * hd + j], s = sn[l * hd + j];
      o[j] = U(a * c - b * s);
      o[j + hd] = U(a * s + b * c);
    } else {
      o[j] = U(a);
      o[j + hd] = U(b);
    }
  }
}
template [[host_name("to_heads_half_half")]] kernel decltype(to_heads<half, half>) to_heads<half, half>;
template [[host_name("to_heads_float_half")]] kernel decltype(to_heads<float, half>) to_heads<float, half>;
template [[host_name("to_heads_float_float")]] kernel decltype(to_heads<float, float>) to_heads<float, float>;
template [[host_name("to_heads_half_float")]] kernel decltype(to_heads<half, float>) to_heads<half, float>;

// out[l, h * D + d] = src[h, l, d]   (d4 = D / 4)
template <typename T, typename T4>
kernel void from_heads(
    device const T *src [[buffer(0)]], device T *out [[buffer(1)]],
    constant uint &L [[buffer(2)]], constant uint &H [[buffer(3)]], constant uint &d4 [[buffer(4)]],
    constant uint &n4 [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  const uint d = i % d4;
  const uint h = (i / d4) % H;
  const uint l = i / (d4 * H);
  ((device T4 *)out)[i] = ((device const T4 *)src)[((ulong)h * L + l) * d4 + d];
}
template [[host_name("from_heads_float")]] kernel decltype(from_heads<float, float4>) from_heads<float, float4>;
template [[host_name("from_heads_half")]] kernel decltype(from_heads<half, half4>) from_heads<half, half4>;

// Exact GELU in place.
template <typename T, typename T4>
kernel void gelu_erf(device T *x [[buffer(0)]], constant uint &n4 [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  float4 v = float4(((device T4 *)x)[i]);
  float4 r;
  for (uint k = 0; k < 4; k++) {
    // erf via Abramowitz-Stegun 7.1.26 is too coarse; use precise::erf-like rational form.
    float z = v[k] * 0.70710678118654752f;
    float az = fabs(z);
    float t = 1.0f / (1.0f + 0.5f * az);
    float y = t * exp(-az * az - 1.26551223f + t * (1.00002368f + t * (0.37409196f +
              t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f +
              t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    float e = z >= 0.0f ? 1.0f - y : y - 1.0f;
    r[k] = 0.5f * v[k] * (1.0f + e);
  }
  ((device T4 *)x)[i] = T4(r);
}
template [[host_name("gelu_erf_float")]] kernel decltype(gelu_erf<float, float4>) gelu_erf<float, float4>;
template [[host_name("gelu_erf_half")]] kernel decltype(gelu_erf<half, half4>) gelu_erf<half, half4>;
"#;

fn pipeline(dev: &candle_core::MetalDevice, name: &str) -> candle_core::Result<ComputePipeline> {
    static KERNELS: crate::metal_util::KernelLibrary =
        crate::metal_util::KernelLibrary::new(SOURCE);
    KERNELS.pipeline(dev, name)
}

fn suffix(dt: DType) -> candle_core::Result<&'static str> {
    match dt {
        DType::F32 => Ok("float"),
        DType::F16 => Ok("half"),
        dt => candle_core::bail!("anima metal kernels: unsupported dtype {dt:?}"),
    }
}

fn offset(l: &Layout, dt: DType) -> candle_core::Result<usize> {
    if !l.is_contiguous() {
        candle_core::bail!("anima metal kernels need contiguous inputs");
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

fn threads(p: &ComputePipeline, want: usize) -> usize {
    let max = p.max_total_threads_per_threadgroup().max(32);
    let t = want.min(max).max(32);
    1 << t.ilog2()
}

fn grid(p: &ComputePipeline, n: usize) -> (MTLSize, MTLSize) {
    let per = threads(p, 256);
    (size(n.div_ceil(per)), size(per))
}

fn no_cpu<T>() -> candle_core::Result<T> {
    candle_core::bail!("anima metal kernels have no cpu implementation")
}

fn expect(
    op: &str,
    s: &MetalStorage,
    l: &Layout,
    dt: DType,
    elems: usize,
) -> candle_core::Result<()> {
    if s.dtype() != dt || l.shape().elem_count() != elems {
        candle_core::bail!(
            "{op}: input is {:?} {:?}, expected {dt:?} with {elems} elements",
            s.dtype(),
            l.dims()
        );
    }
    Ok(())
}

struct LnModulate {
    eps: f32,
    out: DType,
}

impl CustomOp3 for LnModulate {
    fn name(&self) -> &'static str {
        "anima-ln-modulate"
    }
    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
        s: &MetalStorage,
        sl: &Layout,
        b: &MetalStorage,
        bl: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dev = x.device();
        let cols = *xl.dims().last().unwrap_or(&1);
        let n = xl.shape().elem_count();
        expect("ln_modulate", x, xl, DType::F32, n)?;
        expect("ln_modulate scale", s, sl, DType::F32, cols)?;
        expect("ln_modulate shift", b, bl, DType::F32, cols)?;
        if cols % 4 != 0 {
            candle_core::bail!("ln_modulate: last dim {cols} is not a multiple of 4");
        }
        let p = pipeline(dev, &format!("ln_modulate_{}", suffix(self.out)?))?;
        let out = dev.new_buffer(n, self.out, "anima-ln-modulate")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(xl, DType::F32)?);
        e.set_input_buffer(1, Some(s.buffer()), offset(sl, DType::F32)?);
        e.set_input_buffer(2, Some(b.buffer()), offset(bl, DType::F32)?);
        e.set_output_buffer(3, Some(&out), 0);
        e.set_bytes(4, &(cols as u32));
        e.set_bytes(5, &self.eps);
        let t = threads(&p, (cols / 4).next_power_of_two().min(1024));
        e.dispatch_thread_groups(size(n / cols), size(t));
        Ok((
            MetalStorage::new(out, dev.clone(), n, self.out),
            xl.shape().clone(),
        ))
    }
}

struct AddGated;

impl InplaceOp3 for AddGated {
    fn name(&self) -> &'static str {
        "anima-add-gated"
    }
    fn cpu_fwd(
        &self,
        _: &mut candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<()> {
        no_cpu()
    }
    fn metal_fwd(
        &self,
        x: &mut MetalStorage,
        xl: &Layout,
        g: &MetalStorage,
        gl: &Layout,
        y: &MetalStorage,
        yl: &Layout,
    ) -> candle_core::Result<()> {
        let dev = x.device().clone();
        let cols = *xl.dims().last().unwrap_or(&1);
        let n = xl.shape().elem_count();
        if x.dtype() != DType::F32 || cols % 4 != 0 {
            candle_core::bail!("add_gated: x must be f32 with cols % 4 == 0");
        }
        expect("add_gated gate", g, gl, DType::F32, cols)?;
        let ydt = y.dtype();
        expect("add_gated y", y, yl, ydt, n)?;
        let p = pipeline(&dev, &format!("add_gated_{}", suffix(ydt)?))?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        let x_off = offset(xl, DType::F32)?;
        e.set_output_buffer(0, Some(x.buffer()), x_off);
        e.set_input_buffer(1, Some(g.buffer()), offset(gl, DType::F32)?);
        e.set_input_buffer(2, Some(y.buffer()), offset(yl, ydt)?);
        e.set_bytes(3, &((cols / 4) as u32));
        e.set_bytes(4, &((n / 4) as u32));
        let (a, b) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, b);
        Ok(())
    }
}

struct ToHeads {
    heads: usize,
    head_dim: usize,
    eps: f32,
    norm: bool,
    rope: bool,
    out: DType,
}

impl CustomOp3 for ToHeads {
    fn name(&self) -> &'static str {
        "anima-to-heads"
    }
    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
        w: &MetalStorage,
        wl: &Layout,
        cs: &MetalStorage,
        csl: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        // `x` is the [L, width] view of the part, the row stride from its parent.
        let dev = x.device();
        let dt = x.dtype();
        let (h, d) = (self.heads, self.head_dim);
        let dims = xl.dims();
        let l = dims[0];
        let stride = xl.stride()[0];
        if dims.len() != 2 || dims[1] != h * d || xl.stride()[1] != 1 {
            candle_core::bail!("to_heads: bad input layout {:?} {:?}", dims, xl.stride());
        }
        if self.norm {
            expect("to_heads norm", w, wl, DType::F32, d)?;
        }
        if self.rope {
            expect("to_heads rope", cs, csl, DType::F32, l * d)?;
        }
        let p = pipeline(
            dev,
            &format!("to_heads_{}_{}", suffix(dt)?, suffix(self.out)?),
        )?;
        let n = l * h * d;
        let out = dev.new_buffer(n, self.out, "anima-to-heads")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), xl.start_offset() * dt.size_in_bytes());
        e.set_input_buffer(
            1,
            Some(w.buffer()),
            wl.start_offset() * w.dtype().size_in_bytes(),
        );
        let cs_off = csl.start_offset() * cs.dtype().size_in_bytes();
        let sin_off = cs_off + if self.rope { l * (d / 2) * 4 } else { 0 };
        e.set_input_buffer(2, Some(cs.buffer()), cs_off);
        e.set_input_buffer(3, Some(cs.buffer()), sin_off);
        e.set_output_buffer(4, Some(&out), 0);
        for (i, v) in [d, h, l, stride].into_iter().enumerate() {
            e.set_bytes(5 + i, &(v as u32));
        }
        e.set_bytes(9, &self.eps);
        e.set_bytes(10, &(u32::from(self.norm) | (u32::from(self.rope) << 1)));
        let per_group = threads(&p, 256) / 32;
        e.dispatch_thread_groups(size((l * h).div_ceil(per_group)), size(32 * per_group));
        Ok((
            MetalStorage::new(out, dev.clone(), n, self.out),
            Shape::from((1, h, l, d)),
        ))
    }
}

struct FromHeads;

impl CustomOp1 for FromHeads {
    fn name(&self) -> &'static str {
        "anima-from-heads"
    }
    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dev = x.device();
        let dt = x.dtype();
        let (_, h, l, d) = xl.shape().dims4()?;
        let n = h * l * d;
        let p = pipeline(dev, &format!("from_heads_{}", suffix(dt)?))?;
        let out = dev.new_buffer(n, dt, "anima-from-heads")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(xl, dt)?);
        e.set_output_buffer(1, Some(&out), 0);
        for (i, v) in [l, h, d / 4, n / 4].into_iter().enumerate() {
            e.set_bytes(2 + i, &(v as u32));
        }
        let (a, b) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, b);
        Ok((
            MetalStorage::new(out, dev.clone(), n, dt),
            Shape::from((l, h * d)),
        ))
    }
}

struct GeluErf;

impl InplaceOp1 for GeluErf {
    fn name(&self) -> &'static str {
        "anima-gelu-erf"
    }
    fn cpu_fwd(&self, _: &mut candle_core::CpuStorage, _: &Layout) -> candle_core::Result<()> {
        no_cpu()
    }
    fn metal_fwd(&self, x: &mut MetalStorage, xl: &Layout) -> candle_core::Result<()> {
        let dev = x.device().clone();
        let dt = x.dtype();
        let n = xl.shape().elem_count();
        let p = pipeline(&dev, &format!("gelu_erf_{}", suffix(dt)?))?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_output_buffer(0, Some(x.buffer()), offset(xl, dt)?);
        e.set_bytes(1, &((n / 4) as u32));
        let (a, b) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, b);
        Ok(())
    }
}

/// Whether the kernels apply: a Metal tensor whose last dim is a multiple of 4.
pub fn applies(x: &Tensor) -> bool {
    x.device().is_metal() && x.dim(candle_core::D::Minus1).is_ok_and(|d| d % 4 == 0)
}

/// `layer_norm(x) * (1 + scale) + shift`, x f32 `[.., C]`, scale/shift f32 `[C]`; out `dtype`.
pub fn ln_modulate(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f64,
    dtype: DType,
) -> candle_core::Result<Tensor> {
    x.contiguous()?.apply_op3_no_bwd(
        &scale.contiguous()?,
        &shift.contiguous()?,
        &LnModulate {
            eps: eps as f32,
            out: dtype,
        },
    )
}

/// `x += y * gate` in place (x f32 contiguous, gate f32 `[C]`, y f32 or f16).
pub fn add_gated(x: &Tensor, gate: &Tensor, y: &Tensor) -> candle_core::Result<()> {
    x.inplace_op3(&gate.contiguous()?, &y.contiguous()?, &AddGated)
}

/// Heads `[1, H, L, D]` (in `out`) of the `[L, H * D]` part `x` (a column range of a fused
/// projection is fine: rows may be strided), RMS-normalized by `norm` (f32 `[D]`) and
/// rotated by `cos_sin` (f32 `[2, L, D/2]`) if given.
pub fn to_heads(
    x: &Tensor,
    heads: usize,
    norm: Option<&Tensor>,
    cos_sin: Option<&Tensor>,
    eps: f64,
    out: DType,
) -> candle_core::Result<Tensor> {
    let d = x.dim(1)? / heads;
    let op = ToHeads {
        heads,
        head_dim: d,
        eps: eps as f32,
        norm: norm.is_some(),
        rope: cos_sin.is_some(),
        out,
    };
    let dummy = norm.or(cos_sin).cloned().unwrap_or_else(|| x.clone());
    x.apply_op3_no_bwd(norm.unwrap_or(&dummy), cos_sin.unwrap_or(&dummy), &op)
}

/// `[1, H, L, D]` to `[L, H * D]`.
pub fn from_heads(x: &Tensor) -> candle_core::Result<Tensor> {
    x.contiguous()?.apply_op1_no_bwd(&FromHeads)
}

/// Exact GELU, in place (x contiguous).
pub fn gelu_erf_(x: &Tensor) -> candle_core::Result<()> {
    x.inplace_op1(&GeluErf)
}
