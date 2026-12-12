//! Fused Metal kernels for the DiT's elementwise ops (plan §3 (a), §12).
//!
//! candle's generic kernels reach only ~10-35 GB/s on these shapes (broadcast/strided index
//! math, one pass per op); each kernel here is one vectorised pass over its inputs. All are
//! f32 or f16 in and out, accumulate in f32, and require contiguous inputs (start offsets are
//! fine). Callers in [`super::ops`] fall back to candle ops elsewhere.

use candle_core::backend::BackendStorage;
use candle_core::{CustomOp1, CustomOp2, CustomOp3, DType, Layout, MetalStorage, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// out = rms_norm(x) * alpha + shift over rows of `cols` (cols % 4 == 0).
template <typename T, typename T4>
kernel void modulate(
    device const T *x [[buffer(0)]], device const T *alpha [[buffer(1)]],
    device const T *shift [[buffer(2)]], device T *out [[buffer(3)]],
    constant uint &cols [[buffer(4)]], constant float &eps [[buffer(5)]],
    constant uint &has_shift [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[32];
  const uint c4 = cols / 4;
  device const T4 *xr = (device const T4 *)(x + (ulong)row * cols);
  float acc = 0.0f;
  for (uint c = tid; c < c4; c += tpg) {
    float4 v = float4(xr[c]);
    acc += dot(v, v);
  }
  acc = simd_sum(acc);
  if (lane == 0) partial[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = lane < (tpg + 31) / 32 ? partial[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0) partial[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt(partial[0] / float(cols) + eps);
  device const T4 *a4 = (device const T4 *)alpha;
  device const T4 *s4 = (device const T4 *)shift;
  device T4 *o = (device T4 *)(out + (ulong)row * cols);
  for (uint c = tid; c < c4; c += tpg) {
    float4 y = float4(xr[c]) * inv * float4(a4[c]);
    if (has_shift) y += float4(s4[c]);
    o[c] = T4(y);
  }
}

// out = x + y * gate[col]   (n4 = elements / 4, cols4 = cols / 4)
template <typename T, typename T4>
kernel void gated_residual(
    device const T *x [[buffer(0)]], device const T *gate [[buffer(1)]],
    device const T *y [[buffer(2)]], device T *out [[buffer(3)]],
    constant uint &cols4 [[buffer(4)]], constant uint &n4 [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  float4 g = float4(((device const T4 *)gate)[i % cols4]);
  float4 r = float4(((device const T4 *)x)[i]) + float4(((device const T4 *)y)[i]) * g;
  ((device T4 *)out)[i] = T4(r);
}

// out[r, c] = silu(gu[r, c]) * gu[r, H + c]   (h4 = H / 4)
template <typename T, typename T4>
kernel void swiglu(
    device const T *gu [[buffer(0)]], device T *out [[buffer(1)]],
    constant uint &h4 [[buffer(2)]], constant uint &n4 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  const uint r = i / h4, c = i % h4;
  device const T4 *row = (device const T4 *)gu + (ulong)r * 2 * h4;
  float4 g = float4(row[c]);
  float4 u = float4(row[h4 + c]);
  ((device T4 *)out)[i] = T4(g / (1.0f + exp(-g)) * u);
}

// out[b, l, h, d] = o[b, h, l, d] * sigmoid(g[b, l, h, d])   (d4 = D / 4)
template <typename T, typename T4>
kernel void gate_heads(
    device const T *o [[buffer(0)]], device const T *g [[buffer(1)]], device T *out [[buffer(2)]],
    constant uint &L [[buffer(3)]], constant uint &H [[buffer(4)]], constant uint &d4 [[buffer(5)]],
    constant uint &n4 [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  const uint d = i % d4;
  const uint h = (i / d4) % H;
  const uint l = (i / (d4 * H)) % L;
  const uint b = i / (d4 * H * L);
  const ulong oi = (((ulong)b * H + h) * L + l) * d4 + d;
  float4 gv = float4(((device const T4 *)g)[i]);
  float4 ov = float4(((device const T4 *)o)[oi]);
  ((device T4 *)out)[i] = T4(ov / (1.0f + exp(-gv)));
}

// Q4_0 rows -> f16: one thread per 32-value block.
struct block_q4_0 { half d; uchar qs[16]; };
kernel void unpack_q4_0_f16(
    device const block_q4_0 *src [[buffer(0)]], device half *dst [[buffer(1)]],
    constant uint &nblocks [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= nblocks) return;
  block_q4_0 b = src[i];
  const float d = float(b.d);
  device half4 *o = (device half4 *)(dst + (ulong)i * 32);
  for (uint j = 0; j < 4; j++) {
    half4 lo, hi;
    for (uint k = 0; k < 4; k++) {
      uchar q = b.qs[j * 4 + k];
      lo[k] = half(float(int(q & 0xF) - 8) * d);
      hi[k] = half(float(int(q >> 4) - 8) * d);
    }
    o[j] = lo;
    o[4 + j] = hi;
  }
}

// Q8_0 rows -> f16: one thread per 32-value block.
struct block_q8_0 { half d; char qs[32]; };
kernel void unpack_q8_0_f16(
    device const block_q8_0 *src [[buffer(0)]], device half *dst [[buffer(1)]],
    constant uint &nblocks [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= nblocks) return;
  block_q8_0 b = src[i];
  const float d = float(b.d);
  device half4 *o = (device half4 *)(dst + (ulong)i * 32);
  for (uint j = 0; j < 8; j++) {
    half4 v;
    for (uint k = 0; k < 4; k++) {
      v[k] = half(float(b.qs[j * 4 + k]) * d);
    }
    o[j] = v;
  }
}

// Per-head RMSNorm (alpha f32) then half-split rope (f32 tables [L, D/2]) on rows of
// x [B, L, H, D]; one simdgroup per (token, head) row. Output dtype U (f16 for attention).
template <typename T, typename U>
kernel void qk_norm_rope(
    device const T *x [[buffer(0)]], device const float *alpha [[buffer(1)]],
    device const float *cs [[buffer(2)]], device const float *sn [[buffer(3)]],
    device U *out [[buffer(4)]], constant uint &D [[buffer(5)]], constant uint &H [[buffer(6)]],
    constant uint &L [[buffer(7)]], constant uint &rows [[buffer(8)]],
    constant float &eps [[buffer(9)]], constant uint &rope [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  const uint row = tg * sgs + sg;
  if (row >= rows) return;
  const uint hd = D / 2;
  device const T *xr = x + (ulong)row * D;
  float acc = 0.0f;
  for (uint j = lane; j < D; j += 32) {
    float v = float(xr[j]);
    acc += v * v;
  }
  acc = simd_sum(acc);
  const float inv = rsqrt(acc / float(D) + eps);
  const uint l = (row / H) % L;
  device U *o = out + (ulong)row * D;
  for (uint j = lane; j < hd; j += 32) {
    float a = float(xr[j]) * inv * alpha[j];
    float b = float(xr[j + hd]) * inv * alpha[j + hd];
    if (rope) {
      float c = cs[l * hd + j], s = sn[l * hd + j];
      o[j] = U(a * c - b * s);
      o[j + hd] = U(a * s + b * c);
    } else {
      o[j] = U(a);
      o[j + hd] = U(b);
    }
  }
}
template [[host_name("qk_norm_rope_float_float")]] kernel decltype(qk_norm_rope<float, float>) qk_norm_rope<float, float>;
template [[host_name("qk_norm_rope_float_half")]] kernel decltype(qk_norm_rope<float, half>) qk_norm_rope<float, half>;
template [[host_name("qk_norm_rope_half_half")]] kernel decltype(qk_norm_rope<half, half>) qk_norm_rope<half, half>;
template [[host_name("qk_norm_rope_half_float")]] kernel decltype(qk_norm_rope<half, float>) qk_norm_rope<half, float>;

#define INST(name, T, T4) \
  template [[host_name(#name "_" #T)]] kernel decltype(name<T, T4>) name<T, T4>;
INST(modulate, float, float4)
INST(modulate, half, half4)
INST(gated_residual, float, float4)
INST(gated_residual, half, half4)
INST(swiglu, float, float4)
INST(swiglu, half, half4)
INST(gate_heads, float, float4)
INST(gate_heads, half, half4)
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
        dt => candle_core::bail!("dit metal kernels: unsupported dtype {dt:?}"),
    }
}

fn offset(l: &Layout, dt: DType) -> candle_core::Result<usize> {
    if !l.is_contiguous() {
        candle_core::bail!("dit metal kernels need contiguous inputs");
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

/// Launches `n` threads in groups of up to 256 (bounded by the pipeline's limit).
fn grid(p: &ComputePipeline, n: usize) -> (MTLSize, MTLSize) {
    let per = threads(p, 256);
    (size(n.div_ceil(per)), size(per))
}

/// `want` threads per threadgroup, capped to the pipeline's maximum (a power of two >= 32).
fn threads(p: &ComputePipeline, want: usize) -> usize {
    let max = p.max_total_threads_per_threadgroup().max(32);
    let t = want.min(max).max(32);
    1 << t.ilog2()
}

/// Checks a secondary input: dtype and element count.
fn check(
    op: &str,
    what: &str,
    s: &MetalStorage,
    l: &Layout,
    dt: DType,
    elems: usize,
) -> candle_core::Result<()> {
    if s.dtype() != dt || l.shape().elem_count() != elems {
        candle_core::bail!(
            "{op}: {what} is {:?} {:?}, expected {dt:?} with {elems} elements",
            s.dtype(),
            l.dims()
        );
    }
    Ok(())
}

fn no_cpu() -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
    candle_core::bail!("dit metal kernels have no cpu implementation")
}

struct Modulate {
    eps: f32,
    shift: bool,
}

impl CustomOp3 for Modulate {
    fn name(&self) -> &'static str {
        "dit-modulate"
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
        a: &MetalStorage,
        al: &Layout,
        s: &MetalStorage,
        sl: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dt = x.dtype();
        let dev = x.device();
        let cols = *xl.dims().last().unwrap_or(&1);
        let n = xl.shape().elem_count();
        let rows = n / cols.max(1);
        check("modulate", "alpha", a, al, dt, cols)?;
        check("modulate", "shift", s, sl, dt, cols)?;
        if cols % 4 != 0 {
            candle_core::bail!("modulate: last dim {cols} is not a multiple of 4");
        }
        let p = pipeline(dev, &format!("modulate_{}", suffix(dt)?))?;
        let out = dev.new_buffer(n, dt, "dit-modulate")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(xl, dt)?);
        e.set_input_buffer(1, Some(a.buffer()), offset(al, dt)?);
        e.set_input_buffer(2, Some(s.buffer()), offset(sl, dt)?);
        e.set_output_buffer(3, Some(&out), 0);
        e.set_bytes(4, &(cols as u32));
        e.set_bytes(5, &self.eps);
        e.set_bytes(6, &(self.shift as u32));
        // The kernel's partial-sum array holds 32 simdgroups (1024 threads).
        let t = threads(&p, (cols / 4).next_power_of_two().min(1024));
        e.dispatch_thread_groups(size(rows), size(t));
        Ok((
            MetalStorage::new(out, dev.clone(), n, dt),
            xl.shape().clone(),
        ))
    }
}

struct GatedResidual;

impl CustomOp3 for GatedResidual {
    fn name(&self) -> &'static str {
        "dit-gated-residual"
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
        g: &MetalStorage,
        gl: &Layout,
        y: &MetalStorage,
        yl: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dt = x.dtype();
        let dev = x.device();
        let cols = *xl.dims().last().unwrap_or(&1);
        let n = xl.shape().elem_count();
        check("gated_residual", "gate", g, gl, dt, cols)?;
        check("gated_residual", "y", y, yl, dt, n)?;
        let p = pipeline(dev, &format!("gated_residual_{}", suffix(dt)?))?;
        let out = dev.new_buffer(n, dt, "dit-gated-residual")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(xl, dt)?);
        e.set_input_buffer(1, Some(g.buffer()), offset(gl, dt)?);
        e.set_input_buffer(2, Some(y.buffer()), offset(yl, dt)?);
        e.set_output_buffer(3, Some(&out), 0);
        e.set_bytes(4, &((cols / 4) as u32));
        e.set_bytes(5, &((n / 4) as u32));
        let (a, b) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, b);
        Ok((
            MetalStorage::new(out, dev.clone(), n, dt),
            xl.shape().clone(),
        ))
    }
}

struct GatedResidualInplace;

impl candle_core::InplaceOp3 for GatedResidualInplace {
    fn name(&self) -> &'static str {
        "dit-gated-residual-inplace"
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
        candle_core::bail!("dit metal kernels have no cpu implementation")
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
        let dt = x.dtype();
        let dev = x.device().clone();
        let cols = *xl.dims().last().unwrap_or(&1);
        let n = xl.shape().elem_count();
        check("gated_residual", "gate", g, gl, dt, cols)?;
        check("gated_residual", "y", y, yl, dt, n)?;
        let p = pipeline(&dev, &format!("gated_residual_{}", suffix(dt)?))?;
        let x_off = offset(xl, dt)?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), x_off);
        e.set_input_buffer(1, Some(g.buffer()), offset(gl, dt)?);
        e.set_input_buffer(2, Some(y.buffer()), offset(yl, dt)?);
        e.set_output_buffer(3, Some(x.buffer()), x_off);
        e.set_bytes(4, &((cols / 4) as u32));
        e.set_bytes(5, &((n / 4) as u32));
        let (a, b) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, b);
        Ok(())
    }
}

struct SwiGlu;

impl CustomOp1 for SwiGlu {
    fn name(&self) -> &'static str {
        "dit-swiglu"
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
        let dt = x.dtype();
        let dev = x.device();
        let mut dims = xl.dims().to_vec();
        let h = dims.pop().unwrap_or(0) / 2;
        if h % 4 != 0 {
            candle_core::bail!("swiglu: hidden {h} is not a multiple of 4");
        }
        dims.push(h);
        let shape = Shape::from(dims);
        let n = shape.elem_count();
        let p = pipeline(dev, &format!("swiglu_{}", suffix(dt)?))?;
        let out = dev.new_buffer(n, dt, "dit-swiglu")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(xl, dt)?);
        e.set_output_buffer(1, Some(&out), 0);
        e.set_bytes(2, &((h / 4) as u32));
        e.set_bytes(3, &((n / 4) as u32));
        let (a, b) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, b);
        Ok((MetalStorage::new(out, dev.clone(), n, dt), shape))
    }
}

struct GateHeads;

impl CustomOp2 for GateHeads {
    fn name(&self) -> &'static str {
        "dit-gate-heads"
    }
    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(
        &self,
        o: &MetalStorage,
        ol: &Layout,
        g: &MetalStorage,
        gl: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dt = o.dtype();
        let dev = o.device();
        let (b, h, l, d) = ol.shape().dims4()?;
        let n = b * h * l * d;
        check("gate_heads", "g", g, gl, dt, n)?;
        let p = pipeline(dev, &format!("gate_heads_{}", suffix(dt)?))?;
        let out = dev.new_buffer(n, dt, "dit-gate-heads")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(o.buffer()), offset(ol, dt)?);
        e.set_input_buffer(1, Some(g.buffer()), offset(gl, dt)?);
        e.set_output_buffer(2, Some(&out), 0);
        e.set_bytes(3, &(l as u32));
        e.set_bytes(4, &(h as u32));
        e.set_bytes(5, &((d / 4) as u32));
        e.set_bytes(6, &((n / 4) as u32));
        let (a, bb) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, bb);
        Ok((
            MetalStorage::new(out, dev.clone(), n, dt),
            Shape::from((b, l, h * d)),
        ))
    }
}

/// Unpacks Q4_0 (`q8` false) or Q8_0 blocks to f16.
struct UnpackQ40 {
    nblocks: usize,
    shape: (usize, usize),
    q8: bool,
}

impl CustomOp1 for UnpackQ40 {
    fn name(&self) -> &'static str {
        match self.q8 {
            true => "dit-unpack-q8_0",
            false => "dit-unpack-q4_0",
        }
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
        let n = self.nblocks * 32;
        let kernel = match self.q8 {
            true => "unpack_q8_0_f16",
            false => "unpack_q4_0_f16",
        };
        let p = pipeline(dev, kernel)?;
        let out = dev.new_buffer(n, DType::F16, "dit-unpack")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), xl.start_offset());
        e.set_output_buffer(1, Some(&out), 0);
        e.set_bytes(2, &(self.nblocks as u32));
        let (a, b) = grid(&p, self.nblocks);
        e.dispatch_thread_groups(a, b);
        Ok((
            MetalStorage::new(out, dev.clone(), n, DType::F16),
            Shape::from(self.shape),
        ))
    }
}

struct QkNormRope {
    eps: f32,
    rope: bool,
    out: DType,
}

impl CustomOp3 for QkNormRope {
    fn name(&self) -> &'static str {
        "dit-qk-norm-rope"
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
    /// Inputs: x `[B, L, H, D]`, alpha f32 `[D]`, and `cs` = cos and sin stacked, f32
    /// `[2, L, D/2]` (or alpha again without rope).
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
        a: &MetalStorage,
        al: &Layout,
        cs: &MetalStorage,
        csl: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dt = x.dtype();
        let dev = x.device();
        let (_, l, h, d) = xl.shape().dims4()?;
        let n = xl.shape().elem_count();
        let rows = n / d;
        check("qk_norm_rope", "alpha", a, al, DType::F32, d)?;
        if self.rope {
            check("qk_norm_rope", "cos/sin", cs, csl, DType::F32, l * d)?;
        }
        let name = format!("qk_norm_rope_{}_{}", suffix(dt)?, suffix(self.out)?);
        let p = pipeline(dev, &name)?;
        let out = dev.new_buffer(n, self.out, "dit-qk-norm-rope")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(xl, dt)?);
        e.set_input_buffer(1, Some(a.buffer()), offset(al, DType::F32)?);
        let cs_off = offset(csl, DType::F32)?;
        let sin_off = cs_off + l * (d / 2) * 4 * usize::from(self.rope);
        e.set_input_buffer(2, Some(cs.buffer()), cs_off);
        e.set_input_buffer(3, Some(cs.buffer()), sin_off);
        e.set_output_buffer(4, Some(&out), 0);
        for (i, v) in [d, h, l, rows].into_iter().enumerate() {
            e.set_bytes(5 + i, &(v as u32));
        }
        e.set_bytes(9, &self.eps);
        e.set_bytes(10, &u32::from(self.rope));
        let per_group = threads(&p, 256) / 32;
        e.dispatch_thread_groups(size(rows.div_ceil(per_group)), size(32 * per_group));
        Ok((
            MetalStorage::new(out, dev.clone(), n, self.out),
            xl.shape().clone(),
        ))
    }
}

/// Per-head RMSNorm with f32 `alpha` `[D]`, then (with `cos_sin` = f32 `[2, L, D/2]`) the
/// half-split rope, on `x` `[B, L, H, D]`; output in `out`.
pub fn qk_norm_rope(
    x: &Tensor,
    alpha: &Tensor,
    cos_sin: Option<&Tensor>,
    eps: f64,
    out: DType,
) -> candle_core::Result<Tensor> {
    let op = QkNormRope {
        eps: eps as f32,
        rope: cos_sin.is_some(),
        out,
    };
    x.contiguous()?
        .apply_op3_no_bwd(alpha, cos_sin.unwrap_or(alpha), &op)
}

/// Whether the fused kernels apply to `x`.
pub fn applies(x: &Tensor) -> bool {
    x.device().is_metal()
        && matches!(x.dtype(), DType::F32 | DType::F16)
        && x.dim(candle_core::D::Minus1).is_ok_and(|d| d % 4 == 0)
}

/// `rms_norm(x) * alpha (+ shift)`.
pub fn modulate(
    x: &Tensor,
    alpha: &Tensor,
    shift: Option<&Tensor>,
    eps: f64,
) -> candle_core::Result<Tensor> {
    let op = Modulate {
        eps: eps as f32,
        shift: shift.is_some(),
    };
    x.contiguous()?
        .apply_op3_no_bwd(alpha, shift.unwrap_or(alpha), &op)
}

/// `x + y * gate`.
pub fn gated_residual(x: &Tensor, gate: &Tensor, y: &Tensor) -> candle_core::Result<Tensor> {
    x.contiguous()?
        .apply_op3_no_bwd(gate, &y.contiguous()?, &GatedResidual)
}

/// `x += y * gate`, in place in `x`'s storage (which must be contiguous and not aliased by
/// `y`); saves the activation-sized output buffer of [`gated_residual`].
pub fn gated_residual_inplace(x: &Tensor, gate: &Tensor, y: &Tensor) -> candle_core::Result<()> {
    if !x.is_contiguous() {
        candle_core::bail!("gated_residual_inplace: x must be contiguous");
    }
    x.inplace_op3(gate, &y.contiguous()?, &GatedResidualInplace)
}

/// `silu(gu[.., :H]) * gu[.., H:]`.
pub fn swiglu(gu: &Tensor) -> candle_core::Result<Tensor> {
    gu.contiguous()?.apply_op1_no_bwd(&SwiGlu)
}

/// `o [B, H, L, D]` (contiguous) gated by `sigmoid(g [B, L, H * D])`, as `[B, L, H * D]`.
pub fn gate_heads(o: &Tensor, g: &Tensor) -> candle_core::Result<Tensor> {
    o.contiguous()?
        .apply_op2_no_bwd(&g.contiguous()?, &GateHeads)
}

/// Unpacks raw Q4_0 bytes (a U8 tensor on a Metal device, rows of 18-byte blocks) of an
/// `[n, k]` weight to a dense f16 tensor.
pub fn unpack_q4_0(raw: &Tensor, n: usize, k: usize) -> candle_core::Result<Tensor> {
    if raw.dtype() != DType::U8 || raw.elem_count() != n * k / 32 * 18 || k % 32 != 0 {
        candle_core::bail!("unpack_q4_0: bad input {:?} for [{n}, {k}]", raw.shape());
    }
    raw.contiguous()?.apply_op1_no_bwd(&UnpackQ40 {
        nblocks: n * k / 32,
        shape: (n, k),
        q8: false,
    })
}

/// Unpacks raw Q8_0 bytes (a U8 tensor on a Metal device, rows of 34-byte blocks) of an
/// `[n, k]` weight to a dense f16 tensor.
pub fn unpack_q8_0(raw: &Tensor, n: usize, k: usize) -> candle_core::Result<Tensor> {
    if raw.dtype() != DType::U8 || raw.elem_count() != n * k / 32 * 34 || k % 32 != 0 {
        candle_core::bail!("unpack_q8_0: bad input {:?} for [{n}, {k}]", raw.shape());
    }
    raw.contiguous()?.apply_op1_no_bwd(&UnpackQ40 {
        nblocks: n * k / 32,
        shape: (n, k),
        q8: true,
    })
}
