//! Fused Metal kernels of the MOSS-Image DiT, for the f32 residual stream with f16 GEMM
//! operands and branch outputs:
//! - `moss_modulate`: `rms_norm(x) * alpha + shift` from the f32 stream straight to the GEMM
//!   operand dtype (no separate cast pass);
//! - `moss_add_gated`: `x += gate * y` in place in the f32 stream, `y` f16 or f32;
//! - `moss_situ`: SiTU on the fused `ffn_up_gate` output, in f32 inside.
//!
//! All take contiguous inputs (start offsets are fine); [`super::ops`] falls back to candle ops
//! elsewhere.

use candle_core::backend::BackendStorage;
use candle_core::{CustomOp1, CustomOp3, DType, InplaceOp3, Layout, MetalStorage, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// out = rms_norm(x) * alpha + shift over f32 rows of `cols` (cols % 4 == 0); out in U.
template <typename U, typename U4>
kernel void moss_modulate(
    device const float *x [[buffer(0)]], device const float *alpha [[buffer(1)]],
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
  device const float4 *a4 = (device const float4 *)alpha;
  device const float4 *s4 = (device const float4 *)shift;
  device U4 *o = (device U4 *)(out + (ulong)row * cols);
  for (uint c = tid; c < c4; c += tpg) {
    o[c] = U4(xr[c] * inv * a4[c] + s4[c]);
  }
}

// x[i] += y[i] * gate[i % cols], x f32 in place   (cols4 = cols / 4, n4 = elements / 4)
template <typename T, typename T4>
kernel void moss_add_gated(
    device float *x [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const T *y [[buffer(2)]], constant uint &cols4 [[buffer(3)]],
    constant uint &n4 [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  float4 g = ((device const float4 *)gate)[i % cols4];
  device float4 *x4 = (device float4 *)x;
  x4[i] = x4[i] + float4(((device const T4 *)y)[i]) * g;
}

// tanh without the NaN of exp overflow at large |v| (tanh(15) is 1 in f32).
inline float capped_tanh(float v) {
  return precise::tanh(clamp(v, -15.0f, 15.0f));
}

// SiTU without its constant 100 (folded into the residual gate):
// out[r, c] = tanh(g / 4) * sigmoid(g) * tanh(h / 25) with h = gu[r, c], g = gu[r, H + c]
// (h4 = H / 4, n4 = rows * H / 4).
template <typename T, typename T4>
kernel void moss_situ(
    device const T *gu [[buffer(0)]], device T *out [[buffer(1)]],
    constant uint &h4 [[buffer(2)]], constant uint &n4 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n4) return;
  const uint r = i / h4, c = i % h4;
  device const T4 *row = (device const T4 *)gu + (ulong)r * 2 * h4;
  float4 h = float4(row[c]);
  float4 g = float4(row[h4 + c]);
  float4 y;
  for (uint k = 0; k < 4; k++) {
    y[k] = capped_tanh(g[k] / 4.0f) / (1.0f + exp(-g[k])) * capped_tanh(h[k] / 25.0f);
  }
  ((device T4 *)out)[i] = T4(y);
}

// LoRA merge into block-quantized weights, in place: each 32-value block is dequantized,
// gets its slice of the f16 update `delta` (row-major like the blocks) added, and is
// requantized with ggml's scales but dithered rounding, `floor(v / d + u)` with `u` in [0, 1)
// from a hash of the element index `(first + i) * 32 + j` (unbiased, so updates below half a
// step survive; see `moss::merge`). One thread per block.
struct block_q8_0 { half d; char qs[32]; };
struct block_q4_0 { half d; uchar qs[16]; };

inline float dither(uint index) {
  uint h = index * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return float(h >> 8) * (1.0f / 16777216.0f);
}

kernel void merge_q8_0(
    device block_q8_0 *w [[buffer(0)]], device const half *delta [[buffer(1)]],
    constant uint &nblocks [[buffer(2)]], constant uint &first [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= nblocks) return;
  block_q8_0 b = w[i];
  const float d = float(b.d);
  device const half *dl = delta + (ulong)i * 32;
  float v[32];
  float amax = 0.0f;
  for (uint j = 0; j < 32; j++) {
    v[j] = float(b.qs[j]) * d + float(dl[j]);
    amax = max(amax, fabs(v[j]));
  }
  const float nd = amax / 127.0f;
  const float id = nd != 0.0f ? precise::divide(1.0f, nd) : 0.0f;
  const uint base = (first + i) * 32u;
  block_q8_0 o;
  o.d = half(nd);
  for (uint j = 0; j < 32; j++) {
    const float q = clamp(floor(v[j] * id + dither(base + j)), -127.0f, 127.0f);
    o.qs[j] = char(int(q));
  }
  w[i] = o;
}

kernel void merge_q4_0(
    device block_q4_0 *w [[buffer(0)]], device const half *delta [[buffer(1)]],
    constant uint &nblocks [[buffer(2)]], constant uint &first [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= nblocks) return;
  block_q4_0 b = w[i];
  const float d = float(b.d);
  device const half *dl = delta + (ulong)i * 32;
  float v[32];
  for (uint j = 0; j < 16; j++) {
    const uchar q = b.qs[j];
    v[j] = float(int(q & 0xF) - 8) * d + float(dl[j]);
    v[j + 16] = float(int(q >> 4) - 8) * d + float(dl[j + 16]);
  }
  float amax = 0.0f, mx = 0.0f;
  for (uint j = 0; j < 32; j++) {
    if (fabs(v[j]) > amax) {
      amax = fabs(v[j]);
      mx = v[j];
    }
  }
  const float nd = mx / -8.0f;
  const float id = nd != 0.0f ? precise::divide(1.0f, nd) : 0.0f;
  const uint base = (first + i) * 32u;
  block_q4_0 o;
  o.d = half(nd);
  for (uint j = 0; j < 16; j++) {
    const int x0 = int(clamp(floor(v[j] * id + 8.0f + dither(base + j)), 0.0f, 15.0f));
    const int x1 =
        int(clamp(floor(v[j + 16] * id + 8.0f + dither(base + j + 16)), 0.0f, 15.0f));
    o.qs[j] = uchar(x0 | (x1 << 4));
  }
  w[i] = o;
}

#define INST(name, T, T4) \
  template [[host_name(#name "_" #T)]] kernel decltype(name<T, T4>) name<T, T4>;
INST(moss_modulate, float, float4)
INST(moss_modulate, half, half4)
INST(moss_add_gated, float, float4)
INST(moss_add_gated, half, half4)
INST(moss_situ, float, float4)
INST(moss_situ, half, half4)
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
        dt => candle_core::bail!("moss metal kernels: unsupported dtype {dt:?}"),
    }
}

fn offset(l: &Layout, dt: DType) -> candle_core::Result<usize> {
    if !l.is_contiguous() {
        candle_core::bail!("moss metal kernels need contiguous inputs");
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

/// `want` threads per threadgroup, capped to the pipeline's maximum (a power of two >= 32).
fn threads(p: &ComputePipeline, want: usize) -> usize {
    let max = p.max_total_threads_per_threadgroup().max(32);
    let t = want.min(max).max(32);
    1 << t.ilog2()
}

/// Launches `n` threads in groups of up to 256.
fn grid(p: &ComputePipeline, n: usize) -> (MTLSize, MTLSize) {
    let per = threads(p, 256);
    (size(n.div_ceil(per)), size(per))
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

fn no_cpu<T>() -> candle_core::Result<T> {
    candle_core::bail!("moss metal kernels have no cpu implementation")
}

struct Modulate {
    eps: f32,
    out: DType,
}

impl CustomOp3 for Modulate {
    fn name(&self) -> &'static str {
        "moss-modulate"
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
        let f32 = DType::F32;
        let dev = x.device();
        let cols = *xl.dims().last().unwrap_or(&1);
        let n = xl.shape().elem_count();
        let rows = n / cols.max(1);
        check("moss_modulate", "x", x, xl, f32, n)?;
        check("moss_modulate", "alpha", a, al, f32, cols)?;
        check("moss_modulate", "shift", s, sl, f32, cols)?;
        if cols % 4 != 0 {
            candle_core::bail!("moss_modulate: last dim {cols} is not a multiple of 4");
        }
        let p = pipeline(dev, &format!("moss_modulate_{}", suffix(self.out)?))?;
        let out = dev.new_buffer(n, self.out, "moss-modulate")?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(xl, f32)?);
        e.set_input_buffer(1, Some(a.buffer()), offset(al, f32)?);
        e.set_input_buffer(2, Some(s.buffer()), offset(sl, f32)?);
        e.set_output_buffer(3, Some(&out), 0);
        e.set_bytes(4, &(cols as u32));
        e.set_bytes(5, &self.eps);
        // The kernel's partial-sum array holds 32 simdgroups (1024 threads).
        let t = threads(&p, (cols / 4).next_power_of_two().min(1024));
        e.dispatch_thread_groups(size(rows), size(t));
        Ok((
            MetalStorage::new(out, dev.clone(), n, self.out),
            xl.shape().clone(),
        ))
    }
}

struct AddGated;

impl InplaceOp3 for AddGated {
    fn name(&self) -> &'static str {
        "moss-add-gated"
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
        let f32 = DType::F32;
        let dev = x.device().clone();
        let cols = *xl.dims().last().unwrap_or(&1);
        let n = xl.shape().elem_count();
        if x.dtype() != f32 || cols % 4 != 0 {
            candle_core::bail!("moss_add_gated: x must be f32 with a last dim multiple of 4");
        }
        let yt = y.dtype();
        check("moss_add_gated", "gate", g, gl, f32, cols)?;
        check("moss_add_gated", "y", y, yl, yt, n)?;
        let p = pipeline(&dev, &format!("moss_add_gated_{}", suffix(yt)?))?;
        let x_off = offset(xl, f32)?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_output_buffer(0, Some(x.buffer()), x_off);
        e.set_input_buffer(1, Some(g.buffer()), offset(gl, f32)?);
        e.set_input_buffer(2, Some(y.buffer()), offset(yl, yt)?);
        e.set_bytes(3, &((cols / 4) as u32));
        e.set_bytes(4, &((n / 4) as u32));
        let (a, b) = grid(&p, n / 4);
        e.dispatch_thread_groups(a, b);
        Ok(())
    }
}

struct Situ;

impl CustomOp1 for Situ {
    fn name(&self) -> &'static str {
        "moss-situ"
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
            candle_core::bail!("moss_situ: hidden {h} is not a multiple of 4");
        }
        dims.push(h);
        let shape = Shape::from(dims);
        let n = shape.elem_count();
        let p = pipeline(dev, &format!("moss_situ_{}", suffix(dt)?))?;
        let out = dev.new_buffer(n, dt, "moss-situ")?;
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

/// Merges an f16 update into Q8_0 (`q8`) or Q4_0 blocks in place; `first` is the index of
/// the first block within its weight (for the dither).
struct MergeQuant {
    q8: bool,
    first: u32,
}

impl candle_core::InplaceOp2 for MergeQuant {
    fn name(&self) -> &'static str {
        "moss-merge-quant"
    }
    fn cpu_fwd(
        &self,
        _: &mut candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<()> {
        no_cpu()
    }
    fn metal_fwd(
        &self,
        w: &mut MetalStorage,
        wl: &Layout,
        d: &MetalStorage,
        dl: &Layout,
    ) -> candle_core::Result<()> {
        let dev = w.device().clone();
        let block = if self.q8 { 34 } else { 18 };
        let bytes = wl.shape().elem_count();
        let nblocks = bytes / block;
        if w.dtype() != DType::U8 || bytes % block != 0 {
            candle_core::bail!("moss merge: weights must be whole U8 blocks");
        }
        check("moss merge", "delta", d, dl, DType::F16, nblocks * 32)?;
        let kernel = if self.q8 { "merge_q8_0" } else { "merge_q4_0" };
        let p = pipeline(&dev, kernel)?;
        let w_off = offset(wl, DType::U8)?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_output_buffer(0, Some(w.buffer()), w_off);
        e.set_input_buffer(1, Some(d.buffer()), offset(dl, DType::F16)?);
        e.set_bytes(2, &(nblocks as u32));
        e.set_bytes(3, &self.first);
        let (a, b) = grid(&p, nblocks);
        e.dispatch_thread_groups(a, b);
        Ok(())
    }
}

/// `w += delta`, requantized in place with dithered rounding (as
/// [`crate::moss::merge::merge_blocks`]): `raw` is a contiguous U8 view of whole Q8_0 (`q8`)
/// or Q4_0 rows on a Metal device, `delta` the update of the same rows `[rows, k]` (used as
/// f16), `first` the index of the view's first block within its weight.
pub fn merge_quant(raw: &Tensor, delta: &Tensor, q8: bool, first: u32) -> candle_core::Result<()> {
    if !raw.is_contiguous() {
        candle_core::bail!("moss merge: raw weights must be contiguous");
    }
    raw.inplace_op2(
        &delta.to_dtype(DType::F16)?.contiguous()?,
        &MergeQuant { q8, first },
    )
}

/// Whether the kernels apply to the f32 stream `x` (or SiTU input): Metal, f32/f16, last dim a
/// multiple of 4.
pub fn applies(x: &Tensor) -> bool {
    x.device().is_metal()
        && matches!(x.dtype(), DType::F32 | DType::F16)
        && x.dim(candle_core::D::Minus1).is_ok_and(|d| d % 4 == 0)
}

/// `rms_norm(x) * alpha + shift` with `x`, `alpha`, `shift` f32; output in `out` (f32/f16).
pub fn modulate(
    x: &Tensor,
    alpha: &Tensor,
    shift: &Tensor,
    eps: f64,
    out: DType,
) -> candle_core::Result<Tensor> {
    let op = Modulate {
        eps: eps as f32,
        out,
    };
    x.contiguous()?
        .apply_op3_no_bwd(&alpha.contiguous()?, &shift.contiguous()?, &op)
}

/// `x += y * gate` in place in `x` (f32, contiguous, not aliased by `y`); `y` f32 or f16.
pub fn add_gated(x: &Tensor, gate: &Tensor, y: &Tensor) -> candle_core::Result<()> {
    if !x.is_contiguous() {
        candle_core::bail!("moss add_gated: x must be contiguous");
    }
    x.inplace_op3(&gate.contiguous()?, &y.contiguous()?, &AddGated)
}

/// SiTU without the constant 100 on `gu` `[.., 2H]` (hidden, then gate): `[.., H]`.
pub fn situ(gu: &Tensor) -> candle_core::Result<Tensor> {
    gu.contiguous()?.apply_op1_no_bwd(&Situ)
}
