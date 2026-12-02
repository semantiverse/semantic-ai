//! Custom kernels of the VAE.
//!
//! - [`channel_norm`]: Wan's channel `RMS_norm` (L2 over channels, times `gamma`), optionally
//!   followed by SiLU, in one pass over NCHW. candle needs about seven passes for this
//!   (square, sum, sqrt, max, recip, two broadcast multiplies, SiLU). Each output pixel is one
//!   thread that reads its channel column twice, accumulating in f32. On the CPU the same
//!   computation runs in Rust, which is also the reference for the Metal kernel.
//! - [`conv2d`] (Metal only): an implicit-GEMM convolution with simdgroup matrices. candle's
//!   Metal conv2d materialises im2col (9x the input), runs a GEMM and transposes the result
//!   back to NCHW, which made the convs at 96 and 192 channels run at about 0.2 TFLOPS. This
//!   kernel gathers the im2col tiles into threadgroup memory instead, fuses the bias, an
//!   optional residual add and the pixel interleave of the upsampling phase convs, and
//!   accumulates in f32.
//!   The upscalers (`crate::upscale`) use it too, with an activation fused into the epilogue
//!   ([`Act`]).

use candle_core::{CpuStorage, CustomOp2, CustomOp3, DType, Layout, Shape, Tensor, WithDType};

use crate::Result;

/// `x / max(||x||_channels, 1e-12) * gamma`, then SiLU if `silu`; `x [N, C, H, W]`, `gamma
/// [1, C, 1, 1]` in `x`'s dtype. `None` if the fused op does not apply (non-contiguous input,
/// unsupported dtype or device); the caller then falls back to tensor ops.
pub(super) fn channel_norm(x: &Tensor, gamma: &Tensor, silu: bool) -> Result<Option<Tensor>> {
    let supported = x.device().is_cpu() || (cfg!(feature = "metal") && x.device().is_metal());
    if !supported
        || !matches!(x.dtype(), DType::F32 | DType::F16)
        || gamma.dtype() != x.dtype()
        || x.rank() != 4
    {
        return Ok(None);
    }
    let x = x.contiguous()?;
    let gamma = gamma.contiguous()?;
    Ok(Some(x.apply_op2_no_bwd(&gamma, &ChannelNorm { silu })?))
}

struct ChannelNorm {
    silu: bool,
}

fn cpu_norm<T: WithDType>(
    x: &[T],
    gamma: &[T],
    (n, c, hw): (usize, usize, usize),
    silu: bool,
) -> Vec<T> {
    use rayon::prelude::*;
    let mut out = vec![T::zero(); x.len()];
    out.par_chunks_mut(c * hw)
        .zip(x.par_chunks(c * hw))
        .take(n)
        .for_each(|(y, x)| {
            let mut ss = vec![0f32; hw];
            for ch in 0..c {
                for (s, v) in ss.iter_mut().zip(&x[ch * hw..(ch + 1) * hw]) {
                    let v = v.to_f64() as f32;
                    *s += v * v;
                }
            }
            for s in &mut ss {
                *s = 1.0 / s.sqrt().max(1e-12);
            }
            for (ch, g) in gamma.iter().enumerate().take(c) {
                let g = g.to_f64() as f32;
                let range = ch * hw..(ch + 1) * hw;
                for ((y, x), inv) in y[range.clone()].iter_mut().zip(&x[range]).zip(&ss) {
                    let mut v = x.to_f64() as f32 * inv * g;
                    if silu {
                        v /= 1.0 + (-v).exp();
                    }
                    *y = T::from_f64(v as f64);
                }
            }
        });
    out
}

impl CustomOp2 for ChannelNorm {
    fn name(&self) -> &'static str {
        "wan-channel-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let (n, c, h, w) = l1.shape().dims4()?;
        let dims = (n, c, h * w);
        let r1 = l1.start_offset()..l1.start_offset() + n * c * h * w;
        let r2 = l2.start_offset()..l2.start_offset() + c;
        let out = match (s1, s2) {
            (CpuStorage::F32(x), CpuStorage::F32(g)) => {
                CpuStorage::F32(cpu_norm(&x[r1], &g[r2], dims, self.silu))
            }
            (CpuStorage::F16(x), CpuStorage::F16(g)) => {
                CpuStorage::F16(cpu_norm(&x[r1], &g[r2], dims, self.silu))
            }
            _ => candle_core::bail!("wan-channel-norm: unsupported dtypes"),
        };
        Ok((out, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, Shape)> {
        metal::channel_norm(s1, l1, s2, l2, self.silu)
    }
}

/// The geometry of a [`conv2d`] call: output pixel `(oy, ox)` of the GEMM grid `oh x ow`
/// reads input pixels `(oy * stride + ky - pad_t, ox * stride + kx - pad_l)`, zero outside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConvGeom {
    pub kh: usize,
    pub kw: usize,
    pub stride: usize,
    pub pad_t: usize,
    pub pad_l: usize,
    pub oh: usize,
    pub ow: usize,
    /// Upsampling phase mode: the `4 O` output channels are the phases `(a, b)` of a nearest
    /// 2x upsample + 3x3 conv (see `PhaseConv`), grid `(H + 1) x (W + 1)`, written
    /// interleaved to `[N, O, 2H, 2W]`.
    pub phase: bool,
}

impl ConvGeom {
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    fn out_shape(&self, n: usize, cout: usize) -> Shape {
        match self.phase {
            true => (n, cout / 4, 2 * (self.oh - 1), 2 * (self.ow - 1)).into(),
            false => (n, cout, self.oh, self.ow).into(),
        }
    }
}

/// An activation fused into [`conv2d_act`]'s epilogue, applied after the bias and before the
/// skip add.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum Act {
    #[default]
    None,
    /// `max(v, 0) + slope * min(v, 0)`.
    Leaky(f32),
    /// Per output channel PReLU, the slopes stored as an extra last weight column (see
    /// [`gemm_weight_prelu`]).
    PRelu,
}

#[cfg_attr(not(feature = "metal"), allow(dead_code))]
impl Act {
    fn code(self) -> (u32, f32) {
        match self {
            Self::None => (0, 0.0),
            Self::Leaky(slope) => (1, slope),
            Self::PRelu => (2, 0.0),
        }
    }

    /// Weight columns after the kernel taps: the bias, and the PReLU slopes.
    fn extra_columns(self) -> usize {
        match self {
            Self::PRelu => 2,
            _ => 1,
        }
    }
}

/// `conv(x) + bias (+ skip)` with the implicit-GEMM Metal kernel; `None` off Metal (or for
/// dtypes other than F32/F16), so the caller falls back to candle.
///
/// `wb` is `[Cout, kh * kw * Cin + 1]`: the kernel in tap-major order (`k = (ky * kw + kx) *
/// Cin + c`) with the bias as last column, see [`gemm_weight`].
pub(crate) fn conv2d(
    x: &Tensor,
    wb: &Tensor,
    skip: Option<&Tensor>,
    geom: ConvGeom,
) -> Result<Option<Tensor>> {
    conv2d_act(x, wb, skip, geom, Act::None)
}

/// [`conv2d`] with an activation before the skip add: `act(conv(x) + bias) (+ skip)`.
pub(crate) fn conv2d_act(
    x: &Tensor,
    wb: &Tensor,
    skip: Option<&Tensor>,
    geom: ConvGeom,
    act: Act,
) -> Result<Option<Tensor>> {
    if !(cfg!(feature = "metal") && x.device().is_metal())
        || !matches!(x.dtype(), DType::F32 | DType::F16)
        || wb.dtype() != x.dtype()
    {
        return Ok(None);
    }
    let x = x.contiguous()?;
    let op = DirectConv { geom, act };
    Ok(Some(match skip {
        Some(s) => x.apply_op3_no_bwd(wb, &s.contiguous()?, &op)?,
        None => x.apply_op2_no_bwd(wb, &op)?,
    }))
}

/// A conv weight `[O, I, kh, kw]` and bias `[O]` in the layout of [`conv2d`].
pub(crate) fn gemm_weight(w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (o, i, kh, kw) = w.dims4()?;
    let w = w.permute((0, 2, 3, 1))?.reshape((o, kh * kw * i))?;
    let b = b.reshape((o, 1))?.to_dtype(w.dtype())?;
    Ok(Tensor::cat(&[w, b], 1)?.contiguous()?)
}

/// [`gemm_weight`] with the PReLU slopes `[O]` as an extra last column, for [`Act::PRelu`].
pub(crate) fn gemm_weight_prelu(w: &Tensor, b: &Tensor, slopes: &Tensor) -> Result<Tensor> {
    let o = w.dim(0)?;
    let wb = gemm_weight(w, b)?;
    let a = slopes.reshape((o, 1))?.to_dtype(wb.dtype())?;
    Ok(Tensor::cat(&[wb, a], 1)?.contiguous()?)
}

struct DirectConv {
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    geom: ConvGeom,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    act: Act,
}

impl CustomOp2 for DirectConv {
    fn name(&self) -> &'static str {
        "wan-conv2d"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("wan-conv2d runs on Metal only")
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, Shape)> {
        metal::conv2d(s1, l1, s2, l2, None, self.geom, self.act)
    }
}

impl CustomOp3 for DirectConv {
    fn name(&self) -> &'static str {
        "wan-conv2d-skip"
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
        candle_core::bail!("wan-conv2d runs on Metal only")
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
        s3: &candle_core::MetalStorage,
        l3: &Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, Shape)> {
        metal::conv2d(s1, l1, s2, l2, Some((s3, l3)), self.geom, self.act)
    }
}

#[cfg(feature = "metal")]
mod metal {
    use candle_core::backend::BackendStorage;
    use candle_core::{DType, Layout, MetalStorage, Shape};
    use candle_metal_kernels::metal::ComputeCommandEncoder;
    use objc2_metal::MTLSize;

    use super::{Act, ConvGeom};

    const SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define CHANNEL_NORM(NAME, T)                                                              \
kernel void NAME(device const T* x [[buffer(0)]], device const T* gamma [[buffer(1)]],     \
                 device T* y [[buffer(2)]], constant uint& c [[buffer(3)]],                \
                 constant uint& hw [[buffer(4)]], constant uint& total [[buffer(5)]],      \
                 constant uint& silu [[buffer(6)]], uint gid [[thread_position_in_grid]]) { \
    if (gid >= total) return;                                                              \
    uint base = (gid / hw) * c * hw + gid % hw;                                            \
    float ss = 0.0f;                                                                       \
    for (uint k = 0; k < c; k++) { float v = float(x[base + k * hw]); ss += v * v; }       \
    float inv = 1.0f / max(sqrt(ss), 1e-12f);                                              \
    for (uint k = 0; k < c; k++) {                                                         \
        float v = float(x[base + k * hw]) * inv * float(gamma[k]);                         \
        if (silu) { v = v / (1.0f + exp(-v)); }                                            \
        y[base + k * hw] = T(v);                                                           \
    }                                                                                      \
}

CHANNEL_NORM(wan_channel_norm_f32, float)
CHANNEL_NORM(wan_channel_norm_f16, half)

struct ConvParams {
    uint cin, h, w;
    uint cout, oh, ow;
    uint kh, kw, stride;
    int pad_t, pad_l;
    uint phase, has_skip;
    uint ldw, act;
    float slope;
};

#define BM 64
#define BN 64
#define BK 32
#define LDA (BK + 8)
#define LDB (BN + 8)

// Loads the next K tile into registers: 16 weights (row am, k = k0 + ak0 ..) and 16 im2col
// values (pixel bn, k = k0 + bk0 ..).
#define LOAD_TILE(K0)                                                                      \
    {                                                                                      \
        uint ka = (K0) + ak0;                                                              \
        for (uint i = 0; i < 16; i++) {                                                    \
            ra[i] = (row_ok && ka + i < K) ? wrow[ka + i] : T(0);                          \
        }                                                                                  \
        uint k = (K0) + bk0;                                                               \
        uint tap = k / p.cin;                                                              \
        uint c = k - tap * p.cin;                                                          \
        for (uint i = 0; i < 16; i++) {                                                    \
            T v = T(0);                                                                    \
            if (pix_ok && k < K) {                                                         \
                int ky = int(tap / p.kw);                                                  \
                int iy = iy0 + ky;                                                         \
                int ix = ix0 + int(tap) - ky * int(p.kw);                                  \
                if (iy >= 0 && iy < int(p.h) && ix >= 0 && ix < int(p.w)) {                \
                    v = x[(c * p.h + uint(iy)) * p.w + uint(ix)];                          \
                }                                                                          \
            }                                                                              \
            rb[i] = v;                                                                     \
            k++;                                                                           \
            c++;                                                                           \
            if (c == p.cin) { c = 0; tap++; }                                              \
        }                                                                                  \
    }

// One threadgroup (4 simdgroups, 128 threads) computes a 64 (output channels) x 64 (pixels)
// tile of out[co, p] = sum_k W[co, k] * col[k, p], k = tap * cin + c; each simdgroup a 32x32
// quarter as 4x4 8x8 f32 accumulators. The im2col tile is gathered straight from the input;
// the next K tile is fetched into registers while the current one is multiplied. Small
// threadgroup memory (10.7 KB for f16) keeps several threadgroups per core. The tiles stay in
// the input type; the products accumulate in f32.
template <typename T>
void conv_impl(device const T* x, device const T* wb, device const T* skip, device T* y,
               constant ConvParams& p, uint3 tg, uint tid, uint sg, uint lane,
               threadgroup T* As, threadgroup T* Bs, threadgroup float* Es) {
    const uint taps = p.kh * p.kw;
    const uint K = p.cin * taps;
    const uint ldw = p.ldw;
    const uint P = p.oh * p.ow;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    x += tg.z * p.cin * p.h * p.w;

    const uint bn = tid % BN;
    const uint bk0 = (tid / BN) * 16;
    const uint pix = n0 + bn;
    const bool pix_ok = pix < P;
    const int oy = pix_ok ? int(pix / p.ow) : 0;
    const int ox = pix_ok ? int(pix % p.ow) : 0;
    const int iy0 = oy * int(p.stride) - p.pad_t;
    const int ix0 = ox * int(p.stride) - p.pad_l;

    const uint am = tid / 2;
    const uint ak0 = (tid % 2) * 16;
    const bool row_ok = m0 + am < p.cout;
    device const T* wrow = wb + (row_ok ? (m0 + am) * ldw : 0);

    const uint sm = (sg / 2) * 32;
    const uint sn = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    T ra[16];
    T rb[16];
    LOAD_TILE(0)
    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (uint i = 0; i < 16; i++) {
            As[am * LDA + ak0 + i] = ra[i];
            Bs[(bk0 + i) * LDB + bn] = rb[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < K) LOAD_TILE(k0 + BK)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<T, 8, 8> a[4];
            simdgroup_matrix<T, 8, 8> b[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], As + (sm + i * 8) * LDA + kk, LDA);
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], Bs + kk * LDB + sn + j * 8, LDB);
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue, one 8x8 fragment at a time through a per-simdgroup scratch.
    const uint O = p.phase ? p.cout / 4 : p.cout;
    const uint OH = p.phase ? 2 * (p.oh - 1) : p.oh;
    const uint OW = p.phase ? 2 * (p.ow - 1) : p.ow;
    y += tg.z * O * OH * OW;
    if (p.has_skip) skip += tg.z * O * OH * OW;
    threadgroup float* E = Es + sg * 64;
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], E, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64; e += 32) {
                uint m = m0 + sm + i * 8 + e / 8;
                uint n = n0 + sn + j * 8 + e % 8;
                if (m >= p.cout || n >= P) continue;
                uint gy = n / p.ow;
                uint gx = n - gy * p.ow;
                uint co = m;
                uint Y = gy;
                uint X = gx;
                if (p.phase) {
                    uint ph = m / O;
                    co = m - ph * O;
                    uint a = ph / 2;
                    uint b = ph % 2;
                    int ty = int(gy) - int(a);
                    int tx = int(gx) - int(b);
                    if (ty < 0 || ty >= int(p.oh - 1) || tx < 0 || tx >= int(p.ow - 1)) continue;
                    Y = 2 * uint(ty) + a;
                    X = 2 * uint(tx) + b;
                }
                float v = E[e] + float(wb[m * ldw + K]);
                if (p.act == 1) {
                    v = v >= 0.0f ? v : v * p.slope;
                } else if (p.act == 2) {
                    v = v >= 0.0f ? v : v * float(wb[m * ldw + K + 1]);
                }
                uint idx = (co * OH + Y) * OW + X;
                if (p.has_skip) v += float(skip[idx]);
                y[idx] = T(v);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define CONV(NAME, T)                                                                      \
kernel void NAME(device const T* x [[buffer(0)]], device const T* wb [[buffer(1)]],        \
                 device const T* skip [[buffer(2)]], device T* y [[buffer(3)]],            \
                 constant ConvParams& p [[buffer(4)]],                                     \
                 uint3 tg [[threadgroup_position_in_grid]],                                \
                 uint tid [[thread_index_in_threadgroup]],                                 \
                 uint sg [[simdgroup_index_in_threadgroup]],                               \
                 uint lane [[thread_index_in_simdgroup]]) {                                \
    threadgroup T As[BM * LDA];                                                            \
    threadgroup T Bs[BK * LDB];                                                            \
    threadgroup float Es[4 * 64];                                                          \
    conv_impl<T>(x, wb, skip, y, p, tg, tid, sg, lane, As, Bs, Es);                        \
}

CONV(wan_conv_f32, float)
CONV(wan_conv_f16, half)
"#;

    #[repr(C)]
    struct ConvParams {
        cin: u32,
        h: u32,
        w: u32,
        cout: u32,
        oh: u32,
        ow: u32,
        kh: u32,
        kw: u32,
        stride: u32,
        pad_t: i32,
        pad_l: i32,
        phase: u32,
        has_skip: u32,
        ldw: u32,
        act: u32,
        slope: f32,
    }

    static KERNELS: crate::metal_util::KernelLibrary =
        crate::metal_util::KernelLibrary::new(SOURCE);

    fn kernel_name(base: &str, dtype: DType) -> candle_core::Result<&'static str> {
        Ok(match (base, dtype) {
            ("norm", DType::F32) => "wan_channel_norm_f32",
            ("norm", DType::F16) => "wan_channel_norm_f16",
            ("conv", DType::F32) => "wan_conv_f32",
            ("conv", DType::F16) => "wan_conv_f16",
            _ => candle_core::bail!("wan kernels: unsupported dtype {dtype:?}"),
        })
    }

    pub(super) fn channel_norm(
        s1: &MetalStorage,
        l1: &Layout,
        s2: &MetalStorage,
        l2: &Layout,
        silu: bool,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dtype = s1.dtype();
        if s2.dtype() != dtype {
            candle_core::bail!("wan-channel-norm: dtype mismatch");
        }
        let (n, c, h, w) = l1.shape().dims4()?;
        let hw = h * w;
        let total = n * hw;
        let elems = n * c * hw;
        let device = s1.device();
        let pipeline = KERNELS.pipeline(device, kernel_name("norm", dtype)?)?;
        let output = device
            .new_buffer_builder()
            .with_size_for(elems, dtype)
            .with_label("wan-channel-norm")
            .build()?;
        let guard = device.command_encoder()?;
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        let size = dtype.size_in_bytes();
        encoder.set_input_buffer(0, Some(s1.buffer()), l1.start_offset() * size);
        encoder.set_input_buffer(1, Some(s2.buffer()), l2.start_offset() * size);
        encoder.set_output_buffer(2, Some(&output), 0);
        encoder.set_bytes(3, &(c as u32));
        encoder.set_bytes(4, &(hw as u32));
        encoder.set_bytes(5, &(total as u32));
        encoder.set_bytes(6, &(silu as u32));
        let width = pipeline.max_total_threads_per_threadgroup().min(256);
        encoder.dispatch_threads(
            MTLSize {
                width: total,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width,
                height: 1,
                depth: 1,
            },
        );
        drop(guard);
        let storage = MetalStorage::new(output, device.clone(), elems, dtype);
        Ok((storage, l1.shape().clone()))
    }

    pub(super) fn conv2d(
        sx: &MetalStorage,
        lx: &Layout,
        sw: &MetalStorage,
        lw: &Layout,
        skip: Option<(&MetalStorage, &Layout)>,
        g: ConvGeom,
        act: Act,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dtype = sx.dtype();
        let (n, cin, h, w) = lx.shape().dims4()?;
        let (cout, ldw) = lw.shape().dims2()?;
        if ldw != g.kh * g.kw * cin + act.extra_columns()
            || sw.dtype() != dtype
            || !lw.is_contiguous()
        {
            candle_core::bail!(
                "wan-conv2d: weight {:?} does not match the input",
                lw.shape()
            );
        }
        if g.phase && !cout.is_multiple_of(4) {
            candle_core::bail!("wan-conv2d: phase mode needs 4 O output channels");
        }
        let out_shape = g.out_shape(n, cout);
        if let Some((s, l)) = skip
            && (l.shape() != &out_shape || s.dtype() != dtype || !l.is_contiguous())
        {
            candle_core::bail!("wan-conv2d: skip {:?} vs output {out_shape:?}", l.shape());
        }
        let elems = out_shape.elem_count();
        let device = sx.device();
        let pipeline = KERNELS.pipeline(device, kernel_name("conv", dtype)?)?;
        let output = device
            .new_buffer_builder()
            .with_size_for(elems, dtype)
            .with_label("wan-conv2d")
            .build()?;
        let params = ConvParams {
            cin: cin as u32,
            h: h as u32,
            w: w as u32,
            cout: cout as u32,
            oh: g.oh as u32,
            ow: g.ow as u32,
            kh: g.kh as u32,
            kw: g.kw as u32,
            stride: g.stride as u32,
            pad_t: g.pad_t as i32,
            pad_l: g.pad_l as i32,
            phase: g.phase as u32,
            has_skip: skip.is_some() as u32,
            ldw: ldw as u32,
            act: act.code().0,
            slope: act.code().1,
        };
        let guard = device.command_encoder()?;
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        let size = dtype.size_in_bytes();
        encoder.set_input_buffer(0, Some(sx.buffer()), lx.start_offset() * size);
        encoder.set_input_buffer(1, Some(sw.buffer()), lw.start_offset() * size);
        match skip {
            // Bound to the output buffer when unused; the kernel does not read it.
            Some((s, l)) => encoder.set_input_buffer(2, Some(s.buffer()), l.start_offset() * size),
            None => encoder.set_input_buffer(2, Some(sx.buffer()), lx.start_offset() * size),
        }
        encoder.set_output_buffer(3, Some(&output), 0);
        encoder.set_bytes(4, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: (g.oh * g.ow).div_ceil(64),
                height: cout.div_ceil(64),
                depth: n,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        drop(guard);
        let storage = MetalStorage::new(output, device.clone(), elems, dtype);
        Ok((storage, out_shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};

    /// The tensor-op path of `RmsNorm`.
    fn reference(x: &Tensor, gamma: &Tensor, silu: bool) -> Tensor {
        let l2 = x.sqr().unwrap().sum_keepdim(1).unwrap().sqrt().unwrap();
        let y = x.broadcast_div(&l2).unwrap().broadcast_mul(gamma).unwrap();
        if silu { y.silu().unwrap() } else { y }
    }

    #[test]
    fn fused_norm_matches_tensor_ops() {
        let x = (randn(&[2, 7, 5, 3], 1) * 30.0).unwrap();
        let gamma = randn(&[1, 7, 1, 1], 2);
        for silu in [false, true] {
            let expected = reference(&x, &gamma, silu);
            let y = channel_norm(&x, &gamma, silu).unwrap().unwrap();
            assert!(rel_l2(&y, &expected) < 1e-6, "{}", rel_l2(&y, &expected));
            // A narrowed (offset) input and f16 with values whose squares overflow f16.
            let xs = x.narrow(0, 1, 1).unwrap();
            let y = channel_norm(&xs, &gamma, silu).unwrap().unwrap();
            let e = reference(&xs, &gamma, silu);
            assert!(rel_l2(&y, &e) < 1e-6);
            let x16 = (&xs * 100.0).unwrap().to_dtype(DType::F16).unwrap();
            let g16 = gamma.to_dtype(DType::F16).unwrap();
            let y16 = channel_norm(&x16, &g16, silu).unwrap().unwrap();
            assert_eq!(y16.dtype(), DType::F16);
            assert!(rel_l2(&y16, &e) < 2e-3, "{}", rel_l2(&y16, &e));
        }
        assert!(
            channel_norm(&x.to_dtype(DType::BF16).unwrap(), &gamma, false)
                .unwrap()
                .is_none()
        );
    }
}

/// `cargo test --release --features metal -p semantic-image-local bench_convs -- --ignored
/// --nocapture`: candle's conv2d against the custom kernel at the decoder's shapes.
#[cfg(all(test, feature = "metal"))]
mod bench {
    use super::*;
    use crate::test_util::{randn, rel_l2};

    #[test]
    #[ignore = "Metal benchmark"]
    fn bench_convs() {
        let dev = candle_core::Device::new_metal(0).unwrap();
        let time = |f: &dyn Fn() -> Tensor| {
            f();
            dev.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..3 {
                f();
            }
            dev.synchronize().unwrap();
            t.elapsed().as_secs_f64() / 3.0
        };
        for (cin, cout, hw) in [
            (96, 96, 1024),
            (192, 192, 512),
            (384, 384, 256),
            (384, 384, 128),
            (96, 3, 1024),
        ] {
            let x = randn(&[1, cin, hw, hw], 1)
                .to_dtype(DType::F16)
                .unwrap()
                .to_device(&dev)
                .unwrap();
            let w = (randn(&[cout, cin, 3, 3], 2) * 0.05)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
                .to_device(&dev)
                .unwrap();
            let b = randn(&[cout], 3)
                .to_dtype(DType::F16)
                .unwrap()
                .to_device(&dev)
                .unwrap();
            let wb = gemm_weight(&w, &b).unwrap();
            let geom = ConvGeom {
                kh: 3,
                kw: 3,
                stride: 1,
                pad_t: 1,
                pad_l: 1,
                oh: hw,
                ow: hw,
                phase: false,
            };
            let candle = || {
                x.conv2d(&w, 1, 1, 1, 1)
                    .unwrap()
                    .broadcast_add(&b.reshape((1, cout, 1, 1)).unwrap())
                    .unwrap()
            };
            let custom = || conv2d(&x, &wb, None, geom).unwrap().unwrap();
            let err = rel_l2(&custom(), &candle());
            let gflop = 2.0 * 9.0 * (cin * cout * hw * hw) as f64 / 1e9;
            let (tc, tk) = (time(&candle), time(&custom));
            eprintln!(
                "{cin}->{cout} @ {hw}^2: candle {:.1} ms ({:.2} TFLOPS), custom {:.1} ms ({:.2} TFLOPS), rel l2 {err:.1e}",
                tc * 1e3,
                gflop / tc / 1e3,
                tk * 1e3,
                gflop / tk / 1e3
            );
        }
    }
}
