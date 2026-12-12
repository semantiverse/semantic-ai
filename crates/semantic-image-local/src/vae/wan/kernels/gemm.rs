//! Convolutions as banded im2col + candle's GEMM, and a direct kernel for narrow outputs.
//!
//! - [`conv2d`]: for each band of output rows, `im2col` gathers `[K + 1, P]` (taps-major `k =
//!   tap * Cin + c` as in [`super::gemm_weight`], plus a row of ones that multiplies the bias
//!   column), candle's matmul (the MLX GEMM on Metal, ~4.5 TFLOP/s in f16 on an M2 Pro)
//!   computes `D = W [Cout, K + 1] @ col`, and `conv_scatter` writes `D` into the output with
//!   the activation, the residual add and the phase interleave of [`super::ConvGeom`]. The
//!   im2col band is bounded by `band_elems`. The implicit-GEMM kernel spends most of its time
//!   in the gather; this path pays one extra write and read of the band instead.

//! - [`narrow`]: `Cout <= 8` (the decoders' RGB `conv_out`), one thread per output pixel with
//!   all output channels in registers. A 64-row GEMM tile would be 95% padding there.
//!
//! Every op also runs on the CPU (the same index arithmetic in Rust), which is what the Linux
//! tests check against candle's conv2d.

use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, CustomOp3, InplaceOp3, Layout, Shape, Tensor, WithDType,
};

use super::{Act, ConvGeom};
use crate::{Error, Result};

/// The widest output [`narrow`] handles.
pub(crate) const NARROW_MAX: usize = 8;

/// The GEMM's K (taps, bias row and zero rows) and the band width (zero columns) are padded to
/// multiples of this, so that MLX's GEMM runs its aligned loads.
const ALIGN: usize = 16;

/// `act(conv(x) + b) (+ skip)` as banded im2col + GEMM; see the module docs. `wb` is `[Cout,
/// taps * Cin + extra]` as in [`super::gemm_weight`] (PReLU slopes as the last column); PReLU
/// with a skip is not supported.
pub(crate) fn conv2d(
    x: &Tensor,
    wb: &Tensor,
    skip: Option<&Tensor>,
    geom: ConvGeom,
    act: Act,
    band_elems: usize,
) -> Result<Tensor> {
    let (n, cin, _, _) = x.dims4()?;
    let (cout, ldw) = wb.dims2()?;
    let k = geom.kh * geom.kw * cin;
    if ldw != k + act.extra_columns() || wb.dtype() != x.dtype() {
        return Err(Error::invalid_input(format!(
            "conv weight {:?} does not match {cin} input channels",
            wb.shape()
        )));
    }
    if geom.phase && !cout.is_multiple_of(4) {
        return Err(Error::invalid_input("phase convs need 4 O output channels"));
    }
    if act == Act::PRelu && skip.is_some() {
        return Err(Error::unsupported("PReLU with a skip in the GEMM conv"));
    }
    let x = x.contiguous()?;
    // [Cout, K + 1] padded with zero columns to [Cout, kp].
    let kp = (k + 1).next_multiple_of(ALIGN);
    let w = wb
        .narrow(1, 0, k + 1)?
        .pad_with_zeros(1, 0, kp - k - 1)?
        .contiguous()?;
    let out_shape = geom.out_shape(n, cout);
    let skip = skip.map(|s| s.contiguous()).transpose()?;
    if let Some(s) = &skip
        && s.shape() != &out_shape
    {
        return Err(Error::invalid_input(format!(
            "skip {:?} vs conv output {out_shape:?}",
            s.shape()
        )));
    }
    let wb = wb.contiguous()?;
    let aux = skip.as_ref().unwrap_or(&wb);
    let out = Tensor::zeros(out_shape, x.dtype(), x.device())?;
    let rows = (band_elems / (kp * geom.ow).max(1)).clamp(1, geom.oh);
    for item in 0..n {
        for g0 in (0..geom.oh).step_by(rows) {
            let g1 = (g0 + rows).min(geom.oh);
            let col = x.apply_op1_no_bwd(&Im2col { geom, item, g0, g1 })?;
            let d = w.matmul(&col)?;
            out.inplace_op3(
                &d,
                aux,
                &Scatter {
                    geom,
                    item,
                    g0,
                    pb: (g1 - g0) * geom.ow,
                    act,
                    k,
                    ldw,
                    has_skip: skip.is_some(),
                },
            )?;
        }
    }
    Ok(out)
}

/// `act(conv(x) + b) (+ skip)` for `Cout <= NARROW_MAX`, one pixel per thread (not phase
/// convs).
pub(crate) fn narrow(
    x: &Tensor,
    wb: &Tensor,
    skip: Option<&Tensor>,
    geom: ConvGeom,
    act: Act,
) -> Result<Tensor> {
    let (_, cin, _, _) = x.dims4()?;
    let (cout, ldw) = wb.dims2()?;
    if cout > NARROW_MAX
        || geom.phase
        || ldw != geom.kh * geom.kw * cin + act.extra_columns()
        || wb.dtype() != x.dtype()
    {
        return Err(Error::invalid_input("narrow conv: unsupported shape"));
    }
    let x = x.contiguous()?;
    let wb = wb.contiguous()?;
    let op = Narrow { geom, act };
    Ok(match skip {
        Some(s) => x.apply_op3_no_bwd(&wb, &s.contiguous()?, &op)?,
        None => x.apply_op2_no_bwd(&wb, &op)?,
    })
}

/// Gathers output grid rows `[g0, g1)` of batch item `item` into `col [kp, ld]`: rows `k <
/// K` the taps (`k = tap * Cin + c`), row `K` ones, the rest zeros; columns the `pb = (g1 -
/// g0) * ow` band pixels, then zeros up to `ld` (both padded to [`ALIGN`]).
struct Im2col {
    geom: ConvGeom,
    item: usize,
    g0: usize,
    g1: usize,
}

impl Im2col {
    fn dims(&self, l: &Layout) -> candle_core::Result<ColDims> {
        let (_, cin, h, w) = l.shape().dims4()?;
        let k = self.geom.kh * self.geom.kw * cin;
        let pb = (self.g1 - self.g0) * self.geom.ow;
        Ok(ColDims {
            cin,
            h,
            w,
            k,
            pb,
            kp: (k + 1).next_multiple_of(ALIGN),
            ld: pb.next_multiple_of(ALIGN),
        })
    }

    fn cpu<T: WithDType>(&self, x: &[T], l: &Layout) -> candle_core::Result<Vec<T>> {
        let ColDims {
            cin,
            h,
            w,
            k,
            pb,
            kp,
            ld,
        } = self.dims(l)?;
        let g = &self.geom;
        let x = &x[l.start_offset() + self.item * cin * h * w..];
        let mut col = vec![T::zero(); kp * ld];
        for kk in 0..=k {
            for pix in 0..pb {
                col[kk * ld + pix] = if kk == k {
                    T::one()
                } else {
                    let (tap, c) = (kk / cin, kk % cin);
                    let (ky, kx) = (tap / g.kw, tap % g.kw);
                    let (gy, gx) = (self.g0 + pix / g.ow, pix % g.ow);
                    let iy = (gy * g.stride + ky) as isize - g.pad_t as isize;
                    let ix = (gx * g.stride + kx) as isize - g.pad_l as isize;
                    if iy >= 0 && iy < h as isize && ix >= 0 && ix < w as isize {
                        x[(c * h + iy as usize) * w + ix as usize]
                    } else {
                        T::zero()
                    }
                };
            }
        }
        Ok(col)
    }
}

impl CustomOp1 for Im2col {
    fn name(&self) -> &'static str {
        "conv-im2col"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        let d = self.dims(l)?;
        let out = match s {
            CpuStorage::F32(x) => CpuStorage::F32(self.cpu(x, l)?),
            CpuStorage::F16(x) => CpuStorage::F16(self.cpu(x, l)?),
            _ => candle_core::bail!("conv-im2col: unsupported dtype"),
        };
        Ok((out, Shape::from((d.kp, d.ld))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s: &candle_core::MetalStorage,
        l: &Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, Shape)> {
        metal::im2col(s, l, self, self.dims(l)?)
    }
}

/// The shape of an [`Im2col`] band.
struct ColDims {
    cin: usize,
    h: usize,
    w: usize,
    /// `taps * Cin`.
    k: usize,
    /// Band pixels.
    pb: usize,
    /// Padded rows (`>= k + 1`) and columns (`>= pb`).
    kp: usize,
    ld: usize,
}

/// Writes `D [Cout, ld]` (grid rows from `g0`, `pb` valid columns) of batch item `item` into
/// the output: activation,
/// then `+ aux` (the skip) or PReLU slopes from `aux` (the weights, column `k + 1`).
struct Scatter {
    geom: ConvGeom,
    item: usize,
    g0: usize,
    /// Valid columns of `D`.
    pb: usize,
    act: Act,
    /// `taps * Cin`.
    k: usize,
    /// The row stride of the weights.
    ldw: usize,
    has_skip: bool,
}

impl Scatter {
    /// The output index of `D[m, pix]` within the item, or `None` (phase outputs off the
    /// image), and the output channel.
    fn target(&self, m: usize, pix: usize, cout: usize) -> Option<(usize, usize)> {
        let g = &self.geom;
        let (gy, gx) = (self.g0 + pix / g.ow, pix % g.ow);
        if !g.phase {
            return Some(((m * g.oh + gy) * g.ow + gx, m));
        }
        let o = cout / 4;
        let (ph, co) = (m / o, m % o);
        let (a, b) = (ph / 2, ph % 2);
        let (ty, tx) = (gy.checked_sub(a)?, gx.checked_sub(b)?);
        if ty >= g.oh - 1 || tx >= g.ow - 1 {
            return None;
        }
        let (oh, ow) = (2 * (g.oh - 1), 2 * (g.ow - 1));
        Some(((co * oh + 2 * ty + a) * ow + 2 * tx + b, co))
    }

    fn act(&self, v: f32, slope: impl Fn() -> f32) -> f32 {
        match self.act {
            Act::None => v,
            Act::Leaky(s) => {
                if v >= 0.0 {
                    v
                } else {
                    v * s
                }
            }
            Act::PRelu => {
                if v >= 0.0 {
                    v
                } else {
                    v * slope()
                }
            }
        }
    }

    fn cpu<T: WithDType>(
        &self,
        y: &mut [T],
        ly: &Layout,
        d: &[T],
        ld: &Layout,
        aux: &[T],
        la: &Layout,
    ) -> candle_core::Result<()> {
        let (cout, ldd) = ld.shape().dims2()?;
        let per_item = ly.shape().elem_count() / ly.dims()[0];
        let y0 = ly.start_offset() + self.item * per_item;
        let d = &d[ld.start_offset()..];
        let a0 = la.start_offset()
            + if self.has_skip {
                self.item * per_item
            } else {
                0
            };
        for m in 0..cout {
            for pix in 0..self.pb {
                let Some((idx, _)) = self.target(m, pix, cout) else {
                    continue;
                };
                let slope = || aux[a0 + m * self.ldw + self.k + 1].to_f64() as f32;
                let mut v = self.act(d[m * ldd + pix].to_f64() as f32, slope);
                if self.has_skip {
                    v += aux[a0 + idx].to_f64() as f32;
                }
                y[y0 + idx] = T::from_f64(v as f64);
            }
        }
        Ok(())
    }
}

impl InplaceOp3 for Scatter {
    fn name(&self) -> &'static str {
        "conv-scatter"
    }

    fn cpu_fwd(
        &self,
        s1: &mut CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<()> {
        match (s1, s2, s3) {
            (CpuStorage::F32(y), CpuStorage::F32(d), CpuStorage::F32(a)) => {
                self.cpu(y, l1, d, l2, a, l3)
            }
            (CpuStorage::F16(y), CpuStorage::F16(d), CpuStorage::F16(a)) => {
                self.cpu(y, l1, d, l2, a, l3)
            }
            _ => candle_core::bail!("conv-scatter: unsupported dtypes"),
        }
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &mut candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
        s3: &candle_core::MetalStorage,
        l3: &Layout,
    ) -> candle_core::Result<()> {
        metal::scatter(s1, l1, s2, l2, s3, l3, self)
    }
}

/// The direct narrow conv; see [`narrow`].
struct Narrow {
    geom: ConvGeom,
    act: Act,
}

impl Narrow {
    fn cpu<T: WithDType>(
        &self,
        x: &[T],
        lx: &Layout,
        wb: &[T],
        lw: &Layout,
        skip: Option<(&[T], &Layout)>,
    ) -> candle_core::Result<(Vec<T>, Shape)> {
        let g = &self.geom;
        let (n, cin, h, w) = lx.shape().dims4()?;
        let (cout, ldw) = lw.shape().dims2()?;
        let k = g.kh * g.kw * cin;
        let (x, wb) = (&x[lx.start_offset()..], &wb[lw.start_offset()..]);
        let plane = g.oh * g.ow;
        let mut y = vec![T::zero(); n * cout * plane];
        for item in 0..n {
            let xi = &x[item * cin * h * w..];
            for pix in 0..plane {
                let (oy, ox) = (pix / g.ow, pix % g.ow);
                let mut acc = [0f32; NARROW_MAX];
                for tap in 0..g.kh * g.kw {
                    let (ky, kx) = (tap / g.kw, tap % g.kw);
                    let iy = (oy * g.stride + ky) as isize - g.pad_t as isize;
                    let ix = (ox * g.stride + kx) as isize - g.pad_l as isize;
                    if iy < 0 || iy >= h as isize || ix < 0 || ix >= w as isize {
                        continue;
                    }
                    for c in 0..cin {
                        let v = xi[(c * h + iy as usize) * w + ix as usize].to_f64() as f32;
                        for (m, a) in acc.iter_mut().enumerate().take(cout) {
                            *a += wb[m * ldw + tap * cin + c].to_f64() as f32 * v;
                        }
                    }
                }
                for (m, a) in acc.iter().enumerate().take(cout) {
                    let slope = || wb[m * ldw + k + 1].to_f64() as f32;
                    let mut v = *a + wb[m * ldw + k].to_f64() as f32;
                    v = match self.act {
                        Act::None => v,
                        Act::Leaky(s) if v < 0.0 => v * s,
                        Act::PRelu if v < 0.0 => v * slope(),
                        _ => v,
                    };
                    let idx = (item * cout + m) * plane + pix;
                    if let Some((s, ls)) = skip {
                        v += s[ls.start_offset() + idx].to_f64() as f32;
                    }
                    y[idx] = T::from_f64(v as f64);
                }
            }
        }
        Ok((y, Shape::from((n, cout, g.oh, g.ow))))
    }

    fn cpu_dispatch(
        &self,
        x: &CpuStorage,
        lx: &Layout,
        w: &CpuStorage,
        lw: &Layout,
        skip: Option<(&CpuStorage, &Layout)>,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        match (x, w, skip) {
            (CpuStorage::F32(x), CpuStorage::F32(w), None) => {
                let (y, s) = self.cpu(x, lx, w, lw, None)?;
                Ok((CpuStorage::F32(y), s))
            }
            (CpuStorage::F32(x), CpuStorage::F32(w), Some((CpuStorage::F32(s), ls))) => {
                let (y, s) = self.cpu(x, lx, w, lw, Some((s, ls)))?;
                Ok((CpuStorage::F32(y), s))
            }
            (CpuStorage::F16(x), CpuStorage::F16(w), None) => {
                let (y, s) = self.cpu(x, lx, w, lw, None)?;
                Ok((CpuStorage::F16(y), s))
            }
            (CpuStorage::F16(x), CpuStorage::F16(w), Some((CpuStorage::F16(s), ls))) => {
                let (y, s) = self.cpu(x, lx, w, lw, Some((s, ls)))?;
                Ok((CpuStorage::F16(y), s))
            }
            _ => candle_core::bail!("conv-narrow: unsupported dtypes"),
        }
    }
}

impl CustomOp2 for Narrow {
    fn name(&self) -> &'static str {
        "conv-narrow"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        self.cpu_dispatch(s1, l1, s2, l2, None)
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, Shape)> {
        metal::narrow(s1, l1, s2, l2, None, self)
    }
}

impl CustomOp3 for Narrow {
    fn name(&self) -> &'static str {
        "conv-narrow-skip"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        self.cpu_dispatch(s1, l1, s2, l2, Some((s3, l3)))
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
        metal::narrow(s1, l1, s2, l2, Some((s3, l3)), self)
    }
}

#[cfg(feature = "metal")]
mod metal {
    use candle_core::backend::BackendStorage;
    use candle_core::{DType, Layout, MetalStorage, Shape};
    use candle_metal_kernels::metal::ComputePipeline;
    use objc2_metal::MTLSize;

    use super::{ColDims, Im2col, NARROW_MAX, Narrow, Scatter};

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ColParams {
    uint cin, h, w;
    uint kw, stride, ow;
    uint pb, k, g0;
    int pad_t, pad_l;
    uint ld;
};

// col[kk, pix] (row stride ld): taps for kk < k, ones for kk == k, zeros for the padding rows
// and for pix >= pb. Each thread writes four pixels 32 apart, so every store of a simdgroup
// covers 32 consecutive elements.
template <typename T>
kernel void im2col(device const T *x [[buffer(0)]], device T *col [[buffer(1)]],
                   constant ColParams &p [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]]) {
    const uint kk = gid.y;
    const uint base = (gid.x / 32) * 128 + gid.x % 32;
    device T *out = col + (ulong)kk * p.ld;
    if (kk >= p.k) {
        const T fill = kk == p.k ? T(1) : T(0);
        for (uint i = 0; i < 4; i++) {
            const uint pix = base + 32 * i;
            if (pix < p.ld) out[pix] = pix < p.pb ? fill : T(0);
        }
        return;
    }
    const uint tap = kk / p.cin;
    const uint c = kk - tap * p.cin;
    const uint ky = tap / p.kw;
    const uint kx = tap - ky * p.kw;
    device const T *xc = x + (ulong)c * p.h * p.w;
    for (uint i = 0; i < 4; i++) {
        const uint pix = base + 32 * i;
        if (pix >= p.ld) break;
        T v = T(0);
        if (pix < p.pb) {
            const uint row = pix / p.ow;
            const uint gy = p.g0 + row;
            const uint gx = pix - row * p.ow;
            const int iy = int(gy * p.stride + ky) - p.pad_t;
            const int ix = int(gx * p.stride + kx) - p.pad_l;
            if (iy >= 0 && iy < int(p.h) && ix >= 0 && ix < int(p.w)) {
                v = xc[uint(iy) * p.w + uint(ix)];
            }
        }
        out[pix] = v;
    }
}
template [[host_name("im2col_float")]] kernel decltype(im2col<float>) im2col<float>;
template [[host_name("im2col_half")]] kernel decltype(im2col<half>) im2col<half>;

struct ScatterParams {
    uint cout, pb, oh, ow;
    uint g0, phase, has_skip, act;
    uint ldw, k;
    float slope;
    uint ld;
};

// y[target(m, pix)] = act(d[m, pix]) (+ aux[target]); y and aux (skip) start at the item.
template <typename T>
kernel void conv_scatter(device T *y [[buffer(0)]], device const T *d [[buffer(1)]],
                         device const T *aux [[buffer(2)]],
                         constant ScatterParams &p [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint pix = gid.x;
    const uint m = gid.y;
    if (pix >= p.pb || m >= p.cout) return;
    const uint gy = p.g0 + pix / p.ow;
    const uint gx = pix - (pix / p.ow) * p.ow;
    uint co = m, Y = gy, X = gx;
    uint OH = p.oh, OW = p.ow;
    if (p.phase) {
        const uint O = p.cout / 4;
        const uint ph = m / O;
        co = m - ph * O;
        const uint a = ph / 2;
        const uint b = ph % 2;
        const int ty = int(gy) - int(a);
        const int tx = int(gx) - int(b);
        if (ty < 0 || ty >= int(p.oh - 1) || tx < 0 || tx >= int(p.ow - 1)) return;
        Y = 2 * uint(ty) + a;
        X = 2 * uint(tx) + b;
        OH = 2 * (p.oh - 1);
        OW = 2 * (p.ow - 1);
    }
    float v = float(d[(ulong)m * p.ld + pix]);
    if (p.act == 1) {
        v = v >= 0.0f ? v : v * p.slope;
    } else if (p.act == 2) {
        v = v >= 0.0f ? v : v * float(aux[(ulong)m * p.ldw + p.k + 1]);
    }
    const ulong idx = ((ulong)co * OH + Y) * OW + X;
    if (p.has_skip) v += float(aux[idx]);
    y[idx] = T(v);
}
template [[host_name("conv_scatter_float")]] kernel decltype(conv_scatter<float>) conv_scatter<float>;
template [[host_name("conv_scatter_half")]] kernel decltype(conv_scatter<half>) conv_scatter<half>;

struct NarrowParams {
    uint cin, h, w;
    uint cout, oh, ow;
    uint kh, kw, stride;
    int pad_t, pad_l;
    uint has_skip, ldw, act;
    float slope;
};

#define NARROW_MAX 8

// One output pixel per thread, all (<= 8) output channels in registers; gid.y is the item.
template <typename T>
kernel void conv_narrow(device const T *x [[buffer(0)]], device const T *wb [[buffer(1)]],
                        device const T *skip [[buffer(2)]], device T *y [[buffer(3)]],
                        constant NarrowParams &p [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint plane = p.oh * p.ow;
    const uint pix = gid.x;
    if (pix >= plane) return;
    const uint oy = pix / p.ow;
    const uint ox = pix - oy * p.ow;
    const ulong hw = (ulong)p.h * p.w;
    x += (ulong)gid.y * p.cin * hw;
    const uint K = p.kh * p.kw * p.cin;
    float acc[NARROW_MAX];
    for (uint m = 0; m < NARROW_MAX; m++) acc[m] = 0.0f;
    for (uint tap = 0; tap < p.kh * p.kw; tap++) {
        const uint ky = tap / p.kw;
        const uint kx = tap - ky * p.kw;
        const int iy = int(oy * p.stride + ky) - p.pad_t;
        const int ix = int(ox * p.stride + kx) - p.pad_l;
        if (iy < 0 || iy >= int(p.h) || ix < 0 || ix >= int(p.w)) continue;
        device const T *xp = x + uint(iy) * p.w + uint(ix);
        device const T *wt = wb + tap * p.cin;
        for (uint c = 0; c < p.cin; c++) {
            const float v = float(xp[(ulong)c * hw]);
            for (uint m = 0; m < NARROW_MAX; m++) {
                if (m < p.cout) acc[m] += float(wt[m * p.ldw + c]) * v;
            }
        }
    }
    const ulong base = (ulong)gid.y * p.cout * plane + pix;
    for (uint m = 0; m < NARROW_MAX; m++) {
        if (m >= p.cout) break;
        float v = acc[m] + float(wb[m * p.ldw + K]);
        if (p.act == 1) {
            v = v >= 0.0f ? v : v * p.slope;
        } else if (p.act == 2) {
            v = v >= 0.0f ? v : v * float(wb[m * p.ldw + K + 1]);
        }
        const ulong idx = base + (ulong)m * plane;
        if (p.has_skip) v += float(skip[idx]);
        y[idx] = T(v);
    }
}
template [[host_name("conv_narrow_float")]] kernel decltype(conv_narrow<float>) conv_narrow<float>;
template [[host_name("conv_narrow_half")]] kernel decltype(conv_narrow<half>) conv_narrow<half>;
"#;

    #[repr(C)]
    struct ColParams {
        cin: u32,
        h: u32,
        w: u32,
        kw: u32,
        stride: u32,
        ow: u32,
        pb: u32,
        k: u32,
        g0: u32,
        pad_t: i32,
        pad_l: i32,
        ld: u32,
    }

    #[repr(C)]
    struct ScatterParams {
        cout: u32,
        pb: u32,
        oh: u32,
        ow: u32,
        g0: u32,
        phase: u32,
        has_skip: u32,
        act: u32,
        ldw: u32,
        k: u32,
        slope: f32,
        ld: u32,
    }

    #[repr(C)]
    struct NarrowParams {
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
        has_skip: u32,
        ldw: u32,
        act: u32,
        slope: f32,
    }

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
            dt => candle_core::bail!("conv kernels: unsupported dtype {dt:?}"),
        }
    }

    fn offset(l: &Layout, dt: DType) -> candle_core::Result<usize> {
        if !l.is_contiguous() {
            candle_core::bail!("conv kernels need contiguous inputs");
        }
        Ok(l.start_offset() * dt.size_in_bytes())
    }

    fn size(width: usize, height: usize) -> MTLSize {
        MTLSize {
            width,
            height,
            depth: 1,
        }
    }

    fn check_u32(n: usize) -> candle_core::Result<u32> {
        u32::try_from(n).map_err(|_| candle_core::Error::Msg(format!("conv: {n} exceeds u32")))
    }

    pub(super) fn im2col(
        s: &MetalStorage,
        l: &Layout,
        op: &Im2col,
        d: ColDims,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let ColDims {
            cin,
            h,
            w,
            k,
            pb,
            kp,
            ld,
        } = d;
        let dt = s.dtype();
        let g = &op.geom;
        let dev = s.device();
        let elems = kp * ld;
        let out = dev.new_buffer(elems, dt, "conv-im2col")?;
        let params = ColParams {
            cin: check_u32(cin)?,
            h: check_u32(h)?,
            w: check_u32(w)?,
            kw: g.kw as u32,
            stride: g.stride as u32,
            ow: check_u32(g.ow)?,
            pb: check_u32(pb)?,
            k: check_u32(k)?,
            g0: check_u32(op.g0)?,
            pad_t: g.pad_t as i32,
            pad_l: g.pad_l as i32,
            ld: check_u32(ld)?,
        };
        let p = pipeline(dev, &format!("im2col_{}", suffix(dt)?))?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        let item = op.item * cin * h * w * dt.size_in_bytes();
        e.set_input_buffer(0, Some(s.buffer()), offset(l, dt)? + item);
        e.set_output_buffer(1, Some(&out), 0);
        e.set_bytes(2, &params);
        e.dispatch_thread_groups(size(ld.div_ceil(4).div_ceil(256), kp), size(256, 1));
        Ok((
            MetalStorage::new(out, dev.clone(), elems, dt),
            Shape::from((kp, ld)),
        ))
    }

    pub(super) fn scatter(
        y: &mut MetalStorage,
        ly: &Layout,
        d: &MetalStorage,
        ld: &Layout,
        aux: &MetalStorage,
        la: &Layout,
        op: &Scatter,
    ) -> candle_core::Result<()> {
        let dt = y.dtype();
        if d.dtype() != dt || aux.dtype() != dt {
            candle_core::bail!("conv-scatter: dtype mismatch");
        }
        let (cout, ldd) = ld.shape().dims2()?;
        let pb = op.pb;
        let per_item = ly.shape().elem_count() / ly.dims()[0];
        let item = op.item * per_item * dt.size_in_bytes();
        let g = &op.geom;
        let (act, slope) = op.act.code();
        let params = ScatterParams {
            cout: cout as u32,
            pb: check_u32(pb)?,
            oh: check_u32(g.oh)?,
            ow: check_u32(g.ow)?,
            g0: check_u32(op.g0)?,
            phase: g.phase as u32,
            has_skip: op.has_skip as u32,
            act,
            ldw: op.ldw as u32,
            k: op.k as u32,
            slope,
            ld: check_u32(ldd)?,
        };
        let dev = y.device().clone();
        let p = pipeline(&dev, &format!("conv_scatter_{}", suffix(dt)?))?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_output_buffer(0, Some(y.buffer()), offset(ly, dt)? + item);
        e.set_input_buffer(1, Some(d.buffer()), offset(ld, dt)?);
        let aux_item = if op.has_skip { item } else { 0 };
        e.set_input_buffer(2, Some(aux.buffer()), offset(la, dt)? + aux_item);
        e.set_bytes(3, &params);
        e.dispatch_thread_groups(size(pb.div_ceil(256), cout), size(256, 1));
        Ok(())
    }

    pub(super) fn narrow(
        x: &MetalStorage,
        lx: &Layout,
        w: &MetalStorage,
        lw: &Layout,
        skip: Option<(&MetalStorage, &Layout)>,
        op: &Narrow,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let dt = x.dtype();
        let (n, cin, h, wd) = lx.shape().dims4()?;
        let (cout, ldw) = lw.shape().dims2()?;
        let g = &op.geom;
        if cout > NARROW_MAX || w.dtype() != dt {
            candle_core::bail!("conv-narrow: unsupported weight {:?}", lw.shape());
        }
        let shape = Shape::from((n, cout, g.oh, g.ow));
        if let Some((s, l)) = skip
            && (l.shape() != &shape || s.dtype() != dt)
        {
            candle_core::bail!("conv-narrow: skip {:?} vs {shape:?}", l.shape());
        }
        let elems = shape.elem_count();
        let (act, slope) = op.act.code();
        let params = NarrowParams {
            cin: cin as u32,
            h: check_u32(h)?,
            w: check_u32(wd)?,
            cout: cout as u32,
            oh: check_u32(g.oh)?,
            ow: check_u32(g.ow)?,
            kh: g.kh as u32,
            kw: g.kw as u32,
            stride: g.stride as u32,
            pad_t: g.pad_t as i32,
            pad_l: g.pad_l as i32,
            has_skip: skip.is_some() as u32,
            ldw: ldw as u32,
            act,
            slope,
        };
        let dev = x.device();
        let out = dev.new_buffer(elems, dt, "conv-narrow")?;
        let p = pipeline(dev, &format!("conv_narrow_{}", suffix(dt)?))?;
        let enc = dev.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&p);
        e.set_input_buffer(0, Some(x.buffer()), offset(lx, dt)?);
        e.set_input_buffer(1, Some(w.buffer()), offset(lw, dt)?);
        match skip {
            Some((s, l)) => e.set_input_buffer(2, Some(s.buffer()), offset(l, dt)?),
            // Bound when unused; the kernel does not read it.
            None => e.set_input_buffer(2, Some(x.buffer()), offset(lx, dt)?),
        }
        e.set_output_buffer(3, Some(&out), 0);
        e.set_bytes(4, &params);
        e.dispatch_thread_groups(size((g.oh * g.ow).div_ceil(128), n), size(128, 1));
        Ok((MetalStorage::new(out, dev.clone(), elems, dt), shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{randn, rel_l2};
    use candle_core::DType;

    fn geom3(h: usize, w: usize) -> ConvGeom {
        ConvGeom {
            kh: 3,
            kw: 3,
            stride: 1,
            pad_t: 1,
            pad_l: 1,
            oh: h,
            ow: w,
            phase: false,
        }
    }

    fn leaky(y: &Tensor, s: f64) -> Tensor {
        y.maximum(&(y * s).unwrap()).unwrap()
    }

    /// The im2col + GEMM path and the narrow kernel (their CPU twins) against candle's conv2d,
    /// over the geometries the VAEs and upscalers use, in several bands.
    #[test]
    fn gemm_and_narrow_match_candle_conv() {
        let (n, cin, h, w) = (2, 5, 7, 6);
        let x = randn(&[n, cin, h, w], 1);
        let bias = |o: usize| randn(&[o], 3);
        for cout in [3, 12] {
            let wt = randn(&[cout, cin, 3, 3], 2);
            let b = bias(cout);
            let wb = super::super::gemm_weight(&wt, &b).unwrap();
            let expected = x
                .conv2d(&wt, 1, 1, 1, 1)
                .unwrap()
                .broadcast_add(&b.reshape((1, cout, 1, 1)).unwrap())
                .unwrap();
            let skip = randn(&[n, cout, h, w], 4);
            for band in [1, 40, 1 << 20] {
                let y = conv2d(&x, &wb, None, geom3(h, w), Act::None, band).unwrap();
                assert!(rel_l2(&y, &expected) < 1e-6, "{cout} {band}");
                let y = conv2d(&x, &wb, Some(&skip), geom3(h, w), Act::Leaky(0.2), band).unwrap();
                let e = (leaky(&expected, 0.2) + &skip).unwrap();
                assert!(rel_l2(&y, &e) < 1e-6);
            }
            if cout <= NARROW_MAX {
                let y = narrow(&x, &wb, Some(&skip), geom3(h, w), Act::Leaky(0.2)).unwrap();
                let e = (leaky(&expected, 0.2) + &skip).unwrap();
                assert!(rel_l2(&y, &e) < 1e-6);
            }
            // PReLU slopes as the last weight column.
            let slopes = randn(&[cout], 5);
            let wbp = super::super::gemm_weight_prelu(&wt, &b, &slopes).unwrap();
            let e = (expected.relu().unwrap()
                + expected
                    .minimum(0f32)
                    .unwrap()
                    .broadcast_mul(&slopes.reshape((1, cout, 1, 1)).unwrap())
                    .unwrap())
            .unwrap();
            let y = conv2d(&x, &wbp, None, geom3(h, w), Act::PRelu, 30).unwrap();
            assert!(rel_l2(&y, &e) < 1e-6);
            if cout <= NARROW_MAX {
                let y = narrow(&x, &wbp, None, geom3(h, w), Act::PRelu).unwrap();
                assert!(rel_l2(&y, &e) < 1e-6);
            }
        }

        // A residual without activation, batch 2, in bands.
        let cout = 12;
        let wt = randn(&[cout, cin, 3, 3], 9);
        let b = bias(cout);
        let wb = super::super::gemm_weight(&wt, &b).unwrap();
        let skip = randn(&[n, cout, h, w], 10);
        let expected = (x
            .conv2d(&wt, 1, 1, 1, 1)
            .unwrap()
            .broadcast_add(&b.reshape((1, cout, 1, 1)).unwrap())
            .unwrap()
            + &skip)
            .unwrap();
        for band in [1, 100, 1 << 20] {
            let y = conv2d(&x, &wb, Some(&skip), geom3(h, w), Act::None, band).unwrap();
            assert!(rel_l2(&y, &expected) < 1e-6, "band={band}");
        }

        // Stride 2 after a zero pad right and bottom (the encoders' downsample).
        let cout = 4;
        let wt = randn(&[cout, cin, 3, 3], 6);
        let b = bias(cout);
        let wb = super::super::gemm_weight(&wt, &b).unwrap();
        let padded = x
            .pad_with_zeros(2, 0, 1)
            .unwrap()
            .pad_with_zeros(3, 0, 1)
            .unwrap();
        let expected = padded
            .conv2d(&wt, 0, 2, 1, 1)
            .unwrap()
            .broadcast_add(&b.reshape((1, cout, 1, 1)).unwrap())
            .unwrap();
        let (_, _, oh, ow) = expected.dims4().unwrap();
        let geom = ConvGeom {
            kh: 3,
            kw: 3,
            stride: 2,
            pad_t: 0,
            pad_l: 0,
            oh,
            ow,
            phase: false,
        };
        for band in [1, 1 << 20] {
            let y = conv2d(&x, &wb, None, geom, Act::None, band).unwrap();
            assert!(rel_l2(&y, &expected) < 1e-6);
        }
        let y = narrow(&x, &wb, None, geom, Act::None).unwrap();
        assert!(rel_l2(&y, &expected) < 1e-6);

        // Upsample phase convs: nearest 2x + 3x3, interleaved.
        let wt = randn(&[cout, cin, 3, 3], 7);
        let b = bias(cout);
        let up = x.upsample_nearest2d(2 * h, 2 * w).unwrap();
        let expected = up
            .conv2d(&wt, 1, 1, 1, 1)
            .unwrap()
            .broadcast_add(&b.reshape((1, cout, 1, 1)).unwrap())
            .unwrap();
        let wp = crate::vae::wan::phase_weights(&wt).unwrap();
        let wb = super::super::gemm_weight(&wp, &b.repeat(4).unwrap()).unwrap();
        let geom = ConvGeom {
            kh: 2,
            kw: 2,
            stride: 1,
            pad_t: 1,
            pad_l: 1,
            oh: h + 1,
            ow: w + 1,
            phase: true,
        };
        for band in [1, 50, 1 << 20] {
            let y = conv2d(&x, &wb, None, geom, Act::None, band).unwrap();
            assert_eq!(y.dims(), expected.dims());
            assert!(rel_l2(&y, &expected) < 1e-6, "{band}");
        }

        // f16, offset input (a narrowed batch).
        let xs = x.narrow(0, 1, 1).unwrap();
        let wt = randn(&[6, cin, 3, 3], 8);
        let b = bias(6);
        let e = xs
            .conv2d(&wt, 1, 1, 1, 1)
            .unwrap()
            .broadcast_add(&b.reshape((1, 6, 1, 1)).unwrap())
            .unwrap();
        let wb16 = super::super::gemm_weight(&wt, &b)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let x16 = xs.to_dtype(DType::F16).unwrap();
        let y = conv2d(&x16, &wb16, None, geom3(h, w), Act::None, 1 << 20).unwrap();
        assert_eq!(y.dtype(), DType::F16);
        assert!(rel_l2(&y, &e) < 3e-3, "{}", rel_l2(&y, &e));
        let y = narrow(&x16, &wb16, None, geom3(h, w), Act::None).unwrap();
        assert!(rel_l2(&y, &e) < 3e-3);
    }
}
