//! Microbenchmarks of the Krea 2 DiT building blocks at real shapes, with synthetic weights.
//!
//! `cargo run --release --features metal --example dit_bench -- [metal|cpu] [all|matmul|dense|sdpa|ops|block|check] [txt_len] [img_side]`
//!
//! Memory stays under ~2 GB: one weight shape is resident at a time.

use std::borrow::Cow;
use std::collections::HashMap;
use std::time::Instant;

use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use semantic_image_core::TensorMeta;
use semantic_image_core::config::krea2::Krea2DitConfig;
use semantic_image_local::dit::krea2::bench::BenchBlock;
use semantic_image_local::dit::ops::{self, Tuning};
use semantic_image_local::dit::rope::{RopeTable, krea2_ids};
use semantic_image_local::weights::{Linear, WeightSource};
use semantic_image_local::{Result, attention::attention};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// [`Tuning`] defaults overridden from the environment: `SEMANTIC_DIT_MLP_CHUNK=<tokens>`,
/// `SEMANTIC_DIT_MLP_SLABS=0|1`,
/// `SEMANTIC_DIT_ATTN_F16=0|1`, `SEMANTIC_DIT_ATTN_F16_MAX_QK=<x>`, `SEMANTIC_DIT_GEMM=q4|f16`.
fn tuning_from_env() -> Tuning {
    let var = |n: &str| std::env::var(n).ok();
    let mut t = Tuning::default();
    if let Some(v) = var("SEMANTIC_DIT_MLP_CHUNK").and_then(|v| v.parse().ok()) {
        t.mlp_chunk = v;
    }
    if let Some(v) = var("SEMANTIC_DIT_ATTN_F16") {
        t.attn_f16 = v == "1";
    }
    if let Some(v) = var("SEMANTIC_DIT_ATTN_F16_MAX_QK").and_then(|v| v.parse().ok()) {
        t.attn_f16_max_qk = v;
    }
    if let Some(v) = var("SEMANTIC_DIT_MLP_SLABS") {
        t.mlp_slabs = v == "1";
    }
    if let Some(v) = var("SEMANTIC_DIT_GEMM") {
        t.gemm_f16 = v != "q4";
    }
    t
}

/// Random Q4_0 bytes for a `[n, k]` weight with values of std ~ 1/sqrt(k).
fn q4_bytes(n: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let d = half::f16::from_f32(0.22 / (k as f32).sqrt()).to_le_bytes();
    let blocks = n * k / 32;
    let mut out = Vec::with_capacity(blocks * 18);
    for _ in 0..blocks {
        out.extend_from_slice(&d);
        for _ in 0..2 {
            out.extend_from_slice(&rng.next().to_le_bytes());
        }
    }
    out
}

fn q4(n: usize, k: usize, rng: &mut Rng, dev: &Device) -> Result<QTensor> {
    let bytes = q4_bytes(n, k, rng);
    Ok(QTensor::new(
        QStorage::from_data(Cow::Owned(bytes), dev, GgmlDType::Q4_0)?,
        (n, k),
    )?)
}

fn randn(shape: &[usize], scale: f32, rng: &mut Rng, dev: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| rng.f32() * 3.46 * scale).collect();
    Ok(Tensor::from_vec(v, shape, dev)?)
}

/// Seconds per call: one warm-up, then `iters` calls with one sync at the end.
fn time(dev: &Device, iters: usize, mut f: impl FnMut() -> Result<Tensor>) -> Result<f64> {
    drop(f()?);
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        drop(f()?);
    }
    dev.synchronize()?;
    Ok(t.elapsed().as_secs_f64() / iters as f64)
}

const SHAPES: [(&str, usize, usize, usize); 5] = [
    // name, N (out), K (in), uses per block
    ("wq|gate|wo 6144x6144", 6144, 6144, 3),
    ("wk|wv 1536x6144", 1536, 6144, 2),
    ("gate_up 32768x6144", 32768, 6144, 1),
    ("down 6144x16384", 6144, 16384, 1),
    ("(down only, f32 dense skip)", 0, 0, 0),
];

fn matmul(dev: &Device, m: usize, dense: bool) -> Result<()> {
    let mut rng = Rng(1);
    let mut step_q = 0.0;
    #[allow(unused_mut)]
    let mut step_b = 0.0f64;
    println!("M = {m}");
    for (name, n, k, uses) in SHAPES {
        if n == 0 {
            continue;
        }
        let flops = 2.0 * (m * n * k) as f64;
        let x = randn(&[1, m, k], 1.0, &mut rng, dev)?;
        let bytes = q4_bytes(n, k, &mut rng);
        let q = QTensor::new(
            QStorage::from_data(Cow::Borrowed(&bytes), dev, GgmlDType::Q4_0)?,
            (n, k),
        )?;
        let qm = QMatMul::from_qtensor(q)?;
        let t = time(dev, 5, || Ok(qm.forward(&x)?))?;
        step_q += t * uses as f64;
        println!(
            "  {name:<24} q4_0 x f32: {:7.2} ms  {:5.2} TFLOPS",
            t * 1e3,
            flops / t / 1e12
        );
        drop(qm);
        #[cfg(feature = "metal")]
        if dense {
            use semantic_image_local::dit::metal::unpack_q4_0;
            let raw = Tensor::from_vec(bytes, n * k / 32 * 18, dev)?;
            let t_un = time(dev, 5, || Ok(unpack_q4_0(&raw, n, k)?))?;
            let w16 = unpack_q4_0(&raw, n, k)?;
            let x16 = x.to_dtype(DType::F16)?;
            let t16 = time(dev, 5, || Ok(x16.broadcast_matmul(&w16.t()?)?))?;
            let tb = time(dev, 5, || {
                let w = unpack_q4_0(&raw, n, k)?;
                Ok(x.to_dtype(DType::F16)?
                    .broadcast_matmul(&w.t()?)?
                    .to_dtype(DType::F32)?)
            })?;
            step_b += tb * uses as f64;
            println!(
                "  {:<24} f16 dense:  {:7.2} ms  {:5.2} TFLOPS | unpack {:.2} ms | (b) unpack+cast+f16 gemm {:.2} ms",
                "",
                t16 * 1e3,
                flops / t16 / 1e12,
                t_un * 1e3,
                tb * 1e3
            );
            drop(w16);
        }
    }
    println!(
        "  q4_0 matmuls per block: {:.1} ms -> x28 = {:.2} s/step",
        step_q * 1e3,
        step_q * 28.0
    );
    if dense {
        println!(
            "  (b) per block: {:.1} ms -> x28 = {:.2} s/step",
            step_b * 1e3,
            step_b * 28.0
        );
    }
    Ok(())
}

fn sdpa(dev: &Device, l: usize) -> Result<()> {
    let mut rng = Rng(2);
    let (h, kv, d) = (48, 12, 128);
    let flops = 4.0 * (l * l * d * h) as f64;
    for dt in [DType::F32, DType::F16] {
        // Strided views of the [B, L, H, D] layout the projections produce, as in the model.
        let q = randn(&[1, l, h, d], 1.0, &mut rng, dev)?.to_dtype(dt)?;
        let k = randn(&[1, l, kv, d], 1.0, &mut rng, dev)?.to_dtype(dt)?;
        let v = randn(&[1, l, kv, d], 1.0, &mut rng, dev)?.to_dtype(dt)?;
        let (qs, ks, vs) = (q.transpose(1, 2)?, k.transpose(1, 2)?, v.transpose(1, 2)?);
        let s = 1.0 / (d as f64).sqrt();
        let t = time(dev, 3, || attention(&qs, &ks, &vs, s, false))?;
        let (qc, kc, vc) = (qs.contiguous()?, ks.contiguous()?, vs.contiguous()?);
        let tc = time(dev, 3, || attention(&qc, &kc, &vc, s, false))?;
        println!(
            "  sdpa {dt:?} L={l} H={h} KV={kv}: strided {:.1} ms ({:.2} TFLOPS), contiguous {:.1} ms",
            t * 1e3,
            flops / t / 1e12,
            tc * 1e3
        );
    }
    Ok(())
}

fn elementwise(dev: &Device, l: usize, txt: usize, side: usize) -> Result<()> {
    let mut rng = Rng(3);
    let f = 6144;
    let x = randn(&[1, l, f], 1.0, &mut rng, dev)?;
    let y = randn(&[1, l, f], 1.0, &mut rng, dev)?;
    let a = randn(&[f], 1.0, &mut rng, dev)?;
    let b = randn(&[f], 1.0, &mut rng, dev)?;
    let gb = (l * f * 4) as f64 / 1e9;
    let mut total = 0.0;
    let mut report = |name: &str, t: f64, uses: usize, bytes: f64| {
        total += t * uses as f64;
        println!(
            "  {name:<28} {:6.2} ms x{uses}  ({:.0} GB/s)",
            t * 1e3,
            bytes / t
        );
    };
    let t = time(dev, 10, || ops::modulate(&x, &a, &b, 1e-5))?;
    report("modulate (rmsnorm+shift)", t, 2, 3.0 * gb);
    let t = time(dev, 10, || ops::gated_residual(&x, &a, &y))?;
    report("gated_residual", t, 2, 4.0 * gb);
    let o = randn(&[1, 48, l, 128], 1.0, &mut rng, dev)?;
    let t = time(dev, 10, || ops::gate_heads(&o, &y))?;
    report("gate_heads (sigmoid, T)", t, 1, 3.0 * gb);
    let gu = randn(&[1, l, 2 * 16384], 1.0, &mut rng, dev)?;
    let gbm = (l * 16384 * 4) as f64 / 1e9;
    let t = time(dev, 10, || ops::swiglu(&gu))?;
    report("swiglu", t, 1, 3.0 * gbm);
    drop(gu);
    let q = randn(&[1, l, 48, 128], 1.0, &mut rng, dev)?;
    let al = randn(&[128], 1.0, &mut rng, dev)?;
    let t = time(dev, 10, || ops::rms_norm(&q, &al, 1e-5))?;
    report("qk rms_norm (q)", t, 1, 2.0 * gb);
    let ids = krea2_ids(txt, side, side);
    let rope = RopeTable::new(&ids, [32, 48, 48], 1000.0, DType::F32, dev)?;
    let t = time(dev, 10, || rope.apply(&q))?;
    report("rope (q)", t, 1, 2.0 * gb);
    let k = randn(&[1, l, 12, 128], 1.0, &mut rng, dev)?;
    let t = time(dev, 10, || rope.apply(&ops::rms_norm(&k, &al, 1e-5)?))?;
    report("qk norm+rope (k)", t, 1, gb);
    println!(
        "  elementwise per block: {:.1} ms -> x28 = {:.2} s/step",
        total * 1e3,
        total * 28.0
    );
    Ok(())
}

/// Synthetic weights in memory.
struct MemSource(HashMap<String, (GgmlDType, Vec<usize>, Vec<u8>)>);

impl WeightSource for MemSource {
    fn list(&self) -> Vec<TensorMeta> {
        self.0.keys().filter_map(|k| self.meta(k)).collect()
    }
    fn meta(&self, name: &str) -> Option<TensorMeta> {
        self.0.get(name).map(|(dt, s, _)| TensorMeta {
            name: name.into(),
            shape: s.clone(),
            dtype: format!("{dt:?}"),
        })
    }
    fn is_quantized(&self, name: &str) -> bool {
        self.0.get(name).is_some_and(|e| e.0 != GgmlDType::F32)
    }
    fn qtensor(&self, name: &str, dev: &Device) -> Result<QTensor> {
        let (dt, s, b) = self
            .0
            .get(name)
            .ok_or_else(|| semantic_image_local::Error::MissingTensor(name.into()))?;
        Ok(QTensor::new(
            QStorage::from_data(Cow::Borrowed(b), dev, *dt)?,
            s.as_slice(),
        )?)
    }
    fn tensor(&self, name: &str, dev: &Device) -> Result<Tensor> {
        Ok(self.qtensor(name, dev)?.dequantize(dev)?)
    }
}

fn block(dev: &Device, txt: usize, side: usize, dtype: DType) -> Result<()> {
    let cfg = Krea2DitConfig::default();
    let mut rng = Rng(4);
    let mut m = HashMap::new();
    let f = cfg.features;
    let p = "blocks.0";
    for (n, out, inp) in [
        ("attn.wq", f, f),
        ("attn.wk", 1536, f),
        ("attn.wv", 1536, f),
        ("attn.gate", f, f),
        ("attn.wo", f, f),
        ("mlp.gate", cfg.mlp_hidden, f),
        ("mlp.up", cfg.mlp_hidden, f),
        ("mlp.down", f, cfg.mlp_hidden),
    ] {
        m.insert(
            format!("{p}.{n}.weight"),
            (
                GgmlDType::Q4_0,
                vec![out, inp],
                q4_bytes(out, inp, &mut rng),
            ),
        );
    }
    for n in ["attn.qknorm.qnorm.scale", "attn.qknorm.knorm.scale"] {
        let v: Vec<u8> = (0..128)
            .flat_map(|_| (rng.f32() * 0.1).to_le_bytes())
            .collect();
        m.insert(format!("{p}.{n}"), (GgmlDType::F32, vec![128], v));
    }
    let src = MemSource(m);
    let mut blk = BenchBlock::load(&src, 0, &cfg, tuning_from_env(), dev)?;
    drop(src);
    let l = txt + side * side;
    let x = randn(&[1, l, f], 1.0, &mut rng, dev)?.to_dtype(dtype)?;
    let mods = Tensor::cat(
        &[
            (randn(&[1, f], 0.2, &mut rng, dev)? + 1.0)?,
            randn(&[1, f], 0.2, &mut rng, dev)?,
            randn(&[1, f], 0.2, &mut rng, dev)?,
            (randn(&[1, f], 0.2, &mut rng, dev)? + 1.0)?,
            randn(&[1, f], 0.2, &mut rng, dev)?,
            randn(&[1, f], 0.2, &mut rng, dev)?,
        ],
        0,
    )?
    .to_dtype(dtype)?;
    let rope = RopeTable::new(
        &krea2_ids(txt, side, side),
        cfg.axes_dim(),
        1000.0,
        dtype,
        dev,
    )?;
    // `DIT_BENCH_LORA=<file>`: block 0's updates of a LoRA file, interleaved with none.
    if let Ok(path) = std::env::var("DIT_BENCH_LORA") {
        let shapes: HashMap<String, (usize, usize)> = [
            ("attn.wq", f, f),
            ("attn.wk", 1536, f),
            ("attn.wv", 1536, f),
            ("attn.gate", f, f),
            ("attn.wo", f, f),
            ("mlp.gate", cfg.mlp_hidden, f),
            ("mlp.up", cfg.mlp_hidden, f),
            ("mlp.down", f, cfg.mlp_hidden),
        ]
        .into_iter()
        .map(|(n, o, i)| (format!("{p}.{n}"), (o, i)))
        .collect();
        // Every block's updates checked against the block shapes, text fusion's against its
        // own (2560 wide, MLP 6912).
        let mut lora = semantic_image_local::dit::lora::Krea2Lora::load(&path, None, &|t| {
            let (_, rest) = t.split_once('.')?;
            if t.starts_with("blocks.") {
                let target = rest.split_once('.')?.1;
                return shapes.get(&format!("{p}.{target}")).copied();
            }
            let target = rest.split_once('.')?.1.split_once('.')?.1;
            Some(match target {
                "mlp.gate" | "mlp.up" => (6912, 2560),
                "mlp.down" => (2560, 6912),
                _ => (2560, 2560),
            })
        })?;
        lora.pairs.retain(|k, _| k.starts_with("blocks.0."));
        for round in 0..3 {
            for on in [false, true] {
                blk.set_lora(on.then_some((&lora, 1.0)), 0, dev)?;
                let t = time(dev, 3, || blk.forward(&x, &mods, &rope, 1e-5))?;
                println!(
                    "  round {round} lora {on}: block {:.1} ms -> x28 = {:.2} s/step",
                    t * 1e3,
                    t * 28.0
                );
            }
        }
        return Ok(());
    }
    let t = time(dev, 3, || blk.forward(&x, &mods, &rope, 1e-5))?;
    println!(
        "  full block {dtype:?} L={l}: {:.1} ms -> x28 = {:.1} s/step ({:.2} TFLOPS effective)",
        t * 1e3,
        t * 28.0,
        (3.776e12 * l as f64 / 4352.0 + 4.0 * (l * l * 128 * 48) as f64) / t / 1e12
    );
    Ok(())
}

/// Metal correctness checks against the CPU.
fn check(dev: &Device) -> Result<()> {
    let cpu = Device::Cpu;
    let mut rng = Rng(5);
    let rel = |a: &Tensor, b: &Tensor| -> Result<f32> {
        let a = a.to_device(&cpu)?.to_dtype(DType::F32)?;
        let b = b.to_device(&cpu)?.to_dtype(DType::F32)?;
        let d = (&a - &b)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let n = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
        Ok((d / n).sqrt())
    };
    // Strided SDPA vs CPU attention.
    let (l, h, kv, d) = (300, 8, 2, 128);
    let q = randn(&[1, l, h, d], 1.0, &mut rng, &cpu)?;
    let k = randn(&[1, l, kv, d], 1.0, &mut rng, &cpu)?;
    let v = randn(&[1, l, kv, d], 1.0, &mut rng, &cpu)?;
    let s = 1.0 / (d as f64).sqrt();
    let reference = attention(
        &q.transpose(1, 2)?,
        &k.transpose(1, 2)?,
        &v.transpose(1, 2)?,
        s,
        false,
    )?;
    let (qm, km, vm) = (q.to_device(dev)?, k.to_device(dev)?, v.to_device(dev)?);
    let strided = attention(
        &qm.transpose(1, 2)?,
        &km.transpose(1, 2)?,
        &vm.transpose(1, 2)?,
        s,
        false,
    )?;
    let contiguous = attention(
        &qm.transpose(1, 2)?.contiguous()?,
        &km.transpose(1, 2)?.contiguous()?,
        &vm.transpose(1, 2)?.contiguous()?,
        s,
        false,
    )?;
    println!("  sdpa strided vs cpu: {:.2e}", rel(&strided, &reference)?);
    println!(
        "  sdpa contiguous vs cpu: {:.2e}",
        rel(&contiguous, &reference)?
    );

    // QMatMul input with a start offset.
    let w = q4(64, 256, &mut rng, dev)?;
    let lin = Linear::Quant(QMatMul::from_qtensor(w)?, None);
    let x = randn(&[3, 16, 256], 1.0, &mut rng, dev)?;
    let view = x.narrow(0, 1, 1)?;
    let own = view.force_contiguous()?;
    let a = lin.forward(&view)?;
    let b = lin.forward(&own)?;
    println!(
        "  qmatmul offset view vs copy: {:.2e} (view offset {})",
        rel(&a, &b)?,
        view.layout().start_offset()
    );
    // Dense too.
    let wd = randn(&[64, 256], 0.1, &mut rng, dev)?;
    let lind = Linear::dense(wd, None)?;
    println!(
        "  dense offset view vs copy: {:.2e}",
        rel(&lind.forward(&view)?, &lind.forward(&own)?)?
    );
    // M == 1 (mat-vec path) with offset.
    let v1 = x.narrow(1, 5, 1)?.narrow(0, 2, 1)?;
    let o1 = lin.forward(&v1.force_contiguous()?)?;
    println!(
        "  qmatmul mv offset view vs copy: {:.2e}",
        rel(&lin.forward(&v1.contiguous()?)?, &o1)?
    );
    // Fused kernels (ops on Metal) vs the same ops on the CPU (candle).
    for dt in [DType::F32, DType::F16] {
        let tol = if dt == DType::F32 { 1e-5 } else { 2e-3 };
        let x = randn(&[1, 37, 256], 1.0, &mut rng, &cpu)?.to_dtype(dt)?;
        let y = randn(&[1, 37, 256], 1.0, &mut rng, &cpu)?.to_dtype(dt)?;
        let a6 = randn(&[6, 256], 1.0, &mut rng, &cpu)?.to_dtype(dt)?;
        let (xm, ym, am) = (x.to_device(dev)?, y.to_device(dev)?, a6.to_device(dev)?);
        let r = |a: Tensor, b: Tensor| -> Result<f32> { rel(&a, &b) };
        let e = r(
            ops::modulate(&xm, &am.get(1)?, &am.get(4)?, 1e-5)?,
            ops::modulate(&x, &a6.get(1)?, &a6.get(4)?, 1e-5)?,
        )?;
        let g = r(
            ops::gated_residual(&xm, &am.get(2)?, &ym)?,
            ops::gated_residual(&x, &a6.get(2)?, &y)?,
        )?;
        let gu = randn(&[1, 37, 512], 1.0, &mut rng, &cpu)?.to_dtype(dt)?;
        let s = r(ops::swiglu(&gu.to_device(dev)?)?, ops::swiglu(&gu)?)?;
        let o = randn(&[1, 2, 37, 128], 1.0, &mut rng, &cpu)?.to_dtype(dt)?;
        let gg = x.clone();
        let gh = r(
            ops::gate_heads(&o.to_device(dev)?, &gg.to_device(dev)?)?,
            ops::gate_heads(&o, &gg)?,
        )?;
        let q = randn(&[1, 37, 2, 128], 1.0, &mut rng, &cpu)?.to_dtype(dt)?;
        let al = randn(&[128], 1.0, &mut rng, &cpu)?.to_dtype(dt)?;
        let n = r(
            ops::rms_norm(&q.to_device(dev)?, &al.to_device(dev)?, 1e-5)?,
            ops::rms_norm(&q, &al, 1e-5)?,
        )?;
        println!(
            "  fused {dt:?}: modulate {e:.1e} gated {g:.1e} swiglu {s:.1e} gate_heads {gh:.1e} rms {n:.1e}"
        );
        assert!(
            e.max(g).max(s).max(gh).max(n) < tol,
            "fused kernel mismatch"
        );
    }
    #[cfg(feature = "metal")]
    {
        let bytes = q4_bytes(64, 256, &mut rng);
        let qt = QTensor::new(
            QStorage::from_data(Cow::Borrowed(&bytes), &cpu, GgmlDType::Q4_0)?,
            (64, 256),
        )?;
        let reference = qt.dequantize(&cpu)?;
        let raw = Tensor::from_vec(bytes.clone(), bytes.len(), dev)?;
        let un = semantic_image_local::dit::metal::unpack_q4_0(&raw, 64, 256)?;
        println!(
            "  unpack q4_0 -> f16 vs dequantize: {:.1e}",
            rel(&un, &reference)?
        );
    }
    Ok(())
}

/// The LoRA side path's parts at rank 32 over `m` tokens, f16 (per projection shape).
fn lora(dev: &Device, m: usize) -> Result<()> {
    let mut rng = Rng(7);
    let r = 32;
    println!("LoRA side path, M = {m}, rank {r}");
    for (name, n, k) in [
        ("6144 -> 6144", 6144, 6144),
        ("6144 -> 1536", 1536, 6144),
        ("6144 -> 16384", 16384, 6144),
        ("16384 -> 6144", 6144, 16384),
    ] {
        let x = randn(&[1, m, k], 1.0, &mut rng, dev)?;
        let x16 = x.to_dtype(DType::F16)?;
        let a = randn(&[r, k], 0.01, &mut rng, dev)?.to_dtype(DType::F16)?;
        let at = a.t()?.contiguous()?;
        let b = randn(&[n, r], 0.01, &mut rng, dev)?.to_dtype(DType::F16)?;
        let bt = b.t()?.contiguous()?;
        let u = x16.broadcast_matmul(&a.t()?)?;
        let y = randn(&[1, m, n], 1.0, &mut rng, dev)?.to_dtype(DType::F16)?;
        let ms = |t: f64| t * 1e3;
        let t_cast = time(dev, 5, || Ok(x.to_dtype(DType::F16)?))?;
        let t_down = time(dev, 5, || Ok(x16.broadcast_matmul(&a.t()?)?))?;
        let t_down_c = time(dev, 5, || Ok(x16.broadcast_matmul(&at)?))?;
        let t_down_2d = time(dev, 5, || Ok(x16.reshape((m, k))?.matmul(&at)?))?;
        let t_up = time(dev, 5, || Ok(u.broadcast_matmul(&b.t()?)?))?;
        let t_up_c = time(dev, 5, || Ok(u.broadcast_matmul(&bt)?))?;
        let t_add = time(dev, 5, || Ok((&y + &y)?))?;
        println!(
            "  {name:<14} cast {:6.2}  down(A^T view) {:6.2}  down(A^T contig) {:6.2}  down 2d {:6.2}  up(B^T view) {:6.2}  up(B^T contig) {:6.2}  add {:6.2} ms",
            ms(t_cast),
            ms(t_down),
            ms(t_down_c),
            ms(t_down_2d),
            ms(t_up),
            ms(t_up_c),
            ms(t_add)
        );
    }
    Ok(())
}

/// The slab MLP's gate/up side path ops for one pass of `t` tokens (4 slabs of 4096).
fn lora_mlp(dev: &Device, t: usize) -> Result<()> {
    let mut rng = Rng(9);
    let (r, k, h, s) = (32, 6144, 16384, 4096);
    let f16 = DType::F16;
    let xc = randn(&[t, k], 1.0, &mut rng, dev)?.to_dtype(f16)?;
    let a = randn(&[r, k], 0.01, &mut rng, dev)?.to_dtype(f16)?;
    let b = randn(&[h, r], 0.01, &mut rng, dev)?.to_dtype(f16)?;
    let gu = randn(&[t, 2 * s], 1.0, &mut rng, dev)?.to_dtype(f16)?;
    let u = xc.broadcast_matmul(&a.t()?)?;
    let ms = |x: f64| x * 1e3;
    let t_down = time(dev, 5, || Ok(xc.broadcast_matmul(&a.t()?)?))?;
    let t_up = time(dev, 5, || Ok(u.broadcast_matmul(&b.narrow(0, s, s)?.t()?)?))?;
    let d = u.broadcast_matmul(&b.narrow(0, s, s)?.t()?)?;
    let t_narrow_add = time(dev, 5, || Ok((gu.narrow(1, 0, s)? + &d)?))?;
    let half = (gu.narrow(1, 0, s)? + &d)?;
    let t_cat = time(dev, 5, || Ok(Tensor::cat(&[&half, &half], 1)?))?;
    let t_swiglu = time(dev, 5, || ops::swiglu(&gu))?;
    let cat = Tensor::cat(&[&half, &half], 1)?;
    let t_swiglu_cat = time(dev, 5, || ops::swiglu(&cat))?;
    println!(
        "lora mlp t={t}: down {:.2}  up(slab) {:.2}  narrow+add {:.2}  cat {:.2}  swiglu {:.2}  swiglu(cat) {:.2} ms; cat contiguous {}",
        ms(t_down),
        ms(t_up),
        ms(t_narrow_add),
        ms(t_cat),
        ms(t_swiglu),
        ms(t_swiglu_cat),
        cat.is_contiguous()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dev = match args.get(1).map(String::as_str) {
        Some("cpu") => Device::Cpu,
        _ => Device::new_metal(0)?,
    };
    let what = args.get(2).map(String::as_str).unwrap_or("all");
    let txt: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(256);
    let side: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let l = txt + side * side;
    let all = what == "all";
    if all || what == "check" {
        println!("correctness:");
        check(&dev)?;
    }
    if all || what == "matmul" || what == "dense" {
        println!("matmul:");
        matmul(&dev, l, what == "dense" || all)?;
    }
    if all || what == "sdpa" {
        println!("sdpa:");
        sdpa(&dev, l)?;
    }
    if all || what == "ops" {
        println!("elementwise:");
        elementwise(&dev, l, txt, side)?;
    }
    if what == "lora" {
        lora(&dev, l)?;
        lora_mlp(&dev, 2304)?;
    }
    if all || what == "block" || what == "block32" {
        block(&dev, txt, side, DType::F32)?;
    }
    if all || what == "block" || what == "block16" {
        block(&dev, txt, side, DType::F16)?;
    }
    Ok(())
}
