//! ANE feasibility spike (see `ANE_SPIKE.md`): build a Core ML ML Program for one fp16 GEMM
//! `y[M, N] = x[M, K] · W[N, K]ᵀ` at runtime, without coremltools, then compile, load and time
//! it with `MLComputeUnits::CPUAndNeuralEngine`.
//!
//! The `.mlpackage` (protobuf spec + MIL weight blob) is written by hand-rolled code below, so
//! there is no C/C++ or Python anywhere. Weights are synthetic; this never touches real models.
//!
//! Modes (`--mode`):
//! - `linear`  (default) const fp16 weight, MIL `linear` on `[M, K]`.
//! - `conv`    const fp16 weight as a 1×1 `conv` on `[1, K, 1, M]` (Apple's ANE-preferred layout).
//! - `dynamic` weight passed as a second fp16 *input* `[N, K]` to `matmul` (no resident copy).
//! - `q4`      const int4 weight + fp16 per-32 block scale via `constexpr_blockwise_shift_scale`
//!   (the exact Q4_0 dequant `d·(q−8)`, held as `d·q'` with `q' = q−8 ∈ [−8, 7]`).
//!
//! Usage: `cargo run --release --example ane_gemm --features ane[,metal] -- [options]`
//!   --mode linear|conv|dynamic|q4   --m 512,1024,2048   --k 6144 --n 16384
//!   --units ane|gpu|all|cpu   --iters 10   --out DIR   --emit-only   --plan
//!   --gpu-load   (with `metal`: also time a candle f16 GEMM alone and concurrently with the ANE)
//!
//! `--emit-only` writes the packages and exits; it works on any OS.

#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use std::path::{Path, PathBuf};
use std::time::Instant;

use half::f16;

// ---------------------------------------------------------------------------------------------
// Options

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Linear,
    Conv,
    Dynamic,
    Q4,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
struct Opts {
    mode: Mode,
    ms: Vec<usize>,
    k: usize,
    n: usize,
    units: String,
    iters: usize,
    out: PathBuf,
    emit_only: bool,
    plan: bool,
    gpu_load: bool,
    gpu_m: usize,
}

fn parse_opts() -> Opts {
    let mut o = Opts {
        mode: Mode::Linear,
        ms: vec![512, 1024, 2048],
        k: 6144,
        n: 16384,
        units: "ane".into(),
        iters: 10,
        out: std::env::temp_dir().join("ane_gemm"),
        emit_only: false,
        plan: false,
        gpu_load: false,
        gpu_m: 1024,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--mode" => {
                o.mode = match val().as_str() {
                    "linear" => Mode::Linear,
                    "conv" => Mode::Conv,
                    "dynamic" => Mode::Dynamic,
                    "q4" => Mode::Q4,
                    m => panic!("unknown mode {m}"),
                }
            }
            "--m" => o.ms = val().split(',').map(|s| s.parse().unwrap()).collect(),
            "--k" => o.k = val().parse().unwrap(),
            "--n" => o.n = val().parse().unwrap(),
            "--units" => o.units = val(),
            "--iters" => o.iters = val().parse().unwrap(),
            "--out" => o.out = val().into(),
            "--gpu-m" => o.gpu_m = val().parse().unwrap(),
            "--emit-only" => o.emit_only = true,
            "--plan" => o.plan = true,
            "--gpu-load" => o.gpu_load = true,
            "-h" | "--help" => {
                println!("see the doc comment at the top of examples/ane_gemm.rs");
                std::process::exit(0);
            }
            _ => panic!("unknown argument {a}"),
        }
    }
    assert!(o.k % 32 == 0, "--k must be a multiple of 32");
    o
}

// ---------------------------------------------------------------------------------------------
// Synthetic data

/// xorshift64*; uniform in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
        (v as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// The weight of one projection. `W[j, k]` is output-major like GGUF.
enum Weight {
    F16(Vec<f16>),
    /// `q[j*K + k] ∈ [-8, 7]`, `d[j*K/32 + k/32]`.
    Q4 {
        q: Vec<i8>,
        d: Vec<f16>,
    },
}

impl Weight {
    fn synth(mode: Mode, n: usize, k: usize) -> Self {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        match mode {
            // U(-a, a) with std ≈ 0.02, a typical DiT weight scale.
            Mode::Q4 => Weight::Q4 {
                q: (0..n * k)
                    .map(|_| ((r.next() + 1.0) * 8.0).floor().clamp(0.0, 15.0) as i8 - 8)
                    .collect(),
                d: (0..n * k / 32)
                    .map(|_| f16::from_f32(0.004 + 0.002 * r.next()))
                    .collect(),
            },
            _ => Weight::F16(
                (0..n * k)
                    .map(|_| f16::from_f32(0.035 * r.next()))
                    .collect(),
            ),
        }
    }

    fn get(&self, j: usize, kk: usize, k: usize) -> f64 {
        match self {
            Weight::F16(w) => w[j * k + kk].to_f64(),
            Weight::Q4 { q, d } => d[(j * k + kk) / 32].to_f64() * q[j * k + kk] as f64,
        }
    }
}

fn synth_x(m: usize, k: usize) -> Vec<f16> {
    let mut r = Rng(0x1234_5678_9abc_def1);
    // std ≈ 1, like a normalized/modulated activation.
    (0..m * k).map(|_| f16::from_f32(1.7 * r.next())).collect()
}

// ---------------------------------------------------------------------------------------------
// Minimal protobuf writer (proto3 wire format), enough for Model.proto / MIL.proto.

#[derive(Default)]
struct Pb(Vec<u8>);

impl Pb {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn key(&mut self, field: u32, wire: u8) {
        self.varint(((field as u64) << 3) | wire as u64);
    }
    fn uint(&mut self, field: u32, v: u64) -> &mut Self {
        self.key(field, 0);
        self.varint(v);
        self
    }
    fn bytes(&mut self, field: u32, b: &[u8]) -> &mut Self {
        self.key(field, 2);
        self.varint(b.len() as u64);
        self.0.extend_from_slice(b);
        self
    }
    fn str(&mut self, field: u32, s: &str) -> &mut Self {
        self.bytes(field, s.as_bytes())
    }
    fn msg(&mut self, field: u32, m: Pb) -> &mut Self {
        self.bytes(field, &m.0)
    }
    /// Packed repeated varints (int32/int64/bool; negative ints as 10-byte two's complement).
    fn packed(&mut self, field: u32, vs: &[i64]) -> &mut Self {
        let mut p = Pb::default();
        for &v in vs {
            p.varint(v as u64);
        }
        self.bytes(field, &p.0)
    }
    /// One entry of a `map<string, M>`.
    fn map_entry(&mut self, field: u32, k: &str, v: Pb) -> &mut Self {
        let mut e = Pb::default();
        e.str(1, k).msg(2, v);
        self.msg(field, e)
    }
    fn take(&mut self) -> Pb {
        std::mem::take(self)
    }
}

// MIL DataType enum values (MIL.proto).
const DT_BOOL: u64 = 1;
const DT_STRING: u64 = 2;
const DT_F16: u64 = 10;
const DT_INT32: u64 = 23;
const DT_INT4: u64 = 25;

/// `ValueType { tensorType: TensorType { dataType, rank, dimensions } }`.
fn tensor_type(dt: u64, shape: &[usize]) -> Pb {
    let mut t = Pb::default();
    t.uint(1, dt).uint(2, shape.len() as u64);
    for &d in shape {
        let mut c = Pb::default();
        c.uint(1, d as u64);
        let mut dim = Pb::default();
        dim.msg(1, c);
        t.msg(3, dim);
    }
    let mut vt = Pb::default();
    vt.msg(1, t);
    vt
}

fn named(name: &str, dt: u64, shape: &[usize]) -> Pb {
    let mut p = Pb::default();
    p.str(1, name).msg(2, tensor_type(dt, shape));
    p
}

/// An immediate tensor `Value`. `tv` is the TensorValue payload (oneof field + message).
fn immediate(dt: u64, shape: &[usize], tv_field: u32, tv_inner: Pb) -> Pb {
    let mut tv = Pb::default();
    tv.msg(tv_field, tv_inner);
    let mut imm = Pb::default();
    imm.msg(1, tv);
    let mut v = Pb::default();
    v.msg(2, tensor_type(dt, shape)).msg(3, imm);
    v
}

fn imm_ints(vals: &[i64], shape: &[usize]) -> Pb {
    let mut r = Pb::default();
    r.packed(1, vals);
    immediate(DT_INT32, shape, 2, r)
}

fn imm_bool(b: bool) -> Pb {
    let mut r = Pb::default();
    r.packed(1, &[b as i64]);
    immediate(DT_BOOL, &[], 3, r)
}

fn imm_string(s: &str) -> Pb {
    let mut r = Pb::default();
    r.str(1, s);
    immediate(DT_STRING, &[], 4, r)
}

fn blob_value(dt: u64, shape: &[usize], offset: u64) -> Pb {
    let mut b = Pb::default();
    b.str(1, "@model_path/weights/weight.bin").uint(2, offset);
    let mut v = Pb::default();
    v.msg(2, tensor_type(dt, shape)).msg(5, b);
    v
}

/// A `const` op producing `name` with value `val`.
fn const_op(name: &str, dt: u64, shape: &[usize], val: Pb) -> Pb {
    let mut op = Pb::default();
    op.str(1, "const")
        .msg(3, named(name, dt, shape))
        .map_entry(5, "name", imm_string(name))
        .map_entry(5, "val", val);
    op
}

/// An op whose inputs all bind to named values.
fn op(ty: &str, name: &str, inputs: &[(&str, &str)], out: Pb) -> Pb {
    let mut o = Pb::default();
    o.str(1, ty);
    for (param, var) in inputs {
        let mut binding = Pb::default();
        binding.str(1, var);
        let mut arg = Pb::default();
        arg.msg(1, binding);
        o.map_entry(2, param, arg);
    }
    o.msg(3, out).map_entry(5, "name", imm_string(name));
    o
}

// ---------------------------------------------------------------------------------------------
// MIL weight blob file (MILBlob storage format v2).

const BLOB_F16: u32 = 1;
const BLOB_INT4: u32 = 8;

#[derive(Default)]
struct BlobFile {
    buf: Vec<u8>,
    count: u32,
}

impl BlobFile {
    fn new() -> Self {
        Self {
            buf: vec![0; 64],
            count: 0,
        }
    }
    /// Appends one blob; returns the offset of its metadata (what `BlobFileValue.offset` holds).
    fn add(&mut self, dtype: u32, data: &[u8]) -> u64 {
        let meta = self.buf.len() as u64;
        let data_off = meta + 64;
        let mut m = Vec::with_capacity(64);
        m.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        m.extend_from_slice(&dtype.to_le_bytes());
        m.extend_from_slice(&(data.len() as u64).to_le_bytes());
        m.extend_from_slice(&data_off.to_le_bytes());
        m.resize(64, 0); // padding_size_in_bits = 0, reserved.
        self.buf.extend_from_slice(&m);
        self.buf.extend_from_slice(data);
        let pad = (64 - self.buf.len() % 64) % 64;
        self.buf.resize(self.buf.len() + pad, 0);
        self.count += 1;
        meta
    }
    fn finish(mut self) -> Vec<u8> {
        self.buf[0..4].copy_from_slice(&self.count.to_le_bytes());
        self.buf[4..8].copy_from_slice(&2u32.to_le_bytes());
        self.buf
    }
}

fn f16_bytes(v: &[f16]) -> &[u8] {
    // SAFETY: f16 is a plain 2-byte value.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 2) }
}

/// Sub-byte MIL blobs pack element `i` into bits `(i % 2) * 4` of byte `i / 2` (low nibble first).
fn pack_int4(q: &[i8]) -> Vec<u8> {
    q.chunks(2)
        .map(|p| (p[0] as u8 & 0xf) | ((p.get(1).copied().unwrap_or(0) as u8 & 0xf) << 4))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Model spec

struct Built {
    model: Vec<u8>,
    weights: Vec<u8>,
    /// Input feature names and shapes, in order.
    inputs: Vec<(&'static str, Vec<usize>)>,
    output: Vec<usize>,
}

fn feature(name: &str, shape: &[usize]) -> Pb {
    let mut arr = Pb::default();
    arr.packed(1, &shape.iter().map(|&d| d as i64).collect::<Vec<_>>())
        .uint(2, 65552); // FLOAT16
    let mut ft = Pb::default();
    ft.msg(5, arr);
    let mut fd = Pb::default();
    fd.str(1, name).msg(3, ft);
    fd
}

fn build(mode: Mode, m: usize, k: usize, n: usize, w: &Weight) -> Built {
    let mut blob = BlobFile::new();
    let mut ops: Vec<Pb> = Vec::new();
    let (x_shape, y_shape) = match mode {
        Mode::Conv => (vec![1, k, 1, m], vec![1, n, 1, m]),
        _ => (vec![m, k], vec![m, n]),
    };
    let mut inputs = vec![("x", x_shape.clone())];
    match (mode, w) {
        (Mode::Linear, Weight::F16(wv)) => {
            let off = blob.add(BLOB_F16, f16_bytes(wv));
            ops.push(const_op(
                "W",
                DT_F16,
                &[n, k],
                blob_value(DT_F16, &[n, k], off),
            ));
            ops.push(op(
                "linear",
                "y",
                &[("x", "x"), ("weight", "W")],
                named("y", DT_F16, &y_shape),
            ));
        }
        (Mode::Conv, Weight::F16(wv)) => {
            let off = blob.add(BLOB_F16, f16_bytes(wv));
            ops.push(const_op(
                "W",
                DT_F16,
                &[n, k, 1, 1],
                blob_value(DT_F16, &[n, k, 1, 1], off),
            ));
            ops.push(const_op("strides", DT_INT32, &[2], imm_ints(&[1, 1], &[2])));
            ops.push(const_op(
                "pad",
                DT_INT32,
                &[4],
                imm_ints(&[0, 0, 0, 0], &[4]),
            ));
            ops.push(const_op(
                "dilations",
                DT_INT32,
                &[2],
                imm_ints(&[1, 1], &[2]),
            ));
            ops.push(const_op("groups", DT_INT32, &[], imm_ints(&[1], &[])));
            ops.push(const_op("pad_type", DT_STRING, &[], imm_string("valid")));
            ops.push(op(
                "conv",
                "y",
                &[
                    ("x", "x"),
                    ("weight", "W"),
                    ("strides", "strides"),
                    ("pad", "pad"),
                    ("pad_type", "pad_type"),
                    ("dilations", "dilations"),
                    ("groups", "groups"),
                ],
                named("y", DT_F16, &y_shape),
            ));
        }
        (Mode::Dynamic, _) => {
            inputs.push(("w", vec![n, k]));
            ops.push(const_op("tx", DT_BOOL, &[], imm_bool(false)));
            ops.push(const_op("ty", DT_BOOL, &[], imm_bool(true)));
            ops.push(op(
                "matmul",
                "y",
                &[
                    ("x", "x"),
                    ("y", "w"),
                    ("transpose_x", "tx"),
                    ("transpose_y", "ty"),
                ],
                named("y", DT_F16, &y_shape),
            ));
        }
        (Mode::Q4, Weight::Q4 { q, d }) => {
            let qo = blob.add(BLOB_INT4, &pack_int4(q));
            let so = blob.add(BLOB_F16, f16_bytes(d));
            ops.push(const_op(
                "Wq",
                DT_INT4,
                &[n, k],
                blob_value(DT_INT4, &[n, k], qo),
            ));
            ops.push(const_op(
                "Ws",
                DT_F16,
                &[n, k / 32],
                blob_value(DT_F16, &[n, k / 32], so),
            ));
            ops.push(op(
                "constexpr_blockwise_shift_scale",
                "W",
                &[("data", "Wq"), ("scale", "Ws")],
                named("W", DT_F16, &[n, k]),
            ));
            ops.push(op(
                "linear",
                "y",
                &[("x", "x"), ("weight", "W")],
                named("y", DT_F16, &y_shape),
            ));
        }
        _ => unreachable!("weight kind does not match mode"),
    }

    // Program { version: 1, functions: { main: Function { inputs, opset, block_specializations } } }
    const OPSET: &str = "CoreML8"; // iOS 18 / macOS 15 opset (blockwise int4 needs it).
    let mut block = Pb::default();
    block.str(2, "y");
    for o in ops {
        block.msg(3, o);
    }
    let mut func = Pb::default();
    for (name, shape) in &inputs {
        func.msg(1, named(name, DT_F16, shape));
    }
    func.str(2, OPSET).map_entry(3, OPSET, block.take());
    let mut program = Pb::default();
    program.uint(1, 1).map_entry(2, "main", func);

    let mut desc = Pb::default();
    for (name, shape) in &inputs {
        desc.msg(1, feature(name, shape));
    }
    desc.msg(10, feature("y", &y_shape));

    let mut model = Pb::default();
    model.uint(1, 9).msg(2, desc).msg(502, program); // specificationVersion 9 = iOS 18 / macOS 15
    Built {
        model: model.0,
        weights: blob.finish(),
        inputs,
        output: y_shape,
    }
}

/// Writes `<dir>/<name>.mlpackage` and returns its path.
fn write_package(dir: &Path, name: &str, b: &Built) -> std::io::Result<PathBuf> {
    let pkg = dir.join(format!("{name}.mlpackage"));
    let _ = std::fs::remove_dir_all(&pkg);
    let data = pkg.join("Data/com.apple.CoreML");
    std::fs::create_dir_all(data.join("weights"))?;
    std::fs::write(data.join("model.mlmodel"), &b.model)?;
    std::fs::write(data.join("weights/weight.bin"), &b.weights)?;
    let (mid, wid) = (
        "6A0B3B9E-9C3E-4C51-9F1D-1F6A2D3C4B5A",
        "0E2C7D1A-5B4F-4E8A-A2C3-7D9E1F2A3B4C",
    );
    let manifest = format!(
        r#"{{
  "fileFormatVersion": "1.0.0",
  "itemInfoEntries": {{
    "{mid}": {{ "author": "com.apple.CoreML", "description": "CoreML Model Specification", "name": "model.mlmodel", "path": "com.apple.CoreML/model.mlmodel" }},
    "{wid}": {{ "author": "com.apple.CoreML", "description": "CoreML Model Weights", "name": "weights", "path": "com.apple.CoreML/weights" }}
  }},
  "rootModelIdentifier": "{mid}"
}}
"#
    );
    std::fs::write(pkg.join("Manifest.json"), manifest)?;
    Ok(pkg)
}

// ---------------------------------------------------------------------------------------------
// Accuracy: sampled outputs against an f64 reference over the same fp16 inputs.

struct Acc {
    rel_l2: f64,
    max_abs: f64,
    /// The same metrics if the exact result were only rounded to f16 (the GPU path's output
    /// precision): the floor any f16-output GEMM has.
    rel_l2_f16_floor: f64,
}

fn check(
    x: &[f16],
    w: &Weight,
    m: usize,
    k: usize,
    n: usize,
    get_y: impl Fn(usize, usize) -> f32,
) -> Acc {
    let mut r = Rng(42);
    let (mut se, mut sr, mut sf, mut max_abs) = (0f64, 0f64, 0f64, 0f64);
    for _ in 0..512 {
        let i = (((r.next() + 1.0) * 0.5 * m as f32) as usize).min(m - 1);
        let j = (((r.next() + 1.0) * 0.5 * n as f32) as usize).min(n - 1);
        let exact: f64 = (0..k)
            .map(|kk| x[i * k + kk].to_f64() * w.get(j, kk, k))
            .sum();
        let got = get_y(i, j) as f64;
        let e = got - exact;
        se += e * e;
        sr += exact * exact;
        let ef = f16::from_f64(exact).to_f64() - exact;
        sf += ef * ef;
        max_abs = max_abs.max(e.abs());
    }
    Acc {
        rel_l2: (se / sr).sqrt(),
        max_abs,
        rel_l2_f16_floor: (sf / sr).sqrt(),
    }
}

// ---------------------------------------------------------------------------------------------

fn main() {
    let o = parse_opts();
    std::fs::create_dir_all(&o.out).expect("create --out dir");
    println!(
        "ane_gemm: mode={:?} K={} N={} M={:?} units={}",
        o.mode, o.k, o.n, o.ms, o.units
    );
    let t = Instant::now();
    let w = Weight::synth(o.mode, o.n, o.k);
    println!("synth weights: {:.1} s", t.elapsed().as_secs_f64());
    for &m in &o.ms {
        let t = Instant::now();
        let built = build(o.mode, m, o.k, o.n, &w);
        let name = format!("gemm_{:?}_m{m}_k{}_n{}", o.mode, o.k, o.n).to_lowercase();
        let pkg = write_package(&o.out, &name, &built).expect("write package");
        println!(
            "[M={m}] wrote {} (spec {} B, weights {:.1} MiB) in {:.2} s",
            pkg.display(),
            built.model.len(),
            built.weights.len() as f64 / (1 << 20) as f64,
            t.elapsed().as_secs_f64()
        );
        if o.emit_only {
            continue;
        }
        #[cfg(target_os = "macos")]
        mac::run(&o, m, &pkg, &built, &w);
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (&pkg, &built, &w);
            println!("  (not macOS: Core ML compile/run skipped; use --emit-only)");
        }
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::*;
    use objc2::AllocAnyThread;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_core_ml::{
        MLComputePlan, MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider,
        MLFeatureValue, MLModel, MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
    };
    use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

    fn err(e: Retained<NSError>) -> String {
        e.localizedDescription().to_string()
    }

    fn units(s: &str) -> MLComputeUnits {
        match s {
            "ane" => MLComputeUnits::CPUAndNeuralEngine,
            "gpu" => MLComputeUnits::CPUAndGPU,
            "cpu" => MLComputeUnits::CPUOnly,
            "all" => MLComputeUnits::All,
            u => panic!("unknown units {u}"),
        }
    }

    /// An fp16 multi-array of `shape`, filled from row-major `data` (honouring Core ML's strides).
    fn array(shape: &[usize], fill: impl Fn(usize) -> f16) -> Retained<MLMultiArray> {
        let dims: Vec<Retained<NSNumber>> = shape
            .iter()
            .map(|&d| NSNumber::new_isize(d as isize))
            .collect();
        let shape_ns = NSArray::from_retained_slice(&dims);
        let a = unsafe {
            MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &shape_ns,
                MLMultiArrayDataType::Float16,
            )
        }
        .unwrap_or_else(|e| panic!("MLMultiArray: {}", err(e)));
        let strides: Vec<usize> = unsafe { a.strides() }
            .iter()
            .map(|s| s.as_isize() as usize)
            .collect();
        #[allow(deprecated)]
        let p = unsafe { a.dataPointer() }.as_ptr().cast::<f16>();
        // Walk the logical row-major index space; the last dim is contiguous in practice.
        let last = *shape.last().unwrap();
        let rows: usize = shape[..shape.len() - 1].iter().product();
        for r in 0..rows {
            let (mut rem, mut base) = (r, 0usize);
            for d in (0..shape.len() - 1).rev() {
                base += (rem % shape[d]) * strides[d];
                rem /= shape[d];
            }
            for c in 0..last {
                unsafe { *p.add(base + c * strides[shape.len() - 1]) = fill(r * last + c) };
            }
        }
        a
    }

    pub fn run(o: &Opts, m: usize, pkg: &Path, built: &Built, w: &Weight) {
        let (k, n) = (o.k, o.n);
        let url = NSURL::fileURLWithPath(&NSString::from_str(pkg.to_str().unwrap()));
        let t = Instant::now();
        #[allow(deprecated)] // the sync variant is fine for a spike
        let compiled = match unsafe { MLModel::compileModelAtURL_error(&url) } {
            Ok(c) => c,
            Err(e) => return println!("  compile FAILED: {}", err(e)),
        };
        println!("  compileModelAtURL: {:.2} s", t.elapsed().as_secs_f64());

        let cfg = unsafe { MLModelConfiguration::new() };
        unsafe { cfg.setComputeUnits(units(&o.units)) };
        if o.plan {
            print_plan(&compiled, &cfg);
        }
        let t = Instant::now();
        let model =
            match unsafe { MLModel::modelWithContentsOfURL_configuration_error(&compiled, &cfg) } {
                Ok(m) => m,
                Err(e) => return println!("  load FAILED: {}", err(e)),
            };
        println!(
            "  load (incl. ANE specialization on first use): {:.2} s",
            t.elapsed().as_secs_f64()
        );

        // Inputs.
        let x = synth_x(m, k);
        let mut names: Vec<Retained<NSString>> = Vec::new();
        let mut values: Vec<Retained<MLFeatureValue>> = Vec::new();
        for (name, shape) in &built.inputs {
            let arr = match (*name, o.mode) {
                // [1, K, 1, M]: element (kk, i) at kk*M + i.
                ("x", Mode::Conv) => array(shape, |idx| x[(idx % m) * k + idx / m]),
                ("x", _) => array(shape, |idx| x[idx]),
                ("w", _) => match w {
                    Weight::F16(wv) => array(shape, |idx| wv[idx]),
                    Weight::Q4 { .. } => unreachable!(),
                },
                _ => unreachable!(),
            };
            names.push(NSString::from_str(name));
            values.push(unsafe { MLFeatureValue::featureValueWithMultiArray(&arr) });
        }
        let keys: Vec<&NSString> = names.iter().map(|s| &**s).collect();
        let objs: Vec<&AnyObject> = values.iter().map(|v| -> &AnyObject { v }).collect();
        let dict = NSDictionary::<NSString, AnyObject>::from_slices(&keys, &objs);
        let provider = unsafe {
            MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
        }
        .unwrap_or_else(|e| panic!("provider: {}", err(e)));
        let provider = ProtocolObject::<dyn MLFeatureProvider>::from_ref(&*provider);

        let predict = || unsafe { model.predictionFromFeatures_error(provider) };
        // Warm-up (first prediction can include more lazy setup).
        let t = Instant::now();
        let out = match predict() {
            Ok(r) => r,
            Err(e) => return println!("  predict FAILED: {}", err(e)),
        };
        println!("  first predict: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

        // Accuracy on the warm-up output.
        let y = unsafe { out.featureValueForName(&NSString::from_str("y")) }
            .and_then(|v| unsafe { v.multiArrayValue() });
        if let Some(y) = y {
            let strides: Vec<usize> = unsafe { y.strides() }
                .iter()
                .map(|s| s.as_isize() as usize)
                .collect();
            let dt = unsafe { y.dataType() };
            #[allow(deprecated)]
            let p = unsafe { y.dataPointer() }.as_ptr();
            let get = |i: usize, j: usize| -> f32 {
                let off = match o.mode {
                    Mode::Conv => j * strides[1] + i * strides[3],
                    _ => i * strides[0] + j * strides[1],
                };
                unsafe {
                    if dt == MLMultiArrayDataType::Float16 {
                        (*p.cast::<f16>().add(off)).to_f32()
                    } else {
                        *p.cast::<f32>().add(off)
                    }
                }
            };
            let a = check(&x, w, m, k, n, get);
            println!(
                "  accuracy vs f64 (512 samples): rel_l2 {:.3e} (f16-output floor {:.3e}, ratio {:.2}), max_abs {:.3e}; out {:?} strides {:?}",
                a.rel_l2,
                a.rel_l2_f16_floor,
                a.rel_l2 / a.rel_l2_f16_floor,
                a.max_abs,
                built.output,
                strides
            );
        } else {
            println!("  no fp16 multi-array output 'y'");
        }
        drop(out);

        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let mut times = Vec::with_capacity(o.iters);
        for _ in 0..o.iters {
            let t = Instant::now();
            let r = predict();
            times.push(t.elapsed().as_secs_f64());
            drop(r);
        }
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        println!(
            "  ANE alone: median {:.2} ms, min {:.2} ms  →  {:.2} TFLOP/s (median)",
            med * 1e3,
            times[0] * 1e3,
            flops / med / 1e12
        );

        if o.gpu_load {
            gpu_concurrency(o, &predict, flops, med);
        }
    }

    #[cfg(feature = "metal")]
    fn gpu_concurrency<R>(o: &Opts, predict: &dyn Fn() -> R, ane_flops: f64, ane_alone: f64) {
        use candle_core::{DType, Device, Tensor};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let (gm, k, n) = (o.gpu_m, o.k, o.n);
        let gpu_flops = 2.0 * gm as f64 * k as f64 * n as f64;
        let gpu_loop = move |stop: Arc<AtomicBool>, max_secs: f64| -> (usize, f64) {
            let dev = Device::new_metal(0).expect("metal");
            let a = Tensor::randn(0f32, 1., (gm, k), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let b = Tensor::randn(0f32, 0.02, (n, k), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let bt = b.t().unwrap();
            let _ = a.matmul(&bt).unwrap();
            dev.synchronize().unwrap();
            let t = Instant::now();
            let mut it = 0;
            while !stop.load(Ordering::Relaxed) && t.elapsed().as_secs_f64() < max_secs {
                let y = a.matmul(&bt).unwrap();
                dev.synchronize().unwrap();
                drop(y);
                it += 1;
            }
            (it, t.elapsed().as_secs_f64())
        };

        // GPU alone.
        let (it, secs) = gpu_loop(Arc::new(AtomicBool::new(false)), 3.0);
        let gpu_alone = gpu_flops * it as f64 / secs;
        println!(
            "  GPU alone (candle f16 GEMM M={gm}): {:.2} TFLOP/s",
            gpu_alone / 1e12
        );

        // Both. The GPU thread runs until the ANE loop finishes.
        let stop = Arc::new(AtomicBool::new(false));
        let s2 = stop.clone();
        let h = std::thread::spawn(move || gpu_loop(s2, 1e9));
        std::thread::sleep(std::time::Duration::from_millis(300));
        let t = Instant::now();
        let mut n_ane = 0;
        while t.elapsed().as_secs_f64() < 3.0 || n_ane < 3 {
            drop(predict());
            n_ane += 1;
        }
        let ane_secs = t.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let (git, gsecs) = h.join().unwrap();
        let ane_conc = ane_flops * n_ane as f64 / ane_secs;
        let gpu_conc = gpu_flops * git as f64 / gsecs;
        println!(
            "  concurrent: ANE {:.2} TFLOP/s ({:.2}x of alone), GPU {:.2} TFLOP/s (κ = alone/concurrent {:.2}), sum {:.2} vs GPU alone {:.2}",
            ane_conc / 1e12,
            ane_conc / (ane_flops / ane_alone),
            gpu_conc / 1e12,
            gpu_alone / gpu_conc,
            (ane_conc + gpu_conc) / 1e12,
            gpu_alone / 1e12
        );
    }

    #[cfg(not(feature = "metal"))]
    fn gpu_concurrency<R>(_: &Opts, _: &dyn Fn() -> R, _: f64, _: f64) {
        println!("  --gpu-load needs the `metal` feature");
    }

    /// Prints which device Core ML prefers for each MIL op (MLComputePlan, macOS 14.4+).
    fn print_plan(compiled: &NSURL, cfg: &MLModelConfiguration) {
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let block = block2::RcBlock::new(move |plan: *mut MLComputePlan, e: *mut NSError| {
            let mut s = String::new();
            if let Some(plan) = unsafe { plan.as_ref() } {
                let program = unsafe { plan.modelStructure().program() };
                let main = program.and_then(|p| {
                    unsafe { p.functions() }.objectForKey(&NSString::from_str("main"))
                });
                if let Some(main) = main {
                    for op in unsafe { main.block().operations() }.iter() {
                        let name = unsafe { op.operatorName() }.to_string();
                        let dev =
                            unsafe { plan.computeDeviceUsageForMLProgramOperation(&op) }.map(|u| {
                                let pref = unsafe { u.preferredComputeDevice() };
                                let any: &AnyObject = (*pref).as_ref();
                                any.class().name().to_string_lossy().into_owned()
                            });
                        let cost = unsafe { plan.estimatedCostOfMLProgramOperation(&op) }
                            .map(|c| unsafe { c.weight() });
                        s += &format!("    op {name:<34} device {dev:?} cost {cost:?}\n");
                    }
                }
            } else if let Some(e) = unsafe { e.as_ref() } {
                s = format!("    compute plan error: {}\n", e.localizedDescription());
            }
            let _ = tx.send(s);
        });
        unsafe {
            MLComputePlan::loadContentsOfURL_configuration_completionHandler(compiled, cfg, &block)
        };
        match rx.recv_timeout(std::time::Duration::from_secs(120)) {
            Ok(s) => print!("  compute plan:\n{s}"),
            Err(_) => println!("  compute plan: timed out"),
        }
    }
}
