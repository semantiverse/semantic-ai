# ANE spike: run part of the DiT MLP on the Neural Engine, concurrently with the GPU

Status: 1 December 2026. A desk study plus one measured run on the M2 Pro (macOS 27.2.1, synthetic weights): `scripts/ane_spike.sh`, log `~/work/ANE/logs/ane_spike_20261201_151532.log`. The measured numbers are in **Results** at the end. The sections between were written before the run, and where they disagree with Results, Results wins.

## Verdict: no-go for now (deprioritize)

- **The API path works in pure Rust.** All of the following run from Rust alone, with no coremltools, Python, C or C++:
  - We write an ML Program by hand (protobuf + MIL blob), then compile and load it through `objc2-core-ml` with `CPUAndNeuralEngine`.
  - It runs on the ANE: `MLComputePlan` reports `MLNeuralEngineComputeDevice` for the GEMM.
  - Its accuracy is fine: 1.4–1.5× the unavoidable f16-output rounding error, including at K=16384.
- **But public Core ML is slow on the ANE for our shapes, and the design that fits in memory is the slowest one.**
  - Constant fp16 weights: 3.8–3.9 TFLOP/s on the gate/up shape, and only 1.9 on the down shape (K=16384). Constant weights also need 16 GB of extra copies, which can't fit.
  - Weights passed as an input (the only design that fits): **1.65 TFLOP/s on gate/up and 0.97 on down**, so about **1.3 TFLOP/s effective across the MLP**. The gate was ≥3.
  - Exact Q4_0 int4 (`constexpr_blockwise_shift_scale`) is **placed on the CPU**, not the ANE, and loses accuracy there (36× the floor).
- **Expected gain at the measured rates:** ideally `2.63 TFLOP / (5.25 + 1.3)` = 400 ms instead of 500 ms of MLP per block. That saves **≤ ~28 s/image** (~11%) before GPU contention, sync and weight-staging costs. The contention measurement was inconclusive (see Results), so treat 28 s as a ceiling. It costs ~0.6–1.2 GB of transient memory on a 16 GB machine, plus significant engine complexity.
- **Revisit if one of these changes:**
  - (a) int8 dynamic weights (`--mode` to add in P2) reach ≥3 TFLOP/s;
  - (b) a public ObjC/C surface for Core AI appears (Siliconed's path);
  - (c) we accept the private `_ANEClient` API, where the M2 Pro study measured 9 TFLOP/s for a constant-weight MLP.

  Otherwise SPEEDUP_RESEARCH experiments 1 and 3 are the better next steps.

## Q1. How do others reach the ANE, and what can we do from Rust?

| Route | Used by | Usable from pure Rust? |
|---|---|---|
| **Core AI** (new in macOS 27, Swift-only API, `.aimodel`, AOT specialization) | Siliconed (Swift 6, macOS 27+). Its models are "Core AI functions" with fixed shapes, compiled once per Mac in the background. [ENGINE.md](https://github.com/gwenn-ha-dev/Siliconed/blob/main/docs/ENGINE.md) · [WWDC26 Meet Core AI](https://developer.apple.com/videos/play/wwdc2026/324/) | **No.** There are no Objective-C headers, so objc2 can't bind it. It would need a Swift shim, which breaks "pure Rust". Revisit if Apple ships an ObjC/C surface. |
| **Core ML `MLModel`** (public ObjC; still supported on macOS 27 for ML Programs) | coremltools users. Apple keeps Core ML alongside Core AI. | **Yes**, via `objc2-core-ml` 0.3.2. We write the `.mlpackage` ourselves, then call `+[MLModel compileModelAtURL:]` and `modelWithContentsOfURL:configuration:` with `computeUnits = CPUAndNeuralEngine`. `MLComputePlan` reports per-op device placement, so we can detect a silent CPU/GPU fallback. **This is the chosen route.** |
| **Private `AppleNeuralEngine.framework`** (`_ANEClient`, `_ANEInMemoryModel`, …) | ANEForge (used by the [M2 Pro block study](https://github.com/trisanths/ane-llm-prefill/blob/main/results/block_bench.md)), ANE-training hacks | Technically yes (objc2 `msg_send!` on private classes). It has lower dispatch overhead and in-memory compiles. But it is undocumented, breaks across macOS releases, and a failed compile can poison its cache. **Fallback only**, if Core ML overhead turns out to dominate. |
| **MPSGraph** (public ObjC) | – | Yes, but placement onto the ANE is opaque, and in practice it runs on the GPU. Not useful for *additive* throughput. |

**Generating the model at runtime without coremltools is straightforward.** The `.mlpackage` layout is:
- `Manifest.json`
- `Data/com.apple.CoreML/model.mlmodel`: `Model.proto` with `specificationVersion` 9 and `mlProgram` = MIL `Program`
- `Data/com.apple.CoreML/weights/weight.bin`: MILBlob storage v2, i.e. a 64-byte header, then per blob 64-byte metadata (sentinel `0xDEADBEEF`, dtype, size, offset) and 64-aligned data

The protobuf subset we need is ~60 lines of hand-written wire encoding (`Pb` in the example). `prost` and `protoc` are not needed. The example emits four variants (`--emit-only` works on Linux), all decoded and sanity-checked on Linux:
- `linear`
- 1×1 `conv` in the ANE-preferred `[1, C, 1, S]` layout
- `dynamic` (`matmul` with the weight as an input)
- `q4` (`constexpr_blockwise_shift_scale` with int4 data and fp16 per-32 scales, which is exactly Q4_0's `d·(q−8)`)

**Weight formats and memory:**
- **fp16:** always supported on the ANE. 2 B/weight.
- **int8 (W8A16):** Siliconed and ANEForge dequantize int8 inside the function on the ANE. 1 B/weight plus scales. In Core ML that is `constexpr_affine_dequantize` / `constexpr_blockwise_shift_scale` for const weights. For dynamic weights it is an int8 `MLMultiArray` input (`MLMultiArrayDataType::Int8`) followed by `cast`/`mul` in-graph.
- **int4 blockwise / palettized:**
  - Expressible in MIL (iOS 18 opset).
  - coremltools documents per-block int4 as a *GPU* optimization on Macs; on pre-A17/M4 ANEs we expect Core ML to decompress it to fp16 at load. So it is not a memory win on M2. To be confirmed by `--mode q4` (footprint via `time -l`).
  - Palettization (LUT) is ANE-native, but it means re-quantizing, which changes the weights. That is out, because quality must be preserved.
- **Sharing memory with the GPU:**
  - Constant weights are baked into the compiled ANE program (aned's cache plus its own resident copy). They cannot alias our candle buffers.
  - Dynamic inputs *can* be IOSurface-backed (`MLMultiArray initWithPixelBuffer:shape:` on a `OneComponent16Half` CVPixelBuffer). The same IOSurface can back an `MTLBuffer` that our Q4_0 unpack kernel writes into. That is how "surfaces that both units read" (Siliconed's `SharedWeights`) maps onto public API.
  - Core ML may still repack into ANE layout per call; prototype step P2 measures this.
- **Which subset is realistic:**
  - With resident weights: at most a few blocks. ~1 GB buys about 1–6 blocks out of 28 (depending on whether int4 stays compressed), so roughly 2–15 s/image. Not worth the complexity.
  - With dynamic weights: every block's MLP, at ~0.3–0.6 GB transient (one block's gate/up/down in fp16 = 576 MiB, int8 = 288 MiB + scales; slab it further if needed).

## Q2. Realistic ANE throughput on M2 Pro

- **Peak:** Apple quotes 15.8 TOPS for the M2-generation 16-core ANE. On pre-M4 ANEs, fp16 runs at that rate.
- **Best measured, same chip:** [trisanths block_bench](https://github.com/trisanths/ane-llm-prefill/blob/main/results/block_bench.md) on M2 Pro, via the private ANEForge API with *constant* weights.
  - MLP at d=5120, ff=17408, M=1024: **9.04 TFLOP/s** (60.6 ms).
  - Full block: 7.75 TFLOP/s fp16 and 9.1–9.6 W8A16.
  - That is ~1.55× MLX-on-GPU for the same block.
  - Attention on the ANE was slow (1.38 TFLOP/s), so attention stays on the GPU.
  - Compiles took 7–12 s.
- **Expected through Core ML, constant weights:** some per-call overhead (sub-ms to a few ms; nobody publishes it), so probably 6–9 TFLOP/s at M≥1024.
- **Expected with dynamic weights: unknown, which is the key risk.**
  - The bytes are trivial. A [1024×6144]·[6144×16384] call is 0.21 TFLOP and reads 192 MiB of weights. At 5 TFLOP/s that is ~4.5 GB/s of weight traffic against 200 GB/s.
  - The cost lies elsewhere: the ANE compiler's tiling of a non-constant operand, plus Core ML's per-call input handling and repacking. Siliconed's M1 Pro numbers show this path pays off in practice: ρ (ANE/GPU per-FLOP rate) of 1.04–1.7 with int8 dynamic copies.
  - Planning band: **A = 2–6 TFLOP/s**.
- **Concurrency and contention:**
  - Siliconed measured κ (GPU alone vs GPU beside the ANE) = **1.00 on M1 Pro 16 GB** and 1.24 on M5 Pro.
  - Large-M GEMMs are compute-bound, so bandwidth contention should be small.
  - Shared power/thermal budget is the likelier cost on a Mac mini.
  - The script measures κ directly with a candle f16 GEMM running beside the ANE.
- **Dispatch latency:** unpublished. The prototype's median vs. min and the M=512 point give an upper bound.

## Q3. The split design

**Our numbers** at L = 4,352 tokens and 5.25 TFLOP/s GPU:
- MLP: `2·L·6144·(2·16384 + 16384)` = **2.63 TFLOP/block ≈ 500 ms** of the ~760 ms of GEMM per block.
- Attention projections: 0.82 TFLOP ≈ 156 ms.
- The rest is attention core and elementwise ops.
- Total MLP across the image: ~140 s (28 blocks × 10 steps).

**Ops.** Inside `Mlp::forward_slabs`, the token rows `[0, R)` go to the ANE and `[R, L)` stay on the GPU. The ANE runs one fixed-shape model per row-chunk size (512 or 1024 rows). That model is the *whole MLP*: gate, up, SwiGLU, down. This way only `x` (R×6144 f16) goes in and `y` (R×6144 f16) comes out. Gate and up are separate operands of N=16384 each, which keeps every dim ≤16384 (see R4) and makes SwiGLU elementwise.

**Weights.** Per block, the GPU's Q4_0 unpack writes the dense f16 gate/up/down once into a double-buffered set of IOSurface-backed buffers:
- 2 × 576 MiB, or 2 × 288 MiB if we pass int8 codes + per-32 scales and dequantize in-graph.
- The GPU uses the same slabs for its own rows. This merges with SPEEDUP_RESEARCH experiment 3 (unpack each weight once per block).
- While the GPU runs block *i*, it unpacks block *i+1* into the other buffer.

**Synchronisation, once per block:**
1. GPU: attention, `o`-projection, residual, pre-MLP norm/modulate → `x`.
2. A Metal shared event or `waitUntilCompleted` releases the ANE thread.
3. The ANE thread runs a sync Core ML `prediction` on rows `[0, R)`, writing into `outputBackings` that alias a slice of the GPU's `out` buffer.
4. Meanwhile the GPU computes rows `[R, L)`.
5. Join: the GPU's gated residual waits on the ANE's completion.

The ANE is idle during attention (~1/3 of the block). Later it can also take row-local work: the next block's QKV for its rows, or the `o`-projection. Siliconed splits the GPU's preceding call so that the ANE starts earlier.

**Split ratio.** ANE rows = ⌊L·A/(A+G/κ)⌋, rounded to the model chunk size. Adapt it per step from an EMA of measured times, as Siliconed does with a half-life of two steps. Zero rows is valid, and the GPU-only path stays the fallback.

**Net gain.** The MLP time becomes `W/(A + G/κ)` per block, plus about 2–5 ms of dispatch/sync per block (0.6–1.4 s per image):

| ANE A (TFLOP/s) | κ | MLP ms/block (500 now) | Saved per image (280 blocks) |
|---|---|---|---|
| 2 | 1.25 | 425 | ~20 s |
| 2 | 1.1 | 389 | ~30 s |
| 4 | 1.1 | 300 | ~55 s |
| 6 | 1.0 | 233 | ~75 s |

On ~252 s/image, that is 8–30%. Reaching ≤150 s still needs the other experiments in SPEEDUP_RESEARCH.

**Quality.** The ANE path sees exactly the same f16 weights, the same f16 inputs and f16 intermediates as today's GPU path, which is already f16 for the MLP (`cd = f16`). The only change is the ANE's accumulation order and precision.
- The example compares 512 sampled outputs against an f64 reference and reports `rel_l2` divided by the unavoidable f16-output rounding floor.
- Gate at unit level: ratio ≤ 2 for K=6144 (gate/up) and K=16384 (down).
- Then do the per-block and closed-loop comparisons in SPEEDUP_RESEARCH §"Numerical changes", against both the reference and the current GPU path.

## Risks

1. **R1 (decisive): dynamic-weight GEMM on the ANE is slow, or is placed on CPU/GPU.** `--mode dynamic --plan` shows both. Mitigations:
   - int8 inputs;
   - the 1×1-conv layout;
   - the private-API fallback;
   - or stop.
2. **R2: memory.**
   - Core ML may keep extra copies of inputs (ANE-layout repack) or decompress int4 constants.
   - Transient budget: ~0.6–1.2 GB on top of 8.3–8.5 GB step-loop footprint on a 16 GB machine.
   - Watch swap and memory pressure.
   - Slab the weights per ANE call if needed: more calls, each re-reading `x`.
3. **R3: per-call overhead.** Core ML copies or converts large inputs every `prediction` (192 MiB per weight tensor), which costs ~5–15 ms CPU memcpy or more if repacked. Use IOSurface/CVPixelBuffer-backed inputs and `outputBackings`, and measure.
4. **R4: ANE shape limits.** Dims are capped around 16384 per axis on older ANEs, so fused gate/up (32768) must be split. Shapes are fixed, so models must cover each row-chunk size and L=4,352 needs a tail on the GPU.
5. **R5: contention and thermals.** κ > 1, a shared power budget, and GPU clock drops. Measured by `--gpu-load`; the adaptive split absorbs it.
6. **R6: accuracy.** fp16 accumulation is possible on the ANE, and is worst for the down projection with K=16384. Saturation/denormal behaviour differs from Metal. Unit-gated, then closed-loop.
7. **R7: our hand-written spec.**
   - Field numbers and the MILBlob format are taken from coremltools' `.proto` and `StorageFormat.hpp`.
   - The int4 nibble order is assumed low nibble first.
   - The smoke runs (small shapes, accuracy check) catch errors here.
8. **R8: platform drift.**
   - Core ML is de-emphasized in favour of Core AI.
   - macOS 27 forum reports: multifunction ML Programs fail to load (we avoid multifunction), and concurrent ANE predictions are serialized on iOS 27 (we use one ANE thread).
   - Compile and specialization take seconds per model. Cache `.mlmodelc` by spec hash under `~/Library/Caches`, and compile in the background like Siliconed.
9. **R9: M1.** Must also run on M1 16 GB: ANE ~11 TOPS and a weaker GPU, so gains are smaller there. The split simply picks fewer rows.

## Minimal prototype plan

- **P0, done.**
  - `examples/ane_gemm.rs` is behind the `ane` feature. macOS-only target deps are `objc2`, `objc2-foundation`, `objc2-core-ml` and `block2`, so the feature is a no-op on Linux and the default build is unchanged.
  - It builds a single fp16 GEMM `[M×6144]·[6144×16384]` Core ML model at runtime. It compiles, loads (CPU+ANE), prints the `MLComputePlan` device per op, checks accuracy, and times it.
  - With the `metal` feature, `--gpu-load` also runs a candle f16 GEMM alone and concurrently to measure κ.
  - It builds on the Mac. `cargo check --features ane --example ane_gemm` passes on Linux, where `--emit-only` writes the packages.
- **P1, one Mac run (~10 min, synthetic weights).**
  - Run `ssh user@192.168.0.36 'bash ~/work/ANE/repo/crates/semantic-image-local/scripts/ane_spike.sh'` (logs land in `~/work/ANE/logs/`).
  - The run also covers the down-projection shape (`--k 16384 --n 6144`).
  - Gates:
    - (a) smoke models compile, the plan shows `MLNeuralEngineComputeDevice` for the GEMM op, and the accuracy ratio is ≤ 2;
    - (b) const fp16 reaches ≥ 5 TFLOP/s at M=1024 (the ceiling check);
    - (c) **dynamic reaches ≥ 3 TFLOP/s, including input handling**;
    - (d) the concurrent ANE+GPU sum is ≥ 1.3× GPU alone.
  - If (c) fails, try int8 and conv layouts. If those also fail: no-go for Core ML, and only the private API remains.
- **P2, extend the example.**
  - Whole-MLP graph with dynamic weights: fp16, and int8 + per-32 scales via in-graph dequant.
  - IOSurface-backed inputs and `outputBackings`.
  - Measure per-call overhead, footprint and accuracy at both K.
- **P3, engine integration** behind `ane` in `dit/krea2.rs`:
  - an ANE worker thread;
  - fixed-row models cached on disk;
  - shared weight surfaces filled by the existing unpack (combine with SPEEDUP_RESEARCH #3);
  - an adaptive row split with GPU-only fallback.
  - Gate: ≥15% faster complete-block wall time, then the closed-loop quality and latency protocol from SPEEDUP_RESEARCH.
- **P4: move more row-local projections (QKV, `o`) to the ANE.**

## Results (measured 1 Dec 2026, M2 Pro 16 GB, macOS 27.2.1)

Setup:
- Core ML synchronous `predictionFromFeatures`, `CPUAndNeuralEngine`.
- Times are medians over 5–10 warm calls. They include Core ML's per-call input/output handling with plain `MLMultiArray` inputs; none are IOSurface-backed yet.
- Weights are synthetic.
- Accuracy: `rel_l2` over 512 sampled outputs vs an f64 reference, divided by the error of rounding the exact result to f16 (the GPU path's own output floor).

### Throughput, placement and accuracy

| Variant | Shape (M × K → N) | Device (`MLComputePlan`) | Median | TFLOP/s | Accuracy ratio |
|---|---|---|---|---|---|
| `linear`, const fp16 | 512 × 6144 → 16384 | ANE | 29.0 ms | 3.55 | 1.49 |
| `linear`, const fp16 | 1024 × 6144 → 16384 | ANE | 54.3 ms | 3.80 | 1.42 |
| `linear`, const fp16 | 2048 × 6144 → 16384 | ANE | 106.8 ms | 3.86 | 1.45 |
| `conv` 1×1, const fp16 | 1024 × 6144 → 16384 | ANE | 54.3 ms | 3.80 | 1.42 |
| `conv` 1×1, const fp16 | 2048 × 6144 → 16384 | ANE | 105.1 ms | 3.92 | 1.45 |
| `linear`, const fp16 (down shape) | 1024 × 16384 → 6144 | ANE | 107.4 ms | **1.92** | 1.40 |
| `dynamic` (weight as input) | 1024 × 6144 → 16384 | ANE | 124.6 ms | **1.65** | 1.42 |
| `dynamic` (down shape) | 1024 × 16384 → 6144 | (not printed) | 213.3 ms | **0.97** | 1.40 |
| `q4` (int4 + fp16 scales, exact Q4_0) | 1024 × 6144 → 16384 | **CPU** (constexpr decompressed) | 38.0 ms | 5.43 (CPU/AMX) | **36.3** |
| `linear`, `units=gpu` (Core ML on GPU) | 1024 × 6144 → 16384 | GPU | 40.8 ms | 5.05 | 1.00 |

What the table shows:
- **The ANE reaches ~3.8–3.9 TFLOP/s through public Core ML with constant weights.** That is under half the 9 TFLOP/s the private-API study reports on the same chip. Bigger M barely helps.
- **The K=16384 down projection runs at half that rate.**
- **Dynamic weights cost another ~2×.**
- **Small shapes (256 × 512 → 1024) were placed on the CPU** for `conv`, `dynamic` and `q4`. Only `linear` landed on the ANE there.
- **The CPU fallbacks were 14–36× above the f16 floor,** which looks like fp16 accumulation on the CPU. So an engine must *assert* ANE placement, or quality silently degrades.
- **The ANE's own accuracy is fine** at 1.40–1.49× the floor, including K=16384.
- **Compile and load are cheap:** `compileModelAtURL` takes 0.02–0.09 s, and load with ANE specialization 0.4–0.97 s for a 192 MiB model.
- **Footprint is about 3× the weight size:** peak process footprint was 0.58–0.69 GB for one 192 MiB fp16 model, and 0.73 GB for dynamic with K=16384. That comes from our Vec, the package bytes, and Core ML's copy.

### GPU contention (`--gpu-load`: candle f16 GEMM M=1024 on the GPU while the ANE loops)

| Run | GPU alone | ANE concurrent (vs alone) | GPU concurrent | Sum |
|---|---|---|---|---|
| `linear` | 1.51 TFLOP/s (bad baseline: GPU not warmed up) | 3.28 (0.86×) | 5.27 | 8.54 |
| `conv` | 5.24 | 3.79 (0.99×) | 1.97 | 5.76 |

**Inconclusive.**
- The ANE keeps 86–99% of its rate beside the GPU.
- The GPU's concurrent rate swung between 5.27 and 1.97 TFLOP/s across the two runs. The first run's GPU-alone baseline was also clearly too low, because the example's 3 s GPU warm-up window is too short.
- A 4× repeat (`~/work/ANE/contention.sh`, log `~/work/ANE/logs/contention_repeat.log`) is queued on the GPU lock behind other jobs. It does not change the verdict: even at κ = 1 the measured dynamic-weight ANE rate caps the gain at ~28 s/image.

### Gates (P1)

| Gate | Result |
|---|---|
| (a) compiles, on ANE, accuracy ≤ 2× floor | **Pass** for `linear` and `conv` at full size and `dynamic` at the gate/up shape. **Fail** for `q4`: CPU placement and 36× error. |
| (b) const fp16 ≥ 5 TFLOP/s at M=1024 | **Fail:** 3.80. |
| (c) dynamic ≥ 3 TFLOP/s | **Fail:** 1.65 gate/up, 0.97 down. |
| (d) concurrent sum ≥ 1.3× GPU alone | Inconclusive: 1.10× in one run; the other had a bad baseline. |

### If this is picked up again

Next experiments, cheapest first:
1. int8 dynamic weights with in-graph dequant;
2. IOSurface-backed inputs plus `outputBackings`, to see how much of the dynamic 2× is Core ML copying;
3. splitting the down projection into K-chunks of ≤ 8192 with an fp16 sum;
4. the private `_ANEClient` route.

Each must beat ~3 TFLOP/s effective across the MLP before engine integration is worth it.
