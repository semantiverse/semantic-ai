# semantic-image: follow-ups

## Text tokens in the DiT
Krea2 is single-stream: the prompt tokens are joined with the image tokens and go through all 28 blocks at every step. Typical prompts (100–300 tokens) add ~2–7% per step. ~1,000 tokens add ~25%, ~4,000 tokens roughly double the cost, and very long prompts can run out of memory on 16 GB.

- [ ] **Last block, image queries only.** The final block's text outputs are discarded. Skip their MLP and compute attention only for image queries. Exact, but a small win (~1/28 of the text cost).
- [ ] **Reuse text-token states across steps.** An FBCache-style approximation: the text states change slowly between steps. It could remove most of the text cost for long prompts, but quality must be checked in a blind comparison first.
- [ ] (Not viable without retraining) one-way attention, where text doesn't attend to the image, would let text K/V be computed independently of the image. Krea2 uses full joint attention.

## Character references (ReID; tabled 2026-12-02)

Measured on the M2 Pro (stock Turbo Q4_0, 1024², real ReID r32). Tools: `examples/dit_bench metal block32` with `DIT_BENCH_LORA`, `examples/dit_run` with `DIT_RUN_AB_LORA` / `DIT_RUN_AB_SPLIT` / `DIT_RUN_PREFILL_MEM`, and `scripts/mac/{ref_bench,lora_ab,ref_e2e}.sh`.
- **The side path costs little.** Block-level measurements on an idle GPU: no LoRA 872 ms/block, which is 24.4 s/step. With the unmerged ReID side path it was 954 ms (+2.3 s/step, +9%) before the fix. The fix writes the gate/up update into one contiguous delta, where it was added into strided halves and then concatenated. With it the side path is 902 ms (+0.84 s/step, +3.4%). The isolated reference K/V adds little per step on top of that: 1 view is 576 tokens, 3 views are 1728.
- **Most of the "+14 s/step" was environmental.** Whole-step timings drifted between 23.7 and 42 s with or without the LoRA. Other agents' cargo builds and jobs were running beside the GPU-locked runs. In the CLI, text-only steps of an int8 ConvRot community Turbo finetune took 35–36 s and reference steps 37.5–39.4 s. Benchmark with the Mac otherwise idle, and put builds under the lock too.
- **The ref prefill is linear in tokens:** 3.7 s for 1 view, 12.9 s for 3 (16 s with real Qwen grounding in the CLI).
- **Memory: the reference cache pinned about 1.3 GB. Fix implemented, pending Mac validation.** Its tensors total 106 MB, but its Metal allocation was 1.34 GB. candle's pool (`find_available_buffer`) hands each new tensor the smallest *free* buffer that fits, so the ~2 MB K/V tensors land in freed 16–64 MiB scratch buffers. That is the +2 GB peak footprint of reference runs (10.6 vs 8.6 GB).
  - The planned `synchronize()` + `copy()` would not have worked: on Metal `Tensor::copy` (`try_clone`) shares the buffer, and even a real copy through the pool is rounded up to a power of two.
  - Implemented: `memory::compact` copies a tensor into an exact-size buffer from `new_private_buffer`, outside the pool, and removes it from the residency set so it is freed with its last tensor. The prefill trims the pool, compacts every K/V while holding the originals, drops them and trims again. Cached latents and vision features are compacted the same way. `RefCache` now counts `memory::held_bytes`: the whole backing buffer, so pinning would show in `/health` and the budget.
  - Validate on the Mac: `~/work/bin/flock ~/work/gpu.lock caffeinate -s -i bash scripts/mac/ref_mem_validate.sh`. Expect the cache to hold ~106 MB instead of ~1.34 GB of Metal buffers, and the 1-ref peak footprint at ~8.7 GB instead of 10.6 GB (8.6 GB without a reference).
- **Still to do:**
  - Fuse the side path's casts. One `x` → f16 cast and one stacked `A` GEMM for q/k/v/gate saves ~5 ms/block.
  - Benchmark merging `B·A` into the f16 unpack slab. That costs ~0.8 TFLOP/step of K=32 GEMMs, so it is probably not faster than the side path.
  - Turbo cfg-truncation A/B and the cfg 1 vs 1.1 timing (`scripts/mac/turbo_*.sh`) never ran.
- **E2E samples** are in `target/image-samples/ref-e2e/` (`prompts.md` has the prompts, settings and notes). Identity transfers well. The reference outfit is copied into every scene, and scene composition is weak: the café/book scene collapses to the reference framing.

## Native 1024² first
- 512² + 2x upscale was measured and judged visibly worse than native 1024² (user,
  2026-12-03): the models are trained at ~1 MP. Don't make small-then-upscale a default or a
  "fast" mode; optimise the native 1024² path (DiT step, TE stage, VAE decode) instead.

## MOSS-Image (MOSS.md "Open issues")
- [ ] Run MOSS-Image Base and more community finetunes on the Mac (Base not downloaded).
- [ ] Turbo schedule: `simple` (author's workflow) vs `normal` (the LoRA's training anchors), more A/B.
- [ ] Layout prompts: a node/UI that builds `MOSSImageLayoutPrompt`'s JSON.
- [ ] Previews: a TAE (`taef2`) instead of the linear Flux2 factors.
- [ ] Quality mode is ~9 min at 1024² (50 evaluations): evaluate cfg truncation / fewer steps.
- [ ] The Wan VAE's `real_256_f16` parity bound fails (0.0195 vs 1e-2) on HEAD too; find out whether the fixture or the bound is off.
- [ ] Use the GEMM conv path's speedup for Krea 2 / Anima timings (re-measure their decode; not done).

## Other open items
- [ ] Choose the model for the fast preset: a Krea2 Turbo GGUF, a converted int8 community Turbo finetune, or a turbo LoRA merged into Stable Yogi.
- [ ] Validate checkpoint conversion (int8 ConvRot, fp8, bf16 → Q4_0) on the Mac with real files.
- [ ] Validate NVFP4 conversion on the Mac with a real NVFP4 Krea 2 checkpoint: read the real header (`weight_scale`/`weight_scale_2`, any bf16/fp8 layers), convert and generate; compare with the int8 release of the same model.
- [ ] DiT peak memory: ~8.3–8.5 GB, target ≤7.5 GB (f16 activations by default, leaner block-0 f32 attention).
- [x] Clean timing pass of the DiT on an idle Mac: 23.65 s/step at 1024² (slab MLP), attention SDPA 112 ms (f16) / 194 ms (f32) per block.
- [ ] cfg>1 costs >2× per step (28.7–35 s/eval at cfg 5 vs 23.65); batched cond+uncond / shared unpack is a possible follow-up. (Measured while ~10 GB were wired by other processes, see below; re-measure on an idle Mac.)
- [x] Per-step progress times are enqueue-time on Metal: the pipeline now synchronizes before each step's progress and reports a `Finishing` phase for the last step.
- [ ] Character / reference images: single-character mode exists but is tabled (see "Character references" above). The real goal is **multiple distinct characters** per image ("img1: A … img2: B …"); candidates and cost estimates in MULTI_CHARACTER_RESEARCH.md (FLUX.2 klein 4B, Qwen-Image Turbo, regional ReID on Krea 2).
- [ ] LoRA merge at load for Krea 2 (`TODO(lora)` in `Krea2Loader`): wrap the DiT source in `lora::LoraSource` (done for Anima) and requantize merged Q4_0 weights.
- [ ] Anima: see the open issues in ANIMA.md.
- [ ] ANE offload: no-go for now (see ANE_SPIKE.md). Core ML with weights passed as input only reaches ~1–1.65 TFLOP/s on M2 Pro. Revisit if Apple ships an ObjC/C API for Core AI, or if int8/zero-copy weight inputs reach ≥3 TFLOP/s.

## Validation and deployment
- [ ] Redeploy the server on the test Mac: it still runs a build from before the YAML catalog. Rebuild from main (with the local `private.yaml` in place if wanted) and restart with logs to /dev/null and `--gpu-lock`.
- [ ] Run `scripts/mac/reference_validate.sh` (ComfyUI ReID oracle parity, stage table, A/B sheet) once reference work resumes.
- [ ] ~~Measure Anima Turbo at 512² + 2× upscale~~ (deprioritised: small-then-upscale is visibly worse than native 1024², see "Native 1024² first").
- [ ] Re-measure the int8 community Turbo finetune at native 1024² and 768² + 2× now that the sleep fix is in (earlier numbers include sleep stalls).
- [ ] Krea 2 step-caching quality A/B (`scripts/mac/cache_ab.sh`) and Anima ComfyUI baselines (timing + parity on the same Mac).

## Speed
- [ ] Port the Q4_0 unpack + f16 GEMM to Metal 4 tensor ops for GPUs with neural accelerators (M5 and later); projected ~3× per step.
- [ ] Fuse the CFG pair (batched cond + uncond sharing one weight unpack) to make cfg > 1 cheaper than 2×.

## Workflow graphs (WORKFLOW_GRAPH_PLAN.md §13; each a fusion rule + ops + tests)
- [ ] Hires-fix: `KSampler(denoise<1)` after `LatentUpscale`, different seeds/samplers per pass — `SampleSpec` as a pass list (`SamplingPlan` from passes; today's multires is its 2-pass case).
- [ ] Refiner (second DiT): `ModelPool` keyed by `(ModelSetRef, role)`; fusion gives two `Sample` ops; the planner already evicts and reloads with Belady.
- [ ] Pixel hires-fix: `Decode` → `Pixel`/`Upscale` → `EncodeImages` → `Sample`; the planner schedules the DiT reload.
- [ ] Conditioning cache (skip TE loads for repeated prompts): `EncodeText::cache_key` + `Cached::Cond`, pruned by the planner's probe like reference work.
- [ ] Character slots: an `SICharacter { slot }` node, named pinned cache entries, the slot API (REFERENCE_PLAN D).
- [ ] Multi-character / new recipes / FLUX.2 klein: a recipe value, ops, a loader family, fusion rules (regional sets: a `regions` field in `RefSampleInputs`).
- [ ] More Comfy nodes (`SamplerCustomAdvanced` family, `ImageBatch`, …): registry entries + rules over the same ops.
- [ ] Reference images through the graph on the Mac (tabled): old-vs-new equivalence of the reference mode on a converted community Turbo checkpoint, cold then cache-warm in one process (`examples/reference_run ... tokenizer=… repeat=2`), never run.
- [ ] `serve --allow-workflow-device`: honour `CLIPLoader.device = cpu` per workflow (needs pipeline options per model set).
- [ ] ETA for preset jobs uses the static outline (nothing resident, references as misses); the worker's real plan (residency, cache hits) could replace it once the job starts.

## Upscaler
- [ ] RRDBNet's dense convs have 32 output channels, but the conv kernel tiles 64 output channels per threadgroup, so half of each tile is idle on 4 of the 5 convs per dense block (~54% of the FLOPs). A BM=32 variant of the kernel would speed up x2plus/x4plus.
- [ ] More upscalers (4x-UltraSharp and other ESRGAN-family community models load if they use the new key names; old-style `model.0.weight` ESRGAN checkpoints need a key map).

## Live previews: a tiny VAE (TAE) decoder
- Previews are the latent→RGB projection now (`pipeline::latent_preview`, ComfyUI's `Wan21.latent_rgb_factors`): free, but blurry at 1/8 resolution and only roughly colored.
- Better: a TAE for the Wan 2.1 latent space (madebyollin's `taew2_1`, or lighttx2v's `lighttaew2_1` that ComfyUI's `vae_approx` uses for Wan21). It is a small conv decoder (a few MB, 3x3 convs + ReLU + nearest upsampling, ~1 ms-scale on the GPU at 128² latents) that fits our VAE conv kernels. Plan: load it from the models directory's `vae_approx/` if present (no download by default), decode the step's x0 at latent resolution to a ≤384 px preview, fall back to the linear projection. Not done: the file format and the exact layer list need checking against the reference first.
