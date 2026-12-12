# semantic-image: design notes and status

This is a durable summary of the plan. The original PLAN.md and PLAN_REVIEW.md lived in a temporary scratchpad and are gone.

## Target and goals
- Reproduce a ComfyUI Krea 2 workflow natively in pure Rust: candle 0.11.1 plus our own Metal (MSL) kernels, with no C/C++ bindings. The workflow is:
  - DiT: Stable Yogi Krea2 V1.5 Q4_0 GGUF
  - Text encoder: Qwen3-VL-4B, `qwen3vl_4b_fp8_scaled.safetensors`
  - VAE: `qwen_image_vae.safetensors` (Wan 2.1)
  - Sampling: er_sde / normal, 10 steps, cfg 1, 1024²
- Hardware:
  - Primary test machine: M2 Pro Mac mini, 16-core GPU, 16 GB.
  - Must also work on an M1 with 16 GB.
  - The Linux dev box never runs real weights.
- Latency:
  - The user wants ≤1–2 min per image and has accepted ~2–2.5 min for now on Krea2.
  - ComfyUI baseline on the M2 Pro: 340–366 s for the exact workflow (≈34 s per DiT eval).

## Architecture (see the code for details)
- `semantic-image-core`: tensor-free parts. Configs, the Qwen2 byte-level BPE tokenizer, the Krea2 prompt template, sigma schedules (normal/simple with flux shift μ=1.15), ER-SDE coefficients, GGUF/safetensors header detection, image IO, and the hub (HF + civitai).
- `semantic-image-local` (candle):
  - `te/`: Qwen3 text tower. Taps the 12 layers [2,5,…,35] and exits early. fp8 is re-quantized to Q8_0 on load.
  - `dit/`: the Krea2 single-stream DiT. 28 blocks, width 6144, GQA 48/12, 3-axis rope.
    - `prepare` precomputes the text context and the modulations, then frees the weights it used.
    - Fused Metal kernels; Q4_0 weights are unpacked to f16, then a dense f16 GEMM runs.
    - The MLP runs in token chunks.
  - `vae/`: the Wan 2.1 VAE reduced to 2D, encoder and decoder.
    - 3×3 convs as banded im2col + candle's f16 GEMM on Metal (`vae/wan/kernels/gemm.rs`,
      2–3× the earlier implicit-GEMM kernel, which stays as `SEMANTIC_CONV=direct`), a narrow
      kernel for ≤8 output channels; shared by the Wan and FLUX.2 VAEs and the upscalers.
    - Each upsample+conv is turned into 4 phase convs at low resolution.
    - Norm+SiLU is fused.
  - `sampler.rs`, `pipeline.rs`, `exec/`: every generation runs as a workflow graph
    (WORKFLOW_GRAPH_PLAN.md): graph (ComfyUI API format, `semantic_image_core::workflow`;
    requests and presets via `workflow::build`) → type check and pruning → fusion into ops
    (`EncodeText`, `EncodeImages`, `PrepareReferences`/`ReferenceLatents`/`VisionEncode`,
    `Sample` over all passes, `Decode`, `Upscale`, `Emit`) → memory-aware plan (`exec::plan`:
    cache probe and pinning, list scheduling by stage rank, `Load`/`Release`/`Trim` from each
    model's last use, the keep policy and the memory budget, slots freed after their last
    reader) → interpreter (`exec::interp`, the stage code in `exec::ops`). `Txt2Img` is the
    facade (`generate_batch` builds, compiles, plans and runs the request's graph; `run_ops`
    runs a user workflow).
    - ER-SDE and Euler.
    - Stages run one at a time with buffer-pool trimming between them.
    - Multi-resolution sampling.
    - img2img.
    - Progress and cancel.
- `anima/` (second family, see ANIMA.md): Anima / Illustrij, a 2B Cosmos-Predict2 DiT (dense f16 on Metal, own fused LayerNorm-modulate / gated-residual / head-split+rope / GELU kernels), Qwen3-0.6B plus the checkpoint's LLM adapter (run in the text-encoder stage; T5 ids from a pure-Rust Unigram tokenizer), discrete-flow shift 3. `pipeline::loader_for` picks Krea2Loader or AnimaLoader from the DiT's tensor names; `ModelLoader::sampling` gives each family its model sampling.
- `moss/` (third family, see MOSS.md): MOSS-Image (OpenMOSS), a 5B single-stream DiT (42 blocks, width 3072, 24 heads, one *shared* AdaLN modulation for all blocks, SiTU MLP, 4-axis split-half rope, a 2-block text refiner run once in `prepare`), conditioned on the last hidden state of Qwen3.5-9B (`te/qwen35.rs`: 24 Gated-DeltaNet + 8 gated full-attention layers; the delta rule runs on the host, one transfer each way per layer; prompt and negative in one batch), decoded by the FLUX.2 VAE (`vae/flux2.rs`, both key layouts, the Wan VAE's implicit-GEMM conv kernels plus a fused GroupNorm(+SiLU) kernel). Latents are FLUX.2's 32 channels patchified to 128 at /16 and BatchNorm-normalized (sampler space). Discrete-flow shift 5, timestep `1000·sigma`. Skip-layer guidance on the negative branch (`GenerateRequest::uncond_skip`, Comfy `SkipLayerGuidanceDiTSimple`, catalog `uncond_skip`). LoRAs apply unmerged as a low-rank side path (q/k/v map onto row slices of fused `proj.qkv`). Linears unpack Q8_0 (or Q4_0) to f16 for a dense GEMM (`DitLinear::Q8F16`, new).
- `upscale.rs`: GAN super-resolution after the VAE decoder (`GenerateRequest::upscale`, stage `Stage::Upscaler`, progress `UpscalingImage`/`UpscalingTile`): Real-ESRGAN RRDBNet (x2plus, x4plus) and SRVGGNetCompact (general-x4v3), detected from the official key names (safetensors, or `.pth` via candle's pickle reader). On Metal every 3x3 conv runs on the VAE's implicit-GEMM kernel with LeakyReLU/PReLU fused into its epilogue (`vae::conv_kernels::Act`), the upsample+conv pairs as phase convs, the dense blocks write into one channel buffer whose prefixes feed the next conv; f16. Tiles with a cropped context margin (24 px; exact once the margin covers the receptive field), sized from a 1 GiB activation budget. A factor below the model's scale area-downscales its output (2x with a 4x model). The decoder is released before the upscaler loads; it is admitted and kept/released like the other stages. Parity vs spandrel (ComfyUI's loader): `tests/parity_upscale.rs`, fixture from `scripts/reference/image/upscale_ref.py`.
- `lora.rs`: LoRA merge at load as a `WeightSource` wrapper (PEFT / kohya formats), used by Anima; Krea 2 refuses LoRAs until its Q4_0 path requantizes.
- `semantic-image-cli`: `semantic-image generate` (writes to `--out-dir`) and `serve`, an OpenAI Images API (`/v1/images/generations`, `/v1/images/edits` with img2img, `/v1/models`).

## Measured on the M2 Pro, 1024² (2026-12-01)
- **Quality preset:** 266 s to PNG.
  - TE: load ~4 s, encode 0.2 s.
  - DiT: load 2.7 s, prepare 0.7 s, ~25.5–26 s per step.
  - VAE decode: 3.4 s.
  - Peak footprint: 10.4 GB.
- **Fast preset** (7 steps at 640², then 1 at 1024², Euler): 137 s.
- **Parity vs ComfyUI** (exact kernels): ~3e-4 rel L2 per step. The default f16-GEMM path is ~1e-3 at the DiT output (block 27: 4e-3).
- **DiT attention precision:** f16 q/k fail only where the qk-norm scales are huge: block 0 has one dimension with scale ~53 in q and k (max product 2788), block 26 has 29, all others are <= 4.6. All-f16 attention gives 5e-2 at the output. Per-block selection (f32 for products > 16, run one KV-head group at a time; f16 elsewhere) matches all-f32 attention (1.04e-3 at the output).
- **Keep policies are planner policies** (`exec::plan::KeepPolicy`): a model is released after its last use in the job unless the policy keeps it; with kept models the planner evicts by Belady (no later use first, then the furthest next use) when the next load would not fit `available + headroom`, so `--keep-loaded all` on 16 GB evicts on demand instead of running out of Metal memory. Runtime admission (`ModelPool::admit`) stays under every load as the guard.
- **Server residency on 16 GB:** keep nothing loaded (fastest measured: 2-step warm 61.9 s vs 68.5 s keeping DiT+VAE, where the per-request TE load slows from 3.6 s to 13 s under memory pressure). Keeping everything loaded runs out of Metal memory. A kept DiT does not retain its prep weights (~1.3 GB; re-read per `prepare`, ~1 s). `serve --keep-loaded auto`: all at ≥32 GB, else none.
- **Mac practicalities:**
  - macOS returns freed Metal memory to the system about 5 s after release.
  - The Mac idles to sleep during long runs. `caffeinate -i` is not enough: once asleep, the Mac cycles DarkWake / Maintenance Sleep (~10 s awake, 6–11 s asleep), freezing the process (and `Instant`, so in-process timers miss it). A 512² run took 94–116 s of wall time for 72–77 s of pipeline time, and one 1024² run 991 s for 251 s. `generate` and `serve` now hold `caffeinate -u` (full wake) and `caffeinate -s -i -w <pid>` themselves (`keep_awake` in main.rs); measured 58.7 s wall for 58.4 s of pipeline time.

## End-to-end times on the M2 Pro (16-core GPU, 16 GB), prompt to PNG

| workflow | time | notes |
|---|---|---|
| Anima Turbo, 8 steps, 1024² | ~36 s | fastest overall |
| MOSS-Image SFT + 4-step turbo LoRA (`moss-turbo`), 4 Euler steps, cfg 1, 1024² | 53 s | TE 3.1 + 0.3 s, DiT load 4.2 s, 10.6–10.8 s/step, VAE 1.9 s; peak 7.5 GB; ComfyUI on the same Mac: 129 s |
| MOSS-Image SFT (`moss-quality`), 25 ER-SDE steps, cfg 2.5, 1024² | 535 s | 20.9 s/step (two evaluations) |
| Illustrij + Turbo LoRA, 1024² | ~35–40 s | |
| Krea 2 int8 community Turbo finetune, 8 Euler steps at 512² + Real-ESRGAN x2plus → 1024² | ~59 s | fastest realistic option; upscale 2.6 s; peak 7.7 GB |
| same, 768² + 2× → 1536² | ~163 s* | |
| same, native 1024² | ~251 s* | peak 8.6 GB |
| Illustrij A1 / TINKER | ~90 s / ~165 s | |
| Stable Yogi quality (10 ER-SDE steps, 1024²) | ~248 s | ComfyUI on the same Mac: 340–366 s |

\* Measured before the sleep fix (see "Mac practicalities"); likely somewhat faster now.

- Krea 2 DiT step at 1024²: 23.65 s on an idle Mac (~5.25 TFLOP/s f16 measured peak). cfg > 1 runs two evaluations per step (cond + uncond), so cfg 1.1 costs ~2× (47 s/step); that is inherent to classifier-free guidance, not a bug.
- MOSS-Image (MOSS.md): DiT step 10.8 s at 1024² (~4.5 TFLOP/s, Q4_0 equally fast but 15× the error, so Q8_0); the turbo LoRA is merged into the Q8_0 weights at load (dithered requantization; side path +8% per step); FLUX.2 VAE decode 1.9 s (was 4.05 s before the GEMM convs).
- Known pre-existing failure: `tests/wan_vae.rs real_256_f16` (`#[ignore]`, real weights) fails its `max_abs < 1e-2` bound with 0.0195 (PSNR 56.3 dB) on the committed HEAD as well, independent of the conv implementation (bit-identical with all of them). Not investigated further.
- Upscalers (f16): x2plus 2.6 s (512²→1024²) / 14.1 s (1024²→2048²); general-x4v3 0.6 s / 2.4 s (softer); x4plus 15 s / 60 s.
- Not measured: Anima Turbo at 512² + upscale (likely ~10–15 s; quality unchecked).
- **Generate small, then upscale, is not the default path** (user finding, 2026-12-03): 512²
  + Real-ESRGAN 2x is fast but visibly worse than native 1024². The models are trained at
  ~1 MP, and the upscaler cannot restore the detail and composition the DiT produces at full
  size. Native 1024² is the target; speed work goes into the 1024² DiT step, the TE stage and
  the decoder. Upscaling stays an opt-in for going *beyond* 1024².
- Hardware outlook (projection, not measured): Macs whose GPUs have neural accelerators (M5 generation and later) could reach roughly 7–9 s per Krea 2 step at 1024² if the GEMM kernels are ported to Metal 4 tensor ops. The ANE is a no-go (ANE_SPIKE.md).

## Decisions
- Default on Metal (`dit::ops::Tuning`): f16 GEMM, f32 activations, MLP chunks of 512 tokens, f16 attention except in blocks 0 and 26 (f32). Residual updates run in place. The DiT's step scratch is ~1.2 GB above its 6.85 GB of weights (peak ~8.3–8.5 GB process footprint); block 0's f32 attention sets the high-water mark.
- The DiT MLP is tiled by weight slabs: each paired gate/up and each down Q4_0 slab is unpacked once per pass of up to 2304 tokens (two passes at 1024²) instead of once per 512-token chunk (nine), with a `[tokens, hidden]` f16 SwiGLU intermediate (`Tuning::mlp_slabs`). Not yet timed on the Mac (`scripts/mac/validate_dit_speed.sh`).
- `GenerateRequest::terminal` defaults to `TerminalStep::Skip`, applied only when the last nonzero sigma is <= 0.01 (`pipeline::terminal_for`; `simple` at 8 steps ends at 0.3, where skipping left visible noise): the last model call is skipped and its input `x*` returned (it differs by `sigma_last * v*`, sigma_last ~0.001 at 10 steps). A/B on the quality preset (`examples/skip_ab.rs`, 4 prompts × 2 seeds): 57–62 dB PSNR, max pixel difference ≤19; `PreviousVelocity` is worse (50–57 dB). `Evaluate` (CLI `--eval-last-step`) matches ComfyUI.
- Step caching (opt-in, `GenerateRequest::cache`, CLI `--cache`, server `cache`): first-block cache. Block 0 always runs; if its residual's relative L1 change since the last fully computed step is below the threshold, blocks 1..27 are replaced by their residual from that step (stored in f16, ~107 MB per guidance branch). Guards: warm-up steps (default 2), max consecutive reuses (default 1); per-image reset. A/B harness: `examples/cache_ab.rs` / `scripts/mac/cache_ab.sh`. Measured first-block changes at the quality preset (10 ER-SDE steps, fox prompt): 1.33, 0.69, 0.47, 0.38, 0.34, 0.31, 0.30, 0.36 for steps 1–8, far above FLUX-style thresholds (0.08–0.12): the per-step change of a 10-step stochastic sampler is large, so useful thresholds start around 0.35 and their quality is unvalidated (A/B pending).
- Soak (8 back-to-back generations in one process): no leak; Metal allocations return to 0 after each request, footprint 3–4 GB between requests. The earlier slowdowns (quality preset 248 → 355 s per image, ComfyUI also 2× slower at the same time) and the stuck run coincided with ~10 GB of memory wired by the Neural Engine services (`aned`, `ANECompilerService`) of the ANE experiments, leaving ~35% free.
- cfg = 1 skips the negative prompt.
- img2img follows ComfyUI's denoise: the last `steps` sigmas of a `floor(steps/strength)` schedule, computed by index; strength 0 is the VAE round trip, > 0.9999 ignores the image. Init images are downscaled on decode (Lanczos, ≤ 2048²) and box-filtered before the bicubic fit.
- Prompt length: a configurable safety limit only, default 100,000 tokens (`te::krea2::DEFAULT_MAX_PROMPT_TOKENS`, `PipelineOptions::max_prompt_tokens`, `--max-prompt-tokens`); ComfyUI has none. The token count is logged per request. Prompt tokens join every DiT step's sequence, so they cost time and memory (conditioning 120 KB/token in f32); attention never materializes the full score matrix (fused SDPA on Metal; CPU query chunks bounded to 256 MB of scores). The server refuses prompts over 8 characters per allowed token before tokenizing; its JSON body limit grows with the token limit (~4 MB at the default).
- `n` images share one conditioning, one DiT load/prepare and one VAE load.
- VAE encode/decode check the cancel token per tile. Releasing device memory between stages never masks a stage's error.
- CLI/server: `--device` defaults to metal on macOS. A safetensors text encoder's tokenizer is found next to it (`tokenizer.json`, `qwen3vl_tokenizer.json`), in the models directory, or downloaded once into the HF cache. `--dit` overrides any preset's diffusion model (generate and serve). Model files live in a models directory (`--models-dir`/`SEMANTIC_IMAGE_MODELS`, default `~/Library/Application Support/semantic-image/models` on macOS, `$XDG_DATA_HOME/semantic-image/models` on Linux; DiffusionModels/, TextEncoders/, VAE/); the HF cache is also searched; downloads (generate, download, serve) go into the models directory, resumable, SHA-256 checked where pinned. Without the Turbo GGUF, `fast`/`turbo` fall back to the quality model (logged) only while it downloads (serve) or with `--offline`.
- Web UI (`serve`, `/`): three static files embedded with `include_str!` (`crates/semantic-image-cli/ui/`), generic over `/v1/models` (which carries each preset's `defaults`, status, current DiT and download progress) and `/v1/ui/config`. Generation goes through `POST /v1/ui/generate`, an SSE stream (`queued` every second while waiting, with jobs ahead and estimated start and duration from the waiting jobs' ETA estimates (`worker::Stats::waiting`), `started`, `phase`, `step` with timing, `image` with the PNG, `done`/`error`) fed by the worker's job events; dropping the stream cancels the job's token, and a waiting job leaves the queue then and never starts. Each UI submission is its own stream, so the browser queue is the server queue; the UI lists waiting jobs with cancel buttons. History, images and the API key stay in browser memory.
- Server: one worker thread, pipelines keyed by distinct model files (fast and turbo share one); a panicking job is a 500, its pipeline is dropped and `/health` says `degraded`. The queue place is reserved before an upload is read. The server never writes generated data to disk: uploads are parsed (axum multipart) and decoded (`image`, from a byte slice) in memory, results return inline or from an in-memory store for `response_format=url` (128-bit random ids, TTL default 1 h, size cap with LRU eviction, 404 after); `serve` has no output directory. It serves the presets whose files exist; a job for a model not downloaded yet downloads its files first, as a phase of the job with progress (`serve::registry::Registry::ensure`; a file already downloading is waited for), then runs. No fallback models. `/v1/models`/`/health` show state, DiT and download progress. The UI stream carries whole-job `progress`/`eta_s` from `serve::eta` (per-phase durations measured by this process, keyed by model × phase × size bucket, defaults before the first run). The pipeline syncs the device before each step's progress and reports `Finishing` (the queued last step) and decode tiles, so step times and ETAs are real rather than Metal enqueue times. Only `generate --out-dir` writes images and sidecars.
- Memory (`src/memory.rs`): before each model load `Txt2Img::admit` compares the stage's need (`ModelLoader::stage_bytes`, else `estimate_stage_bytes` from the files, or the larger footprint growth this process measured for the stage) plus `PipelineOptions::memory_headroom` with the free memory (macOS: max of free+inactive+purgeable+speculative pages and `kern.memorystatus_level` × RAM; Linux: MemAvailable). Short: clear the reference cache, drop models kept for other stages, sync (candle drops its unused pooled Metal buffers), wait up to `memory_wait` (15 s; Metal frees asynchronously, also after another GPU process exits) with `Progress::WaitingForMemory`, then `Error::OutOfMemory` (server: 503 `insufficient_memory`). `Txt2Img::release_idle` after every server job. Measured on the M2 Pro (macOS 27): the system allocator never returns freed large blocks (1 GB freed stays in the footprint; `malloc_zone_pressure_relief` returns 0), which left ~1.1 GB of dead host buffers per job and up to ~9.6 GB right after a cancelled job; `memory::ReturningAllocator` (the CLI's global allocator on macOS) maps allocations ≥ 1 MiB and unmaps them on free.
- Reference images (`REFERENCE_PLAN.md`, `src/reference.rs`): a model set has a `ReferenceRecipe` when `ModelPaths::reference` names the adapter and vision projector (catalog `reference` modes). Stages: VAE encode of uncached views (skipped when the ordered set's K/V is cached) → vision tower (uncached views) → text encoder with image spans → denoiser load, K/V prefill on a miss, steps → decode; each model released after its stage. `RefCache`: memory-only LRU by bytes + idle TTL, keys from SHA-256 of the prepared view, the recipe and `ModelIds` (SHA-256 of the weight files, memoised per path/size/mtime; the VAE options and vision dtype actually used; adapter strength); shared by the server's pipelines. Its budget counts the device memory each value keeps alive (`memory::held_bytes`: the whole Metal buffer), and every value is compacted before it is cached (`memory::compact`): candle's Metal pool rounds requests up to a power of two and gives a new tensor the smallest *free* pooled buffer that fits, so long-lived small tensors created after a stage (the ~2 MB K/V of the prefill, latents, vision features) land in freed 16–64 MiB scratch buffers and pin them (106 MB of K/V held 1.34 GB). `Tensor::copy` does not help (Metal `try_clone` shares the buffer), and after a pool trim the pool still rounds up, so the copy goes to an exact-size buffer from `MetalDevice::new_private_buffer`, outside the pool and taken out of the residency set (which would otherwise retain it forever); the prefill trims the pool, copies while holding the originals, drops them and trims again. A `ReferenceImage` is prepared when created (decode with alpha dropped, optional crop, recipe resize), so requests only carry ~3.5 MB views. Requests: cfg 1, no init image, no multires, ≤ max views; the server checks combinations before queueing (400 with the field) and decodes references with C's recipe limits (EXIF, alpha on white, min side, aspect).
- Safetensors diffusion checkpoints (bf16/f16/f32, Comfy fp8_scaled, Comfy int8_tensorwise with ConvRot, Comfy nvfp4) are converted once to a GGUF in the native layout (block linears at the family's default, Q4_0 for Krea 2 and Q8_0 for MOSS-Image, or `--dit-quant q4_0|q5_k|q8_0`; everything else f32; which tensors are quantized is `convert::Layout`'s choice, detected from the names). MOSS-Image's Qwen3.5-9B text encoder is converted the same way (`convert::resolve_text_encoder`: the language model only, projections and the token embedding Q8_0, the vision tower, MTP head and `lm_head` dropped), streamed in row chunks, and cached in `~/Library/Caches/semantic-image/converted` (macOS) / `$XDG_CACHE_HOME/semantic-image/converted` / `$SEMANTIC_IMAGE_CACHE`, keyed by path + size + mtime + type (`convert.rs`; `--no-convert-cache` converts to a temp file per start). ConvRot verified against `comfy_kitchen` (`dequantize_int8_convrot_weight`): `W = (Q * s_row) H` per group (256; 64 for `first`), H the normalized *regular* Hadamard (`H4^{⊗k}`, `H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`), not Sylvester. NVFP4 verified against `comfy_kitchen` (`TensorCoreNVFP4Layout`, eager `dequantize_nvfp4`, `from_blocked`): weight U8 `[N, K/2]`, high nibble first, e2m1 codes; `weight_scale` F8_E4M3 per 16 inputs in cuBLAS's swizzled block-scale layout (`[roundup(N,128), roundup(K/16,4)]`, 128x4 tiles stored `[32, 16]`); `weight_scale_2` the f32 per-tensor scale; `W = e2m1 * fp8(bs) * s2` (f32 here, the model dtype in ComfyUI). `pre_quant_scale` (AWQ-style) and padded shapes are refused. Test: `tests/convert.rs::nvfp4_dequant_matches_comfy_kitchen` (torch-literal `to_blocked`, exact match). NVFP4 → Q4_0 quantizes twice to 4 bits, so the int8 release of a model is the better source when both exist.
- The same seed gives a different image than ComfyUI, because the RNGs differ.
- Status of earlier deferrals (2026-12-02):
  - Character/reference images: implemented for one character (Krea 2 Turbo + ReID r32, unmerged LoRA side path, cached reference K/V; `reference` modes), then tabled. Open work in TODO.md "Character references"; multi-character options in MULTI_CHARACTER_RESEARCH.md.
  - LoRA: merged at load for Anima; Krea 2 has only the unmerged side path (used by ReID). A general merged Krea 2 LoRA path is still `TODO(lora)` in `Krea2Loader::new`.
  - Step caching: implemented (opt-in), quality A/B on Krea 2 never finished.
  - Model families: Krea 2, Anima and MOSS-Image. New checkpoints of these families mostly need only a catalog entry (`catalog/`).
- Open: which model the fast preset should use. Options are a Krea2 Turbo GGUF, an int8 community Turbo finetune, or a turbo LoRA merged into Yogi.

## Verification
- Python reference fixtures: `scripts/reference/image/`, run against the Mac's ComfyUI install. The fixtures are on the Mac in `~/semantic-ref/fixtures`.
- `#[ignore]` parity tests: `parity_te`, `parity_dit`, `wan_vae`, `e2e`. They take `PARITY_FIXTURES`, plus model paths through env vars.

## Models and modes (catalog)
- The catalog is YAML, embedded at build time (`crates/semantic-image-cli/catalog/`, format in its README): `public.yaml` (committed) and, if present, the git-ignored `private.yaml` merged on top by id (`build.rs` embeds it optionally). `--catalog FILE` / `SEMANTIC_IMAGE_CATALOG` loads one file instead. `src/catalog.rs` parses (`serde_yaml_ng`, errors with file, YAML path and line), merges and checks it into `ModelEntry`s: id, name, description, family, checkpoint (`ModelFile`: kind, `hf://`/`civitai://` reference built from the source fields, local names, size; no source means local only) and modes (first = default). A `Mode` holds the recommended settings (steps, cfg, sampler, scheduler, shift, size, multires, LoRAs, negative prompt, prompt prefix, example prompt, and optionally its own checkpoint for a release variant); shared modes are referenced by id or used as a `base`. The shared files (VAE, text encoders, tokenizers, vision projector, ReID adapter), the families' modes for discovered checkpoints, the aliases, the default preset and the upscalers come from the catalog too. `catalog/public.snapshot.txt` pins the resolved public catalog (test `public_catalog_snapshot`).
- Flattened at startup (`presets::init(models_dir)`) into `Preset`s with id `<model>-<mode>`, plus checkpoints in the models directory whose family is detected from their tensor names (named after the file, slugified). `preset(name)` accepts ids, plain model ids (default mode) and the old aliases (the catalog's `aliases`).
- `/v1/models` lists every preset with `model`, `mode`, `default_mode`, `defaults` (form defaults), status (`ready`, `downloading`, `missing` = downloads on first request, `failed`), current DiT and download progress; the UI groups them into model and mode selectors.

## Previews, example prompts, privacy
- Previews (`preview: true` on `/v1/ui/generate`): after each model evaluation the pipeline projects the denoised x0 `[1,16,h,w]` to RGB with ComfyUI's Wan21 `latent_rgb_factors` + bias on the device and copies back only `3 x h x w` (`pipeline::latent_preview`, sink via `Txt2Img::set_preview`); the server scales it to ≤ 384 px, encodes a JPEG and sends a `preview` event. A TAE decoder is a TODO.
- Catalog example prompts: `ModelEntry.prompt` (a `Mode` may override), exposed as `defaults.prompt`; distinct from `prompt_prefix`, which is always prepended. Discovered checkpoints get their family's example.
- No-store: a middleware sets `Cache-Control: no-store, no-transform` and `Pragma: no-cache` on everything but the static UI files.
