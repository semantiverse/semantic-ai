# Anima and its finetunes (Illustrij)

Anima is CircleStone Labs' 2B anime text-to-image model. Illustrij (reijlita) and other
"Anima" checkpoints on Civitai are finetunes of the same architecture. This file records what
the engine implements, where each fact comes from, and the measurements. Code:
`src/anima/` (DiT, text conditioning, kernels, loader), `src/lora.rs`, the core crate's
`config/anima.rs`, `prompt.rs` (`anima_tokenize`), `unigram.rs` (T5 tokenizer) and
`schedule.rs` (discrete-flow shift, `beta`).

## Architecture (from the Mac's ComfyUI)

These facts come from the ComfyUI install on the Mac (`/Applications/Data/Packages/ComfyUI`, read only).

### Detection
- `comfy/model_detection.py`: a state dict with `blocks.0.mlp.layer1.weight` is Cosmos Predict2. If it also has `llm_adapter.blocks.0.cross_attn.q_proj.weight`, it is `image_model: "anima"`.
- Config derived from the weights:
  - `model_channels` = `x_embedder.proj.1.weight.shape[0]` (2048).
  - `in_channels` = `shape[1] / 4 - 1` = 16. The `-1` is a zero padding-mask channel that is concatenated to the input.
  - 16 heads for 2048 channels; 28 blocks (counted).
  - AdaLN-LoRA with dim 256.
  - rope extrapolation h, w = 4 and t = 1; no fps modulation; `crossattn_emb_channels` 1024.
- Ours: `gguf_meta::ModelFamily::Anima`, the same marker tensors. Shapes go through `AnimaConfig::from_tensors`; heads come from the `q_norm` size, so wider or deeper derivatives also load.
- Prefixes:
  - ComfyUI-style files (Turbo v1.2, Illustrij, other community finetunes) use `model.diffusion_model.`.
  - HF `anima-base-v1.0` uses `net.`.
  - The prefix is taken from the marker tensor.

### DiT (`comfy/ldm/cosmos/predict2.py` `MiniTrainDIT`, `comfy/ldm/anima/model.py`)
- **Patch embedding.** Latent `[1, 16, h, w]` plus a zero mask channel, 2×2 patches, features ordered `(c, row, col)`, then `Linear(68 → 2048)`, no bias. We drop the mask columns.
- **Timestep embedding.**
  - Input: sinusoid `[cos, sin]` of `sigma · 10000^(-i/1024)`. The timestep is sigma, since the multiplier is 1.
  - `t_embedding_norm` (RMSNorm) gives `emb`.
  - AdaLN-LoRA: `linear_2(silu(linear_1(sinusoid)))`, width 3·2048.
- **28 blocks**, each with three branches: self-attention, cross-attention and MLP.
  - Every branch: `LayerNorm(no affine, eps 1e-6)(x)·(1 + scale) + shift`, then a gated residual `x += gate · branch`.
  - `(shift, scale, gate)` = `Linear(256→6144)(Linear(2048→256)(silu(emb))) + adaln_lora`.
  - Self-attention: 16 heads × 128; RMSNorm on q and k (with weights); 3-axis half-split rope.
  - Cross-attention: to the 1024-wide context; RMS q/k norms; no rope.
  - MLP: `Linear(2048→8192)`, exact GELU, `Linear(8192→2048)`. All linear layers have no bias.
  - ComfyUI keeps the residual stream in f32 even when computing in fp16, and so do we.
- **Rope** (`VideoRopePosition3DEmb`).
  - Per head: t = 44, h = 42, w = 42 dims.
  - theta = `10000 · ratio^(d/(d-2))`: 4^(42/40) for h and w, 1 for t.
  - Frequency order: t, h, w. Rotation pairs are `(j, j + D/2)` (`rms_rope_split_half` in `comfy_kitchen`).
- **Final layer.** `LayerNorm·(1+scale)+shift`, with `(shift, scale)` from its own AdaLN-LoRA (`adaln_lora[:4096]`). Then `Linear(2048→64)`. The unpatchify feature order is `(row, col, c)`.
- **Model sampling.**
  - `supported_models.Anima`: `ModelSamplingDiscreteFlow` with `shift = 3.0`, `multiplier = 1.0`.
  - So `sigma(t) = 3t / (1 + 2t)`, the table has 1000 entries, `timestep = sigma`.
  - `ModelType.FLOW`: `denoised = x − sigma · out`.
  - Ours: `FluxSampling::discrete_flow`.
- **Latent format.** `latent_formats.Wan21`: 16 channels, 8× spatial compression, the Wan 2.1 per-channel mean and std. It is the same VAE as Krea 2 (`qwen_image_vae.safetensors`).

### Text conditioning (`comfy/text_encoders/anima.py`, `model_base.Anima.extra_conds`)
- **Text encoder: Qwen3-0.6B Base** (`llama.Qwen3_06B`).
  - 28 layers, hidden 1024, 16/8 heads, head dim 128, rope theta 1e6.
  - Output: the **last hidden state after the final norm** (`layer="last"`).
  - Tokenized with `Qwen2Tokenizer`: no template, no BOS or EOS. An empty prompt is one pad token (151643).
- **Tokenization (`AnimaTokenizer`).**
  - Two tokenizers run on the same text: Qwen, and **T5** (`T5TokenizerFast`, vocab 32128).
  - ComfyUI's weighting syntax applies: `(x)`, `(x:1.3)`, `\(` escapes.
  - Each weighted segment, and each `embedding:` split, is tokenized **separately**.
  - Qwen weights are forced to 1. T5 tokens keep their weights and get a final `</s>`.
- **LLM adapter**, stored in the DiT checkpoint as `llm_adapter.*`. It runs once per sampling, in `extra_conds`.
  - T5 token embeddings (`Embedding(32128, 1024)`).
  - 6 blocks, each with: self-attention (RMSNorm, q/k RMS norms, HF-style rope theta 1e4, head dim 64); cross-attention to the Qwen states (rope on q at the T5 positions and on k at the Qwen positions); a GELU MLP 1024→4096→1024 with biases.
  - Then `out_proj` (with bias) and RMSNorm.
  - The output is multiplied by the T5 token weights and **zero-padded to 512 tokens**. The zeros count in the cross-attention softmax: they are not masked.
- **Ours.**
  - The text-encoder stage runs Qwen3 and the adapter, so the denoiser gets the final `[1, max(T, 512), 1024]` context.
  - The tokenizers are our Qwen2 BPE and a new pure-Rust Unigram (`semantic-image-core::unigram`, with the `spm_precompiled` charsmap).
  - The T5 vocabulary comes from `hf://google-t5/t5-base/tokenizer.json`. Its pieces, scores and charsmap are identical to ComfyUI's bundled `t5_tokenizer`. That file is an older format (WhitespaceSplit pre-tokenizer); we apply ComfyUI's newer normalizer and pre-tokenizer pipeline.

### Checkpoint formats
- Released and finetuned Anima DiTs are **bf16 safetensors**, ~4.18 GB.
- Some finetunes ship fp16, fp8, mxfp8 or GGUF builds (for example quantized community releases).
- The loader (`anima/load.rs`) reads bf16, fp16 and f32 directly, converting on the GPU. Comfy fp8 (`weight_scale`) and GGUF are dequantized on the CPU.
- On Metal all linear weights are dense f16 (3.1 GB hot), on the CPU f32.
- Quantize-on-load via `convert.rs` is not used. For a 2B model the f16 weights fit easily, and a Q4/Q8 file would be unpacked to f16 for the GEMMs anyway, so it would only cost quality.

## Illustrij (Civitai model 1025051, by reijlita)

The data comes from the Civitai API (`https://civitai.red/api/v1/models/1025051`). The Anima versions are A1 and TINKER (`baseModel: "Anima"`). Versions v1–v21 are Illustrious (SDXL), not Anima.

| Version | id | DiT file (fileId) | SHA-256 |
|---|---|---|---|
| TINKER | 3349494 | `IllustrijN.safetensors` (3236645), bf16, 4,183,186,440 B | `939A73FB…5112840` |
| A1 | 3343918 | `IllustrijA.safetensors` (3232866), bf16, 4,183,186,440 B | `C0CCBC53…DB89D7503` |

- Both versions also list two files:
  - `qwen_image_vae.safetensors`, the same hash as the official VAE.
  - `anima_baseV10_txt.safetensors`, the same hash as the official `qwen_3_06b_base.safetensors`.
- The DiT files are DiT-only, with prefix `model.diffusion_model.`.
- **Recommended settings** (quoted from the model description; the version descriptions are empty):
  - A: "10 steps (minimum) - 40 steps / Euler simple & DPM++2M karras & er_sde beta / CFG 3-7 / 832 x 1216 / 720 x 1280 / scores_ welcome / adetailer & hires optional"
  - TINKER: "20 steps (minimum) - 40 steps / Euler simple & DPM++2M karras & er_sde beta / CFG 3-7 / 832 x 1216 / 720 x 1280 / scores_ welcome / adetailer & hires optional"
  - "Please remember to use the original VAE and the text encoder."
  - There is no Anima-specific negative or quality prefix. The `masterpiece, best quality` / `worst quality` lists further down the description belong to the Illustrious versions.
- We use Anima's official negative prompt (below) whenever cfg > 1.

## Anima itself, and Anima Turbo
- **Base.** HF `circlestone-labs/Anima`, `split_files/diffusion_models/anima-base-v1.0.safetensors`; also Civitai model 2458426.
  - Card settings: 30–50 steps, CFG 4–5 (4–6 on Civitai); 512²–1536²; er_sde as the default sampler.
  - The official example workflow: 30 steps, cfg 4, er_sde, `simple`, 1024².
  - Positive prefix: "masterpiece, best quality, score_7, safe, ".
  - Negative: "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration".
  - Tag style: lowercase tags with spaces; `@artist`.
  - Prompt weights need larger values than on SDXL, for example `(chibi:2)`.
  - No shift is stated anywhere; 3.0 is ComfyUI's built-in.
- **Anima Turbo exists.** It is official, by CircleStone Labs, and a full checkpoint.
  - turbo-v1.2 (Civitai version 3497765; HF `split_files/diffusion_models/anima-turbo-v1.2.safetensors`, SHA-256 `61399914…22BE21`): "Trained specifically for 8 steps, CFG 1, Euler sampler". The sample metadata uses `simple`.
  - Earlier versions v1.0 and v1.1: "CFG 1 and 8-12 steps".
- **Official Turbo LoRA v0.2** (Civitai 2560840; HF `circlestone-labs/Anima-Official-LoRAs/anima-turbo-lora-v0.2.safetensors`, 149 MB, rank 32, PEFT `lora_A`/`lora_B` keys, no alpha).
  - It covers the DiT blocks (including the AdaLN-LoRA inputs) and the LLM adapter.
  - "Use CFG 1 and 8-12 steps. Works well on other Anima checkpoints… ER-SDE might be too noisy… Plain Euler works well… remove quality tags".
- **Third-party variants:** Flash-8 and 4-step LoRAs, INT8/MXFP8/GGUF quantizations. We have not tried them.

## civitai.red
- Same API as civitai.com.
- `/api/v1/models/<id>` and `/api/v1/model-versions/<vid>` are public JSON.
- `/api/download/models/<vid>?fileId=<fid>` needs a token for these files (401 without one), via `Authorization: Bearer` or `?token=`.
- With a token it returns a **307** to a presigned Cloudflare R2 URL that is valid for 24 h. That URL supports ranges; a HEAD request on it returns 403.
- `?type=Model&format=SafeTensor` gave 404; use `fileId`.
- The hub (`semantic-image-core::hub`):
  - `civitai://<vid>?fileId=…&host=civitai.red`, or `CIVITAI_HOST`.
  - With no host set it tries civitai.com, then civitai.red if the first cannot be reached.
  - The token never goes to the storage host.
  - Verified: `semantic-image download --preset illustrij-a1` fetched A1 from civitai.red and checked its SHA-256.

## Presets

All Anima presets use the Wan VAE, Qwen3-0.6B, shift 3, and `Euler` unless noted. The negative prompt is Anima's official one when cfg > 1.

| Preset | Model | Steps | CFG | Sampler / scheduler | Size |
|---|---|---|---|---|---|
| `anima-turbo` | Anima Turbo v1.2 (HF) | 8 | 1 | euler / simple | 1024² |
| `anima` | Anima Base v1.0 (HF) | 30 | 4 | er_sde / simple | 1024² |
| `illustrij-a1` | Illustrij A1 (Civitai) | 12 | 5 | euler / simple | 720×1280 |
| `illustrij-tinker` | Illustrij TINKER (Civitai) | 20 | 5 | euler / simple | 720×1280 |
| `illustrij-a1-turbo` | A1 + Turbo LoRA v0.2 at 1.0 | 8 | 1 | euler / simple | 720×1280 |
| `illustrij-tinker-turbo` | TINKER + Turbo LoRA v0.2 at 1.0 | 8 | 1 | euler / simple | 720×1280 |

- Step counts follow the author's ranges at their fast ends: A1's minimum is 10, TINKER's 20.
- CFG 5 is the middle of the author's 3–7.
- Euler/simple is the author's first listed pair, and it appears in the gallery metadata. `er_sde` with `beta` (also listed) is available: `--sampler er-sde --scheduler beta`; `beta` matches ComfyUI's `beta_scheduler` (0.6, 0.6) to f32 rounding.
- The `-turbo` Illustrij presets are approximate: faster, but not exactly the finetune's look. See the samples.
- Adding presets and finetunes:
  - A finetune or variant is one `models:` entry in `semantic-image-cli/catalog/public.yaml` with its `dit` file (`civitai: { version, file, name, sha256, host: civitai.red }` or `hf: { repo, path }`).
  - The CLI (`models`, `download`, `generate`) and the server (`/v1/models`, background downloads, the web UI) list whatever is there.
  - `--dit <file>` runs any Anima checkpoint with a preset's settings; the family is detected from the file.

## LoRA merge at load (`src/lora.rs`)
- `LoraSource` wraps a model's `WeightSource`. Each patched weight comes out as `W + Σ strength·alpha/rank·(up @ down)`, computed in f32 (on the device) from the original weight. fp8 weights are dequantized and scaled first.
- Formats: PEFT, kohya (`lora_down`/`lora_up`/`alpha`, also as `lora_unet_*`) and `lora.down`/`lora.up`, each with an optional `diffusion_model.`-style prefix.
- A LoRA that matches nothing is an error; unmatched keys are logged.
- The Anima loader wraps both the DiT and the adapter source, so the Turbo LoRA's adapter updates apply too.
- Krea 2 refuses LoRAs for now. Its hook is `TODO(lora)` in `Krea2Loader::new`; Q4_0 weights would need requantizing after the merge.
- Where LoRAs are set:
  - Presets: `loras: &[(ModelFile, strength)]`.
  - CLI: `--lora FILE[:STRENGTH]` (repeatable), `--no-preset-loras`.
  - Server: the request field `lora: "name[:strength],…"`, with names in the models directory's `Loras/`. It loads as a separate model set.

## Verification

### Tiny random weights (`tests/anima.rs`, runs on Linux)
- `tests/data/anima_tiny_ref.py` builds a tiny `MiniTrainDIT` and `LLMAdapter` with **ComfyUI's own classes**.
- Adapter context: 4e-7 rel L2.
- DiT output at two sigmas: 3–4e-7, CPU f32.
- On Metal, f32 and f16, plus the adapter, all within tolerance.
- ComfyUI's `AnimaTokenizer` on 5 prompts (weights, escapes, `embedding:`, Unicode, full-width) matches exactly. This check needs the real tokenizer files, so it ran on the Mac.

### Real weights (`tests/parity_anima.rs`, Turbo v1.2)
- `scripts/reference/image/anima_ref.py`: ComfyUI on the CPU in f32, 512².
- **TE and adapter:**
  - Qwen3 hidden state: 1.8–2.3e-6.
  - Context: 2.8–3.8e-6.
  - T5 ids: exact.
- **DiT** (sigma 0.95 / 0.5 / 0.1):
  - f32: 1.0e-5 / 9.5e-6 / 8.8e-6.
  - The default f16: 2.1e-3 / 8.9e-4 / 9.0e-4.

### Precision
The default is f16 weights and branches, f16 attention, f32 residual and norms. This is ComfyUI's fp16 strategy. All-f16 attention is fine for Anima (unlike Krea 2's block 0).

## Measured on the M2 Pro 16 GB
These are our engine's numbers, with the f16 default, warm file cache and the last step evaluated. The gaps are listed under open issues.

| Run | Time | Breakdown |
|---|---|---|
| `anima-turbo` (v1.2), 1024², 8 steps, 1 image | **35.8 s to PNG** | TE load 0.3 s, encode 0.07 s (first cold run: 10.6 s, page cache); DiT load 1.9 s, prepare 0.25 s; **~3.7 s per step**; VAE decode 3.4 s |
| `anima-turbo`, 1024², `-n 2` | 93.1 s | |
| `illustrij-a1`, 720×1280, 12 steps, cfg 5, `-n 2` | 181 s (~90 s per image) | **6.4 s per step** (2 × 3.2 s evals) |
| `illustrij-tinker`, 720×1280, 20 steps, cfg 5, `-n 2` | 331 s (~165 s per image) | |
| `illustrij-a1-turbo` / `-tinker-turbo`, 8 steps, cfg 1, `-n 2` | 77.5 s / 87.8 s (~35–40 s per image) | DiT load with the LoRA merge 6–8 s; 3.2 s per step |
| one DiT eval, 512² (parity test) | 0.76 s f16 / 0.96 s f32 | |

- A 1024² eval is 17.8 TFLOP (SPEEDUP_RESEARCH.md), so 3.7 s per eval is ~4.8 TFLOP/s effective, about 70% of the M2 Pro's f16 peak. Each eval is compute bound.
- Batching cond and uncond would save only the weight traffic: 3.1 GB at ~200 GB/s ≈ 15 ms of 3.2–3.7 s, under 1%. It is not implemented. The modulations and the prompt K/V are already shared or prepared once per request.
- Some steps took 9–11 s instead of 6.4 s while another process was loading.
- ComfyUI on the same Mac: not measured yet (the run was stopped); see open issues.

### Samples
`target/image-samples/anima/` holds prompt p1 (silver-haired schoolgirl under cherry blossoms), seeds 100 and 101, for all five presets, with JSON sidecars, plus `anima-turbo_1024_seed1.png`.
- `illustrij-a1-turbo` stays close to stock A1: the same semi-realistic shading, a different composition.
- `illustrij-tinker-turbo` drifts toward a realistic, painterly look and follows colours less well (silver hair came out blonde, blue eyes grey).
- So the stock modes stay the default; the LoRA modes are labelled approximate.

## Open issues
- **Runs not done yet** (the GPU went to the user's server tests):
  - ComfyUI `anima_ref.py e2e` timing baselines: Turbo 1024² at 8 steps, A1 720×1280 at 12 steps.
  - Peak memory footprints (`/usr/bin/time -l`) of `anima-turbo`, `illustrij-a1`, `illustrij-a1-turbo`.
  - The p2/p3 sample prompts (knight, cyberpunk street) for the side-by-side.
  - Anima Base v1.0. Its checkpoint uses the `net.` prefix; detection is unit-tested, but the real-file run waits for the download, which keeps stalling on the HF CDN.
  - A server request with the `lora` field.
- **LoRA merges cost 6–8 s per DiT load.** A cache of merged f16 weights, keyed by checkpoint, LoRAs and strengths, would remove that on a server that reloads per request.
- **Speed:** the DiT runs at ~70% of f16 peak. What is left is kernel tuning: attention is ~22% of FLOPs at 1024² and more at larger sizes; the MLP GEMM shapes are 2048↔8192. Cross-step caching stays off for 8-step Turbo.
- **cfg-interval guidance** (skip the uncond branch for part of the schedule) is untested. It could save ~25% on the stock Illustrij modes.
- **Downloader:** HF/Civitai transfers sometimes stall. The downloader now times out (30 s connect, 120 s read) and resumes on rerun, but it does not retry by itself.
- **T5 tokenizer:** special tokens in prompt text (`</s>`, `<extra_id_N>`) are matched naively, by earliest and longest match. That fits ComfyUI for realistic prompts but is not proven in general.
- **Untested formats:** fp8 and GGUF Anima checkpoints load through the generic dense path, but no real file has been tried.
