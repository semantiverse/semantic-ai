# Krea 2 txt2img reference fixtures

`krea2_ref.py` computes reference tensors for `crates/semantic-image-*` with **ComfyUI's own
modules**, imported in-process (`--comfy <ComfyUI dir>`, ComfyUI-GGUF under `custom_nodes/`).
Nothing is reimplemented on the Python side except the mock model of the sampler fixture and the
torch-free coefficient port `er_sde_coeffs.py`.

```
scripts/reference/image/generate_image.sh <out dir> [tokens|sampler|te|vae|e2e|dit ...]
PARITY_FIXTURES=<out dir> cargo test -p semantic-image-local --release --test parity -- --ignored
```

`generate_image.sh` documents the env vars (`COMFYUI_DIR`, `COMFY_PYTHON`, `KREA2_DIT`, `KREA2_TE`,
`KREA2_VAE`). Without `COMFYUI_DIR` it clones the pinned revisions into a uv venv with CPU torch.

Reference run (2026-11-30): Mac mini M2 Pro 16 GB, ComfyUI `a277b5bf2` (v0.46.0), ComfyUI-GGUF
`6ea2651`, torch 2.15, and these weights:
- DiT `Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf`
- TE `qwen3vl_4b_fp8_scaled.safetensors`
- VAE `qwen_image_vae.safetensors`

The fixtures live on the Mac in `~/semantic-ref/fixtures`. A copy is on the Linux box in the session
scratchpad `fixtures/`.

## Conventions

- Every fixture is a **safetensors** file. Float tensors are **f32**, except the explicitly
  `f64` sampler entries, which are F64. Token ids are **I64**. 8-bit images are **U8**.
- The safetensors `__metadata__` holds the settings (JSON-encoded values), the model file
  names and the ComfyUI/ComfyUI-GGUF git revisions.
- All stages except `e2e` run ComfyUI on the CPU with `--cpu --force-fp32 --fp32-unet --fp32-vae
  --fp32-text-enc`, so compute is f32. The weights are the real quantized files and are dequantized
  the way ComfyUI does it (see the notes below).
- Latents are stored **4D** `[B, 16, h, w]`. ComfyUI carries them 5D `[B, 16, T=1, h, w]`; the time
  axis is squeezed out.
- "Model space" latent = what the sampler works on. "VAE space" `z = latent * std + mean`
  (`Wan21.process_out`, the per-channel constants in PLAN §5.3).

## tokens.safetensors + tokens.json (no weights)

`Krea2Tokenizer.tokenize_with_weights` (template applied, Qwen2 BPE from
`comfy/text_encoders/qwen25_tokenizer`) for 8 prompts. The prompts are in the `prompts` metadata and
in `tokens.json`. They are: the fox prompt, "a cat", the empty string, whitespace/tabs/newlines,
unicode (accents, CJK, Cyrillic, emoji), numbers/contractions, ComfyUI escape syntax, and code with a
literal `<|im_end|>`.

| name | dtype / shape | meaning |
|---|---|---|
| `p{i}.ids` | I64 `[L]` | full token ids, template included (what the TE runs on) |
| `p{i}.raw_prompt_ids` | I64 `[n]` | the HF tokenizer on the bare prompt, with no template and no Comfy preprocessing |

For every entry, `tokens.json` also has `template_end` (always 34) and `kept_ids = ids[template_end:]`,
the tokens whose hidden states form the conditioning.

## te.safetensors (Qwen3-VL-4B text tower, CPU f32)

`comfy.sd.load_clip(type=KREA2)`, then `clip.encode_from_tokens_scheduled`, which is the code path
of `CLIPTextEncode`. There are two prompts: `p0` = the fox prompt (55 tokens, 21 kept) and
`p1` = "a cat" (41 tokens, 7 kept).

| name | shape | meaning |
|---|---|---|
| `p{i}.ids` | I64 `[L]` | input ids (full sequence) |
| `p{i}.template_end` | I64 `[1]` | 34 |
| `p{i}.cond` | `[1, L-34, 12, 2560]` | **final conditioning**, layout (B, seq, tap, dim). Taps are hidden_states `[2,5,…,35]`. ComfyUI's flat `[1, L', 30720]` is this reshaped (tap-major within a token). |
| `p{i}.embed` | `[1, L, 2560]` | `embed_tokens` output = hidden_states[0] (full sequence) |
| `p{i}.layer0_out` | `[1, L, 2560]` | output of layer 0 = hidden_states[1] |
| `p{i}.layer1_out` | `[1, L, 2560]` | output of layer 1 = hidden_states[2]. `cond[..., 0, :]` equals `layer1_out[:, 34:]`. |
| `p{i}.layer34_out` | `[1, L, 2560]` | output of layer 34 = hidden_states[35]. `cond[..., 11, :]` equals `layer34_out[:, 34:]`. |

The per-layer taps cover the whole sequence, template included, because the LLM runs causally on
everything and only the output is sliced.

Weights: in the fp8_scaled file the 7 projections per layer are `float8_e4m3fn` with a per-tensor
f32 `weight_scale`. Everything else is bf16. With f32 activations, ComfyUI's linear uses **exactly
`f32(fp8) * scale`**: it matches an f32 matmul against that weight bit for bit. Note that
`QuantizedTensor.dequantize()` alone would round to bf16 (rel err 2e-3). Our Q8_0 GGUF TE has
slightly different weights, so compare it with a tolerance (PLAN §6.2). An fp8 safetensors path
should match to ~1e-4.

## sampler.safetensors (no weights)

Runs ComfyUI's `comfy.k_diffusion.sampling.sample_er_sde` and `sample_euler` with a deterministic mock
denoiser, in f32 (as ComfyUI does) and again in f64.
`model_sampling` = `ModelSamplingFlux(shift=1.15)` + `CONST`, built exactly as `model_base.model_sampling(FLUX)`.

Mock: `v(x, σ) = (x − x0)/σ + 0.2·tanh(x)`, `denoised = x − σ·v = x0 − 0.2·σ·tanh(x)` (via
`CONST.calculate_denoised`).
ER-SDE takes its noise from a `noise_sampler` that returns `eps[k]` on its k-th call. That call
happens on every step except the last one (σ_next = 0), so steps − 1 draws are used.

| name | shape | meaning |
|---|---|---|
| `ms.sigmas_table` | `[10000]` | `ModelSamplingFlux.sigmas` (`shift((i+1)/10000)`) |
| `ms.sigma_min`, `ms.sigma_max`, `ms.percent_to_sigma_1e-4` | `[1]` | 3.1575e-4, 1.0, 0.99996833 |
| `sigmas.{normal,simple}.{1,2,4,10,20,30}` | `[steps+1]` | `comfy.samplers.calculate_sigmas` |
| `sigmas` | `[11]` | = `sigmas.normal.10`, the input of the sampler runs |
| `noise` | `[1,16,8,8]` | x at step 0 |
| `mock.x0` | `[1,16,8,8]` | mock target |
| `eps` | `[10,1,16,8,8]` | injected noise. `eps[i]` is used at step i, and `eps[9]` is unused. |
| `er_sde.{f32,f64}.x` | `[11,1,16,8,8]` | x before step i (`x[0] = noise`), `x[10]` = result |
| `er_sde.{f32,f64}.denoised` | `[10,1,16,8,8]` | D_i |
| `er_sde.{f32,f64}.model_sigmas` | F64 `[10]` | σ the model was called with. `[0]` is 0.99996833 (offset first sigma) |
| `er_sde.{f32,f64}.sigmas_offset`, `.er_lambdas` | `[11]` | solver-internal σ list and `er_λ = σ/(1−σ)` |
| `euler.{f32,f64}.x`, `.denoised` | as above | `sample_euler`, the same mock with no noise |
| `er_sde.coeffs` | F64 `[10, 13]` | per-step coefficients from the pure-Python port `er_sde_coeffs.py` (columns in metadata `er_sde.coeffs.columns`). Replaying them in f64 reproduces `er_sde.f64.x[10]` to 1e-7. |

`python3 er_sde_coeffs.py` prints the same table as JSON, with no torch needed, for hard-coded unit tests.

## vae.safetensors (Wan 2.1 / Qwen-Image VAE decoder, CPU f32)

`comfy.sd.VAE(sd)` → `VAE.decode(z)` with T=1 and a one-shot (untiled) decode. The input is the model-space
latent; the fixture applies `Wan21.process_out` first, as `KSampler`→`VAEDecode` would.
`d256.*` decodes a `randn(seed 42)` latent `[1,16,32,32]` → 256². `d512.*` decodes a 64×64 latent
(the metadata `d512.latent` says which: a center crop of the 1024² e2e result when available) → 512².

| name | shape | meaning |
|---|---|---|
| `d*.latent` | `[1,16,h,w]` | model-space input |
| `d*.z` | `[1,16,h,w]` | `latent·std + mean` (VAE input) |
| `d256.conv2` | `[1,16,32,32]` | after `conv2` (1×1) |
| `d256.dec.conv1` | `[1,384,32,32]` | after `decoder.conv1` |
| `d256.dec.middle` | `[1,384,32,32]` | after the middle block (Res, Attn, Res) |
| `d256.dec.up{2,3,7,11,14}` | `[1,C,H,W]` | after `decoder.upsamples[i]`: 2 = last 384-ch res block at 32², 3/7/11 = the three Resamples (→64², 128², 256²), 14 = last res block |
| `d256.dec.head_norm` | `[1,96,256,256]` | after `head[0]` (RMS_norm) |
| `d*.raw` | `[1,3,H,W]` | decoder output (≈[-1,1], unclamped) |
| `d256.image` | `[1,H,W,3]` | `VAE.decode` output = `clamp((raw+1)/2, 0, 1)`, channels last |
| `d*.image_u8` | U8 `[H,W,3]` | SaveImage: `clip(255·image).astype(uint8)` (**truncation**, not rounding) |

## dit.safetensors (Krea2 SingleStreamDiT, real Q4_0 weights, CPU f32)

The GGUF is loaded exactly like `UnetLoaderGGUF` (`gguf_sd_loader` + `GGMLOps`, default dequant).
`diffusion_model(x, σ, context)` is then called directly, i.e. what `BaseModel.apply_model` hands it:
the 4D latent, `timesteps = σ` (flux: `timestep(σ) = σ`) and the flat context.
Inputs: `x = randn(seed 7) [1,16,32,32]` (a 256² image), `σ = 0.7`, context = `te.safetensors:p0.cond`
(21 text tokens). The sequence is 21 text + 256 image tokens = 277.

| name | shape | meaning |
|---|---|---|
| `x` | `[1,16,32,32]` | input latent (model space) |
| `sigma` | `[1]` | 0.7 (= timestep) |
| `context_in` | `[1,21,12,2560]` | conditioning (= `te.safetensors:p0.cond`) |
| `img_in` | `[1,256,6144]` | `first(patchify(x))`. Patch features are ordered (c, ph, pw). |
| `t` | `[1,1,6144]` | `tmlp(timestep_embedding(σ, 256))`, used by `last` |
| `tvec` | `[1,1,36864]` | `tproj(t)`, the 6·F block modulation input |
| `pe` | `[1,1,277,64,2,2]` | RoPE matrices `[[cos,−sin],[sin,cos]]` per (token, freq pair). Text rows are identity. |
| `txtfusion.layerwise0`, `.layerwise1` | `[21,12,2560]` | after each layer-wise block (attention across the 12 taps, batch = tokens) |
| `txtfusion.projector` | `[1,21,2560,1]` | `projector` (12→1) output |
| `txtfusion.out` | `[1,21,2560]` | after the 2 refiner blocks |
| `context` | `[1,21,6144]` | `txtmlp(...)`: the hoistable text context |
| `block0.attn` | `[1,277,6144]` | block 0 attention output (`wo(out ⊙ σ(gate))`, before `pregate`) |
| `block0.mlp` | `[1,277,6144]` | block 0 SwiGLU output (before `postgate`) |
| `block{0,1,14,27}` | `[1,277,6144]` | the sequence `[txt(21), img(256)]` after block i |
| `last` | `[1,277,64]` | `last(x, t)` for all tokens |
| `out` | `[1,16,32,32]` | model output (velocity) = unpatchified `last[:, 21:]` |
| `l2.last`, `l2.out` | as above | variant with only blocks 0–1 |

Residual-stream magnitudes grow quickly: |x|max is about 2.7e3 after block 0, 6.7e3 at block 14 and
1.4e4 after block 27. That is still inside the f16 range (65504) but has less than 5× headroom, so
watch for overflow if the Metal path keeps the residual in f16. The CPU forward took 16.5 s on the
M2 Pro.

Variant `l2.*`: the same inputs with `blocks` cut to the first 2 (`--layers 2`), so `last` is applied
after block 1. Use it to validate a `--max-layers 2` Rust run cheaply.

Q4_0 dequant note: ComfyUI-GGUF computes `d * q` with `d` as **float16** (`dequant_dtype=None`) and
only then casts to f32. Each weight is therefore f16-rounded (≤ 2^-11 relative), whereas
ggml/candle multiply in f32. The effect on the output is far below the 1e-3 rel-L2 budget, but it is
not bit-exact.

## e2e_1024.safetensors / .json / .png (the ComfyUI workflow, MPS)

`krea2_ref.py e2e` runs the workflow through the real node code, in process:
`CLIPLoader(type=krea2)` → `CLIPTextEncode` (positive and an empty negative) → `UnetLoaderGGUF` →
`EmptySD3LatentImage` → `common_ksampler` (`KSampler`: seed 1550003098, 10 steps, cfg 1.0, `er_sde`,
`normal`, denoise 1) → `VAELoader` → `VAEDecode`. It uses the reference server's flags
(`--force-fp16 --use-pytorch-cross-attention`) on MPS. Two functions are wrapped only to *record*
values: `default_noise_sampler` (ε draws) and `latent_preview.prepare_callback` (per-step x).
The prompt is "A casual smartphone photo of a red fox sitting in a snowy forest, natural light".

| name | shape | meaning |
|---|---|---|
| `ids` | I64 `[55]` | prompt tokens |
| `cond` | `[1,21,12,2560]` | positive conditioning as computed on MPS (rel L2 2e-6 vs the CPU `te.safetensors:p0.cond`) |
| `noise` | `[1,16,128,128]` | `prepare_noise(seed)`, the initial x (x₀ = noise exactly, verified) |
| `sigmas` | `[11]` | KSampler sigmas (before the ER-SDE first-sigma offset) |
| `eps` | `[9,1,16,128,128]` | the ER-SDE noise draws, in order (MPS generator seeded with `seed`; the `+1` only applies on CPU) |
| `x_steps` | `[10,1,16,128,128]` | x before step i (`x_steps[0] == noise`) |
| `denoised_steps` | `[10,1,16,128,128]` | D_i |
| `latent` | `[1,16,128,128]` | KSampler output (model space, before `process_out`) |
| `image` | `[1,1024,1024,3]` | VAEDecode output in [0,1] |

`e2e_1024.png` is the SaveImage-equivalent PNG. `e2e_1024.json` holds the metadata plus timings and
memory.

Replaying `noise` + `eps` with our sampler and DiT should reproduce `latent` up to fp16/MPS noise
(ComfyUI ran the DiT in **fp16** on MPS; `unet_dtype=float16`). Do not expect pixel parity at 1024².

**ComfyUI baseline (to beat)**, M2 Pro 16 GB, MPS, Q4_0 GGUF, fp8 TE, bf16 VAE, 1024², 10 steps:

| stage | seconds |
|---|---|
| TE load + encode (pos + empty neg) | 0.4 + 5.2 |
| DiT load (lazy) | 0.1 |
| sampling, 10 steps | **540.5** (≈ 54 s/step; 35–62 s/step, slowed by swapping) |
| VAE load + decode | 1.2 + 12.3 |
| **total** | **559.7** |

Peak memory: `/usr/bin/time -l` *peak memory footprint* **15.27 GB**, max RSS 5.2 GB, MPS driver
allocation peak **13.8 GB** (`torch.mps.driver_allocated_memory`), MPS current-allocated peak
8.9 GB. The machine was swapping heavily during sampling (an idle ComfyUI server was also resident).
So the bar is "under ~9 min and without swap".

### e2e_256_cpu.* (CPU f32, 256², 2 steps)

The same graph with the CPU f32 flags, at 256² and 2 steps. It has the same tensor names
(`noise` `[1,16,32,32]`, `eps` `[1,…]`, `x_steps` `[2,…]`, …). It is the exact-arithmetic end-to-end
check: TE → DiT with sampler → VAE, with no fp16 anywhere. Here the noise sampler is a CPU generator
seeded with `seed + 1`.

## Anima (`anima_ref.py`)

`anima_ref.py` does the same for Anima, with ComfyUI's own modules in-process. It has three subcommands:
- `cond`: the Qwen3-0.6B hidden states, the T5 ids and weights, and the LLM adapter context for three prompts.
- `dit`: the raw DiT output for a fixed latent at sigma 0.95 / 0.5 / 0.1.
- `e2e`: the whole workflow on ComfyUI's default device, for timings.

`cond` and `dit` run on the CPU in f32. On the Mac:

```
cd /Applications/Data/Packages/ComfyUI
./venv/bin/python <repo>/scripts/reference/image/anima_ref.py --comfy . --out ~/work/anima/fixtures \
    cond --te $M/TextEncoders/qwen_3_06b_base.safetensors --dit $M/DiffusionModels/anima-turbo-v1.2.safetensors
./venv/bin/python ... dit --dit $M/DiffusionModels/anima-turbo-v1.2.safetensors --size 512
ANIMA_FIXTURES=~/work/anima/fixtures ANIMA_DIT=... ANIMA_TE=... ANIMA_QWEN_TOKENIZER=... ANIMA_T5_TOKENIZER=... \
    cargo test --release -p semantic-image-local --features metal --test parity_anima -- --ignored --nocapture
```

The tiny random-weight fixture of `tests/anima.rs` (`crates/semantic-image-local/tests/data/anima_tiny_ref.py`) runs on Linux without real weights.

## ReID reference mode (`reid_oracle.py`)

`reid_oracle.py` runs the ReID author's ComfyUI graph
(`yijunwang2/krea2-reid@da2d32b/workflow/krea2_reid_comfyui.json`) in-process and dumps what
`examples/reference_parity.rs` compares: the scaled reference pixels, every vision-tower
merger output (main and DeepStack), the positive conditioning (the 12 taps as Comfy produces
them, i.e. the shipping DeepStack-tap convention) with its reference latent, each model call's
input / sigma / denoised plus the initial noise, the Ostris patch's cached reference K/V (best
effort: tensors reachable from the model options), and the final PNG.

One-time setup on the Mac (nothing in the ComfyUI install changes):

```
mkdir -p ~/semantic-ref/custom_nodes && cd ~/semantic-ref/custom_nodes
git clone https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit && git -C ComfyUI-Krea2-Ostris-Edit checkout 7756566
# the adapter and Krea 2 Turbo Q4_0 into the models directory:
semantic-image download --preset krea2turbo-reference
```

- The script registers `~/semantic-ref/custom_nodes` and the models directory as extra paths of
  ComfyUI's `folder_paths`; ComfyUI-GGUF (installed) loads the same Q4_0 GGUF the Rust side
  uses, so the DiT comparison is exact-weight (pass the converted GGUF of an int8 finetune from
  `~/Library/Caches/semantic-image/converted/` for one). Comfy's graph uses
  `krea2_turbo_int8_convrot.safetensors` and `qwen3vl_4b_bf16`; with the Q4_0 GGUF and the
  installed `qwen3vl_4b_fp8_scaled` both sides read the same weights instead.
- Nodes are called through their `INPUT_TYPES` (inputs filled by type: CLIP, VAE, IMAGE,
  MODEL, CONDITIONING), so classic and V3 node APIs both work.
- Run it under the GPU lock: `~/work/bin/flock ~/work/gpu.lock caffeinate -i
  /Applications/Data/Packages/ComfyUI/venv/bin/python scripts/reference/image/reid_oracle.py ...`
  (`scripts/mac/reference_validate.sh oracle REF.png` does this for Turbo and an optional converted finetune).

Open questions it answers: the DeepStack tap convention (`reference_parity` reports the taps
with DeepStack added before and after the tap; Comfy's is the oracle), whether the K/V cache is
reachable for a direct comparison, and the end-to-end PSNR from the same initial noise.
