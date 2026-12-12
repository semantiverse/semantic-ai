# MOSS-Image and its finetunes

MOSS-Image is OpenMOSS's 5B text-to-image DiT (released 2026-10-16, Apache-2.0). It is
conditioned on the last hidden state of **Qwen3.5-9B** and decodes with the **FLUX.2 VAE**.
There are two official checkpoints:
- **Base**: undistilled, for finetuning.
- **SFT**: Base finetuned on curated data, recommended for generation.

Community finetunes, merges and turbo LoRAs exist on Civitai ("MOSS Image" base model). This
file records the architecture, where each fact comes from, how the engine implements it, and
what is still unverified.

Code:
- `src/moss/`: DiT, text encoder, LoRA side path, loader.
- `src/vae/flux2.rs`: the VAE.
- `src/te/qwen35.rs`: the Qwen3.5 text tower with Gated DeltaNet.
- In the core crate: `config/moss.rs`, `prompt.rs` (`moss_prompt`) and `gguf_meta.rs`
  (`ModelFamily::Moss`).

## Sources
- Official repository `github.com/OpenMOSS/MOSS-Image` (README, sampling defaults) and HF
  `OpenMOSS-Team/MOSS-Image-Base` (rev `85975793`):
  - `pipeline_moss_image.py`: the reference DiT `MOSSImageTransformer`, the scheduler
    `MOSSImageScheduler` and the pipeline.
  - `transformer/config.json`, `text_encoder/config.json`, `vae/config.json`,
    `scheduler/scheduler_config.json`, `tokenizer/*`.
- ComfyUI native support, PR #17095 (merge commit `e087d8f6`):
  - `comfy/ldm/moss_image/model.py`, `comfy/text_encoders/moss_image.py`
  - `comfy/model_detection.py`, `supported_models.MOSSImage`, `model_base.MOSSImage`
  - `comfy/lora.py`: fused-qkv LoRA mapping.
- Comfy-Org repackage `Comfy-Org/MOSS-Image`. Only the safetensors headers were read (HTTP
  range requests); no weights were downloaded.
- The ComfyUI template workflows `image_moss_image_t2i.json` and
  `image_moss_image_base_t2i.json` (Comfy-Org/workflow_templates).
- transformers 5.25 `models/qwen3_5/modeling_qwen3_5.py` and diffusers 0.43
  `AutoencoderKLFlux2`: the reference implementations of the TE and the VAE that the tiny
  fixtures are generated from.
- Civitai API: models 3005406 (official mirror), 3006599 / 3038322 /
  3063613 (turbo LoRAs) and 3015382 (turbo checkpoint).

## DiT (`MOSSImageTransformer`; ComfyUI `comfy/ldm/moss_image/model.py`)
Config: `dim 3072, ffn_dim 8192, num_heads 24 (head_dim 128), num_layers 42, text_dim 4096,
freq_dim 256, latent_channels 128, rope_base 10000`. ComfyUI derives these from the weights:
- `dim = shared_block_modulation.weight.shape[0] / 6`
- `ffn = layers.0.proj.ffn_up_gate.weight.shape[0] / 2`
- `heads = dim / 128`
- `fused_qkv = layers.0.proj.qkv.weight` present

It is a **single-stream** transformer: image tokens first, then text tokens, joint full
attention, with no masks (each sample is run at its true text length).

- **Inputs.** The latent is `[B, 128, H/16, W/16]` (the FLUX.2 VAE's 32 channels at /8,
  patchified 2×2). Tokens are `x.flatten(2).transpose(1, 2)`, then `video_embedder`
  (`Linear(128 → 3072)`, with bias).
- **Timestep.**
  - The sinusoid is `[cos, sin]` of `t · 10000^(-i/128)`, with `t = 1000 · sigma` (ComfyUI
    `flux.layers.timestep_embedding`, `time_factor = 1000`, with model multiplier 1; the
    official pipeline passes `scheduler.timesteps = 1000 · sigma`).
  - `time = Linear(3072,3072)(silu(Linear(256,3072)(sinusoid)))` (`time_embedding.0/2`).
  - There is **one shared modulation** for all blocks:
    `shared_block_modulation(time)` → `[6, 3072]` =
    `shift_a, scale_a, gate_a, shift_f, scale_f, gate_f`.
    `video_head_modulation(time)` → `[2, 3072]` = `shift, scale` of the final layer.
  - These depend only on sigma, so the engine computes them once per step in `prepare`.
- **Text embedder.** This is a refiner (`text_embedder.*`), run once per prompt (it does not
  depend on sigma):
  - `proj`: `Linear(4096 → 3072)`, with bias.
  - Then 2 `TextBlock`s, each:
    - `x += proj(attn(qkv(rms(x))))`, with `qkv` and `proj` biased, per-head RMS q/k norms
      and rope at the text positions.
    - `x += ffn_down(situ(ffn_up(rms2(x)), ffn_gate(rms2(x))))`, all biased.
  - The norms are RMSNorm, eps 1e-6, with a plain weight (`x̂ · w`, not `1 + w`).
- **Blocks** (42), with no biases in the block linears:
  - `y = rms(x)·w1·(1 + scale_a) + shift_a`
  - `q, k, v = proj.q/k/v(y)`; Comfy-Org repacks fuse these into `proj.qkv` `[9216, 3072]`
    in the order q, k, v.
  - Per-head RMS `q_norm`/`k_norm` (weight), then split-half rope.
  - SDPA (scale `1/sqrt(128)`), 24 heads, no GQA.
  - `x += gate_a · proj.o(attn)`
  - `y = rms(x)·w2·(1 + scale_f) + shift_f`
  - `hidden, gate = proj.ffn_up_gate(y).chunk(2)`: the **first half is `hidden`, the second
    is `gate`**.
  - `x += gate_f · ffn_down(situ(hidden, gate))`
- **SiTU** (soft-capped gated unit):
  `situ(h, g) = (4·tanh(g/4)·sigmoid(g)) · (25·tanh(h/25))`. ComfyUI moves the 100 onto the
  residual gate (`gate_f · 100`); the result is the same.
- **Final layer.** `rms(x[:HW])·w·(1 + scale) + shift`, then `final_linear_video`
  (`3072 → 128`, no bias), then `[B, 128, H, W]` (token-major → channel-major). Text tokens
  are dropped.
- **Rope** (`_RoPE`; ComfyUI `EmbedND(axes_dim=[32]*4, theta=10000)`):
  - Four axes `(r, f, h, w)`, each with `head_dim/8 = 16` bands `1/10000^(i/16)`, so 64
    frequencies, axis-major.
  - Rotation pairs are `(j, j + 64)` (split half; `_rotate` / `rms_rope_split_half`).
  - Positions:
    - Image token `(row i, col j)`: `r = 0`, `f = T` (the text length), `h = i − (H−1)/2`,
      `w = j − (W−1)/2`. These are *fractional* for even sizes.
    - Text token `k`: `r = 0`, `f = k`, `h = w = 0`.
  - The text embedder uses the text part of the same table.
- **Precision.** The official default is bf16 weights with fp32 rope phases, and CFG and
  Euler in fp32. KBlueLeaf's "FP16-fixed" release exists because the stock residual stream
  overflows fp16, so **the engine keeps the residual stream in f32** and uses f16 only for
  GEMM operands and branch outputs, as for Krea 2.
- `rope.bands` (F32 `[16]`) is a constant buffer in the files; it is ignored, as in ComfyUI.
- `layers.N.comfy_attention.config` (U8 JSON, e.g. `{"attention": "comfy_kitchen_int8"}`) is
  a ComfyUI runtime hint in the int8 files, and is ignored.

### Model sampling and guidance
- **Flow matching:** `denoised = x − sigma · v`.
  - ComfyUI: `ModelSamplingDiscreteFlow`, shift 5, multiplier 1, so
    `sigma(t) = 5t / (1 + 4t)` over a 1000-entry table.
  - The official `MOSSImageScheduler` snaps the shifted `linspace` to the same 1000-step
    training grid, so it equals ComfyUI's `simple` on that table up to the snapping.
  - Ours: `FluxSampling::discrete_flow(5.0)` (`MOSS_SHIFT`).
- **Official defaults (README):** Euler, 50 steps, cfg 3, shift 5, and the negative branch
  run with **block 22 skipped** (`uncond_skip_layers=[22]`).
- **ComfyUI templates:**
  - 25 steps, cfg 2.5, `er_sde`, `simple`, 1024², `flux2-vae_small`.
  - `SkipLayerGuidanceDiTSimple(single_layers="22", start 0, end 0.5)`, which skips block 22
    in the uncond pass while `sigma >= percent_to_sigma(0.5)` (= 0.8333 at shift 5).
  - Negative prompt: empty, or "nsfw, worst quality, bad anatomy, watermark, jpeg artifact".
- **Ours:** `GenerateRequest::uncond_skip` (layers, start, end in percent; ComfyUI's
  semantics) and the catalog mode field `uncond_skip`.

## Text encoder: Qwen3.5-9B (`Qwen3_5Model`, text part)
`text_config`:
- 32 layers, hidden 4096, intermediate 12288, vocab 248320, rms eps 1e-6, SiLU MLP.
- `layer_types`: 3 × `linear_attention` then 1 × `full_attention`, repeated 8 times
  (`full_attention_interval 4`).
- **Full attention:**
  - 16 q heads, 4 kv heads, head_dim 256.
  - `attn_output_gate`: `q_proj` outputs `[q | gate]` per head (2 × 256).
  - The output is multiplied by `sigmoid(gate)`.
  - q/k RMS norms (zero-centred weights, `1 + w`).
  - **Partial rope:** factor 0.25, so 64 of 256 dims, theta 1e7.
  - `mrope_interleaved` with sections [11, 11, 10]: for text all three position ids are
    equal, so this is plain 1-D rope on the rotary dims.
- **Linear attention** (Gated DeltaNet):
  - `in_proj_qkv` (`[8192, 4096]`: q 16×128, k 16×128, v 32×128), `in_proj_z` (4096),
    `in_proj_a`/`in_proj_b` (32 each).
  - A causal depthwise `conv1d` (kernel 4) over qkv, then SiLU.
  - q and k are L2-normalized and repeated to 32 heads.
  - `g = −exp(A_log) · softplus(a + dt_bias)`, `beta = sigmoid(b)`.
  - The gated delta rule.
  - The output goes through `RMSNormGated(norm.weight)·silu(z)`, then `out_proj`.
- **RMSNorm** is Qwen3-Next style, `x̂ · (1 + w)` (weights stored zero-centred), except the
  gated norm of the linear attention (`x̂ · w`).
- **Output:** the **last hidden state after the final norm** (`layer="last"`). The full
  32-layer stack runs, with no early exit, unlike Krea 2's taps.
- **Template** (`apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)`;
  ComfyUI `MOSSImageTokenizer`):
  ```
  <|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n
  ```
  - All tokens are kept; there is no system prompt and nothing is dropped.
  - Max 4096 tokens (official).
  - The tokenizer is Qwen2-style byte-level BPE (`tokenizer.json`, 248044 merges vocab + 33
    added tokens, NFC, the Qwen 3.5 split regex).
- **Files:**
  - Comfy-Org `qwen3.5_9b_int8_convrot.safetensors` (9.75 GB): language model linears and
    `embed_tokens` are int8 ConvRot (group 256, per-row scale); `lm_head`, `visual.*` and
    `mtp.*` are not needed.
  - `qwen3.5_9b_bf16.safetensors` (19.3 GB).
  - `qwen3.5_9b_w4a8_gptq.safetensors` (7.3 GB, GPTQ; **not supported**: int8 ConvRot is the
    source).
  - Keys are `model.language_model.*`.
- **Memory on 16 GB.**
  - Text-only weights are ≈ 7.9 B (embedding 1.0 B, 32 layers ≈ 6.9 B).
  - At Q8_0 that is ≈ 7.5 GB of projections plus the embedding table, which is read by rows
    from the file (never loaded whole).
  - It runs as its own stage and is released before the DiT loads; the planner already does
    this.
  - The TE file is converted once into the conversion cache: a GGUF with the language model
    only, linears at Q8_0 (or Q4_0 with `--te-quant`), small tensors f32.

## VAE: FLUX.2 (`AutoencoderKLFlux2`)
- An SD-style KL autoencoder with 32 latent channels at 8× compression. The encoder has
  `block_out_channels [128, 256, 512, 512]`, 2 resnets per level, GroupNorm(32), SiLU, and a
  mid block with one single-head attention.
- `quant_conv`/`post_quant_conv` are 1×1.
- Two decoder sizes ship:
  - `flux2-vae.safetensors` (336 MB, ldm/Comfy key names, decoder `[128, 256, 512, 512]`).
  - `flux2-vae_small.safetensors` (250 MB, diffusers key names, decoder
    `decoder_block_out_channels [96, 192, 384, 384]`). The official HF `vae/` is this small
    decoder.
- `bn` (BatchNorm2d over 128 channels, eps 1e-4): **the sampler space is the BN-normalized
  patchified latent**. Decoding: `z·sqrt(var + eps) + mean`, then unpatchify (channel
  `c·4 + dy·2 + dx` → `[32, 2H, 2W]`), then `post_quant_conv`, then the decoder, then clamp
  to [-1, 1]. Encoding is the inverse, using the posterior mean.
- **Previews:** ComfyUI `latent_formats.Flux2` gives 32×3 `latent_rgb_factors` + bias over
  the unpatchified 32 channels.

## Checkpoint formats and conversion
- **Comfy-Org files have no name prefix**, and repacked files fuse `proj.qkv`. The int8 files
  are `comfy_quant` `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`
  on every block linear (I8 + F32 `weight_scale [N, 1]`); everything else is bf16.
- **DiT conversion** (`convert.rs`, family-aware): block linears (`layers.*` and the text
  embedder's `blocks.*` linears) are re-quantized; everything else is f32.
- **Quant choice for MOSS: Q8_0.**
  - The block linears are 4.76 B parameters: **5.06 GB at Q8_0** (2.68 GB at Q4_0), ≈ 5.6 GB
    with the f32 rest.
  - The Metal path unpacks each slab to f16 for a dense f16 GEMM anyway. Q8_0 only doubles
    the unpack read traffic, ≈ 25 ms per evaluation against ~10 s of GEMMs at 1024², so it
    is not slower.
  - Re-quantizing an int8 per-row source to Q8_0 (per-32 scales) is near-lossless, whereas
    Q4_0 would be a second 4-bit loss on top of int8.
  - A ~7 GB DiT stage fits a 16 GB M1/M2 with the TE released.
  - **Measured** (M2 Pro, parity vs ComfyUI's f32 reference on the dequantized int8 weights,
    512², sigma 0.95 / 0.5 / 0.1): Q8_0 6.2e-3 / 2.2e-2 / 2.0e-2 (the same with f32
    activations, so this is the requantization), Q4_0 9.3e-2 / 3.2e-1 / 3.0e-1, at the same
    step time (10.9 s at 1024²). Q8_0 is the default; `--dit-quant q4_0` stays available for
    8 GB machines.

## Finetunes and LoRAs
- **Community finetunes** (Civitai, base model "MOSS Image") are usually Comfy int8 ConvRot
  or bf16 single files with the Comfy-Org layout. Many are merges of SFT or Base with LoRAs,
  and which base a merge started from is often not stated. Photoreal finetunes typically
  recommend cfg 2.5, ~25 ER-SDE / simple steps, shift 5 and portrait sizes around 1152×1440.
  Private entries go in the git-ignored `catalog/private.yaml`.
- **Turbo LoRAs** (ComfyUI/kohya format: `diffusion_model.layers.N.proj.{q,k,v,o,
  ffn_up_gate,ffn_down}.{lora_down,lora_up,alpha}`):
  - They address **separate q/k/v**. On fused-qkv checkpoints they apply to row slices of
    `proj.qkv`, as in ComfyUI's `lora.py`.
  - `MossDitOptions::lora` (`moss::LoraMode`):
    - `Merge` (the default on Q8_0, `Auto`): merged into the quantized weights at load on the
      device (one f16 GEMM per 16 MiB slab, then an in-place requantize kernel). Rounding is
      **dithered** (`floor(v/d + u)` with a hashed `u`): a distilled LoRA's per-weight update
      is mostly below half a Q8_0 step, so round-to-nearest dropped ~37% of it (measured at
      real shapes, `tests/moss_merge.rs`; the first real-weight run was 0.57–0.70 off).
    - `Side` (the default on Q4_0): `y += s · B(A x)` per step, exact on top of the stored
      weights, +8% per step at rank 128.
    - `MergeDense`: dense f16 weights (~9.5 GB): runs out of Metal memory on 16 GB; for
      larger Macs.
  - **Measured** with the akhaliq 4-step LoRA (rank 128) at 1024²: Merge 10.79 s per step
    (load +0.3 s), Side 11.64 s. Parity vs an exact unmerged f32 reference (512²): Merge
    0.118 / 0.067 / 0.026, Side 0.112 / 0.066 / 0.023 at sigma 0.95 / 0.5 / 0.1. The
    distilled model amplifies weight perturbations: ComfyUI's own merged-and-requantized
    LoRA is 0.072 / 0.041 / 0.017 from the exact one.
  - `akhaliq/MOSS-Image-SFT-4-steps` v2 (HF, Apache-2.0; `moss_image_sft_4step_v2.0`, fp32
    rank 128, alpha 128; Civitai 3006599 v3414934 is a rank-72 bf16 resize): for SFT ("also
    on Base"), 4 steps, cfg 1. The author's ComfyUI workflow uses euler / **simple** (sigmas
    1, .9375, .833, .625); it was trained on the official scheduler's anchors (t =
    1000/910/717/24), which ComfyUI's **normal** reproduces exactly. Both give good images
    (A/B on the fisherman prompt: simple slightly crisper); the `turbo` mode keeps the
    author's simple.
  - lvladikov SFT-Distill-4step (v3490837): rank 64, sigmas 1, .91, .717, .024
    ("normal ≈ these").
  - HaDeS 8-step Base v2.0 (3038322 v3489258).
  - **HaDeS 8-step SFT v1.0** (3038322 v3486082; the `hades8` mode): rank 2 on blocks
    24-41, kohya keys with alpha, fused qkv; DMD + regression (HaDeS MOSS Suite
    `tools/moss_dmd_train.py`). 8 Euler / simple steps, cfg 1, shift 5, strength 1.
    `LoraMode::Auto` keeps LoRAs of rank <= 16 unmerged (side path nearly free, exact).
    The author also suggests 15 steps at cfg 2.5 with strength 0.35-0.5 as a hybrid.
  - Fast-12 OPD (3063613, SFT only): tried as a mode and removed (2026-12-04). It is niche
    (250 downloads, self-reported quality only, "OPD s500"), and the user found it much worse
    than the 4-step turbo on complex prompts. A static check found our setup matching the
    author's workflow (keys, scale, euler/normal, shift 5, cfg 1); the only difference was
    the merge into Q8_0, which `Auto` now avoids for low-rank LoRAs only.

## Verification

### Tiny random weights (Linux CPU, `cargo test`)
- DiT: `tests/moss_dit.rs` vs the official `MOSSImageTransformer`
  (`tests/data/moss_tiny_ref.py`): ~2e-7 rel L2, separate and fused qkv, guided with a
  different-length negative and a skipped block, kohya LoRA side / merged.
- Conversion: `tests/moss_convert.rs` (Comfy int8 ConvRot and bf16 → Q8_0 GGUF),
  `tests/moss_merge.rs` (LoRA merge at real block shapes, per linear).
- TE: `tests/moss_te.rs` vs transformers' `Qwen3_5TextModel` (`qwen35_tiny_ref.py`): 1.6e-6;
  int8 ConvRot → Q8_0 GGUF; tokenizer goldens (`moss_tokens_ref.json`, with the real
  `tokenizer.json` via `MOSS_TOKENIZER`).
- VAE: `tests/flux2_vae.rs` vs diffusers' `AutoencoderKLFlux2` (`flux2_vae_tiny_ref.py`):
  < 1e-5, diffusers and ldm key layouts, encode, tiling.

### Real weights vs ComfyUI (M2 Pro, `tests/parity_moss.rs`, `scripts/reference/image/moss_ref.py`)
ComfyUI `a277b5bf2` on the CPU in f32. Its int8 layers are switched to dequantize-and-f32
(`_full_precision_mm`), since the default W8A8 `_int_mm` also quantizes the activations and
takes ~1 h per evaluation on the CPU.
- Tokens: our template and tokenizer give ComfyUI's `MOSSImageTokenizer` ids exactly (4
  prompts: plain, empty, CJK + escapes + weights syntax + emoji, JSON layout).
- TE (Q8_0 GGUF of the int8 file): last hidden state 1.7–3.1e-2. Through the DiT this is
  negligible: velocity 9.4e-3 vs 6.2e-3 with ComfyUI's own conditioning at sigma 0.95, equal
  at 0.5 and 0.1.
- DiT: see "Checkpoint formats" (Q8_0) and "Finetunes and LoRAs" (LoRA). The negative branch
  with block 22 skipped: 6.6e-3.
- VAE (small and full decoders): f32 decode 4e-7, encode 3e-6; f16 decode 2.1e-4, encode
  2.8e-3.

## Measured on the M2 Pro (16 GB), 1024², prompt to PNG

| Run | Time | Breakdown |
|---|---|---|
| `moss-turbo` (SFT + 4-step LoRA, 4 Euler steps, cfg 1) | **53 s** | TE load 3.1 s + encode 0.3 s; DiT load 4.2 s (LoRA read + merge included); 4 × 10.8 s; VAE decode 1.9 s |
| `moss-quality` (25 ER-SDE steps, cfg 2.5, block 22 skipped in the first half) | **535 s** | 25 × 20.9 s (two evaluations per step); VAE 1.9 s |
| ComfyUI on the same Mac, turbo workflow (int8 files, MPS) | 129 s | load + encode 25.6 s, sampling 101.6 s (~25 s per step), decode 1.8 s; peak 11.6 GB |

- DiT step: 10.8 s at 1024² (4096 image + ~60 text tokens): 257 ms per block, ~4.5 TFLOP/s
  f16, near the M2 Pro's measured GEMM peak. Q4_0 runs at the same speed. Two blocks (40, 41;
  max |q_norm·k_norm| 42 and 55) use f32 attention.
- Peak footprint: 7.5 GB (TE stage: 7.4 GB of Q8_0 weights; the DiT stage ~6.7 GB).
- TE: Q8_0 GGUF of the language model (7.9 B parameters) loads in 3.0 s; a 50–100-token
  prompt encodes in 0.3–0.6 s, mostly the gated delta rule on the host. The first run of a
  new binary takes ~10 s longer, while macOS compiles candle's quantized Metal kernels once
  (cached per executable).
- VAE decode at 1024²: 1.9 s (small decoder; full 2.8 s), encode 1.6 s, after moving the 3×3
  convs to banded im2col + candle's f16 GEMM (2–3× the old implicit-GEMM kernel, shared with
  the Wan VAE and the upscalers) and a narrow kernel for `conv_out`. Before: 4.05 s.
- Native 1024² is the target (small-then-upscale is visibly worse, see TODO.md).

## Open issues
- Real-weight runs not done: MOSS-Image Base (not downloaded); community finetunes that need
  `CIVITAI_TOKEN` (the private catalog entry, and the Civitai copies of turbo LoRAs).
- `normal` vs `simple` for the 4-step LoRA: one A/B only.
- Layout prompts (the JSON format of `MOSSImageLayoutPrompt`) pass through as text; there is
  no node or UI for building them.
- Latent previews use ComfyUI's linear Flux2 factors; a TAE (`taef2`) would be sharper.
- The TE's gated delta rule runs on the host (~5 ms per token per 24 layers); a Metal kernel
  would matter only for very long prompts.
- The quality mode costs two evaluations per step for 25 steps (~9 min at 1024²); cfg
  truncation or a distilled CFG would be the way to make it faster, at some quality cost.
