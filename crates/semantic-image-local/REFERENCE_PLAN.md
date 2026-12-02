# Character reference generation on Krea 2 Turbo and community Turbo finetunes

**Decision, 2026-12-01.** Implement ReID r32 with both Qwen3-VL image grounding and isolated clean-reference attention. Start the target from fresh noise. The adapter was trained on Raw with one same-person reference per example and evaluated on distilled Turbo. This gives us a stock Turbo oracle and exact reuse of reference K/V when the scene changes. Three views of one character and a converted community Turbo finetune (Q4_0) are separate release gates. I found no public demonstration establishing their combination. Publish capabilities per checkpoint, adapter and reference count. Keep Stable Yogi optional. [ReID card and examples](https://huggingface.co/yijunwang2/krea2-reid/blob/da2d32b1aaaa62fdba496e3d1bec856cc94238c3/README.md) · [serialized Comfy oracle](https://huggingface.co/yijunwang2/krea2-reid/blob/da2d32b1aaaa62fdba496e3d1bec856cc94238c3/workflow/krea2_reid_comfyui.json)

## First request and operating constraints

Accept previously unseen RGB images with an empty cache. Every character uses the same fixed adapter. The first request performs ordinary forward passes only; per-character training, fitting and embedding optimization are outside the API contract. A character slot is optional and saves repeated inference. Load and unload the VAE encoder, vision tower, language tower, DiT and VAE decoder sequentially as specified below. The first request needs no preparation by the caller.

Against the measured 189.6 s for eight text-only DiT steps, extra live image conditioning adds an estimated **11 s for one view or 35 s for three** across eight warm steps. On a cache miss the reference-only DiT pass adds roughly **3 s or 9 s**, respectively. The cold PNG ranges below budget another **2–12 s or 6–26 s** for visual/VAE encoding, loading and transfers. Those are allowances, with no isolated Mac measurements yet. Adapter execution and ordinary stage loads are included in the end-to-end ranges. Publish empty-cache latency alongside slot-hit latency; use the former when deciding whether arbitrary uploads are fast enough.

## Candidates in implementation order

| Route | Conditioning, artifact and settings | Evidence and decision |
|---|---|---|
| ReID | One shared 228,587,752-byte rank-32 adapter, strength 1. Per-view VAE + Qwen features, isolated reference-only pass at zero. Prepared RGB, 384² area for both branches, Turbo Euler/simple 8, CFG 1 (HF guidance 0 disables CFG), HF Turbo shift μ=1.15. | Author shows same face in new scenes, with wardrobe and pose changes. Age and texture can drift. Generic code loops over views, Ostris node exposes three slots. ReID training used exactly one. Primary candidate on both bases. [Weights and examples](https://huggingface.co/yijunwang2/krea2-reid/tree/main) · [Ostris nodes](https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit/blob/7756566160c4a1b24bb1bd9f0ff3ced1a83d7547/nodes.py) |
| Krea Identity Edit V2 | Raw-trained, author recommends Turbo 8/CFG 1 for restaging. R64 457,140,008 B, r128 914,188,768 B, full 1,828,285,728 B. Dual Qwen image grounding (longest side 768) + fitted VAE ref on target canvas. Full joint sequence [text,refs,target], current step modulation for all. Frame IDs 1,2. Starting boost 2 on subject, aligned for training geometry or beside to ease pose changes. Attention adds log(boost) only on target queries to selected reference keys. | Best independent likeness comparator. Two-source recipe uses a scene and a person, with distinct roles. No published three-view same-person result. No cross-step ref K/V. One 1024² ref adds 4096 VAE tokens before vision/text overhead. Full ref attention and larger image grids make this a costly fallback. V2 terms cover commercial use of outputs and services. General Edit V2 is a separate instruction adapter. [Card and files](https://huggingface.co/conradlocke/krea2-identity-edit) · [node math](https://github.com/lbouaraba/comfyui-krea2edit/blob/main/__init__.py) · [license](https://huggingface.co/conradlocke/krea2-identity-edit/blob/main/LICENSE_V2.md) |
| KonokoAz reference v1 | Qwen vision conditioning, numbered character/style roles, up to four images. Layered LoRA strength 1 on text fusion/input, 0 on body. Turbo 8/CFG 1. Detail levels 256/512/1024/1280 px. No clean-latent KV pass needed on its vision-only path. | Useful second multi-view trial if checkpoint becomes available. Training on ~2700 reference triplets, cartoon identity examples, partial character+style adherence and reported cloning from character sheets. Public node and examples available. Exact weight URL, size, training-base revision and three-view identity evidence unresolved. [Author](https://github.com/KonokoAz/ComfyUI-Krea2-Reference) · [weight availability issue](https://github.com/KonokoAz/ComfyUI-Krea2-Reference/issues/1) |
| AdwolfCzar multiref_step500 | 484,768,712 B, gated PEFT checkpoint. Separate VAE spans with cumulative width offsets (slot i at x+(i+1)W), Qwen labels “image 1”, “image 2”. Training 512px, max two refs, 2200 samples. Author's accelerated path adds official Turbo LoRA, 8/CFG 1/μ1.15. | Author reports correct referencing on six of six held-out anime examples at 1024. The test addresses distinct people/objects. It does not evaluate face identity from three views. Preserve its own packing if trialled. Direct stock Turbo/finetune transfer and isolated KV unsupported by evidence. [Card](https://huggingface.co/AdwolfCzar/reference-adapters-anima-krea2) · [files](https://huggingface.co/AdwolfCzar/reference-adapters-anima-krea2/tree/main/krea2) |
| Ostris edit and official Comfy style reference | Ostris is an inference/training interface. Its example loads the 457,111,760 B style LoRA. Generic defaults allow up to 1024² VAE and 384² vision each. Stock Comfy template uses the style LoRA, TextEncodeQwenImageEditPlus, index_timestep_zero, Euler/simple 8, CFG 1. Generic EditPlus takes three image inputs. | Good wiring/parity control. The author demonstrates style transfer. Zero-time modulation alone still permits joint attention and changing deeper ref states. Only enable isolated KV for adapters trained with that graph. Use the ReID author's custom graph for identity parity. [Ostris](https://huggingface.co/ostris/Krea2OstrisEdit) · [style adapter](https://huggingface.co/ostris/krea2_turbo_style_reference) · [stock workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_int8_image_style_reference.json) · [stock node/template](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_qwen.py) |

The OzzyGT modular blocks provide vision-only, append and prepend controls for comparisons. They use existing community weights. None of the candidate sources supplies finetune-specific identity results. Avoid combining different adapters’ position schemes or stacking two identity adapters by default. [Modular blocks](https://huggingface.co/OzzyGT/krea2_reference_blocks)

## Artifacts and adapter contract

Use the project's existing Qwen3-VL-4B text weights/tokenizer, Wan/Qwen Image VAE with encoder and decoder (253,806,246 B), and selected Turbo Q4_0 (stock molbal 8,314,016,800 B on disk) or a locally converted int8 ConvRot community finetune. Preserve that conversion fingerprint including ConvRot transformation. Add ReID and Qwen's standalone F16 vision projector, approximately 836 MB, SHA256 256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331. It contains the ViT and all mergers. The optional Q8_0 projector is ~454 MB and needs a separate quality test. Treat Comfy BF16 as the vision oracle. [DiT](https://huggingface.co/molbal/krea2-gguf/tree/main) · [VAE](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/main/split_files/vae) · [projectors](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/main) · [adapter](https://huggingface.co/yijunwang2/krea2-reid/tree/main)

Small safetensors JSON-header ranges verified 512 tensors in ReID and the Ostris style checkpoint. ReID has 256 A/B pairs. Import all three namespaces: `diffusion_model.blocks.{0..27}`, `diffusion_model.txtfusion.layerwise_blocks.{0..1}` and `diffusion_model.txtfusion.refiner_blocks.{0..1}`. Targets in each are `attn.{gate,wq,wk,wv,wo}` and `mlp.{gate,up,down}`, each suffixed `.lora_A.weight` [r,in], `.lora_B.weight` [out,r]. DiT widths are 6144, KV 1536, MLP 16384; fusion uses 2560, KV 2560, MLP 6912. Rank/alpha 32/32 for ReID. A loader that patches only the 28 DiT blocks silently misses 32 fusion projections. Reject unmapped pairs, duplicate targets, mismatched shapes, and unknown scale conventions. The V2 identity r64 header has 768 BF16 tensors including per-target `.alpha` scalars alongside A and B. Use its own stored scaling when implementing that comparator. [Reference loader](https://huggingface.co/yijunwang2/krea2-reid/blob/da2d32b1aaaa62fdba496e3d1bec856cc94238c3/pipeline.py)

Use the logical pre-fusion projection y = xWᵀ + strength·(alpha/r)·(xAᵀ)Bᵀ. Implement the unmerged path first. Apply deltas before QK norm, attention gate or SwiGLU, including cached-reference prefill. Match every fused/row-permuted projection in dit/load.rs by permuting B outputs or adding in original row order. Handle lazy text-fusion loading too. Avoid the generic dense fallback in lora.rs for quantized model tensors. One functional adapter serves all characters, so changing a character never requires changing weights. If side GEMMs dominate, benchmark adding BA into the existing per-layer f16 unpack slab, or a separately versioned offline merged Q4_0 from the highest precision available after undoing ConvRot in the proper basis. Requantizing existing Q4 weights creates another source of likeness drift. Never materialize the full dense model in RAM.

## Work package A — DiT and cached attention

Extend dit/krea2.rs with explicit joint-zero-time, isolated-reference and ordinary text-only modes. Preserve the current experimental ref-latent behavior for its callers. For ReID, take normalized clean VAE [B,16,H/8,W/8]. Pack 2×2 in channel, dy, dx order, raster token order, yielding [B,R,64], R=HW/256. Use existing image projection. Each view starts its own spatial grid with DiT IDs (1+i,y,x) for zero-based view i. Target is (0,y,x), text (0,0,0). Existing rotary axes (32,48,48). All references together make one sequence in supplied order. Run only these tokens through all 28 blocks at flow time zero, including modulation, residuals, attention gates and MLPs. At each layer retain K after norm and RoPE, V before repeat, [B,12,R,128]. Reference queries see the whole ordered reference set and cannot see target or text. Cache the set jointly; moving or appending a view can change earlier views’ deeper K/V. [Pinned reference implementation](https://huggingface.co/yijunwang2/krea2-reid/blob/da2d32b1aaaa62fdba496e3d1bec856cc94238c3/pipeline.py#L501)

Denoise live [text,target] at current flow time. Per block use live Q with both live and cached reference K/V in one softmax. Use a split-source tiled SDPA with shared online maximum and denominator, or concatenate unexpanded KV for the correctness implementation. Respect 48 Q heads / 12 KV heads and high-range blocks 0 and 26. Never allocate a full attention probability matrix. Project/unpatchify only target rows and update only target latents. Fixed ref tokens have no sampler state. Isolated attention is the mathematical reason reuse is exact. A zero timestep on a bidirectionally attending reference does not give that property.

**Acceptance.** Compare isolated cached versus an explicit block-masked forward pass (ref→refs only, live→all) for two target noises and two prompts. Compare per-layer K/V and target velocities at first/middle/last steps, one and three views including unequal ARs. Assert reference-cache independence of prompt and target noise, sensitivity to ordered reference content, exact target dimensions, finite high-range blocks, complete LoRA mapping, and unchanged text-only outputs with the feature disabled.

## Work package B — Qwen grounding and prompt

ReID uses the Krea description system turn. The stock Qwen-Image EditPlus node uses a longer editing instruction, with different prefix handling. Store template and prefix trim with each recipe. The exact ReID UTF-8 prompt is the following concatenation (escape sequences denote newlines). For each image concatenate the numbered marker with no separator, then append the scene prompt and suffix. No added newline or space between the last marker and prompt. [Pinned prompt encoder](https://huggingface.co/yijunwang2/krea2-reid/blob/da2d32b1aaaa62fdba496e3d1bec856cc94238c3/pipeline.py#L914)

```text
prefix = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
view(i) = "Picture {i}: <|vision_start|><|image_pad|><|vision_end|>"   # i starts at 1
suffix = "<|im_end|>\n<|im_start|>assistant\n"
```

Expand marker IDs 151652 / 151655 / 151653 with one pad per merged feature. Preserve entire image spans; reject prompts exceeding a declared total budget instead of truncating inside a view. For three same-person views, describe one character and request one subject in the scene. Allow different outfits only when requested. Reserve all images in marker order. Retain the HF hidden-state tuple indices 2,5,…,35 (index 0 is embedding output; verify existing TE tap convention). Trim 34 leading system tokens after extraction and retain image, user and assistant-suffix rows [B,S,12,2560]. Derive timestep schedule from the target geometry per recipe, independently of reference count.

Implement the visual tower in Rust with selectable CPU/Metal tensor ops. Canonical HF prefix `model.visual.`: `patch_embed.proj.{weight,bias}` [1024,3,2,16,16] plus bias, `pos_embed.weight` [2304,1024]; 24 `blocks.i.{norm1,norm2,attn.qkv,attn.proj,mlp.linear_fc1,mlp.linear_fc2}.{weight,bias}`. Hidden 1024, 16 heads × 64, FF 4096, LayerNorm eps 1e-6, tanh-approx GELU in blocks. Duplicate each still frame across temporal pair. Bilinearly interpolate learned 48×48 positions with aligned corners, use 2D vision RoPE and bidirectional attention independently per image. Pack patches merge-cell-major (grid_t, outer_y, outer_x, inner_y, inner_x, C, temporal, patch_y, patch_x). Main `merger` normalizes width 1024 before spatial grouping; `deepstack_merger_list.{0,1,2}` normalizes width 4096 after grouping. Each uses `norm`, `linear_fc1` [4096,4096], `linear_fc2` [2560,4096] with bias and exact GELU between projections. Capture after visual blocks 5/11/17 and final after 23. Main merge replaces language image-pad embeddings. Add three deep features at those positions after text decoder blocks 0/1/2. [HF config](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json) · [tensor index](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/model.safetensors.index.json) · [Comfy vision tower](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/qwen3vl.py)

GGUF uses `v.patch_embd.weight` and `.weight.1` for the two temporal halves, one bias; `v.position_embd.weight`, `v.blk.i.{ln1,ln2,attn_qkv,attn_out,ffn_up,ffn_down}`, `v.post_ln`, `mm.0`, `mm.2`, `v.deepstack.{5,11,17}.{norm,fc1,fc2}`. Convert GGUF dimension order in the existing loader convention. Text mRoPE uses interleaved sections [24,20,20], theta 5e6. Starting at cursor b, visual cell (y,x) gets (b,b+y,b+x); next text position is b+max(grid_height,grid_width) in merged cells. Continue normal scalar IDs across suffix tokens. [GGUF converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen3vl.py) · [Comfy position code](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/qwen_vl.py)

**Acceptance.** Golden fixtures for marker IDs, expanded masks/positions including suffix, first/last visual positions, all four visual outputs and twelve text taps, one square and three mixed aspect ratios. Check one still-image split-patch projection against HF BF16 with bias applied once. Check text-only prompts still use existing fast path. Cache visual vectors per image; rerun the language forward with each new scene. Final text conditioning depends on the prompt.

## Work package C — reference pixels and VAE

Use the ReID Comfy workflow as primary reproducible recipe. Decode, respect orientation, convert to agreed RGB/alpha background, optionally accept explicit crop per view. Show the user the actual crop. For face/hair plus unchanged wardrobe and body, use a clear full/three-quarter figure or complementary single-subject face, torso and body views. Automatic face-only cropping removes outfit evidence. Comfy's bundled ImageScaleToTotalPixels uses area, 0.140625 × 1024² pixels and multiple 16 before both conditioning branches. Preserve AR, including portrait inputs. Match the subsequent node/VL processor's actual rounded grids, normalization (RGB [0,1] → [-1,1]), patch16, merge2 and still-frame duplication. Keep per-view VAE and ViT dimensions separate; the latter snaps to multiples of 32. For VAE use Wan posterior mean in the Comfy recipe, engine Krea normalization once, drop singleton frame. A square produces [1,16,48,48] and 576 reference tokens; ViT gives 576 raw patches and 144 merged tokens. [Comfy graph](https://huggingface.co/yijunwang2/krea2-reid/blob/da2d32b1aaaa62fdba496e3d1bec856cc94238c3/workflow/krea2_reid_comfyui.json) · [Ostris nodes](https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit/blob/7756566160c4a1b24bb1bd9f0ff3ced1a83d7547/nodes.py)

HF oracle is a distinct recipe: VLM pre-scale only when over area cap, bicubic antialias, clamp/minimum side before HF processor, no double pixel rescale. VAE bilinear resize with nearest multiple of 16, RGB [-1,1], sampled posterior then (z−mean)/std. HF draws target noise first. For HF parity supply both captured target noise and posterior sample. Resampling that posterior each request would invalidate the reference KV cache. Use deterministic Comfy mean for the shipping preset. [Pinned VAE and packing](https://huggingface.co/yijunwang2/krea2-reid/blob/da2d32b1aaaa62fdba496e3d1bec856cc94238c3/pipeline.py#L1056)

**Acceptance.** Match resized pixels, actual grid sizes, normalization, posterior and packed token order against the chosen oracle. Cover mixed AR, EXIF rotation, alpha, repeated/reordered images and invalid dimensions. Validate decode pixel limits before unbounded allocation. Never silently crop a face or stretch a body.

## Interfaces

### A — DiT reference K/V and the Krea2 LoRA side path (implemented; `src/dit/krea2.rs`, `src/dit/lora.rs`; tested on tiny synthetic models)

- Isolated references, through the `Denoiser` trait (D's `crate::RefKv` wrapper):
  - `prefill_references(&mut self, latents: &[Tensor]) -> Result<RefKv>`: clean, normalized views `[1, 16, h, w]` in order (any aspect ratio). Runs them alone through all 28 blocks at t = 0, with ids `(1 + i, y, x)`, references attending only to references. `RefKv::bytes()` is the cache size. Depends only on the ordered views, the weights, the LoRA (and strength), dtype and tuning, not on prompt, noise or sigmas.
  - `set_reference_kv(&mut self, Option<RefKv>)`: the live `[text, target]` tokens attend to their own and the cached reference K/V in one softmax, from the next evaluation on, until cleared. Works with `prepare`/`prepare_guided`, any target size, batch, and step caching. It is exclusive with the joint `set_reference_latents` mode, which is unchanged.
  - Inherent equivalents on `Krea2Dit`: `prefill_reference_kv(&[Tensor]) -> Krea2RefKv` (`tokens()`, `grids()`, `bytes()`, `layer(i) -> (K, V)`, each `[1, R, 12, 128]`) and `use_reference_kv(Option<Arc<Krea2RefKv>>)`. A cache from another model configuration or LoRA is refused. Callers keying caches across model loads must add the weight files' content hashes (`reference::ModelIds::denoiser`).
- Unmerged LoRA (Krea2 side path, `dit/lora.rs`):
  - `Krea2Options::lora: Option<LoraSpec>` (one LoRA, applied at load), or `Krea2Dit::load_lora(path, alpha: Option<f32>) -> Krea2Lora` plus `Krea2Dit::set_lora(Option<(Arc<Krea2Lora>, f32)>)` to attach/replace/remove without reloading. `Krea2Loader::denoiser` passes `ReferencePaths::{adapter, adapter_strength}` as `Krea2Options::lora` (wired). One LoRA at a time.
  - Maps `blocks.{0..27}`, `txtfusion.layerwise_blocks.{0,1}` and `txtfusion.refiner_blocks.{0,1}` × `attn.{gate,wq,wk,wv,wo}`, `mlp.{gate,up,down}` (prefixes `diffusion_model.`, `model.diffusion_model.`, `transformer.`). Unmapped keys, duplicates, stray tensors and shape mismatches are errors. `alpha` = the file's `.alpha` tensors, else the argument, else rank (ReID: 32/32).
  - `y = x W^T + strength * (alpha / r) * (x A^T) B^T` beside the Q4 projection, with `B` rows in the projection's stored order (rope-reordered wq/wk, fused and slab-interleaved gate/up). It applies in the reference prefill and in the lazily loaded text-fusion blocks. Side tensors are f16 on Metal, f32 on the CPU (~229 MB f16 for ReID r32).

### D — what the pipeline calls (implemented; `src/reference.rs`, `src/model.rs`, `src/pipeline.rs`)

```rust
// Capability, per model set (Krea2Loader: Some(REID) when ModelPaths::reference is set).
ModelLoader::reference_recipe(&self) -> Option<ReferenceRecipe>   // name, max_images 3, validated 1
ModelLoader::vision_encoder(&self, &PipelineOptions) -> Result<BoxVisionEncoder>  // B: implemented (Qwen3VisionTower)
ModelLoader::model_ids(&self, &PipelineOptions) -> ModelIds     // vae / vision / denoiser(+adapter) ids for cache keys
ModelPaths::reference: Option<ReferencePaths { adapter, adapter_strength, vision }>
//   Krea2Loader::denoiser must load the adapter when set (A: implemented, via Krea2Options::lora).

// B — vision tower and grounded prompt:
trait VisionEncoder { fn encode(&self, view: &VisionPixels /* C */) -> Result<VisionFeatures>; }
struct VisionFeatures { embeds: Tensor /*[n,2560]*/, deepstack: Vec<Tensor> /*3×[n,2560]*/, grid: (h, w) /*merged*/ }
TextEncoder::encode_with_references(&mut self, prompt: &str, views: &[VisionFeatures]) -> Result<Cond>
//   views are on the text encoder's device, in marker order ("Picture 1", ...).

// A — reference K/V (opaque to the pipeline, cached by it):
Denoiser::prefill_references(&mut self, latents: &[Tensor] /*[1,16,h,w] each, ordered*/) -> Result<RefKv>
Denoiser::set_reference_kv(&mut self, Option<RefKv>) -> Result<()>  // Some before prepare, None after the steps
RefKv::new(value, bytes) / downcast_ref::<T>()
```

Order per request: `reference::prepare` (C's `prepare_view`, view digest) → VAE encode of uncached
latents (skipped entirely when the ordered set's K/V is cached) → vision tower for uncached
views → `encode_with_references` → DiT load, `prefill_references` on a K/V miss,
`set_reference_kv`, steps, `set_reference_kv(None)` → decode. Progress: `Loading{ImageEncoder}`,
`EncodingImages`, `Loading{VisionEncoder}`, `EncodingReferences`, `Loading{TextEncoder}`,
`Encoding`, `Loading{Denoiser}`, `PrefillingReferences`, `Preparing`, steps, decode.
`RefCache` (`PipelineOptions::reference_cache`, shared by the server's pipelines): LRU
by bytes (default 512 MiB) + idle TTL (30 min), memory only; keys = SHA-256 of view digest +
`ModelIds` part (latent, vision) or of the ordered latent keys + denoiser id (K/V). Requests
with references must have cfg 1, no init image, no multires, ≤ `max_images` views.

In the workflow graph (WORKFLOW_GRAPH_PLAN.md §6.4) references are the native nodes
`SIReferenceSet` (recipe, ordered `image_i` with optional `crop_i`) → `SIReferenceEncode`
(clip, vae, refs, text) with `SIReferenceAdapter` in the model chain (the adapter unmerged and
the vision tower), which presets and requests build; ComfyUI's oracle chain
(`LoadImage` → `TextEncodeKrea2OstrisEdit` → `FluxKontextMultiReferenceLatentMethod
(index_timestep_zero)`, the ReID LoRA in a `LoraLoaderModelOnly`, `Krea2OstrisEditModelPatch`)
fuses to the same ops with a warning (tap convention). The ops are `PrepareReferences` (run
at plan time: views, digests, keys), `ReferenceLatents` and `VisionEncode` (narrowed to the
cache misses, dropped on a hit) and `Sample` with the reference inputs; the planner probes
`RefCache` and pins hits into the plan, so a cache eviction between plan and run cannot
invalidate it. The stage order and progress events above are unchanged
(`tests/exec.rs`, `tests/pipeline.rs`).

### C — reference pixels and VAE (implemented)

Pixels: `semantic_image_core::reference` (tensor-free). VAE: `semantic_image_local::vae::reference`.

```rust
// 1. Decode: header size check before allocation (RefLimits), decoder alloc cap, EXIF
//    orientation, alpha composited (default white) or dropped (AlphaMode::Drop = Comfy parity).
let src = SourceImage::decode(&bytes, &RefLimits::default(), AlphaMode::default())?;
//    or SourceImage::from_rgb(RgbImage) for already oriented pixels.
//    src.image: canonical RGB8; src.digest: SHA-256 of "rgb8"|w|h|pixels.

// 2. Prepare one view (optional explicit crop in oriented pixels; never clamped or automatic).
let view = prepare_view(&src, Some(CropRect { x, y, width, height }), &RefRecipe::default(), &limits)?;
//    view.vae:    PlanarImage [3,H,W] f32 in [0,1], H,W multiples of 16, ~384² area, AR kept.
//                 view.vae.to_rgb() = the exact pixels to show the user.
//    view.vision: VisionPixels { pixels: [3,h,w] f32 normalised (v-0.5)/0.5 in [-1,1],
//                 grid_h, grid_w (= h/16, w/16, both even) }; merged_tokens() = grid/4.
//                 B packs patches (temporal duplication, merge-cell-major) from these pixels.
//    view.digest: SHA-256(RECIPE_VERSION, recipe params, source digest, crop) = pixel cache key.
//    view.latent_hw() = (H/8, W/8); view.dit_tokens() = H/16 * W/16.

// 3. VAE (posterior mean, Krea/Wan21 normalisation applied once, frame dropped):
let z: Tensor = encode_reference(&wan_vae_encoder, &view)?;   // [1,16,H/8,W/8] f32, deterministic
let key = latent_cache_key(&view, vae_sha256, &wan_vae_encoder); // + VAE identity, dtype, tiling
let tokens = pack_latent_tokens(&z)?;  // optional helper for A: [1, R, 64], (c, dy, dx), raster
```

Recipe (`RefRecipe::default()`, `RECIPE_VERSION = "krea2-reid-comfy-v1"`): Comfy `LoadImage`
(`v/255` f32) → `ImageScaleToTotalPixels(area, 0.140625 MP, 16)` (Python half-even rounding,
adaptive average pooling) → VAE branch unchanged (Ostris `_fit_area(1024², 16)` is a no-op) →
vision branch Ostris `_fit_area(384², 1)` (area, downscale only) → Comfy
`process_qwen2vl_images(patch 16, mean=std=0.5)`: bilinear (align_corners=False) to half-even
multiples of 32, then normalise. Square input: VAE 384² → [1,16,48,48], 576 DiT tokens;
vision 384², grid 24×24, 144 merged tokens. 600×900: VAE 320×464, vision 320×448 (via 319×462).

Validation: empty, > `max_pixels`/`max_side` (from the header), crop outside the image, a side
below `min_side` (64) or aspect above `max_aspect` (4:1) are errors; nothing is clamped,
auto-cropped or stretched beyond the recipe's own grid rounding.

### B — vision tower and grounded prompt (implemented; `src/te/vision.rs`, `src/te/krea2.rs`, `src/te/qwen3.rs`, `semantic_image_core::prompt`)

```rust
// Vision tower: its own stage, loaded alone and dropped after use (~1.7 GB f32 weights on the device).
let tower = te::Qwen3VisionTower::load(path, &te::VisionLoadOptions::default(), &device)?;
//   path: llama.cpp `mmproj-Qwen3VL-4B-Instruct-F16.gguf` (v.*, mm.*, v.deepstack.{5,11,17}.*)
//   or any safetensors with `model.visual.*`, e.g. the user's qwen3vl_4b_fp8_scaled.safetensors
//   (its tower is BF16 = the Comfy oracle's weights; no extra download needed).
//   VisionLoadOptions::for_device(&device): F16 storage on Metal (0.83 GB, each GEMM upcasts to
//   f32: same accuracy as F32), F32 on the CPU; heads 16, deepstack None => [5,11,17].
let f: VisionFeatures = VisionEncoder::encode(&tower, &view.vision)?; // C's VisionPixels
//   or tower.encode_image(&RgbImage) (Comfy process_qwen2vl_images: smart_resize to ×32,
//   bilinear, (v-0.5)/0.5) / tower.encode(&VisionInput::from_pixels(..)).
//   crate::VisionFeatures { embeds [n,2560], deepstack 3×[n,2560], grid (h,w) merged } on the CPU,
//   f32; bytes() = 4·n·2560·4 (1.41 MiB per 384² view). Cacheable; depends only on pixels + weights.
//   Krea2Loader::vision_encoder loads it from ReferencePaths::vision onto PipelineOptions::device.

// Language side (the same Krea2TextEncoder; text-only path untouched):
te.encode_with_images(prompt, &[f1, f2, f3])? -> Cond   // also TextEncoder::encode_with_references
//   [1, L', 12, 2560]: L' = image pads + "Picture i: " markers + prompt + assistant suffix
//   (the 34-token system prefix is trimmed after the taps). Empty slice = TextEncoder::encode.
te.tokenize_with_images(prompt, &[(h, w), ..])? -> ReidTokens { ids, spans, positions }
te.set_deepstack_in_taps(bool) // default false = transformers ≥ 5 hidden_states (ReID's training
//   stack); true = ComfyUI. Per recipe: ReferenceRecipe::deepstack_in_taps (REID: false), applied
//   by Krea2Loader::text_encoder.
// Tensor-free helpers (semantic_image_core::prompt): reid_prompt(prompt, n), REID_PREFIX/SUFFIX,
// VISION_START/IMAGE_PAD/VISION_END = 151652/151655/151653, expand_image_pads(ids, grids),
// mrope_positions(len, spans), ImageSpan.
// Lower level: Qwen3Model::forward_taps_multimodal(ids, &MultimodalInput{positions, spans,
// embeds, deepstack}, taps, deepstack_in_taps).
```

Semantics, checked against transformers 5.25 on a tiny random Qwen3-VL (two images, 2×3 and
3×2 merged cells; rel L2 < 1e-5 for the merged and DeepStack features, positions exactly, and
every text tap) and on the real files' headers (projector GGUF, Comfy safetensors):
- Prompt: `REID_PREFIX + "Picture {i}: <|vision_start|><|image_pad|><|vision_end|>"… + prompt +
  REID_SUFFIX`, prompt verbatim (no Comfy `\(` handling), one pad per merged cell; prompts
  containing vision tokens are rejected. Golden ids vs HF for 1/2/3 images.
- Positions: text counts up on t/h/w; cell (y,x) of a span at b → (b, b+y, b+x); text resumes at
  b + max(h, w). Interleaved mRoPE [24,20,20], θ 5e6.
- DeepStack j is added to the image rows after decoder layer j (j = 0,1,2). **Tap convention:**
  ReID was trained with ai-toolkit 0.10.22 / transformers 5.5.3, whose `hidden_states` record the
  layer output *before* that addition; ComfyUI's intermediates include it (tap 2 differs by ~0.39
  rel L2). Default and REID recipe: transformers (`false`).
- **Mac results (2026-12-01, real weights from qwen3vl_4b_fp8_scaled.safetensors,
  `scripts/reference/image/reid_te_ref.py` + `reid_hf_ref.py`, test `parity_te`):**
  - vs transformers 5.5.3 (f32): vision features 1.7–2.2e-5 (F32 and F16-stored, CPU and
    Metal); ids and mRoPE positions exact (355 tokens, 384² + 448×320 views); text taps 0–2 with
    `deepstack_in_taps=false` 1.6–1.9e-5 vs `hidden_states`.
  - vs ComfyUI: Comfy's vision features differ from transformers by 1.4–1.5e-2 because it
    interpolates the position table in BF16 (2.9e-3 on the positions; patch embedding identical).
    With Comfy's features and convention, our text side matches Comfy exactly in dense f32
    (≤ 7e-7) and with the default Q8_0 tower at 1.7–1.9e-2 over all 12 taps.
  - Metal timing: vision load 0.32 s, 0.23 s per 384² view warm (2.8 s once per machine for
    shader compilation); TE load 3.2 s, encode 0.68 s with one view (174 kept tokens), 1.6 s with
    two. Footprint with tower and TE both resident: 5.6 GB.
- Patch embedding folds the duplicated still frame into one linear (`W[:,:,0] + W[:,:,1]`, bias once).

Still open: an end-to-end identity check of the ReID adapter with the `false` convention (A/D's
qualification); a full 36-layer transformers comparison was not run (the first 3 layers decide
the convention; later layers are the text-only path).

## Time and unified memory

Estimates are for eight full 1024² steps, CFG 1, warm character cache and freshly loaded generation stages. They are planning ranges, not Mac timings. Baseline 23.7 s at L0=4352. At 384² per view, approximate live L=L0+150n (144 visual plus marker text); use the actual unpadded/padded length for the active kernel. R=576n clean keys. Warm projection/MLP scales as L/L0, attention as L(L+R)/L0². At 85% linear/other, 15% attention, step time ≈23.7 times the weighted sum. Reference preparation uses a single additional R-row forward, with no target rows. Prompt length, rank-side GEMM efficiency, SDPA dtype, and Q4 conversion are major uncertainties.

| Square views | Clean tokens / extra visual text | Warm linear / attention multiplier | DiT step; eight steps before overhead | Warm PNG estimate | First-use PNG estimate |
|---|---|---|---|---|---|
| 1 | 576 / 144 | 1.034 / 1.21 | ~25 s; 201 s | 210–235 s | 215–250 s |
| 3 | 1728 / 432 | 1.103 / 1.65 | ~28 s; 225 s | 235–265 s | 250–300 s |

Ranges allow roughly 8–15 s of normal stage load/TE/decode, up to ~10% LoRA/kernel overhead, and extra cold vision/VAE/KV setup. The cold DiT prefill alone models at ~3/~9 s. ViT estimates are ~0.4 TF per square view; CPU execution is feasible with the 0.83 GB payload but timing on M2 Pro is unknown. Default to staged Metal for cold prefill, keep CPU as a parity/fallback path. With joint ref attention instead, linear work scales with (L+R)/L0, attention with its square, every step. Larger refs are particularly expensive: 768² gives 2304 VAE and 576 visual tokens per view. A ≤150 s target needs a separately validated fast sampling schedule/resolution on the reference path. Do not promise it from caching.

At native 12 KV heads, fp16 KV costs 2×28×12×128×2 bytes/token, or 94.5/283.5 MiB for one/three. If both K and V in two blocks are f32, reserve 101.25/303.75 MiB. Four [144,2560] fp16 visual arrays cost 2.81 MiB/view; one Wan latent is 72 KiB fp16. Text tensors grow too: three views add ~25 MiB for twelve retained 2560-wide fp16 taps, before workspaces. Larger live rows, KV temporaries and allocator arenas increase the measured 8.4 GB DiT peak. Stage in this order: VAE encode on miss and release, ViT on miss and release, TE (~4.9 GB) and release, then DiT + r32 (~229 MB on disk) and active reference KV, release DiT before VAE decode. Retain compact unexpanded KV, use tiled MLP and SDPA, serialize heavy inference. CPU buffers also consume unified memory. Measure total process footprint, Metal allocations, swap growth and OS pressure over a multi-request soak. Aim for ≤12 GB process peak on 16 GB with no sustained swap growth, including cache; disable resident inactive KV first if pressure rises.

## Work package D — pipeline, service, CLI and UI

Model capabilities should distinguish init/img2img, reference presence, recipe and max validated count. Dispatch references into both encoder branches. Bind prompt, input order, model/adapter version and RNG to a request-local snapshot. Keep one heavy job active, support cancellation while queued and between stages, and release partial buffers on failure.

- OpenAI-compatible multipart POST /v1/images/edits accepts repeated image[] in arrival order, plus image for single-file clients, model, prompt, size and established output fields. Provide a reference-mode model ID so an ordinary SDK can request new scenes without proprietary fields; also accept explicit image_mode=reference on supported base IDs. Preserve existing legacy single-image img2img selection. Reject ambiguous mixes of init/mask and reference, excessive images or unsupported models with a field-specific 400. Never discard extra images. Keep /generations for ordinary text-only requests.
- POST /v1/ui/generate adds ordered reference_images (base64/data URLs) and optional character_slot; preserve existing streaming progress and result format. UI shows ordered thumbnails, add/remove/reorder, per-image crop and a character picker, separately from init image. CLI adds repeatable --reference-image PATH, distinct from --init-image; CLI writes PNGs to its specified output dir. Local CLI caches last only for that process; server-backed clients may reuse a slot.
- Scope character slots to authenticated principal or use a server-issued opaque capability under shared credentials. Explicit create/replace/release; atomically replace an ordered set with version, never silently mutate it during generation. Reject ambiguous simultaneous slot and inline refs. Hash canonical oriented pixels, crop, resize, colorspace and recipe; include source/preprocessor version. Key visual cache also by vision weight/dtype; latent by VAE and normalization; KV by ordered latent digests, frame numbering, model and adapter content hashes/scale, dtype/attention mode and rotary config. A slot aliases cache keys. Bound caches by bytes plus TTL/LRU, evict unpinned entries, pin only active jobs; start with 512 MiB total, grow only with measured headroom. Fall back to regenerating KV from compact conditioning if evicted. Retain minimal data, never persist uploads, embeddings, KV, prompts, slots or generated images. Disable body/thumbnail logging, multipart disk spooling, persistent browser history and HTTP caching; response Cache-Control: no-store. Public weight cache remains independent.
- Acceptance: multipart via standard SDK with one and three distinct images, UI JSON and CLI produce same ordering/seed behavior. Test limits, duplicate/reordered input, unsupported recipe, slot replacement and expiry during a job, tenant isolation, restart invalidation, no temporary uploads or server outputs on disk, and cold/warm equality within backend tolerance.

## Mac qualification for later

1. Freeze graph/node revisions, checkpoint/LoRA/projector hashes, precision, dimensions, captured initial noise and sampler sigmas. Begin with the ReID author's Comfy graph on stock Turbo INT8, then stock Q4 and the converted finetune Q4. Cross-precision final PNG hashes cannot diagnose a tensor-order error. Record intermediate relative RMS/cosine, compare against measured precision-only variance, and inspect first divergent layer. Repeat on M1 16 GB before claiming M1 performance.
2. Stage a blinded held-out set of at least 12 consenting/synthetic characters across realistic and stylized rendering. For each, use disjoint face/torso/full-body views, four different scenes (profile/action, close-up, full-body, explicit outfit change), two seeds. Pair no-ref, best single ref and three real views at identical noise, rotating order. Score face/hair, body, outfit retention or requested change, pose/scene compliance, duplicates and reference-background copying separately. Use face embedding cosine on detectable realistic faces as secondary evidence, with detection coverage; use human character retrieval for stylized cases. Include conflicting outfits and a negative-control swapped character. Score both bases independently.
3. Proposed release gate per base: ≥80% correct blinded identity retrieval across new scenes, ≥80% requested scene/outfit-change compliance, ≤5% duplicate-person failures. Three-view support must additionally preserve single-view results within five percentage points and show improved recovery of a feature visible only in an extra view. Report per-character results and uncertainty; expand ambiguous samples. If a base fails, keep that count experimental. Evaluate an already-trained, fixed multi-reference adapter before claiming support; silently using only the best view does not fulfill the requirement.
4. Report warm/cold end-to-PNG p50/p95, per-stage timings, high-water footprint and swap delta at one/three refs, changing prompt and repeated slots. Measure unmerged versus merged parity, then fp16 vs optional Q8 vision and full-res vs any fast preset. Treat a speedup as shippable only for the model/ref counts clearing the same identity and scene gates.
