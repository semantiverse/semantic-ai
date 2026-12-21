# Workflow graphs: graph → planner → execution plan → interpreter

Status: plan, 2026-12-02. This version replaces the first plan of 2026-12-01, which compiled workflows straight into `GenerateRequest`. The user chose a real graph design, with a planner that starts with exactly today's flows and can be extended later. It is one shot: no stages, gates or phases.

## 1. Decision and honest assessment

**Every generation runs as a graph.** That covers presets, the OpenAI API, the CLI and user ComfyUI workflows. The graph is ComfyUI API format, using a supported subset of Comfy node types plus a few native `SI*` node types. It runs through four steps:

1. **Parse and type-check** against a node registry, giving a typed graph.
2. **Fuse.** Rewrite rules turn typed node patterns into a small set of *fused ops*, such as "sample with prepare across all passes plus the reference K/V". This is where today's optimisations live.
3. **Plan.** A memory-aware scheduler orders the ops. It probes the caches, prunes ops whose results are cached, and inserts model `Load`/`Release` steps from each model's last use, the keep policy and the memory budget. It also frees intermediate values after their last reader. The output is an `ExecPlan`.
4. **Interpret.** The interpreter runs the `ExecPlan` op by op, with today's stage code, today's progress events and today's cancellation.

**Why this is sound:**

- `Txt2Img` is already split into stages (`encode_cond`, `encode_pixels`, `encode_references`, `denoise_batch`, `decode_each`, `admit`/`learn`/`trim`). The ops are those stages, moved.
- Load/unload becomes a scheduling decision instead of hard-coded `KeepLoaded` branches. It can, for example, keep all models loaded on 32 GB and still evict one when the DiT needs room. Today, keep-all on 16 GB simply runs out of Metal memory.
- Cross-node optimisations are *fusion rules* that hold by construction, not hopes.

**Costs and risks I'd state openly:**

- **The graph adds no model capabilities.** It makes wiring cheap once a model exists (the GAN upscaler is the first example), but every unsupported node remains an error.
- **A static plan is not enough on macOS.** Free memory moves, and Metal frees about 5 s late. Runtime admission (`admit`: wait, evict caches, fail clearly) stays underneath the plan as a guard.
- **Rule: if the fusion rules don't match, the graph is rejected.** There is no slow unfused fallback. Fusion rules are the extension point.
- **This change is bigger than the first plan.** It is roughly 4–5k lines including tests, plus a refactor of `pipeline.rs`. It pays off only if refiners, pixel hires-fix, multiple outputs, more reference recipes or multi-character follow. The user has said they will.

**Prior art, briefly:**

- **ComfyUI:** output-driven topological execution, an output cache keyed by input signature, lazy inputs, and a reactive LRU model manager with no lookahead.
- **InvokeAI:** typed nodes plus a model cache. It is a large subsystem.
- **stable-diffusion.cpp:** a fixed pipeline with no graph.
- **Rust:** the ComfyUI crates (`comfyui-client`, `comfyui-rs`) are HTTP clients, not executors.

The design here takes Comfy's *format* and its pruning and caching ideas. It adds the two things Comfy lacks: fusion and lookahead memory planning.

## 2. Scope of this change

**Supported flows** are exactly what the engine does today, plus the GAN upscaler being built now:

| Flow | Today's code | In the graph |
|---|---|---|
| txt2img, `n` images, cfg / negative, `cfg_until` | `generate_batch` | `EmptySD3LatentImage(batch=n)` → `KSampler` → `VAEDecode` |
| img2img (strength in (0,1]), strength 0 = VAE round trip | `encode_images`, `round_trip` | `LoadImage` → `SIFitCover` → `VAEEncode` → `KSampler(denoise)`; a round trip has no sampler |
| Multires `Renoise` / `Latent` | `SamplingPlan` two stages | `KSamplerAdvanced(end=k, leftover=disable)` → `LatentUpscale` → `KSamplerAdvanced(start=k, add_noise=enable)`; `Latent` = leftover enable + add_noise disable |
| LoRA stack (merged at load; Anima, and Krea 2 once requantised) | `ModelPaths::loras` | `LoraLoaderModelOnly` chain |
| ReID references (Krea 2 Turbo and its finetunes, ≤3 views, cfg 1) | `encode_references`, `prefill_references`, `RefCache` | `SIReferenceSet` → `SIReferenceEncode` + adapter (§6.4); the Comfy oracle chain is also accepted |
| Experimental joint ref latents (`ref_images`, `experimental_ref_latents`) | `encode_images` + `set_reference_latents` | `LoadImage` → `SIFitReference` → `VAEEncode` → `ReferenceLatent` (Comfy node), behind the same option |
| GAN upscale after decode (in flight, `src/upscale.rs`) | new | `UpscaleModelLoader` → `ImageUpscaleWithModel` (optional `ImageScaleBy` folded into the factor) |
| Engine knobs: terminal-step skip, `capture_terminal`, step cache, previews, eval-last-step | `GenerateRequest` fields | job options `extra.semantic_image` (§4.3) |
| Anima (Qwen3-0.6B + LLM adapter, discrete-flow shift 3) | `AnimaLoader` | same nodes; family from the DiT file |

**Rejected with specific errors** until a fusion rule is added (the extension list in §13):

- two diffusion models in one graph (refiners)
- a pixel round trip between samplers (pixel hires-fix)
- `KSampler`-with-denoise hires-fix after a `LatentUpscale`
- more than one independent output chain
- ControlNet / IPAdapter / masks
- Qwen-Image Edit conditioning
- custom samplers (`SamplerCustom*`)
- UI-format workflows

## 3. Module layout

```
semantic-image-core/src/workflow/          tensor-free, no candle
  graph.rs      Comfy API JSON / PNG "prompt" chunk ⇄ Graph
  registry.rs   NodeSpec table (Comfy subset + SI* nodes), types, enums, defaults
  typed.rs      type check, pruning to outputs → TypedGraph
  fuse.rs       fusion rules → OpGraph (fused ops + value slots + model refs)
  ops.rs        OpGraph data types (shared with local)
  build.rs      GenerateRequest-equivalent description → Graph (presets, API, CLI)
  bind.rs       API/UI parameters → slots of a user workflow
  diag.rs       diagnostics
  mod.rs        compile(graph, options, resolver) -> Result<(OpGraph, Diagnostics), Diagnostics>
semantic-image-local/src/exec/
  pool.rs       ModelPool: resident models by ModelKey; measured sizes (`learn`)
  plan.rs       memory-aware scheduler → ExecPlan; outline for ETA
  interp.rs     interpreter: slots, Load/Release/Run, cancel, progress, admission
  ops/          the stage code moved out of pipeline.rs:
    text.rs     EncodeText (encode_cond)
    image.rs    EncodeImage, RoundTrip (encode_pixels, fit_cover, ref_size)
    reference.rs PrepareReferences, ReferenceLatents, VisionEncode (encode_references, split)
    sample.rs   Sample (denoise_batch: prefill, prepare, passes, previews, captures)
    decode.rs   Decode (decode_each)
    upscale.rs  PixelUpscale (calls crate::upscale)
    pixel.rs    CPU pixel ops (fit cover, resize)
semantic-image-local/src/pipeline.rs  Txt2Img = facade: request → Graph → compile → plan → run
semantic-image-cli/src/workflow.rs    resolver (models dir), workflow presets, CLI subcommand
semantic-image-cli/src/serve/          endpoints, binding, ETA from plan outline
```

**Type moves.** These types move to `semantic_image_core::schedule`, with `pub use` re-exports from their current paths so no caller breaks:

- `SamplerKind` (the enum, `name`, `Display`, `FromStr`)
- `LatentUpscale`
- `TerminalStep`
- `MultiResMode`
- `StepCache`
- `RefMethod`

`model_sigmas` stays in local as `sampler::model_sigmas(kind, …)` if it needs local types. The fusion layer uses these types, and it must stay tensor-free.

## 4. Graph model, parser, registry

### 4.1 Graph and parser (`graph.rs`)

```rust
pub struct NodeId(pub String);   // order: numeric ids by value, then lexical
pub enum Input { Link { node: NodeId, slot: u32 }, Literal(serde_json::Value) }
pub struct Node { pub id: NodeId, pub class: String, pub title: Option<String>,
                  pub inputs: BTreeMap<String, Input> }
pub struct Graph { pub nodes: BTreeMap<NodeId, Node>, pub extra: JobOptions /* §4.3 */ }
impl Graph {
    pub fn from_json(bytes: &[u8]) -> Result<Graph, Diagnostics>;  // bare graph or {"prompt":…, "extra_data":…}
    pub fn from_png(bytes: &[u8]) -> Result<Graph, Diagnostics>;   // tEXt/iTXt keyword "prompt" (png crate)
    pub fn to_json(&self) -> serde_json::Value;                    // stable key order
}
```

- **Links vs literals.** An input value that is a 2-element array `[id, int]` is a link; anything else is a literal.
- **UI-format files** (top-level `nodes` + `links`, or a PNG with only a `workflow` chunk) get the `UiFormat` error: "export with Workflow → Export (API)".
- **Limits:** at most 256 nodes, and the server body limit.
- **Structural validation:** dangling links, out-of-range slots and cycles (via Kahn, reporting the nodes in the cycle). All errors are collected, not just the first.

### 4.2 Registry (`registry.rs`)

```rust
pub enum Ty { Model, Clip, Vae, Conditioning, Latent, Image, UpscaleModel, RefSet,
              Int, Float, Str, Bool, Enum(&'static [&'static str]) }
pub struct InputSpec { pub name: &'static str, pub ty: Ty, pub required: bool, pub default: Option<Lit> }
pub struct NodeSpec { pub class: &'static str, pub category: Cat, pub inputs: &'static [InputSpec],
                      pub outputs: &'static [Ty], pub output_node: bool, pub doc: &'static str }
pub static NODES: &[NodeSpec];       // sorted; `lookup(class)` by binary search
```

The node list is in §5. Unknown inputs on a known node only give a warning, because newer Comfy versions add widgets. Ints and floats convert as in Comfy.

### 4.3 Job options (not nodes)

The graph's `extra_data.semantic_image` object (the same place Comfy's `/prompt` keeps `extra_data`) carries what is not a Comfy concept. Comfy ignores it.

```rust
pub struct JobOptions { pub terminal: TerminalStep, pub capture_terminal: bool,
                        pub step_cache: Option<StepCache>, pub cfg_until: Option<f32>,
                        pub preview: bool, pub max_prompt_tokens: Option<usize>,
                        pub experimental_ref_latents: bool }
```

`cfg_until` applies to every sampler of the job (today there is one guided pass sequence).

### 4.4 Typing and pruning (`typed.rs`)

- Look up every reachable node in the registry.
- Check link types against the source output types, and literals against their `Ty`.
- Prune to the ancestors of output nodes (`SaveImage`, `PreviewImage`).
- Pruned nodes give an `Unused` warning and are not checked, so a stray unsupported node off the output path does not block a run.

The result is a `TypedGraph`: the nodes in topological order, each input resolved to `Value::Link(typed)` or `Value::Lit(typed literal)`.

## 5. Supported node types

These are the **Comfy subset** (semantics as in Comfy unless noted):

| Class | Inputs → outputs | Notes |
|---|---|---|
| `UNETLoader` | `unet_name`, `weight_dtype` → Model | `weight_dtype` is ignored with a warning (we convert/quantise per `convert.rs`). |
| `UnetLoaderGGUF` | `unet_name` → Model | |
| `CLIPLoader` / `CLIPLoaderGGUF` | `clip_name`, `type`, (`device`) → Clip | The family is detected from the file and must match the DiT. `type` is not interpreted. |
| `VAELoader` | `vae_name` → Vae | The Wan 2.1 / Qwen-Image VAE, checked by header. |
| `LoraLoaderModelOnly` | `model`, `lora_name`, `strength_model` → Model | Appended to the stack in chain order; strength 0 is dropped. A LoRA that is the reference adapter is treated per §6.4. |
| `LoraLoader` | `model`, `clip`, `lora_name`, `strength_model`, `strength_clip` → Model, Clip | `strength_clip` must be 0, or the file must have no TE keys. |
| `ModelSamplingFlux` | `model`, `max_shift`, `base_shift`, `width`, `height` → Model | Krea 2 (`TimeShift::Flux`) only. `mu` is computed with Comfy's formula: `m=(max-base)/(4096-256)`, `b=base-256m`, `mu=(w·h/256)m+b`. |
| `ModelSamplingAuraFlow` | `model`, `shift` → Model | `TimeShift::Linear` families (Anima). |
| `CLIPTextEncode` | `clip`, `text` → Conditioning | |
| `ConditioningZeroOut` | `conditioning` → Conditioning | Only as an unused negative (cfg 1). |
| `EmptySD3LatentImage` / `EmptyLatentImage` | `width`, `height`, `batch_size` → Latent | `batch_size` becomes `n`. Sizes must be multiples of 16. |
| `VAEEncode` | `pixels`, `vae` → Latent | img2img input, or `ReferenceLatent` input. |
| `ReferenceLatent` | `conditioning`, `latent` → Conditioning | Joint ref latents. Needs `experimental_ref_latents`. |
| `KSampler` | `model`, `seed`, `steps`, `cfg`, `sampler_name∈{er_sde,euler}`, `scheduler∈{normal,simple,beta}`, `positive`, `negative`, `latent_image`, `denoise` → Latent | |
| `KSamplerAdvanced` | `model`, `add_noise`, `noise_seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `positive`, `negative`, `latent_image`, `start_at_step`, `end_at_step`, `return_with_leftover_noise` → Latent | Only in the multires pair shape (§6.3). |
| `LatentUpscale` | `samples`, `upscale_method∈{bicubic,bilinear}`, `width`, `height`, `crop=disabled` → Latent | Only between the two multires samplers. |
| `LatentUpscaleBy` | `samples`, `upscale_method`, `scale_by` → Latent | Same. The size is rounded to 16. |
| `VAEDecode` / `VAEDecodeTiled` | `samples`, `vae` (+ tile params) → Image | Tiled `tile_size` is a hint for `vae_tile`. |
| `LoadImage` | `image` → Image, Mask | The name resolves to a request attachment or `--input-dir`, **never** a server path. Mask unsupported. |
| `ImageScale`, `ImageScaleBy`, `ImageScaleToTotalPixels` | per Comfy → Image | CPU resize (lanczos, bicubic, bilinear, area, nearest). Allowed on inputs and outputs. It is our resize, so pixels may differ slightly from Comfy. |
| `UpscaleModelLoader` | `model_name` → UpscaleModel | The file must be detected by `upscale::detect` (RRDBNet / SRVGGNetCompact). |
| `ImageUpscaleWithModel` | `upscale_model`, `image` → Image | Only after the final decode. A following `ImageScaleBy`/`ImageScale` to a divisor of the model scale is folded into `Upscale::factor`. |
| `SaveImage` / `PreviewImage` | `images` (+ `filename_prefix`) | Output nodes. A `PreviewImage` on a non-final image is dropped with a warning. |
| `TextEncodeKrea2OstrisEdit` (ReID oracle custom node) | `clip`, `vae`, `image`, `prompt` → Conditioning | Only in the oracle chain shape (§6.4). |
| `FluxKontextMultiReferenceLatentMethod` | `conditioning`, `reference_latents_method` → Conditioning | Must wrap the oracle encoder or `ReferenceLatent`. The method selects `RefMethod`. |

These are the **native `SI*` nodes**, for exact semantics of ours that Comfy has no node for. The preset builder emits them; users may use them too.

| Class | Inputs → outputs | Semantics |
|---|---|---|
| `SIFitCover` | `image`, `width`, `height` → Image | Today's `fit_cover`: center-crop to aspect, box-filter by integer factor, then bicubic. Used for init images. |
| `SIFitReference` | `image`, `max_pixels`, `count` → Image | Today's `ref_size` + `fit_cover` for joint ref latents. |
| `SIReferenceSet` | `recipe∈{reid-r32, inpaint-edit}`, `images` (1..=max as `image_1..image_N` Image inputs), `crop_i` (opt Str "x,y,w,h") → RefSet | The ordered reference views. It is `reference::prepare` with the recipe, so it keeps the recipe's EXIF, alpha (`AlphaMode::Drop` for ReID), size and min-side/aspect limits. |
| `SIReferenceEncode` | `clip`, `vae`, `refs: RefSet`, `text` → Conditioning | A prompt grounded on the views through the recipe's template, plus the isolated reference K/V for the sampler. |
| `SIReferenceAdapter` | `model`, `adapter_name`, `strength`, `vision_name` → Model | Attaches the recipe's adapter **unmerged** (`ReferencePaths`) and names the vision tower. |

`GET /v1/workflows/nodes` serves this table from the registry.

## 6. Fusion: typed graph → OpGraph (`fuse.rs`, `ops.rs`)

### 6.1 OpGraph

```rust
pub struct SlotId(u32);                         // a value: Cond, Latents, Images, RefViews, VisionFeats, …
pub enum ModelRole { TextEncoder, ImageEncoder, VisionEncoder, Denoiser, Decoder, Upscaler }
pub struct ModelRef { pub set: ModelSetRef, pub role: ModelRole }   // one model set per job (this change)
pub struct ModelSetRef { pub dit: FileRef, pub te: FileRef, pub vae: FileRef,
                         pub loras: Vec<(FileRef, f32)>, pub reference: Option<RefAdapterRef>,
                         pub upscaler: Option<FileRef> }
pub enum FileRef { Name(String /* Comfy name, resolved by Resolver */), Path(PathBuf) }

pub enum Op {
    LoadInput { name: String, out: SlotId },                         // attachment → RGB
    Pixel { input: SlotId, op: PixelOp, out: SlotId },               // SIFitCover, ImageScale*, …
    EncodeText { prompt: String, negative: Option<String>, views: Option<SlotId>, out: SlotId },
    EncodeImages { inputs: Vec<SlotId>, out: SlotId },               // VAE encoder (init and joint refs)
    PrepareReferences { recipe: String, inputs: Vec<SlotId>, crops: Vec<Option<CropRect>>, out: SlotId },
    ReferenceLatents { views: SlotId, out: SlotId },                 // VAE encode of uncached views
    VisionEncode { views: SlotId, out: SlotId },                     // vision tower, uncached views
    Sample { spec: SampleSpec, cond: SlotId, uncond: Option<SlotId>, init: Option<SlotId>,
             joint_refs: Option<SlotId>, references: Option<RefSampleInputs>, count: u32, out: SlotId },
    RoundTrip { image: SlotId, count: u32, out: SlotId },            // strength 0
    Decode { latents: SlotId, out: SlotId },
    Upscale { images: SlotId, factor: u32, out: SlotId },
    Emit { images: SlotId, outputs: Vec<OutputSpec> },               // per-output pixel ops, prefix
}
pub struct OpNode { pub op: Op, pub model: Option<ModelRole>, pub rank: u8, pub origin: Vec<NodeId> }
pub struct OpGraph { pub set: ModelSetRef, pub ops: Vec<OpNode>, pub slots: u32, pub options: JobOptions }
```

**`SampleSpec` is exactly today's sampling state**, so `SamplingPlan::new` and `denoise_batch` stay unchanged. Bit-identity is then by construction:

`{ width, height, steps, cfg, sampler, scheduler, shift, seed, denoise: Option<f32>, multires: Option<MultiRes>, ref_method, terminal, capture_terminal, cache, cfg_until }`

The interpreter builds the internal `GenerateRequest` that `SamplingPlan::new` takes from it.

**The rank** is the tie-break for scheduling, set so today's stage order comes out:

| Rank | Op |
|---|---|
| 0 | `PrepareReferences` |
| 1 | `ReferenceLatents` |
| 2 | `VisionEncode` |
| 3 | `EncodeText` |
| 4 | `EncodeImages` |
| 5 | `Sample` / `RoundTrip` |
| 6 | `Decode` |
| 7 | `Upscale` |
| 8 | `Emit` |

Pixel ops and `LoadInput` take the rank of their first consumer.

### 6.2 Rule engine

Rules are Rust functions over the `TypedGraph`, tried in a fixed order. Each one matches an anchor node and its upstream pattern, consumes those nodes, and emits ops and slots.

After all rules run, any reachable node that is not consumed is an `UnsupportedTopology` error. It names the node and the rule that came closest ("a second KSampler after VAEDecode → VAEEncode is a pixel hires-fix; not supported yet").

The rules, by anchor:

1. **Model chain** (anchor: every `Model` consumer). Walk loader → LoRA* → (ModelSampling*) → (`SIReferenceAdapter`) to a `ModelSetRef` + shift. All samplers must reach the *same* set; two distinct sets give the error "refiner / second model: not supported yet".
2. **Text** (`CLIPTextEncode` → positive/negative). Gives `EncodeText`. Positive and negative of one sampler fuse into one `EncodeText { prompt, negative }`, which keeps today's single TE load for both. `ConditioningZeroOut` as negative means no negative, and is valid only at cfg 1.
3. **Sampler** (anchor: `KSampler` / `KSamplerAdvanced`):
   - `latent_image` from an empty latent gives txt2img: `count = batch_size`.
   - From `VAEEncode(SIFitCover|ImageScale*(LoadImage))` gives img2img: `denoise` must be in (0,1), `init` is the `EncodeImages` slot. `SIFitCover`'s size must equal the first stage's pixel size (the builder sets it). For a user's `ImageScale` (Comfy-style img2img), a `SIFitCover` to the sampler size is inserted: today's behaviour, plus a warning that the user's resize is replaced.
   - The **multires pair**: `KSamplerAdvanced A(start 0, end k, steps n, leftover disable|enable)` → `LatentUpscale(By)` → `KSamplerAdvanced B(start k, end ≥ n, add_noise enable|disable)` gives one `Sample` with `multires = {low size from A's latent, steps k, mode Renoise|Latent, upscale method}`. The rule requires identical model, conditioning, steps, sampler, scheduler and cfg, and a seed that is equal or unused (B's `noise_seed` with add_noise enable must equal A's, since today one noise stream continues; otherwise "different seeds per pass: not supported yet").
   - Mismatches get errors that name the differing input.
4. **VAE round trip** (`VAEDecode(VAEEncode(img))` with no sampler) gives `RoundTrip`, which is today's `denoise() == Some(0)`.
5. **Decode** (`VAEDecode` of the final sampler) gives `Decode`. Decoding an intermediate latent is unsupported (it is a pixel round trip).
6. **Upscale** (`ImageUpscaleWithModel` after the final decode, plus an optional folded scale) gives `Upscale`, and adds the upscaler to the model set.
7. **Outputs.** Each output node on the final image gives an `OutputSpec`. Several outputs share one `Emit`, each with its own pixel ops. Two different final images give the error "one generation per workflow".
8. **References** (§6.4).
9. **Joint ref latents** (`ReferenceLatent`). Needs `experimental_ref_latents`, as today's validation does. Gives the `joint_refs` slot from `EncodeImages` and `ref_method` from the wrapping `FluxKontextMultiReferenceLatentMethod`.

**Validation that lives in `Txt2Img::validate` today moves into fusion, as diagnostics.** This covers sizes as multiples of 16, steps ≥ 1, finite cfg/shift, strength range, `ref_max_pixels`, reference constraints and the token limit pre-check. `Txt2Img::validate` keeps calling the same checks for the facade.

### 6.3 Why fused ops keep every optimisation

| Optimisation | Where it lives now |
|---|---|
| `prepare`/`prepare_guided` over all model sigmas, including both multires stages | inside `Sample` (moved `denoise_batch`) |
| `n` images share one encode, one DiT load/prepare and one decoder load | `Sample.count`; `Decode` over the batch slot |
| last-step skip (`terminal_for`, `MAX_SKIPPED_TERMINAL_SIGMA`), `capture_terminal` | `SampleSpec` |
| `cfg_until` truncation | `SampleSpec` |
| step cache | `SampleSpec.cache` |
| previews (`latent_preview` sink) | interpreter context → `Sample` |
| per-step device sync, `Finishing`, tile progress | unchanged inside the ops |
| reference K/V prefill + `RefCache` | `Sample.references` + planner cache probe (§7.2) |
| TE positive+negative in one load | rule 2 |

### 6.4 ReID references in the graph

The ReID system as it stands (REFERENCE_PLAN.md interfaces A–D, all implemented except character slots):

- **Pixels:** `reference::prepare` (recipe `krea2-reid-comfy-v1`, `AlphaMode::Drop` default), which gives the view digest.
- **VAE:** `vae::reference` encode with `latent_cache_key`.
- **Vision:** the `Qwen3VisionTower` (f16 on Metal) gives `VisionFeatures`.
- **Text:** `encode_with_references` with the recipe's `deepstack_in_taps` (ReID: false).
- **Denoiser:** `prefill_references` → `RefKv`, then `set_reference_kv(Some)` before prepare and `None` after the steps.
- **Adapter:** unmerged via `Krea2Options::lora` from `ReferencePaths { adapter, adapter_strength, vision }`.
- **Cache:** `RefCache` (512 MiB LRU, 30 min TTL) holds `Cached::{Latent, Vision, Kv}` with keys from `ModelIds`.

**Graph shapes accepted** (both fuse to the same ops):

- **Native, emitted by presets:** `SIReferenceAdapter(model chain)` + `SIReferenceSet(images…)` → `SIReferenceEncode(clip, vae, refs, text)` → `KSampler(positive; negative ConditioningZeroOut or same; cfg 1)`.
- **Comfy oracle:**
  - Ref images and prompt: `LoadImage(s)` → `TextEncodeKrea2OstrisEdit(clip, vae, image, prompt)` → `FluxKontextMultiReferenceLatentMethod(index_timestep_zero)`.
  - Model: a `LoraLoaderModelOnly` whose file is the ReID adapter. Match it by the catalog's `ModelFile` names, or by SHA-256 where pinned. It is removed from the LoRA stack and becomes the unmerged adapter.
  - Vision tower: resolved as in `presets` (the catalog file `vision-projector`, or the CLIP file if it contains `model.visual.*`).
  - The chain shape for several views is taken from `scripts/reference/image/reid_oracle.py`; only that shape is accepted.
  - Fusion adds a warning: the Comfy oracle path uses ComfyUI's tap convention, and our recipe uses transformers', so results differ slightly by design.

**Fused ops:**

`PrepareReferences(recipe, images, crops)` gives `RefViews`: the per-view `PreparedReference`, digests, the latent keys, vision keys and `kv_key` computed from `ModelIds`.

`ReferenceLatents(views)` gives VAE latents for the views. The planner drops this op when the set's K/V is cached, and the op's view list is narrowed to the latent-cache misses.

`VisionEncode(views)` covers vision misses only; it is dropped when all views hit.

`EncodeText { prompt, views: Some(vision slot) }`.

`Sample { references: Some(RefSampleInputs { kv: KvSource::Cached(pinned) | Prefill { latents slot, key } }) }`. The `Sample` op inserts the prefilled K/V into the cache, and always calls `set_reference_kv(None)` afterwards, including on error.

**Constraints carried over as fusion diagnostics:** cfg 1, no init image, no multires, at most `max_images` views, and the recipe must be available for the model set (`reference_recipe()`).

**Requests through the API** (`/v1/images/edits` `image[]` + reference mode or `image_mode=reference`, `/v1/ui/generate reference_images`, CLI `--reference-image`) keep their current parsing. The resulting `GenerateRequest::references` goes into the builder (§8), which emits the native shape.

**In-flight ReID work and this plan:**

- **Adapter speed fix** (folding B·A into the per-layer f16 unpack slabs, being profiled): internal to `dit/lora.rs` / `krea2.rs`. The API (`Krea2Options::lora`, `set_lora`, `ReferencePaths`) is expected to stay. Model identity is unchanged: the adapter and strength are part of `ModelSetRef` and `ModelIds::denoiser`, so the pool never reuses a DiT with the wrong adapter. The planner's DiT size comes from `stage_need`, which learns the measured footprint, so a changed footprint is picked up automatically.
- **Memory fix** (release between jobs, admission per stage, `/health` state): `admit`, `learn`, `trim`, `release_idle` and `memory::release` move into `exec::interp`/`pool` unchanged. "Release everything between jobs" is the `JobEnd` policy of §7.3. The `WaitingForMemory` progress event stays.
- **Reference polish** (decode to recipe size in serve, weight content-hash keys, `AlphaMode::Drop`): lives in `reference.rs`, `vae::reference` and `serve`. The graph calls the same functions, so whatever lands is used as is.
- **Character slots** (deferred): extension point only. A slot would be a named, versioned, pinned set of `RefCache` entries, with a node `SICharacter { slot }` → RefSet whose `PrepareReferences` resolves from the slot. Not part of this change.
- **More recipes and multi-character** (MULTI_CHARACTER_RESEARCH.md: FLUX.2 klein, Qwen-Image-2.1-Turbo, regional ReID): each is a new recipe value for `SIReferenceSet`, a fusion rule, and ops (and a family for new DiTs). The OpGraph and planner need no changes for per-op model roles. Regional / multiple sets would add a `regions` field to `RefSampleInputs`.

## 7. Planner (`exec/plan.rs`)

### 7.1 Inputs

- The `OpGraph`.
- A `ModelPool` snapshot: which roles of this model set are resident, and their bytes.
- A `MemoryView`: available bytes now (`memory::available_bytes`), headroom (`PipelineOptions::memory_headroom`), and `need(role)` from `Txt2Img::stage_need` logic (loader figure, file estimate, learned max).
- The `KeepPolicy` (from `KeepLoaded`, §7.3).
- The cache handle (`RefCache`) for probing.

### 7.2 Cache probe and pruning (the lazy part)

1. Run the CPU-only `LoadInput`/`Pixel`/`PrepareReferences` ops first, at plan time. They are cheap, and they produce the digests and keys.
2. Probe `RefCache`:
   - If `kv_key` hits, pin the `RefKv` (clone the handle into the plan) and drop `ReferenceLatents`.
   - Otherwise narrow `ReferenceLatents` to the latent misses and pin the hits.
   - Narrow `VisionEncode` to the vision misses and pin the hits. If nothing misses, drop the op.

   Pinned values live in plan slots, so a later cache eviction (e.g. `admit` clearing caches under pressure) can't invalidate the plan.
3. Remove ops that no remaining op or output reads. This repeats until nothing changes.

There are **no other result caches** in this change. Ops declare `cache_key() -> Option<Digest>`, so a conditioning cache (prompt → `Cond`, which would skip a TE load for repeated prompts) is one `impl` later. Listed in §13.

### 7.3 Scheduling and lifetimes

**Order.** List scheduling over the op DAG. Among ready ops, prefer:

1. an op whose model is already resident;
2. otherwise the lowest `rank`;
3. then the lowest origin `NodeId`.

This reproduces today's order: refs (latents → vision → TE), or TE → init encode, then DiT, decode, upscale.

**Model lifetimes.** Walk the order and keep a projected resident set `R`. Before an op that needs model `M`:

- If `M ∉ R`: while `Σ need(R ∪ {M}) + headroom > available_now + Σ bytes(R)`, evict from `R`. Evict a model with no later use first; otherwise the model whose next use is furthest away (Belady). Emit `Release(x)` for each eviction, then `Load(M)`.
- After a model's last use in the job, emit `Release(M)` unless the keep policy keeps it.

| `KeepLoaded` | Policy after last use | Equals today |
|---|---|---|
| `None` (server default on 16 GB) | release | yes (each stage releases after use) |
| `TextEncoder` | keep TE, release others | yes |
| `All` | keep, but evicted by the rule above when a later load needs room | today keeps and may run out of memory; now evicts instead (a behaviour fix) |
| `Auto` (`serve --keep-loaded auto`) | `All` at ≥32 GB, else `None` | yes |

**Value lifetimes.** Every slot is freed (its tensor dropped) right after its last reader. That reproduces today's explicit `drop((cond, uncond, …))` before decode, and frees intermediate images and latents early.

**Trim.** After each `Release`, a `Trim(device)` is emitted. It is today's `trim`/`memory::release`.

**Job end.** The plan ends with `JobEnd`, which is today's `release_idle` according to the keep policy.

### 7.4 ExecPlan and outline

```rust
pub enum Step { Load(ModelRole), Release(ModelRole), Trim(DeviceSel), Run(OpIndex), FreeSlot(SlotId), JobEnd }
pub struct ExecPlan { pub steps: Vec<Step>, pub pinned: Vec<(SlotId, Pinned)>, pub outline: PlanOutline }
pub struct PlanOutline { pub phases: Vec<PlannedPhase> }   // e.g. Load(TE), Encode, Load(DiT), RefPrefill?, Prepare, Step×k@size, Finishing, Load(VAE), Decode×n, Upscale×n, Png×n
```

`ExecPlan` implements `Display`, a readable listing used in logs at debug level and in `workflow check --plan`.

## 8. Interpreter and facade

### 8.1 Interpreter (`exec/interp.rs`)

```rust
pub struct Ctx<'a> { pub progress: &'a mut dyn FnMut(Progress), pub cancel: &'a CancelToken,
                     pub preview: Option<&'a mut PreviewSink>, pub on_image: &'a mut dyn FnMut(u32, RgbImage) -> Result<()> }
pub fn run(plan: &ExecPlan, graph: &OpGraph, pool: &mut ModelPool, loader: &dyn ModelLoader,
           opts: &PipelineOptions, cache: &RefCache, ctx: Ctx) -> Result<RunReport>
```

**`Load(role)`** runs `admit(stage)`, emits `Progress::Loading { stage }`, calls `loader.{text_encoder, encoder, vision_encoder, denoiser, decoder, upscaler}(opts)`, and records the base footprint for `learn`.

The `ModelRole` ↔ `Stage` mapping is one-to-one. A new `Stage::Upscaler` is added. Coordinate the name with the upscaler delegate; see §11.

**`Release(role)`** runs `learn`, then drops the model.

**`Run(op)`** calls `exec::ops::*`:

- **`EncodeText`**: moved `encode_cond`, with `Encoding` progress; cond is moved to the main device.
- **`EncodeImages`**: moved `encode_pixels`, with `EncodingImages`.
- **`ReferenceLatents`**: `encode_pixels` on the misses; inserts `Cached::Latent`.
- **`VisionEncode`**: the tower loop, with `EncodingReferences`; inserts `Cached::Vision`.
- **`Sample`**: moved `denoise_batch` body. It rebuilds the internal `GenerateRequest` from the `SampleSpec`, then runs: prefill (`PrefillingReferences`), `set_reference_kv`, `Preparing`, steps (`Step`), multires `Upscaling`, `Finishing`, captures, skipped steps and cache changes.
- **`RoundTrip`**: moved `round_trip`.
- **`Decode`**: moved `decode_each`, with `Decoding`/`DecodingTile`. It writes the batch slot; with no `Upscale` op following, it streams each image to `on_image` as soon as decoded, as today.
- **`Upscale`**: `crate::upscale` per image, with a new `Progress::UpscalingImage { i, n }` and tile progress. It streams to `on_image`.
- **`Emit`**: the per-output pixel ops. It calls `on_image` unless an earlier op streamed.

`cancel.check()` runs before every step, and inside ops exactly where it runs today.

**On error:** the error is kept. Each resident model is then released according to the job-end policy and a trim runs; these never mask the original error, as today. `set_reference_kv(None)` is guaranteed by `Sample` itself.

`RunReport` carries `skipped_steps`, `step_cache_changes`, `terminal_captures` and the timings per step kind.

### 8.2 Model pool (`exec/pool.rs`)

`ModelPool` replaces the five `Option` fields of `Txt2Img`:

```rust
pub struct ModelPool { text_encoder: Option<BoxTextEncoder>, encoder: Option<BoxEncoder>, vision: Option<BoxVisionEncoder>,
                       denoiser: Option<BoxDenoiser>, decoder: Option<BoxDecoder>, upscaler: Option<upscale::Upscaler>,
                       measured: HashMap<Stage, u64> }
```

It holds one model set, which matches today's one `Txt2Img` per model set in the server worker. Multi-set pools are an extension (§13).

### 8.3 `Txt2Img` facade (public API unchanged)

These keep their signatures:

- `generate`, `generate_batch`
- `encode`, `denoise`, `denoise_batch`, `decode`
- `stage_need`, `release_idle`, `unload`, `set_preview`
- `last_skipped_steps`, `last_step_cache_changes`, `take_terminal_captures`
- `options`, `new`, `with_loader`

`generate_batch(req, count, …)` does the following:

1. `self.validate(req)`.
2. `let graph = workflow::build::request_graph(&req.as_description(), self.model_set_ref(), count)`.
3. `compile` with the absolute-path resolver.
4. `plan`.
5. `interp::run`.

The lower-level `encode`, `denoise_batch` and `decode` stay as thin wrappers that run a single op with load and release through the pool. Examples, tests and parity code use them.

`Txt2Img::plan(req, count) -> Result<ExecPlan>` is new and public. The server uses it for the ETA outline, and `generate --dry-run` prints it.

### 8.4 Builder: requests and presets → graph (`core::workflow::build`)

The builder is a tensor-free mirror of `GenerateRequest`:

```rust
pub struct JobDescription { pub prompt: String, pub negative: Option<String>, pub width: u32, pub height: u32,
    pub steps: u32, pub cfg: f32, pub seed: u64, pub sampler: SamplerKind, pub scheduler: Scheduler, pub shift: Option<f64>,
    pub multires: Option<MultiResDesc>, pub init: Option<InitDesc /* input name, strength */>,
    pub references: Option<RefDesc /* recipe, input names, crops */>, pub joint_refs: Option<JointRefDesc>,
    pub upscale: Option<UpscaleDesc>, pub count: u32, pub options: JobOptions }
pub fn request_graph(job: &JobDescription, set: &ModelSetRef) -> Graph;
```

`GenerateRequest::as_description()` lives in local; images become named inputs (`init`, `ref_1`…) passed alongside the graph.

The builder emits fixed node ids and canonical shapes:

- **Loaders:** `UnetLoaderGGUF`/`UNETLoader`, `LoraLoaderModelOnly`*, `ModelSamplingFlux`/`AuraFlow` when a shift is set (Flux with `max_shift = base_shift = mu`), `SIReferenceAdapter`, `CLIPLoader`, `VAELoader`.
- **Conditioning:** `CLIPTextEncode`×2 or `SIReferenceEncode`.
- **Latent input:** `EmptySD3LatentImage`, or `LoadImage → SIFitCover → VAEEncode`.
- **Sampling:** `KSampler`, or the `KSamplerAdvanced` multires pair.
- **Output:** `VAEDecode`, (`UpscaleModelLoader` + `ImageUpscaleWithModel`), `SaveImage`.

It is the *only* producer of graphs from presets, the API and the CLI. `GET /v1/presets/{id}/workflow` and `workflow export` serialise it, with `FileRef::Path` written as the file's basename so the export is a portable Comfy-style workflow.

**Round-trip invariant:** `fuse(build(job))` gives the ops that reproduce today's request exactly (tested, §10).

## 9. User workflows, presets as templates, endpoints

**Workflow presets.** Files `Workflows/*.json|*.png` in the models dir become presets `wf-<slug>` (mode `workflow`). An optional sidecar `<stem>.toml` holds `name`, `description`, `example_prompt` and `[bind]` overrides (`prompt = "6.text"`).

**Binding (`bind.rs`).** No template language: slots are inferred from the fused structure and set on the Comfy graph before compile.

| Param | Slot |
|---|---|
| `prompt` | the text of the positive encoder (`CLIPTextEncode`, `SIReferenceEncode` or the oracle node) |
| `negative_prompt` | the negative encoder's text. With `ConditioningZeroOut` and cfg ≠ 1 this is an error. |
| `size` | the final size. A multires low size is scaled by the same ratio and rounded to 16, as in `serve::preset_request`. |
| `seed` | `seed`/`noise_seed` of every sampler that had the first sampler's seed |
| `steps` | `steps` of the samplers. Multires `k` is clamped as in `serve::build`. |
| `cfg`, `sampler`, `scheduler` | every sampler |
| `n` | `batch_size` |
| `strength` (edits) | `denoise`; needs the `VAEEncode` input |
| `image[]` | `LoadImage` inputs in node-id order, or by part name = `LoadImage.image` |
| `lora` | appended to the LoRA chain |
| `upscale` | adds or replaces the `ImageUpscaleWithModel` tail |
| `cache`, `eval_last_step`, `cfg_until`, `preview` | `extra_data.semantic_image` |

**Catalog presets stay Rust consts.** They become graphs through `Preset` → `GenerateRequest` (the existing `serve::build`/CLI code, whose request goldens stay valid) → `request_graph`. There is no second preset path.

**Endpoints** (`serve/mod.rs`, with the existing auth and no-store middleware):

- **`GET /v1/workflows/nodes`** returns the registry.
- **`POST /v1/workflows/validate`** takes JSON or multipart (`workflow` JSON/PNG). It returns 200 `{ok, summary, plan_outline, warnings, missing_files}` or 422 `{errors: [Diag]}`. It never loads models.
- **`POST /v1/workflows/run`** takes multipart: `workflow`, image parts named by their `LoadImage.image` value, and optional `prompt`/`seed`/`n`/`response_format`/`stream`.
  - Queueing and responses are those of `/v1/images/generations`: the queue place is reserved before reading uploads, and `CancelOnDrop` applies. `stream=true` gives the `/v1/ui/generate` SSE events.
  - A missing image is 400 `MissingImage`. A missing file is 422 `MissingFile` with the searched dirs; workflows never download.
- **`GET /v1/presets/{id}/workflow`** returns the export.
- **Flags:** `--workflows on|off|validate-only` and `--allow-workflow-device`.

**File names** resolve by basename only, inside the models dir and HF cache, through `presets::user_file` and the Comfy folder names (`unet`, `diffusion_models`, `clip`, `text_encoders`, `vae`, `loras`, `upscale_models`). `..` and absolute paths are rejected.

**Worker.** `Registry::intern(ModelPaths) -> usize` maps a workflow's resolved model set to a pipeline slot. The existing "one model set resident" rule stays. The LoRA-request path (`model_set: None` + `ensure`) is rebuilt on top of `intern`.

**ETA** (`serve/eta.rs`): phases come from `Txt2Img::plan(..).outline` instead of being predicted from the request. Per-stage sizes for multires steps, cache-pruned vision/latent work, and loads skipped because a model stays resident are all exact now. The measured-duration table keyed by model × phase × size bucket stays. New phases: `UpscalerLoad`, `Upscale`.

**Diagnostics** (`diag.rs`) use the codes:

`Parse`, `UiFormat`, `TooLarge`, `DanglingLink`, `BadSlot`, `Cycle`, `NoOutput`, `UnknownNode`, `TypeMismatch`, `MissingInput`, `UnsupportedValue`, `UnsupportedTopology`, `FamilyMismatch`, `MissingFile`, `MissingImage`, `Unused` (warning), `Ignored` (warning).

Every message names `#12 "Upscale Latent" (LatentUpscale).upscale_method`, states what is supported, and gives a hint. Fixed hints:

- upscale models → "use `UpscaleModelLoader` + `ImageUpscaleWithModel` after `VAEDecode`"
- Qwen edit → "use a reference mode"
- `CheckpointLoaderSimple` → "use separate loaders"
- `SamplerCustom*` → "use KSampler"

**CLI:**

- `generate --workflow FILE [--input-dir D] [--prompt …] [--dry-run]`
- `workflow check FILE [--plan]`
- `workflow export PRESET`
- `workflow nodes`

**UI:**

- a "Workflow" model group for `wf-*` presets
- "Import workflow…", which validates, shows the diagnostics and plan outline, and runs with streaming
- "Export as ComfyUI workflow" per preset

## 10. Tests

**Goldens that prove bit-identity.** The interrupted implementer of the old plan already wrote these as untracked files. **Reuse them**, after first checking that they pass on the tree *before* this refactor:

- `crates/semantic-image-local/tests/passes_golden.rs` + `tests/data/passes_golden.txt`: per scenario, the sampling plan's f64 bits, every model call (step, sigma bits, hash of `x`) and output hashes. The scenarios are txt2img, img2img, round trip, multires Renoise/Latent, cfg + `cfg_until`, references (miss and hit), joint ref latents and `n=2`.
- `crates/semantic-image-cli/src/golden_tests.rs` + `crates/semantic-image-cli/testdata/{requests,cli_requests}.golden` (+ `openai_requests.json`, `openai_capture.py`): every catalog preset × the parameter matrix gives `GenerateRequest` + plan bits. `GenerateRequest` stays the API, so these must pass unchanged.

Their doc comments cite the old plan's sections; update the references to this file.

**Extend `passes_golden.rs`** (with the current code, before refactoring) to also record:

- the full `Progress` event sequence;
- model construction and drop events. The mock loader logs `load(stage)`, and a `Drop` impl on each mock model logs `drop(stage)`.

These goldens pin today's ordering and lifetimes under `KeepLoaded::None` and `TextEncoder`. The graph path must reproduce them exactly.

**Unit tests, all on Linux without weights:**

- **Parser:** links vs literals, the wrapper with `extra_data`, UI-format detection, the PNG chunk (fixture written with the `png` encoder), limits, dangling links and bad slots, cycles, pruning with an unsupported node off the output path.
- **Registry:** sorted order, unique inputs, the JSON snapshot of `/nodes`.
- **Typing:** type mismatches, int/float coercion, unknown-input warnings.
- **Fusion:**
  - one test per rule and per diagnostic;
  - the multires pair in both modes, plus seed and steps mismatches;
  - a refiner rejected, pixel hires-fix rejected, two output chains rejected;
  - an intermediate `PreviewImage` dropped;
  - `ConditioningZeroOut` with cfg > 1;
  - the ReID native and oracle shapes giving identical OpGraphs (except the warning), and the adapter removed from the LoRA stack;
  - `ReferenceLatent` without the experimental flag;
  - the upscale tail with a folded `ImageScaleBy`;
  - the `ModelSamplingFlux` `mu` formula against hand-computed values.
- **Builder:** a JSON snapshot per scenario; `parse(to_json(build(j))) == build(j)`; `fuse(build(j))` gives the `SampleSpec` equal to `j`'s request.
- **Planner,** with synthetic OpGraphs and fake `need` and available figures:
  - today's order per scenario;
  - each keep policy;
  - Belady eviction when keep-all exceeds the budget;
  - cache-hit pruning for K/V hit, partial latent hits, all vision hits;
  - pinned values surviving a `RefCache::clear()` between plan and run;
  - slot freeing points;
  - outline contents.
- **Interpreter:** cancel before and within ops; error paths release models and still return the op's error; `set_reference_kv(None)` after a failing sample; `on_image` streaming order with and without upscale.
- **Bind:** each parameter, and errors for `steps` on a multires workflow without `k` clamping info, and for a missing image.
- **Server** (`serve/tests.rs` mock loader): the validate, run and stream endpoints, `MissingImage`/`MissingFile`, `--workflows off`, path traversal rejected, `wf-*` presets in `/v1/models`, `Registry::intern` dedupe, and ETA from the outline.

**Comfy fixtures** live in `crates/semantic-image-core/tests/data/workflows/`. Hand-written API JSON:

- Krea 2 quality (DESIGN.md target)
- Krea 2 Turbo, and Turbo multires as a `KSamplerAdvanced` pair
- the Anima official example, and Anima Turbo
- an img2img workflow and a LoRA stack
- the ReID oracle chain, from `reid_oracle.py`
- the upscale tail
- negatives: refiner, pixel hires-fix, ControlNet, UI-format

The implementer also exports the real workflows from the Mac's ComfyUI with *Export (API)*, adds them, and records the `CLIPLoader.type` values in them.

**Mac check:** a new `scripts/mac/workflow_equivalence.sh`, run on the Mac by the implementer, never on Linux.

1. Run the old and new binaries with fixed seeds on `stableyogi-quality`, `krea2turbo-fast` (multires), `anima-quality`, `anima-turbo-turbo`, one img2img, `krea2turbo-reference` (cold and then cache-warm) and one upscale run. The PNG SHA-256s must match.
2. Run the new binary with `--workflow <exported preset>`; the hashes must match too.
3. Log per-stage footprints to confirm the plan's releases and loads match today's at `KeepLoaded::None`.

## 11. Coordination with work in flight

The in-flight work all edits `pipeline.rs` and the same `Progress`/`Stage` types this refactor moves:

- the adapter speed fix (`dit/`)
- the memory fix (`pipeline.rs` admission, `memory.rs`, serve `/health`)
- reference polish (`reference.rs`, `serve`, `input.rs`)
- the GAN upscaler (`upscale.rs`, then `GenerateRequest`, pipeline stage, CLI/server/UI)

**The implementer starts from the tree after those have landed.** For each, it moves the landed code into `exec/ops` or `exec/interp` verbatim, and regenerates goldens only for changes those tasks made on purpose (and says so in the commit). This is a dependency on the current state of the tree, not a phase of this plan.

**Naming, to avoid the clash the manager flagged.** `GenerateRequest::upscale` does not exist yet; today only `MultiRes::upscale: LatentUpscale` and `Progress::Upscaling { width, height }` (latent multires) exist. The pixel upscaler should use:

- `GenerateRequest::upscaler: Option<upscale::Upscale>`
- `Stage::Upscaler`
- `Progress::Loading { stage: Stage::Upscaler }`
- `Progress::UpscalingImage { i, n }` and `Progress::UpscalingTile { i, n }`

`Progress::Upscaling` keeps its latent meaning, which the UI already shows.

If the upscaler lands with other names, this plan's ops adopt them. The only requirement is that the pixel and latent upscale stay distinct.

## 12. Docs

- **README "Images":**
  - "Workflows": what runs, export from ComfyUI (API format or PNG), `Workflows/` presets + sidecar, endpoints with curl, `workflow check --plan`.
  - "Same seed ≠ ComfyUI pixels."
  - The unsupported list with hints.
- **DESIGN.md:**
  - The architecture bullet becomes graph → fuse → plan → interpret.
  - The memory decision bullet notes that keep policies are planner policies and that keep-all evicts on demand.
- **REFERENCE_PLAN.md:** the D section notes that the references are expressed as `SIReference*` nodes and the oracle chain.
- **TODO.md:** the §13 extensions as items.

## 13. Extension points (not in this change; each is local)

| Extension | What it needs |
|---|---|
| Hires-fix: `KSampler(denoise<1)` after `LatentUpscale`, different seeds/samplers per pass | `SampleSpec` gets a pass list. `SamplingPlan` is built from passes; today's multires is its 2-pass case. Plus a fusion rule. |
| Refiner (second DiT) | `ModelPool` keyed by `(ModelSetRef, role)`. A fusion rule gives two `Sample` ops. The planner already evicts and reloads with Belady. |
| Pixel hires-fix | a rule: `Decode` → `Pixel`/`Upscale` → `EncodeImages` → `Sample`. The planner schedules the DiT reload. |
| Conditioning cache (skip TE loads for repeated prompts) | `EncodeText::cache_key` + `Cached::Cond`; the probe prunes it like reference work. |
| Character slots | the `SICharacter` node + named pinned cache entries + slot API (REFERENCE_PLAN D). |
| Multi-character / new recipes / FLUX.2 klein | a recipe value, ops, a loader family, fusion rules. |
| More Comfy nodes (`SamplerCustomAdvanced` family, `ImageBatch`, …) | registry entries + rules over the same ops. |

## 14. Risks

| Risk | Mitigation |
|---|---|
| The refactor changes results or ordering. | Goldens (request, engine call log, progress and load/drop sequence) are captured before the change; `SampleSpec` is today's state, so `SamplingPlan`/`denoise_batch` math is untouched; the Mac SHA-256 script. |
| The planner mispredicts memory. | Runtime `admit` stays under every `Load`; `learn` feeds measured sizes back into `need`; Belady eviction only matters when keeping models, and the default releases after last use like today. |
| A cache entry is evicted between plan and run. | Hits are pinned into plan slots. |
| Users expect any Comfy graph, or Comfy-identical pixels. | `/v1/workflows/nodes`, specific diagnostics with hints, plan output in `validate`; the docs state that the RNG and the ReID tap convention differ. |
| Scope creep. | Unmatched graphs are rejected; new capability means a rule + op + test; §13 lists the next ones. |
| Conflicts with in-flight edits. | §11: start after they land and move their code verbatim. |
| The facade hides errors behind graph plumbing. | `Txt2Img::validate` runs first, with today's messages; fusion diagnostics carry the original node and input. |

## 15. As implemented (2026-12-02)

The code is the source of truth; this records where it differs from or adds to the plan above.

- **Layout.** `semantic-image-core/src/workflow/{graph,registry,typed,fuse,ops,build,bind,diag}.rs`
  (diagnostics are in `diag.rs`, `compile`/`resolve_files`/`Resolver`/`PathResolver` in
  `mod.rs`); `semantic-image-local/src/exec/{pool,plan,interp}.rs` + `exec/ops/`; the CLI's
  resolver, workflow presets, exports and subcommand in `semantic-image-cli/src/workflow.rs`;
  endpoints in `serve/workflows.rs`. The moved types (`SamplerKind`, `LatentUpscale`,
  `TerminalStep`, `MultiResMode`, `StepCache`, `RefMethod`, and `SamplerKind::model_sigmas`)
  live in `semantic_image_core::schedule`, re-exported from their old paths.
- **No `RoundTrip` op.** A round trip spans two models, which one op cannot (an op has one
  `model`), so it fuses to `EncodeImages` → `Decode` with `Emit { repeat }`; the planner then
  loads and releases the encoder and decoder like any stages. `Decode`/`Upscale` carry a
  `stream` flag (deliver each image as it is done, as before); round trips do not stream (the
  images are delivered after the decoder/upscaler release, as before).
- **`EncodeImages` has one output slot per input** and takes the init image and the joint
  reference images together (one encoder load and one `EncodingImages` event, as before).
- **Builder shapes beyond §8.4.** img2img with `n > 1` uses `RepeatLatentBatch`, a round trip
  with `n > 1` `RepeatImageBatch` (both Comfy nodes, added to the registry). img2img *with*
  multi-resolution is the `KSamplerAdvanced` pair starting at `T − steps` of a
  `T = floor(steps/strength)` schedule; fusion recovers a strength with the same `T`
  (`fuse::denoise_for`), so the sigmas are identical. The upscale factor is written as an
  `ImageScale` to `size × factor` after `ImageUpscaleWithModel` (folded into the factor), so it
  is exact without reading the model; without a scale node the factor is the model's
  (`Resolver::upscaler_scale`, else the interpreter uses `Upscaler::scale`).
  `Krea2OstrisEditModelPatch` is accepted in the oracle chain's model path.
- **Planner order.** Rank first, then "model resident", then origin id (§7.3 lists resident
  first): with `KeepLoaded::Models` a resident VAE encoder would otherwise encode the init image
  before the prompt, changing today's order. `KeepLoaded::Models` (not in §7.3's table) keeps
  the DiT, VAE encoder/decoder and upscaler; the vision tower is never kept. Belady eviction
  uses the projected free memory (now + bytes of released models − needs of loaded ones).
  `learn` runs after each op of a model (once per load), as the stages did; `JobEnd` emits
  `Done` and releases by the keep policy (the worker's `release_idle` after every job is
  unchanged, so the idle footprint and the release after a cancelled job are as before).
- **Admission and memory** (`ModelPool::admit`, `learn`, `stage_need`) are the pipeline's code
  moved verbatim into `exec::pool`: estimated need + `--memory-headroom-gb` vs available, then
  clear the `RefCache`, drop the other models, `WaitingForMemory` up to `memory_wait`, then
  `Error::OutOfMemory` (503). It runs under every `Load`.
- **Upscaler** (`src/upscale.rs`, unchanged): `Load(Upscaler)` calls `Upscaler::load` on the
  op graph's upscaler file, the op `upscale_rgb`; progress stays `Loading { Upscaler }`,
  `UpscalingImage { factor }`, `UpscalingTile` (the landed names), distinct from the latent
  `Progress::Upscaling` of multi-resolution sampling.
- **References** reuse `reference::prepare`, `ReferenceImage::new` (crop, `AlphaMode::Drop`),
  `latent_key`/`vision_key`/`kv_key` with `ModelLoader::model_ids` (weight SHA-256 + dtypes)
  and `RefCache`; the probe pins hits into the plan. The DiT is reached only through
  `ModelLoader::denoiser` (`Krea2Options::lora` from `ReferencePaths`).
- **ETA.** The server cannot reach the worker's pipeline when it queues a job, so the ETA uses
  `exec::plan::static_outline` (nothing resident, references as misses; phases that do not
  happen drop out as the job runs, as before) for preset jobs (`/v1/ui/generate`) and workflow
  runs; `Txt2Img::plan` (exact, against the resident models) serves `generate --dry-run` and
  `workflow check --plan`.
- **Not done:** `serve --allow-workflow-device` (needs pipeline options per model set; in
  TODO.md). `JobOptions::max_prompt_tokens` is parsed but the pipeline's limit applies.
- **Mac equivalence (2026-12-02, M2 Pro, Metal).** The old (pre-graph) and new binaries gave
  bit-identical PNGs, with identical peak footprints, for stableyogi-quality, a converted int8 Turbo finetune
  multi-resolution, anima-quality (cfg 4), anima-turbo-turbo, a LoRA stack
  (illustrij-a1-turbo), upscale 2x and img2img; each exported preset run as a workflow matched too. Timings
  differ only by page-cache order (the old binary ran first, cold).
  **Open:** the reference cases (a Turbo reference mode cold then cache-warm, old vs new)
  did not run: the harness lacked `tokenizer=` for the safetensors text encoder, and reference
  images were then tabled before the re-run.
- **Tests.** The pre-refactor goldens (`passes_golden`, the request goldens) and the Mac
  old-vs-new script were used to verify the switch and then removed, at the user's request;
  the remaining coverage is `workflow/tests.rs` (parser, registry snapshot, typing, every
  fusion rule, builder snapshots and round trips, binding), `tests/exec.rs` (keep policies,
  Belady, cache pruning and pinning, slot lifetimes, outline, cancel and error paths),
  `tests/pipeline.rs` and the server's `serve/workflow_tests.rs`.
