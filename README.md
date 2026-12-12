# semantic-ai

Pure-Rust local voice: Kyutai Pocket TTS and Kyutai STT on [candle](https://github.com/huggingface/candle).

- [`semantic-voice-local`](crates/semantic-voice-local): the library, with batch and streaming
  APIs for text-to-speech and speech-to-text.
- [`semantic-voice-cli`](crates/semantic-voice-cli): `semantic-voice`, a demo command line.
- [`semantic-voice-core`](crates/semantic-voice-core): the parts that do not depend on a tensor
  library (tokenizer, audio, configs, CPU kernels), shared by both implementations.
- [`semantic-voice-burn`](crates/semantic-voice-burn): the same models on burn, for evaluation.
- [`semantic-voice-bench`](crates/semantic-voice-bench): benchmarks candle against burn.

## CLI

```sh
cargo build --release -p semantic-voice-cli
alias sv=target/release/semantic-voice

sv models                                          # models and voices
sv tts "Hello world." -o hello.wav                 # default model and voice
sv tts --model french --voice estelle "Bonjour !"
sv tts --voice ./me.wav --save-voice me.safetensors "Cloned."   # needs the gated weights
echo "Streamed text." | sv tts --stream | aplay -f FLOAT_LE -r 24000 -c 1

sv stt speech.wav                                  # transcript
sv stt --timestamps speech.wav                     # one word per line, with times
sv stt --json speech.wav
sv stt --stream --realtime --vad speech.wav        # words as recognized, end-of-turn marks
sv stt --model 2.6b speech.mp3

# Streaming STT, then each turn said back with streaming TTS (a turn ends when the semantic
# VAD detects it, or at the end of a sentence with the 2.6b model).
sv roundtrip --realtime speech.wav -o said.wav
```

Live microphone input and speaker output need the `audio-device` feature, which links the
system audio library through `cpal` (ALSA on Linux, found with `pkg-config`). With Nix,
`nix develop` provides them along with the Rust toolchain:

```sh
cargo build --release -p semantic-voice-cli --features audio-device
sv tts --play "Played while it is generated."
sv stt --mic --vad
sv roundtrip --mic --play                          # repeats what you say; muted while talking
```

Global options: `--device cpu|cuda|metal` (the GPU backends need the `cuda` or `metal` build
feature) and `--threads` (default 4). Logs go to stderr; set `RUST_LOG=info` for more.

## Tests

```sh
cargo test                                                   # unit tests
cargo test --release --test models -- --ignored              # end to end, downloads models
scripts/reference/generate.sh /tmp/fixtures                  # Python reference outputs
PARITY_FIXTURES=/tmp/fixtures cargo test --release --test parity -- --ignored
cargo test --release -p semantic-voice-burn --test candle_parity -- --ignored   # burn vs candle
```

## Benchmarks

`semantic-voice-bench` runs both implementations on the same inputs, each configuration in its
own process, and reports CPU-seconds per audio second (the efficiency metric), real-time factor,
load time and peak RSS (medians after a warm-up). It refuses to run on a busy machine.

```sh
cargo run --release -p semantic-voice-bench -- --tasks tts,tts-q8,stt-1b,stt-2.6b --threads 1,2,4
```

## Images

Local text-to-image with Krea 2 (12 B DiT, GGUF Q4_0), the Qwen3-VL-4B text encoder and the
Wan 2.1 / Qwen-Image VAE (also Anima and MOSS-Image, see below), in [`semantic-image-local`](crates/semantic-image-local) (library,
`Txt2Img`) and [`semantic-image-cli`](crates/semantic-image-cli) (`semantic-image`). The
default reproduces a ComfyUI workflow: 1024², 10 steps of ER-SDE on the `normal` schedule at
cfg 1. The sampler math matches ComfyUI (tested against it); seeds do not, so the same seed
gives a different image than ComfyUI.

Further docs:
- [DESIGN.md](crates/semantic-image-local/DESIGN.md): status, measured times, decisions.
- [TODO.md](crates/semantic-image-local/TODO.md): open work.
- [scripts/mac/README.md](scripts/mac/README.md): how to test on the Mac.
- Research and plans: [SPEEDUP_RESEARCH](crates/semantic-image-local/SPEEDUP_RESEARCH.md), [ANE_SPIKE](crates/semantic-image-local/ANE_SPIKE.md), [ANIMA](crates/semantic-image-local/ANIMA.md), [MOSS](crates/semantic-image-local/MOSS.md), [REFERENCE_PLAN](crates/semantic-image-local/REFERENCE_PLAN.md), [MULTI_CHARACTER_RESEARCH](crates/semantic-image-local/MULTI_CHARACTER_RESEARCH.md), [WORKFLOW_GRAPH_PLAN](crates/semantic-image-local/WORKFLOW_GRAPH_PLAN.md).
- The model catalog format: [catalog/README.md](crates/semantic-image-cli/catalog/README.md).

```sh
cargo build --release -p semantic-image-cli --features metal
alias si=target/release/semantic-image

si models                                  # presets, and which files are present
si download --preset quality               # ~13 GB; the Civitai file is SHA-256 checked
si --device metal generate "a red fox in the snow" -o out/          # out/<time>-<seed>.png + .json
si --device metal generate --preset fast -n 4 "..."                 # 4 seeds, prompt encoded once
si --device metal generate --init-image photo.jpg --strength 0.5 "the same, at dusk"
si generate --preset krea2turbo-reference --reference-image face.jpg "the same woman hiking"  # see below
si --device metal serve --listen 127.0.0.1:8080 --api-key sk-local # OpenAI Images API
```

`serve` also has a web UI at `/` (open `http://127.0.0.1:8080/`): every setting of the
selected model and mode (its defaults filled in, its download status and diffusion model
shown), img2img, an optional LoRA from the models directory's `Loras/`, live progress (phase,
step, elapsed time, a whole-job progress bar and ETA, cancel, errors), a queue (keep
submitting while a job runs; each waiting job shows its position and estimated start and
finish, and can be cancelled before it starts, or all at once with "Cancel all queued") and a
history of the session's images that lives only in the page's memory (enlarge, download,
reuse settings, remove). With `--api-key` the page asks for the key and keeps it in memory
only. It uses `POST /v1/ui/generate`, the generation JSON (plus `sampler`, `scheduler`,
`lora`, and `init_image` as base64 with `strength`) answered by a server-sent event stream:
queue position, phases (downloading with bytes/speed/ETA, loading, encoding, steps with
timing, finishing, decoding per tile, image encoding), the PNG images, and on every event
the whole job's `progress` (0-1) and `eta_s`, estimated per phase from this server's earlier
jobs (kept in memory). With `preview: true` (the UI's default) the stream also carries a small
JPEG preview after each step: the step's denoised prediction projected to RGB (ComfyUI's
latent-to-RGB factors, ≤ 384 px, computed on the GPU). Closing the stream cancels the job.
Each model in `/v1/models` carries its defaults, including an example `prompt` in its
recommended style and a `negative_prompt`: the UI puts them into empty fields (or replaces the
previous model's untouched defaults) and never overwrites typed text. Unlike a mode's
`prompt_prefix` (tags always prepended to the prompt, e.g. Anima's quality tags), the example
prompt is only a suggestion.

Privacy: the server keeps no generated data on disk (see below), and responses that carry
images or prompts are `Cache-Control: no-store` (`Pragma: no-cache`), so browsers do not cache
them either. The page holds images, previews and the API key in memory only (object or data
URLs, revoked when removed), uses no localStorage, sessionStorage, IndexedDB, Cache API or
service worker, never puts prompts in URLs, and turns off autocomplete on the prompt fields.
Residual caveats: the OS may swap the browser's memory to disk; an image you download is a
file you chose to save; and the browser's back/forward cache can keep the page (in memory)
after you navigate away.

`serve` answers `POST /v1/images/generations` and `/v1/images/edits` (multipart, `image` or
`image[]`) and `GET /v1/models` like the OpenAI API, so the official clients work with
`base_url="http://127.0.0.1:8080/v1"`. Presets whose files are present are served at once; a
request for a model that is not downloaded yet is accepted and downloads it into the models
directory first (resumable, SHA-256 checked where pinned; a file already downloading is waited
for, not fetched twice), then generates; presets named with `--preset` download at startup. A
plain `/v1/images/generations` request then simply takes longer (the server has no request
timeout; set your client's accordingly). A failed download fails the job (the partial file
stays for resuming). There are no fallback models: a model id always means that model. `GET /v1/models` and `/health` show each preset's state, its current
diffusion model and the download progress. `--dit` serves every preset with another
diffusion model. A safetensors text encoder's `tokenizer.json` is found next to it or in the models
directory, else downloaded once. `--device` defaults to `metal` on macOS. `model` is a preset name (unknown names are a 404,
never substituted); without one, `quality` picks it (`low`/`medium` → `fast`, `high` →
`quality`). Extensions: `seed`, `steps`, `cfg`, `negative_prompt`, `sampler`, `scheduler`, and for edits `strength`
(default 0.6; the image is the init image, downscaled on upload to at most 2048²). The prompt
limit is a safety bound only (`--max-prompt-tokens`, default 100,000); each request logs its
token count. `mask` is refused.

Reference images: **one character** in a new scene (`crates/semantic-image-local/
REFERENCE_PLAN.md`; not yet validated on real weights). The reference modes
(`krea2turbo-reference` and the same mode on other Krea 2 Turbo checkpoints: ReID r32, 8 Euler / simple, cfg 1,
shift 1.15) take 1–3 photos of ONE character; more than one photo means more views of that same
character and is experimental (several different characters are not supported yet). Describe
the new scene in the prompt and refer to the character naturally ("the woman", "he"); the
template numbers the photos "Picture 1: …" for the model automatically. Each photo can be
cropped (`x,y,width,height` in its pixels): a face or head-and-shoulders crop leaves the prompt
the most freedom, a full figure carries clothing and pose over. `/v1/models` lists each mode's
`reference` capability. Edits with repeated `image[]` (and optional repeated `crop[]`, in image
order, empty for none) and a reference mode, or `image_mode=reference` on another mode of such a
model, use the images as references; `/v1/ui/generate` takes `reference_images` (ordered;
base64 or `{"image", "crop": {"x","y","width","height"}}`); the CLI a repeatable
`--reference-image PATH[#crop=x,y,w,h]`. Mixing references with an init image, strength,
guidance or a model without a reference mode is a 400 naming the field. Uploads are decoded
(EXIF orientation, alpha dropped like ComfyUI's LoadImage), cropped and scaled to the recipe's
~384² at request time; only that prepared view is queued. The adapter downloads within the
first job; the vision encoder is the Qwen3-VL projector or ComfyUI's full Qwen3-VL safetensors.
Per-view vision features, VAE latents and the ordered set's reference K/V are cached in memory
only (`--reference-cache-mb`, default 512; `--reference-cache-ttl`, default 30 min), keyed by
content and the weights' SHA-256, so repeated images skip those stages; nothing is written to
disk.

Memory: before loading each model, the free memory (macOS: the kernel's available share, also
counting reclaimable file cache) must cover the stage's estimated need (file sizes plus working
memory, or what this process measured for it) plus `--memory-headroom-gb` (default 1.5, 0
turns it off). Otherwise the reference cache and models kept loaded are released, the job waits
up to 15 s ("waiting for memory"; memory of a process that just exited takes seconds to come back) and then fails with "not enough free memory: …" (503,
`insufficient_memory`) instead of swapping. After every job the server drops what is not kept,
empties candle's Metal buffer pool and returns freed host memory to the system; `/health`
shows free memory, the footprint and the pressure level.

One job runs at a time; `--queue` more wait (default 16), beyond that 429 (before the upload is
read). `--gpu-lock PATH` holds an exclusive `flock` on PATH while each job runs, so the
server and other GPU work using the same file (e.g. `flock PATH benchmark.sh`) take turns;
a waiting job reports "waiting for the GPU". A client that disconnects cancels its job. The server writes nothing to disk: uploads
are decoded in memory and `response_format=url` images are held in memory only (random
128-bit ids, `--url-ttl` seconds, default 1 h, then 404; `--url-store-mb`, default 256, with
least-recently-used eviction). `GET /health` reports the worker (503 if it stopped, `degraded` after a
crashed job, whose pipeline is dropped and reloaded).

Models and modes: every preset is `<model>-<mode>`, from a catalog of models
(YAML, embedded at build time: [`crates/semantic-image-cli/catalog/`](crates/semantic-image-cli/catalog/README.md),
`public.yaml` plus an optional git-ignored `private.yaml`; `--catalog FILE` or
`SEMANTIC_IMAGE_CATALOG` uses another file instead) each with its own recommended settings
per mode (steps, cfg, sampler, scheduler, shift, size, multi-resolution, LoRAs, negative
prompt, prompt tags) and download sources. A plain model id selects its default mode.
`semantic-image models` lists them all:

- Krea 2: `stableyogi-quality` (the workflow above) and `stableyogi-fast` (8 Euler steps, the
  first 7 at 640²), `krea2turbo-turbo` / `krea2turbo-fast`, `krea2raw-quality` (20 steps at
  cfg 3.5). Community checkpoints released as ComfyUI int8 ConvRot or NVFP4 safetensors are
  converted once to a Q4_0 GGUF in the conversion cache (~8.3 GB); of two releases of one
  model the INT8 one is the better source (NVFP4 → Q4_0 rounds to 4 bits twice). A mode can
  use its own checkpoint file (`dit:` in the catalog), e.g. for such a second release.
- Anima (anime; [ANIMA.md](crates/semantic-image-local/ANIMA.md)): `anima-quality` (Anima Base,
  30 ER-SDE steps at cfg 4), `anima-turbo-turbo` (Anima Turbo v1.2, the official distilled
  checkpoint, 8 Euler steps at cfg 1; plain `anima-turbo` selects it),
  `illustrij-a1-quality` / `illustrij-a1-turbo` and `illustrij-tinker-quality` /
  `illustrij-tinker-turbo` (from civitai.red with `CIVITAI_TOKEN`). The finetunes' turbo modes merge the official
  Turbo LoRA at load (they have no Turbo checkpoint); on Anima Base the LoRA is available
  through the LoRA field.
  Anima uses Qwen3-0.6B and a T5 tokenizer (downloaded with the model) and the same VAE.
- MOSS-Image (OpenMOSS, 5 B, natural-language prompts and in-image text;
  [MOSS.md](crates/semantic-image-local/MOSS.md)): `moss-quality` (MOSS-Image SFT, 25 ER-SDE
  steps at cfg 2.5 with block 22 skipped in the unconditional pass for the first half, the
  ComfyUI template), `moss-turbo` (the SFT 4-step LoRA at load: 4 Euler steps at cfg 1),
  `moss-base-quality`. The int8 ConvRot (or bf16) checkpoints are converted once to a Q8_0
  GGUF (~5.6 GB); the 9 B Qwen3.5 text encoder (9.75 GB download) is converted once to a Q8_0
  GGUF of its language model and runs as its own stage, released before the DiT loads; the
  VAE is FLUX.2's. `--no-uncond-skip` turns the skip-layer guidance off. Community MOSS
  finetunes (Civitai "MOSS Image") load the same way.
- Any other checkpoint of a known family in the models directory appears too, named after its
  file (`my-merge-v2-quality`, ...), with the family's default modes.

The old names `quality`, `fast`, `turbo`, `raw`, `animaturbo` and `animaturbo-turbo` still work
(the last two are `anima-turbo-turbo`). Every setting can be
overridden: `--steps`, `--cfg`, `--sampler er-sde|euler`, `--scheduler normal|simple|beta`,
`--shift`, `--low-size 640 --low-steps 7` / `--no-multires`, `-W/-H` (multiples of 16),
`--seed`. `--lora FILE[:STRENGTH]` (server: `lora: "name[:strength],..."`, files in the models
directory's `Loras/`) merges further LoRAs into an Anima model, or applies them unmerged (a
low-rank side path on the quantized weights) to a MOSS-Image model.

Upscaling: `--upscale 2x` (or `4x`; server and UI: `upscale`, `upscale_model`) runs a GAN
super-resolution model (Real-ESRGAN, BSD-3) on each image after the VAE decoder, as a stage of
its own (decoder released first, own progress phase "upscaling" and ETA share). Generating at
512² and upscaling is much faster than generating at 1024² (Krea 2 Turbo on the M2 Pro: 74 s
to a 1024² PNG vs 270 s). `-W/-H` stay the generated size; the image is the factor larger
(at most 4096 px per side on the server). Upscalers (`semantic-image models`, `--upscaler ID`;
downloaded into the models directory's `Upscalers/` on first use, which also accepts the
official `.pth` files and ComfyUI's `upscale_models/`):

| upscaler | 512²→1024² | 1024²→2048² | 512²→2048² | peak footprint |
|---|---|---|---|---|
| `realesrgan-x2plus` (2x default) | 2.6 s | 14.1 s | – | 0.7 / 1.9 GB |
| `realesrgan-x4plus` (4x default) | 15.1 s | 60 s | 15.1 s | 1.7–1.9 GB |
| `realesr-general-x4v3` (fast, softer) | 0.6 s | 2.4 s | 0.6 s | 0.3–1.2 GB |

(M2 Pro, f16 on our Metal conv kernels, tiles of a 1 GiB activation budget; a 4x model gives
2x by area-downscaling its output.) The web UI's size field has an "Upscale" choice that shows
the final size; the history and the image viewer note upscaled images.

The last sampling step's model call is skipped by default when it is negligible: it only moves
the latent by `sigma_last * v`, and the skip applies only for `sigma_last` <= 0.01 (~0.001 at 10
steps of ER-SDE / normal; 8 `simple` steps end at 0.3 and are always evaluated); on the quality
preset the result is within 57–62 dB PSNR of evaluating it, one step faster. `--eval-last-step` (server:
`eval_last_step: true`) evaluates it like ComfyUI. Step caching is opt-in and approximate:
`--cache 0.1` (server: `cache`) runs only the DiT's first block when its residual changed by
less than that since the last fully computed step and reuses the other 27 blocks' residual;
`--cache-warmup` (default 2) and `--cache-max-consecutive` (default 1) bound it, and the
reused steps are logged.

Model files are taken, in order, from `--dit/--te/--vae` (paths, file names in the models
directory, or `hf://` / `civitai://` references), from the models directory (`--models-dir`
or `SEMANTIC_IMAGE_MODELS`, default `~/Library/Application Support/semantic-image/models` on
macOS and `~/.local/share/semantic-image/models` on Linux, with `DiffusionModels/`,
`TextEncoders/` and `VAE/` or ComfyUI's folder names; for example `/Applications/Data/Models`),
from the Hugging Face cache, or downloaded into the models directory (`--offline` forbids
that), resumable; set `HF_TOKEN` / `CIVITAI_TOKEN` for gated files. The Stable Yogi model must not be redistributed.

Memory: the stages run one after another (text encoder, VAE encoder for input images, DiT,
VAE decoder), each model freed before the next loads, so a 16 GB Mac peaks at about the DiT's
~7 GB plus activations (measured peak 10.4 GB). `-n` images share one load of each model;
`serve --keep-loaded none|te|models|all` keeps models between requests (`auto`: nothing on
16 GB, which measured fastest there; everything from 32 GB). On an M2 Pro, `quality` takes
about 248 s per 1024² image with the last step evaluated (23.7 s per step on an idle machine),
one step less with the default skip, and `fast` about 137 s.

### Workflows

Every generation runs as a workflow graph in ComfyUI's API format
([WORKFLOW_GRAPH_PLAN.md](crates/semantic-image-local/WORKFLOW_GRAPH_PLAN.md)): presets, the
API and the CLI build one, and you can run your own. A graph is type-checked against the
supported nodes, *fused* into a few engine ops (prompt encoding, image encoding, references,
sampling over all passes, decoding, upscaling), planned against the memory budget and the
models already loaded (loads, releases and cache hits are decided up front; `--dry-run` and
`workflow check --plan` print the plan) and interpreted with the same stage code and progress
events as before. Unsupported patterns are rejected with a diagnostic naming the node and
input (`#12 "Upscale Latent" (LatentUpscale).upscale_method: …`); there is no slow fallback.

Export a workflow from ComfyUI with *Workflow → Export (API)*, or use a PNG ComfyUI saved (its
`prompt` chunk). UI-format files are refused with that hint.

```sh
si workflow nodes                                  # the supported node types
si workflow check my.json --plan                   # diagnostics, the fused ops, the plan
si workflow export stableyogi-quality > yogi.json  # a preset as a portable workflow
si generate --workflow my.json --input-dir imgs/ --seed 1 -n 2 "a new prompt"
si generate --preset stableyogi-fast --dry-run "a fox"   # the plan, without generating
```

`generate --workflow` reads `LoadImage` files from `--input-dir` by file name and replaces the
workflow's prompt, seed, count, size (`-W`/`-H`), steps, cfg and upscale when given. Model
files resolve by file name only, in the models directory (our layout and ComfyUI's
`diffusion_models`, `unet`, `text_encoders`, `clip`, `vae`, `loras`, `upscale_models`) and the
download cache; workflows never download, and `..` or absolute paths are refused.
Workflows in the models directory's `Workflows/` (`*.json` or `*.png`) become presets
`wf-<name>` (CLI `--preset wf-<name>`, `/v1/models`, the UI's "Workflow" group), with an optional
sidecar `<name>.toml`: `name`, `description`, `example_prompt`, and a `[bind]` table naming the
input a parameter sets (`prompt = "6.text"`); by default the prompt, negative prompt, size,
seed, steps, cfg, sampler, scheduler, `n`, `strength`, LoRAs and the step cache are found
from the graph's structure.

Server endpoints (with the usual auth, no-store and no-disk rules):

```sh
curl localhost:8080/v1/workflows/nodes
curl -X POST localhost:8080/v1/workflows/validate -H 'content-type: application/json' -d @my.json
#  200 {ok, summary, plan_outline, warnings, missing_files} or 422 {errors: [...]}
curl -X POST localhost:8080/v1/workflows/run -F workflow=@my.json -F photo.png=@photo.png \
     -F prompt="a new prompt" -F seed=1 -F n=2        # stream=true: the UI's SSE events
curl localhost:8080/v1/presets/stableyogi-quality/workflow
```

Images are form parts named by their `LoadImage.image` value (a missing one is a 400
`MissingImage`; a missing model file a 422 `MissingFile` naming the places searched).
`serve --workflows on|validate-only|off` (default `on`). Options that are not ComfyUI concepts
go in the `/prompt` wrapper's `extra_data.semantic_image`: `terminal`/`eval_last_step`,
`step_cache`, `cfg_until`, `preview`, `capture_terminal`, `experimental_ref_latents`.

Supported: txt2img (`EmptySD3LatentImage`/`EmptyLatentImage`, `batch_size` images), img2img
(`VAEEncode` of `SIFitCover` or `ImageScale`, which is replaced by our fit-cover, into
`KSampler` with denoise in (0, 1]; `RepeatLatentBatch` for several), the VAE round trip,
multi-resolution as a `KSamplerAdvanced` pair around `LatentUpscale`, LoRA chains
(`LoraLoaderModelOnly`, `LoraLoader` with `strength_clip` 0), `ModelSamplingFlux` (Krea 2) and
`ModelSamplingAuraFlow` (Anima), ReID references (the native `SIReferenceSet` →
`SIReferenceEncode` + `SIReferenceAdapter`, or ComfyUI's oracle chain with
`TextEncodeKrea2OstrisEdit`, whose ReID LoRA becomes the unmerged adapter), experimental
`ReferenceLatent`, the GAN upscaler (`UpscaleModelLoader` + `ImageUpscaleWithModel`, with an
`ImageScale`/`ImageScaleBy` after it folded into the factor), and `ImageScale*` resizes on
inputs and outputs (our filters). Samplers `er_sde` and `euler`, schedulers `normal`, `simple`,
`beta`.

Same seed ≠ ComfyUI pixels: the noise RNG differs, so does the ReID oracle chain (ComfyUI's
tap convention; ours follows the adapter's training), and our resize filters are close to but
not ComfyUI's. Not supported yet, each with a specific error: refiners or a second diffusion
model, a pixel round trip between samplers (pixel hires-fix), a `KSampler` with denoise after
`LatentUpscale` (use the `KSamplerAdvanced` pair), different seeds or samplers per pass, more
than one output chain, ControlNet / IPAdapter / masks, Qwen-Image edit conditioning (use a
reference mode), `SamplerCustom*` (use `KSampler`), `CheckpointLoaderSimple` (use separate
loaders), other upscale nodes (use `UpscaleModelLoader` + `ImageUpscaleWithModel` after
`VAEDecode`).

## Text embeddings and reranking

[`semantic-embed-cli`](crates/semantic-embed-cli) runs the pinned multilingual models in
[`semantic-embed-local`](crates/semantic-embed-local) on Candle. The defaults are
`arctic-embed-m-v2.0` for embeddings and `mmarco-mMiniLMv2-L12-H384` for reranking.
Choose `multilingual-e5-small` for faster CPU embedding or
`gte-multilingual-reranker-base` when reranking quality takes priority over latency.
See the [registry model table](crates/semantic-embed-core/README.md) for licenses,
prompts, and context limits.

```sh
cargo build --release -p semantic-embed-cli
alias se=target/release/semantic-embed

se models
se models --fetch-defaults
se embed --input-type query --dims 256 "What is semantic search?"
printf '%s\n' 'First document' 'Second document' | se embed --input-type document
se rerank --query "How does local inference work?" --top-n 1 "Runs on CPU." "Paris is in France."
se serve --bind 127.0.0.1:8095
se bench --model arctic-embed-m-v2.0 --json
se serve --embedder multilingual-e5-small --reranker mmarco-mMiniLMv2-L12-H384
```

`embed` writes one JSONL record per input with its index, token count, truncation flag, and
vector. `rerank` writes a JSON array in descending logit order. Both read one input per
stdin line when given no positional texts. Global options include `--threads` (defaults to
physical cores capped by available parallelism), `--model-dir DIR` (reads `DIR/<model-id>`), and
`--device cpu|cuda[:index]|metal` (GPU backends need their respective build feature).

The server exposes `POST /v1/embeddings` (OpenAI text inputs, optional `dimensions` and
`encoding_format`), `POST /v1/rerank` (query and string or `{"text": "..."}` documents),
`GET /v1/models`, `GET /v1/models/{id}`, and `GET /health`. For example:

```sh
curl -sS http://127.0.0.1:8095/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"example","dimensions":256,"input_type":"query"}'
curl -sS http://127.0.0.1:8095/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query":"example","documents":["one","two"],"top_n":1,"return_documents":true}'
```

The rerank endpoint orders results by descending logit and breaks logit ties
by input index. It returns sigmoid scores as `relevance_score`. The pinned
mMARCO checkpoint specifies identity as its native activation. This API applies
sigmoid to map logits to the (0, 1) range, with floating-point rounding possible
at either endpoint. Compare scores only within the same reranker and tune
thresholds separately for each model.

The server resolves configured checkpoints and loads their tokenizers at startup. Without
`--preload`, the first request per model pays the weight-loading cost. Supply `--embedder`
or `--reranker` to serve only the listed IDs. Set `SEMANTIC_EMBED_API_KEY` or `--api-key`
to require Bearer authentication on `/v1/*`.

Requests default to at most 512 inputs and 4,194,304 text characters. A separate byte limit
applies to the serialized JSON body. The shared inference queue defaults to 64 jobs,
including jobs in active or coalesced batches. Saturated admission returns HTTP 429 with
`Retry-After: 1`. Body reads time out after 10 seconds with HTTP 408.
On Ctrl-C, queued requests and pending batches are dropped with HTTP 503.
An in-flight forward can finish. Reranks and embeddings of up to eight inputs use the
interactive lane, which the worker checks between forwards. Use `"truncate": false` on either
endpoint to reject inputs exceeding the selected model's runtime limit. The
default embedder uses 2,048 tokens, E5 uses 512, and both rerankers use 512
per query/document pair.

For a Semantic OpenAI-compatible space, set the base URL to `http://127.0.0.1:8095/v1`
and leave `input_type` unset so the server embeds the client-rendered text as given.
All embedding models use normalized vectors and cosine similarity.

| Model | Dimensions | `query_template` | `document_template` |
| --- | --- | --- | --- |
| `arctic-embed-m-v2.0` | 768 or 256 | `query: {text}` | unset |
| `gte-multilingual-base` | 128–768 | unset | unset |
| `multilingual-e5-small` | 384 fixed | `query: {text}` | `passage: {text}` |

Clients without templates can send `"input_type": "query"` or `"input_type": "document"`
to apply the corresponding model prefix. The models endpoint publishes the prefixes and
dimension metadata. Its `max_tokens` field reports the limit enforced by the server.
For Semantic CPU reranking, start with 10–20 candidates using the default mMARCO model.

For LangChain `OpenAIEmbeddings`, set `check_embedding_ctx_length=False` to send text.
The endpoint rejects token ID arrays with HTTP 400.
