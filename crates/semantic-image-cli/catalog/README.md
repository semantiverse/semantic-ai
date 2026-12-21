# Model catalog

The models, modes, example prompts, shared model files and upscalers that `semantic-image`
knows, with their download sources. The CLI, the server (`/v1/models`, `/v1/ui/config`) and the
web UI list whatever is here.

- `public.yaml`: committed, embedded at build time.
- `private.yaml`: optional and git-ignored. When it exists at build time, `build.rs` embeds it
  too and it is merged on top of `public.yaml`. The build works without it.
- `public.snapshot.txt`: the fully resolved public catalog, pinned by the test
  `catalog::tests::public_catalog_snapshot`. After a deliberate change:
  `UPDATE_CATALOG_SNAPSHOT=1 cargo test -p semantic-image-cli public_catalog_snapshot`.

`--catalog FILE` (or `SEMANTIC_IMAGE_CATALOG=FILE`) uses one catalog file **instead of** the
built-in ones; it must be complete (copy `public.yaml` and edit it). Errors name the file, the
YAML path and the line, e.g.
`my.yaml: models[0].modes[0].steps: invalid type: string "many", expected u32 (line 37, column 7)`.

## Format

```yaml
default_preset: demo-quality        # used when no preset is given

aliases:                            # extra names for presets
  old-name: demo-fast

files:                              # model files by id
  vae:                              # the ids below are looked up by the code and required:
    kind: vae                       #   vae, te-q8, te-q4km, anima-te, tokenizer,
    hf:                             #   t5-tokenizer, vision-projector, reid-adapter,
                                    #   moss-te, moss-vae, moss-tokenizer
      repo: example-org/example-repo
      path: split_files/vae/vae.safetensors
      revision: 0123abcd            # optional
    local_names: [vae.safetensors]  # names in a models directory, preferred first;
    size_gb: 0.25                   #   default: the source's file name
  demo-lora:
    kind: lora                      # dit | text_encoder | tokenizer | vae | lora | adapter
    civitai:                        #   | vision | upscaler
      model: 1000                   # informational
      version: 2000                 # required
      file: 3000                    # optional
      name: Demo LoRA.safetensors   # the cached file name
      sha256: ABCDEF...             # checked after download
      host: civitai.com             # optional (default: try the known hosts)
    size_gb: 0.1
  # Neither `hf` nor `civitai`: local only (used if present in the models directory, never
  # downloaded); `local_names` is then required.

references:                         # reference-image recipes (a mode's `reference`)
  reid: { recipe: reid-r32, adapter: reid-adapter, adapter_strength: 1.0,
          vision: vision-projector, max_images: 3, validated_images: 1 }
  # recipe inpaint-edit: an inpainting mode (an init image and a mask; the masked-out image
  # is the one view), chosen automatically for a masked edit on the model's other modes.
  inpaint: { recipe: inpaint-edit, adapter: inpaint-adapter, adapter_strength: 1.0,
             vision: vision-projector, max_images: 1, validated_images: 1 }

prompts:                            # example prompts by id (offered by the UI, never applied)
  demo: A lighthouse on a cliff at dusk.
negatives:                          # negative prompts by id (used at cfg != 1)
  demo: blurry, low quality

modes:                              # shared modes, referenced by id
  demo-fast:
    name: fast                      # the preset id is `<model id>-<mode name>`
    description: 8 Euler steps.
    steps: 8
    cfg: 1.0
    sampler: euler                  # er_sde | euler
    scheduler: simple               # normal | simple | beta
    # optional:
    size: [1024, 1024]              # default 1024²
    multires: { size: 640, steps: 7 }   # the first `steps` steps at `size`
    shift: 1.15                     # Flux time shift (default: the family's)
    loras: [{ file: demo-lora, strength: 1.0 }]
    negative: demo                  # an id of `negatives`
    prompt_prefix: "masterpiece, "  # put in front of every prompt
    prompt: demo                    # an id of `prompts`, instead of the model's
    cfg_until: 0.5                  # guide only the first fraction of the steps
    uncond_skip: { layers: [22], start: 0.0, end: 0.5 }   # MOSS-Image: skip these blocks in
                                    #   the unconditional pass over this part of the sampling
    dit: <file>                     # a checkpoint for this mode instead of the model's
    reference: reid                 # takes reference images

families:                           # modes and prompt of checkpoints found in the models
  krea2: { modes: [demo-fast], prompt: demo }   # directory (krea2, anima and moss required)
  anima: { modes: [demo-fast], prompt: demo }
  moss: { modes: [demo-fast], prompt: demo }

models:                             # in listing order
  - id: demo                        # lower case, digits and `-`
    name: Demo Model
    description: A demo checkpoint.
    family: krea2                   # krea2 | anima | moss
    dit: <file>                     # a file id, or a file defined in place
    modes:                          # the first is the default (what `demo` selects)
      - demo-fast                   # a shared mode by id,
      - { base: demo-fast, name: big, size: [1536, 1536] }   # one based on it,
      - { name: quality, description: ..., steps: 20, cfg: 3.5, sampler: er_sde,
          scheduler: normal }       # or one defined in place
    prompt: demo
    after: other-model              # when merging: insert after this model (default: end)

upscalers:                          # the default of each factor first
  - { id: demo-x2, name: Demo x2, description: ..., scale: 2, file: <file> }
```

Wherever a file is expected (`dit`, `loras[].file`, `adapter`, `vision`, `upscalers[].file`)
either a file id or a file defined in place works.

## Merging (`private.yaml` on top of `public.yaml`)

Keyed tables (`aliases`, `files`, `references`, `prompts`, `negatives`, `modes`, `families`)
merge by id, the later file winning. A model with a new id is added (after `after`, or at the
end); a model with an existing id gets the fields given and its `modes` appended. Upscalers
merge by id. Everything is checked after merging: unknown ids, duplicate preset ids, aliases
and the default preset naming no preset, and the required file ids.
