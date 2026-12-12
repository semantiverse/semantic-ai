#!/bin/bash
# MOSS-Image on the Mac, end to end, for one catalog model (PRESET: a model id such as `moss`,
# or any MOSS-Image model id of the catalog, private ones included):
#
#   1. builds the CLI and the benches (release, metal);
#   2. downloads the model's files (`semantic-image download`);
#   3. ComfyUI reference fixtures (scripts/reference/image/moss_ref.py: tokens, cond, dit with
#      the turbo LoRA if present, vae) unless FIXTURES already has them, then the parity tests
#      (tests/parity_moss.rs);
#   4. benches: the TE (load, encode), the DiT (ms/step at 1024² and the mode sizes, with and
#      without the LoRA, Q8_0 and Q4_0) and the VAE decode;
#   5. samples: each mode of the model (MODES, default all) for each prompt x SEEDS, at the
#      mode's size and (SQUARE=1) at 1024², recording wall time, pipeline time, s/step and the
#      peak footprint in results.tsv, the prompts in prompts.md.
#
# Run it under the GPU lock (scripts/mac/README.md):
#   nohup ~/work/bin/flock ~/work/gpu.lock caffeinate -s -i env PRESET=moss \
#     bash scripts/mac/moss_validate.sh > moss-validate.log 2>&1 &
#
# Env: PRESET (default moss), MODES (default: all of the model's), SEEDS (default 42),
#   PROMPTS_FILE (one prompt per line; default three built-in ones), SQUARE (default 1),
#   STEPS (1-5, default 1 2 3 4 5), MODELS (default /Applications/Data/Models),
#   COMFY (default /Applications/Data/Packages/ComfyUI), FIXTURES (default
#   ~/semantic-ref/moss-fixtures), OUT (default target/image-samples/moss/<PRESET>),
#   CARGO_TARGET_DIR.
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
PRESET=${PRESET:-moss}
MODELS=${MODELS:-/Applications/Data/Models}
COMFY=${COMFY:-/Applications/Data/Packages/ComfyUI}
COMFY_PY=$COMFY/venv/bin/python
FIXTURES=${FIXTURES:-$HOME/semantic-ref/moss-fixtures}
OUT=${OUT:-$PWD/target/image-samples/moss/$PRESET}
STEPS=${STEPS:-1 2 3 4 5}
SEEDS=${SEEDS:-42}
SQUARE=${SQUARE:-1}
BIN=${CARGO_TARGET_DIR:-$PWD/target}/release
SI="$BIN/semantic-image --device metal --models-dir $MODELS"
mkdir -p "$OUT/raw" "$FIXTURES"
want() { [[ " $STEPS " == *" $1 "* ]]; }
secs() { # a Duration's Debug text (1.2s, 850ms) to seconds
  python3 -c "import re,sys
s=sys.argv[1]; m=re.match(r'([0-9.]+)(ms|µs|ns|s)',s)
print('' if not m else round(float(m[1])*{'s':1,'ms':1e-3,'µs':1e-6,'ns':1e-9}[m[2]],2))" "$1"
}

echo "===== 1. build"
cargo build --release --features metal -p semantic-image-cli --bin semantic-image 2>&1 | grep -E "^error|Finished" -A5
cargo build --release --features metal -p semantic-image-local \
  --example moss_bench --example moss_te_bench --example flux2_vae_bench 2>&1 | grep -E "^error|Finished" -A5

echo "===== 2. files"
FILES=$($SI download --preset "$PRESET" 2>&1) || { echo "$FILES"; exit 1; }
echo "$FILES"
DIT=$(echo "$FILES" | head -1 | sed -E 's/^[^/]*//')
TE=$MODELS/TextEncoders/qwen3.5_9b_int8_convrot.safetensors
TOK=$MODELS/TextEncoders/qwen3.5_tokenizer.json
VAE=$MODELS/VAE/flux2-vae_small.safetensors
LORA=$MODELS/Loras/moss_image_sft_4step_v2.0.safetensors
echo "DiT $DIT"
GGUF=$($SI convert "$DIT" 2>&1 | tail -1)
GGUF_Q4=$($SI convert "$DIT" --dit-quant q4_0 2>&1 | tail -1)
echo "converted: $GGUF (Q8_0), $GGUF_Q4 (Q4_0)"

if want 3; then
  echo "===== 3. parity vs ComfyUI"
  ref() { "$COMFY_PY" scripts/reference/image/moss_ref.py --comfy "$COMFY" --out "$FIXTURES" "$@"; }
  [ -f "$FIXTURES/tokens.safetensors" ] || ref tokens
  [ -f "$FIXTURES/cond.safetensors" ] || ref cond --te "$TE"
  if [ ! -f "$FIXTURES/dit.safetensors" ]; then
    if [ -f "$LORA" ]; then ref dit --dit "$DIT" --lora "$LORA"; else ref dit --dit "$DIT"; fi
  fi
  for v in flux2-vae_small flux2-vae; do
    [ -f "$MODELS/VAE/$v.safetensors" ] && [ ! -f "$FIXTURES/vae_$v.safetensors" ] && ref vae --vae "$MODELS/VAE/$v.safetensors"
  done
  VAES=$(ls "$MODELS"/VAE/flux2-vae*.safetensors | paste -sd: -)
  MOSS_FIXTURES=$FIXTURES MOSS_TE=$TE MOSS_TOKENIZER=$TOK MOSS_DIT=$DIT MOSS_VAE=$VAES \
    MOSS_LORA=$([ -f "$LORA" ] && echo "$LORA") \
    cargo test --release -p semantic-image-local --features metal --test parity_moss \
    -- --ignored --nocapture --test-threads 1 2>&1 | grep -vE "^\s*(Compiling|Running)"
fi

if want 4; then
  echo "===== 4. benches"
  "$BIN/examples/moss_te_bench" "$TE" "$TOK" 2>&1 | tail -20
  for size in 1024 1152x1440; do
    for g in "$GGUF" "$GGUF_Q4"; do
      echo "--- DiT $(basename "$g") at $size"
      "$BIN/examples/moss_bench" "$g" $size 2>&1 | tail -6
      [ -f "$LORA" ] && "$BIN/examples/moss_bench" "$g" $size "" "$LORA" 2>&1 | tail -3
    done
  done
  for v in "$MODELS"/VAE/flux2-vae*.safetensors; do
    for wh in "1024 1024" "1152 1440"; do
      echo "--- VAE $(basename "$v") $wh"
      "$BIN/examples/flux2_vae_bench" "$v" $wh 2>&1 | tail -4
    done
  done
fi

if want 5; then
  echo "===== 5. samples"
  if [ -n "${PROMPTS_FILE:-}" ]; then
    PROMPTS=(); while IFS= read -r line; do [ -n "$line" ] && PROMPTS+=("$line"); done < "$PROMPTS_FILE"
  else PROMPTS=(
    "A candid photograph of an elderly fisherman mending a net on a wooden pier at dawn, mist over the harbour, small boats with peeling blue paint, natural skin texture, shot on 35mm film"
    "A young woman reading a book by a sunlit cafe window, freckles, knitted sweater, steam rising from a cup of coffee. A chalkboard behind her reads \"TODAY: LEMON CAKE\"."
    "A narrow cobblestone street in an Italian hill town at golden hour, flower boxes on stone walls, a red scooter parked by a green door, detailed textures"
  ); fi
  # The model's modes: presets `<PRESET>-<mode>` (mode names without `-`, so another model
  # whose id starts with `<PRESET>-` is not picked up; set MODES for others).
  MODES=${MODES:-$($SI models 2>/dev/null | sed -n "s/^  $PRESET-\([a-z0-9]*\)\( \[default\]\)\{0,1\}$/\1/p")}
  MODES=$(echo $MODES)
  echo "modes: $MODES"
  {
    echo "# $PRESET samples"; echo
    for i in "${!PROMPTS[@]}"; do echo "$((i + 1)). ${PROMPTS[$i]}"; done
    echo; echo "Seeds: $SEEDS. Timings and settings in results.tsv."
  } > "$OUT/prompts.md"
  printf "prompt\tmode\tsize\tseed\twall_s\tpipeline_s\tte_load_s\tencode_s\tdit_load_s\tstep_s_median\tdecode_s\tpeak_gb\n" > "$OUT/results.tsv"
  MODELS_TXT=$($SI models 2>/dev/null)
  mode_size() { # the preset's default size, WxH
    echo "$MODELS_TXT" | awk -v p="  $PRESET-$1" '$0 == p || index($0, p" ") == 1 { f = 1; next }
      f && /defaults:/ { sub(/.*defaults: /, ""); sub(/,.*/, ""); print; exit }'
  }
  run() { # prompt-index mode seed [W H]
    local i=$1 mode=$2 seed=$3 w=${4:-} h=${5:-}
    local size=${w:+${w}x$h}; size=${size:-$(mode_size "$mode")}
    local tag="p$((i + 1))-$mode-$size-s$seed"
    local extra=(); [ -n "$w" ] && extra=(-W "$w" -H "$h")
    echo "--- $tag"
    local t0=$(python3 -c 'import time;print(time.time())')
    local log
    log=$(RUST_LOG=warn,semantic_image_local=info /usr/bin/time -l $SI generate "${PROMPTS[$i]}" \
      --offline --preset "$PRESET-$mode" --seed $seed --no-sidecar -o "$OUT/raw" "${extra[@]+"${extra[@]}"}" 2>&1)
    local wall=$(python3 -c "import time;print(round(time.time()-$t0,1))")
    echo "$log" | grep -E "loaded in|encoded in|prepared in|step [0-9]+/[0-9]+ took|decoded in|generated .* in|peak memory footprint|rror" | sed 's/^/    /'
    local png=$(echo "$log" | grep '\.png$' | tail -1)
    [ -n "$png" ] && cp "$png" "$OUT/$tag.png"
    local g=$(secs "$(echo "$log" | sed -n 's/.*generated [0-9]* in \(.*\)/\1/p' | tail -1)")
    local tel=$(secs "$(echo "$log" | sed -n 's/.*text encoder loaded in \(.*\)/\1/p' | tail -1)")
    local enc=$(secs "$(echo "$log" | sed -n 's/.*prompt encoded in \(.*\)/\1/p' | tail -1)")
    local dl=$(secs "$(echo "$log" | sed -n 's/.*denoiser loaded in \(.*\)/\1/p' | tail -1)")
    local step=$(echo "$log" | sed -n 's/.*step [0-9]*\/[0-9]* took \(.*\)/\1/p' | while read -r s; do secs "$s"; done | sort -n | awk '{a[NR]=$1} END {if (NR) print a[int((NR+1)/2)]}')
    local dec=$(secs "$(echo "$log" | sed -n 's/.*decoded in \(.*\)/\1/p' | tail -1)")
    local peak=$(echo "$log" | awk '/peak memory footprint/ {printf "%.2f", $1/1e9}')
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $((i + 1)) "$mode" "$size" "$seed" \
      "$wall" "$g" "$tel" "$enc" "$dl" "$step" "$dec" "$peak" >> "$OUT/results.tsv"
    sleep 8
  }
  for mode in $MODES; do
    for i in "${!PROMPTS[@]}"; do
      for seed in $SEEDS; do
        run $i "$mode" $seed
        [ "$SQUARE" = 1 ] && [ "$(mode_size "$mode")" != 1024x1024 ] && run $i "$mode" $seed 1024 1024
      done
    done
  done
  column -t -s$'\t' "$OUT/results.tsv"
fi
echo "===== done: $OUT"
