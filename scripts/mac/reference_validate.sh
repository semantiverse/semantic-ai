#!/bin/bash
# Reference mode (ReID, one character) validation on the Mac: component parity against the
# ComfyUI oracle, end-to-end runs on Krea 2 Turbo (and EXTRA_DIT, an optional second converted Turbo GGUF) with 1 reference and 3 views (time
# and peak memory per stage, cold and warm cache), and an identity A/B sheet.
#
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/reference_validate.sh \
#       [all|oracle|parity|e2e|sheet] REF1 [REF2 REF3]
#
# REF1..3: photos of ONE character (REF1 the main one, e.g. a face / head-and-shoulders crop;
# REF2/REF3 more views of the same person). Outputs go to target/reference-validate/<date>/.
#
# Needs (see scripts/reference/image/README.md for the one-time setup):
# - Loras/krea2_reid_rank32.safetensors in the models directory (si download --preset
#   krea2turbo-reference fetches it);
# - DiffusionModels/krea2_turbo_bf16-Q4_0.gguf (same) and optionally EXTRA_DIT=<a converted
#   int8 finetune's Q4_0 GGUF from ~/Library/Caches/semantic-image/converted/>;
# - the vision encoder: TextEncoders/qwen3vl_4b_fp8_scaled.safetensors (carries the tower) or
#   the mmproj F16 GGUF;
# - for the oracle: ostris/ComfyUI-Krea2-Ostris-Edit @ 7756566 in ~/semantic-ref/custom_nodes.
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
WHAT=${1:-all}; shift || true
[ $# -ge 1 ] || { echo "usage: $0 [all|oracle|parity|e2e|sheet] REF1 [REF2 REF3]"; exit 2; }
REFS=("$@")
M=${MODELS:-/Applications/Data/Models}
COMFY=${COMFY:-/Applications/Data/Packages/ComfyUI}
OUT=target/reference-validate/$(date +%Y%m%d-%H%M)
mkdir -p $OUT
exec > >(tee "$OUT/validate.log") 2>&1

TURBO=$M/DiffusionModels/krea2_turbo_bf16-Q4_0.gguf
EXTRA=${EXTRA_DIT:-}
TE=$M/TextEncoders/qwen3vl_4b_fp8_scaled.safetensors
TOK=$M/TextEncoders/qwen3vl_tokenizer.json
VAE=$M/VAE/qwen_image_vae.safetensors
ADAPTER=$M/Loras/krea2_reid_rank32.safetensors
VISION=${VISION:-$TE}
COMMON="te=$TE tokenizer=$TOK vae=$VAE adapter=$ADAPTER vision=$VISION"
PROMPT=${PROMPT:-"A full-body photo of the same person wearing a red winter coat, standing on a snowy city street at dusk"}

for f in "$TURBO" "$TE" "$VAE" "$ADAPTER"; do
  [ -f "$f" ] || { echo "missing $f (si download --preset krea2turbo-reference)"; exit 1; }
done

state() { echo "[$1] $(memory_pressure | tail -1) | swap $(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+M).*/\1/')"; }

cargo build --release --features metal -p semantic-image-local \
  --example reference_run --example reference_parity 2>&1 | grep -E "^error|Finished" -A5

# 1. Oracle: the ReID ComfyUI graph on the same Q4_0 weights, its intermediates dumped.
if [ "$WHAT" = all ] || [ "$WHAT" = oracle ]; then
  state "oracle start"
  for unet in "$TURBO" ${EXTRA:+"$EXTRA"}; do
    name=$(basename "$unet" .gguf)
    $COMFY/venv/bin/python scripts/reference/image/reid_oracle.py --comfy $COMFY --models $M \
      --image "${REFS[0]}" --prompt "$PROMPT" --unet "$unet" \
      --clip $(basename $TE) --out $OUT/oracle-$name || echo "oracle failed for $name"
  done
  state "oracle end"
fi

# 2. Component parity: pixels, vision features, the 12 taps (both DeepStack tap conventions),
#    reference latent and K/V, one step's velocity, the image from the oracle's noise.
if [ "$WHAT" = all ] || [ "$WHAT" = parity ]; then
  for dir in $OUT/oracle-*/ $(ls -d target/reference-validate/*/oracle-*/ 2>/dev/null | tail -2); do
    [ -f "$dir/inputs.json" ] || continue
    unet=$(python3 -c "import json,sys; print(json.load(open('$dir/inputs.json'))['unet'])")
    echo "===== parity $dir ($unet)"
    /usr/bin/time -l ./target/release/examples/reference_parity "$dir" dit="$unet" $COMMON 2>&1 \
      | grep -vE "^\s+[0-9]+ +(instructions|cycles|page|block|voluntary|involuntary|signals|messages|swaps)"
    break
  done
fi

# 3. End to end: 1 reference and all views, cold then warm (cache hit), per model, with the
#    stage table (time, footprint at the end of each stage, peak during it).
if [ "$WHAT" = all ] || [ "$WHAT" = e2e ]; then
  for dit in "$TURBO" ${EXTRA:+"$EXTRA"}; do
    for n in 1 ${#REFS[@]}; do
      args=(); for r in "${REFS[@]:0:$n}"; do args+=("ref=$r"); done
      state "e2e $(basename $dit) $n refs"
      /usr/bin/time -l ./target/release/examples/reference_run run dit="$dit" $COMMON \
        out=$OUT/e2e-$(basename $dit .gguf)-$n "${args[@]}" prompt="$PROMPT" seed=17072027 repeat=2 2>&1 \
        | grep -vE "^\s+[0-9]+ +(instructions|cycles|page|block|voluntary|involuntary|signals|messages|swaps)"
      [ $n = ${#REFS[@]} ] && break
    done
  done
  state "e2e end"
fi

# 4. Identity A/B sheet: no references (plain checkpoint) vs references, 4 scenes x 2 seeds.
if [ "$WHAT" = all ] || [ "$WHAT" = sheet ]; then
  for dit in "$TURBO" ${EXTRA:+"$EXTRA"}; do
    ./target/release/examples/reference_run sheet dit="$dit" $COMMON out=$OUT/sheet-$(basename $dit .gguf) \
      ref="${REFS[0]}" seeds=17072027,7 2>&1 | grep -E "^---|sheet:|after:"
  done
fi
state "done"
echo "===== outputs: $OUT"
