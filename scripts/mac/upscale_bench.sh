#!/bin/bash
# Real-ESRGAN upscaler timings, memory and samples on the Mac:
# - generates a 512² and a 1024² Krea 2 Turbo image (and times them),
# - upscales them with each upscaler (time per pass, peak footprint via /usr/bin/time -l),
# - checks the real x2plus weights against spandrel (f32 CPU torch) on a 256² crop,
# - runs the CLI end to end with `-W 512 -H 512 --upscale 2x`.
#   nohup ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/upscale_bench.sh > upscale.log 2>&1 &
# Env: CARGO_TARGET_DIR (the build), OUT (default target/image-samples/upscale), SKIP_GEN=1
# reuses the generated inputs.
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
BIN=${CARGO_TARGET_DIR:-$PWD/target}/release
M=/Applications/Data/Models
U=$M/Upscalers
OUT=${OUT:-$PWD/target/image-samples/upscale}
COMFY_PY=/Applications/Data/Packages/ComfyUI/venv/bin/python
mkdir -p "$OUT"
cargo build --release --features metal -p semantic-image-cli -p semantic-image-local \
  --example upscale_bench --bin semantic-image 2>&1 | grep -E "^error|Finished" -A5

TURBO=$(ls ~/.cache/huggingface/hub/models--molbal--krea2-gguf/snapshots/*/krea2_turbo_bf16-Q4_0.gguf 2>/dev/null | head -1)
if [ -n "$TURBO" ]; then
  MODEL=(--preset krea2turbo-turbo --dit "$TURBO")
else
  MODEL=(--preset ${PRESET:-krea2turbo-turbo})
fi
P="A casual smartphone photo of an old fisherman mending a net on a wooden pier, weathered hands, \
rope texture, harbor boats in the background, overcast light"
mem() { grep -E "peak memory footprint|maximum resident set size|real " | sed 's/^ */    /'; }
cli() {
  /usr/bin/time -l "$BIN/semantic-image" --device metal --models-dir $M generate "$P" --offline \
    --te qwen3vl_4b_fp8_scaled.safetensors --seed 42 --no-sidecar "${MODEL[@]}" "$@" 2>&1
}

if [ "${SKIP_GEN:-0}" != 1 ]; then
  for size in 512 1024; do
    echo "===== generate ${size}² (${MODEL[*]})"
    log=$(cli -W $size -H $size -o "$OUT/gen")
    echo "$log" | grep -E "^done in|^step 1/|loaded in" | head -5
    echo "$log" | mem
    cp "$(echo "$log" | grep '\.png$' | tail -1)" "$OUT/input-${size}.png"
    sleep 8
  done
fi

bench() { # weights input factor output
  /usr/bin/time -l "$BIN/examples/upscale_bench" "$@" 3 2>&1 | grep -vE "^\s+[0-9]+ +(involuntary|voluntary|block|messages|signals|page|swaps|instructions|cycles|average)"
  sleep 6
}
for model in RealESRGAN_x2plus RealESRGAN_x4plus realesr-general-x4v3; do
  for size in 512 1024; do
    echo "===== $model ${size}² -> 2x"
    bench "$U/$model.safetensors" "$OUT/input-${size}.png" 2 "$OUT/${model}-${size}-to-$((size * 2)).png"
  done
done
for model in RealESRGAN_x4plus realesr-general-x4v3; do
  echo "===== $model 512² -> 4x"
  bench "$U/$model.safetensors" "$OUT/input-512.png" 4 "$OUT/${model}-512-to-2048.png"
done

echo "===== x2plus vs spandrel (real weights, 256² crop, f32 CPU torch)"
"$COMFY_PY" -I -c "
from PIL import Image; import sys
Image.open(sys.argv[1]).crop((128, 128, 384, 384)).save(sys.argv[2])" "$OUT/input-512.png" "$OUT/crop-256.png"
for model in RealESRGAN_x2plus realesr-general-x4v3; do
  "$COMFY_PY" -I scripts/reference/image/upscale_ref.py real "$U/$model.safetensors" "$OUT/crop-256.png" "$OUT/ref-$model.safetensors"
  PARITY_REF="$OUT/ref-$model.safetensors" "$BIN/examples/upscale_bench" "$U/$model.safetensors" "$OUT/crop-256.png" 2 /tmp/upscale-crop.png 1 | grep -E "reference"
done
if [ -d ~/work/upscale/official ]; then
  echo "===== the HF safetensors vs the official GitHub .pth files"
  "$COMFY_PY" -I -c "
import sys, torch
from safetensors.torch import load_file
for st, pth in zip(sys.argv[1::2], sys.argv[2::2]):
    try: sd = torch.load(pth, map_location='cpu', weights_only=True)
    except Exception as e: print(pth, 'not readable:', e); continue
    sd = sd.get('params_ema', sd.get('params', sd))
    a = load_file(st)
    same = a.keys() == sd.keys() and all(torch.equal(a[k], sd[k]) for k in a)
    print(st.split('/')[-1], 'identical to', pth.split('/')[-1], ':', same)
" "$U/RealESRGAN_x2plus.safetensors" ~/work/upscale/official/RealESRGAN_x2plus.pth \
    "$U/RealESRGAN_x4plus.safetensors" ~/work/upscale/official/RealESRGAN_x4plus.pth \
    "$U/realesr-general-x4v3.safetensors" ~/work/upscale/official/realesr-general-x4v3.pth
fi

echo "===== end to end: 512² + --upscale 2x (x2plus)"
log=$(cli -W 512 -H 512 --upscale 2x -o "$OUT/gen")
echo "$log" | grep -E "^done in|upscal|loading the" | head -8
echo "$log" | mem
cp "$(echo "$log" | grep '\.png$' | tail -1)" "$OUT/e2e-512-upscale-2x.png"
echo "===== done"
