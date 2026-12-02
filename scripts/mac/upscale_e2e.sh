#!/bin/bash
# End-to-end: a preset (PRESET, default krea2turbo-turbo: 8 Euler steps, cfg 1) through the CLI,
# prompt 1 (PROMPT_IDS="0 1 2" for all three) x seed 42, each as (a) native 1024², (b) 512² + Real-ESRGAN 2x, (c) 768² + 2x
# (1536²). Records the wall time, the pipeline's own time, the upscale stage and the peak
# footprint per run (results.tsv), and writes one side-by-side PNG per prompt.
#   nohup ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/upscale_e2e.sh > upscale-e2e.log 2>&1 &
# Env: CARGO_TARGET_DIR, PRESET, OUT (default target/image-samples/upscale/<PRESET>).
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
BIN=${CARGO_TARGET_DIR:-$PWD/target}/release
M=/Applications/Data/Models
PRESET=${PRESET:-krea2turbo-turbo}
OUT=${OUT:-$PWD/target/image-samples/upscale/$PRESET}
COMFY_PY=/Applications/Data/Packages/ComfyUI/venv/bin/python
mkdir -p "$OUT/raw"
cargo build --release --features metal -p semantic-image-cli --bin semantic-image 2>&1 | grep -E "^error|Finished" -A5

PROMPTS=(
  "A casual smartphone photo of an old fisherman mending a net on a wooden pier, weathered hands, rope texture, harbor boats in the background, overcast light"
  "A young woman reading a book in a sunlit cafe by the window, freckles, knitted sweater, steam rising from a cup of coffee, shallow depth of field"
  "A narrow cobblestone street in an Italian hill town at golden hour, flower boxes on stone walls, a red scooter parked by a green door, detailed textures"
)
printf "prompt\tmode\tsize\twall_s\tpipeline_s\tdecode_s\tupscale_load_s\tupscale_s\tpeak_gb\n" > "$OUT/results.tsv"
printf "%s\n" "${PROMPTS[@]}" > "$OUT/prompts.txt"

secs() { # a Duration's Debug text (1.2s, 850ms, 3.1µs) to seconds
  python3 -c "import re,sys
s=sys.argv[1]; m=re.match(r'([0-9.]+)(ms|µs|ns|s)',s)
print('' if not m else round(float(m[1])*{'s':1,'ms':1e-3,'µs':1e-6,'ns':1e-9}[m[2]],2))" "$1"
}
run() { # prompt-index mode size [args]
  local i=$1 mode=$2 size=$3; shift 3
  echo "===== prompt $i, $mode: ${size}² $*"
  local t0=$(python3 -c 'import time;print(time.time())')
  local log
  log=$(RUST_LOG=warn,semantic_image_local::pipeline=info /usr/bin/time -l "$BIN/semantic-image" \
    --device metal --models-dir $M generate "${PROMPTS[$i]}" --offline \
    --te qwen3vl_4b_fp8_scaled.safetensors --preset $PRESET --seed 42 \
    -W $size -H $size --no-sidecar -o "$OUT/raw" "$@" 2>&1)
  local wall=$(python3 -c "import time;print(round(time.time()-$t0,1))")
  echo "$log" | grep -E "step 8/8|decoded in|upscaler .*loaded in|upscaled .* in|generated .* in|^done in|peak memory footprint|error|Error" | sed 's/^/    /'
  local png=$(echo "$log" | grep '\.png$' | tail -1)
  [ -n "$png" ] && cp "$png" "$OUT/p$((i + 1))-$mode.png"
  local pipe=$(secs "$(echo "$log" | sed -n 's/.*generated [0-9]* in \(.*\)/\1/p' | tail -1)")
  local dec=$(secs "$(echo "$log" | sed -n 's/.*decoded in \(.*\)/\1/p' | tail -1)")
  local upl=$(secs "$(echo "$log" | sed -n 's/.*loaded in \(.*\)/\1/p' | grep -v '^$' | tail -1)")
  echo "$log" | grep -q "upscaler" || upl=""
  local ups=$(secs "$(echo "$log" | sed -n 's/.*upscaled .* in \(.*\)/\1/p' | tail -1)")
  local peak=$(echo "$log" | awk '/peak memory footprint/ {printf "%.2f", $1/1e9}')
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $((i + 1)) "$mode" "$size" "$wall" "$pipe" "$dec" "$upl" "$ups" "$peak" >> "$OUT/results.tsv"
  sleep 8
}
for i in ${PROMPT_IDS:-0}; do
  run $i a-1024 1024
  run $i b-512-up2x 512 --upscale 2x
  run $i c-768-up2x 768 --upscale 2x
done
echo "===== side by side"
"$COMFY_PY" -I -c "
import sys
from PIL import Image, ImageDraw
out = sys.argv[1]
for p in sorted({int(n[1]) for n in __import__('os').listdir(out) if n.startswith('p') and n.endswith('-a-1024.png')}):
    names = [f'p{p}-a-1024.png', f'p{p}-b-512-up2x.png', f'p{p}-c-768-up2x.png']
    labels = ['native 1024', '512 + ESRGAN 2x', '768 + ESRGAN 2x (1536, shown at 1024)']
    ims = [Image.open(f'{out}/{n}').convert('RGB').resize((1024, 1024), Image.LANCZOS) for n in names]
    canvas = Image.new('RGB', (3 * 1024 + 2 * 16, 1024 + 40), 'white')
    d = ImageDraw.Draw(canvas)
    for k, (im, label) in enumerate(zip(ims, labels)):
        canvas.paste(im, (k * 1040, 40))
        d.text((k * 1040 + 8, 12), label, fill='black')
    canvas.save(f'{out}/p{p}-side-by-side.jpg', quality=90)
    print('wrote', f'p{p}-side-by-side.jpg')
" "$OUT"
cat "$OUT/results.tsv"
echo "===== done"
