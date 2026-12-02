#!/bin/bash
# cfg > 1 on the Mac: ComfyUI reference fixtures with a negative prompt, our parity against
# them, and cfg 1 vs cfg 5 timings/footprint through the full pipeline.
#
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/cfg_check.sh
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
DIT="$M/DiffusionModels/Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf"
TE=$M/TextEncoders/qwen3vl_4b_fp8_scaled.safetensors
TOK=$M/TextEncoders/qwen3vl_tokenizer.json
VAE=$M/VAE/qwen_image_vae.safetensors
FX=$HOME/semantic-ref/fixtures
OUT=target/image-samples/cfg-ab
NEG="blurry, low quality"
mkdir -p "$OUT"
LOG=$OUT/cfg-check-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1
PY=/Applications/Data/Packages/ComfyUI/venv/bin/python
ref() {
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l $PY scripts/reference/image/krea2_ref.py \
    --comfy /Applications/Data/Packages/ComfyUI --out "$FX" --dit "$DIT" --te "$TE" --vae "$VAE" \
    e2e "$@" 2>&1 | grep -vE "^\s+[0-9]+  (average|block|messages|signals|voluntary|involuntary|swaps|page|instructions|cycles)"
}
step() { echo; echo "===== $* ($(date +%H:%M:%S))"; memory_pressure | tail -1; sysctl vm.swapusage; }

step build
cargo build --release -p semantic-image-local --features metal --example cfg_run --test parity_cfg 2>&1 \
  | grep -E "^error|Finished" -A5

step "ComfyUI fixture 256² CPU f32, cfg 5, negative \"$NEG\""
[ -f "$FX/e2e_256_cpu_cfg5.safetensors" ] || ref --size 256 --cpu --cfg 5 --negative "$NEG"

parity() {
  E2E_FIXTURE=$FX/$1.safetensors E2E_DIT="$DIT" E2E_TE=$TE E2E_TOKENIZER=$TOK E2E_VAE=$VAE \
    E2E_DEVICE=metal E2E_OUT=$PWD/$OUT/$1_ours${3:-}.png E2E_COND=${2:-ours} \
    cargo test -q --release -p semantic-image-local --features metal --test parity_cfg \
    -- --ignored --nocapture 2>&1 | grep -vE "^running|^$"
}
step "our parity vs 256² cfg 5 (our TE)"
parity e2e_256_cpu_cfg5
step "our parity vs 256² cfg 5 (ComfyUI's conditioning)"
parity e2e_256_cpu_cfg5 fixture
cp "$FX/e2e_256_cpu_cfg5.png" "$OUT/e2e_256_cpu_cfg5_comfy.png"

step "cfg 1 vs cfg 5 through the pipeline, 1024², 3 steps: time per stage and footprint"
./target/release/examples/cfg_run "$DIT" "$TE" "$TOK" "$VAE" 3 1,5

step "ComfyUI's own 1024² image at cfg 5 (MPS fp16, server flags)"
[ -f "$FX/e2e_1024_cfg5.safetensors" ] || ref --size 1024 --cfg 5 --negative "$NEG"
cp "$FX/e2e_1024_cfg5.png" "$OUT/e2e_1024_cfg5_comfy.png"
step "ours with ComfyUI's 1024² cfg 5 noise"
parity e2e_1024_cfg5

echo; echo "===== done ($(date +%H:%M:%S)), log: $LOG"
