#!/bin/bash
# Follow-up to cfg_check.sh: our images with ComfyUI's cfg 5 noise (256² and 1024²), with the
# default and the exact kernels, saved next to ComfyUI's.
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/cfg_check2.sh
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
DIT="$M/DiffusionModels/Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf"
TE=$M/TextEncoders/qwen3vl_4b_fp8_scaled.safetensors
TOK=$M/TextEncoders/qwen3vl_tokenizer.json
VAE=$M/VAE/qwen_image_vae.safetensors
FX=$HOME/semantic-ref/fixtures
OUT=$PWD/target/image-samples/cfg-ab
mkdir -p "$OUT"
LOG=$OUT/cfg-check2-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1
cargo build --release -p semantic-image-local --features metal --test parity_cfg 2>&1 | grep -E "^error|Finished" -A5
parity() { # fixture cond(ours|fixture) exact(0|1) suffix
  echo; echo "===== $1 cond=$2 exact=$3 ($(date +%H:%M:%S))"
  E2E_FIXTURE=$FX/$1.safetensors E2E_DIT="$DIT" E2E_TE=$TE E2E_TOKENIZER=$TOK E2E_VAE=$VAE \
    E2E_DEVICE=metal E2E_OUT=$OUT/$1_ours$4.png E2E_COND=$2 E2E_EXACT=$3 \
    cargo test -q --release -p semantic-image-local --features metal --test parity_cfg \
    -- --ignored --nocapture 2>&1 | grep -E "cond |uncond |step [0-9]+ (x|cfg)|final|image|times|wrote|panicked"
}
parity e2e_256_cpu_cfg5 fixture 1 _exact_fixturecond
parity e2e_256_cpu_cfg5 ours 0 ""
cp $FX/e2e_256_cpu_cfg5.png $OUT/e2e_256_cpu_cfg5_comfy.png
[ -f $FX/e2e_1024_cfg5.safetensors ] && {
  parity e2e_1024_cfg5 ours 0 ""
  cp $FX/e2e_1024_cfg5.png $OUT/e2e_1024_cfg5_comfy.png
}
echo "===== done"
