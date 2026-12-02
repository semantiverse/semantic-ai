#!/bin/bash
# Step-caching A/B at the quality preset (6 prompts x 2 seeds x {off, thresholds (default 0.35,0.45,0.6)}).
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/cache_ab.sh [THRESHOLDS] [SEEDS] [PROMPTS]
# Output: target/image-samples/cache-ab/{off,<threshold>}/p<i>_s<seed>.png, sheets/ (contact
# sheets: off then each threshold, left to right) and the log with PSNR/SSIM/time/reused steps.
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
OUT=$PWD/target/image-samples/cache-ab
mkdir -p "$OUT"
LOG=$OUT/cache-ab-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1
cargo build --release -p semantic-image-local --features metal --example cache_ab 2>&1 | grep -E "^error|Finished" -A5
cargo test -q --release -p semantic-image-local --features metal --test dit_krea2 2>&1 | grep -E "test result|panicked" -A3
memory_pressure | tail -1; sysctl vm.swapusage; vm_stat | grep wired
./target/release/examples/cache_ab "$M/DiffusionModels/Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf" \
  $M/TextEncoders/qwen3vl_4b_fp8_scaled.safetensors $M/TextEncoders/qwen3vl_tokenizer.json \
  $M/VAE/qwen_image_vae.safetensors "$OUT" ${1:-0.35,0.45,0.6} ${2:-1550003098,7} ${3:-0,1,2,3,4,5}
echo "===== done, log: $LOG"
