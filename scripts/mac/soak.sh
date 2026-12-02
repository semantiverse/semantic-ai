#!/bin/bash
# Back-to-back generations in one process: per-run time, Metal allocated, footprint, swap.
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/soak.sh [RUNS] [STEPS] [CAPTURE]
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
OUT=target/image-samples
mkdir -p $OUT
LOG=$OUT/soak-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1
cargo build --release -p semantic-image-local --features metal --example soak 2>&1 | grep -E "^error|Finished" -A5
memory_pressure | tail -1; sysctl vm.swapusage
./target/release/examples/soak "$M/DiffusionModels/Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf" \
  $M/TextEncoders/qwen3vl_4b_fp8_scaled.safetensors $M/TextEncoders/qwen3vl_tokenizer.json \
  $M/VAE/qwen_image_vae.safetensors ${1:-8} ${2:-4} ${3:-1}
memory_pressure | tail -1; sysctl vm.swapusage
echo "===== done, log: $LOG"
