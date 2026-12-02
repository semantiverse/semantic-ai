#!/bin/bash
# LoRA side-path cost: one-step timings with the ReID adapter restricted to target subsets,
# interleaved in one process, then the reference end-to-end samples.
#   nohup ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/lora_ab.sh &
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
N=$(ls ~/.cache/huggingface/hub/models--molbal--krea2-gguf/snapshots/*/krea2_turbo_bf16-Q4_0.gguf | head -1)
cargo build --release -p semantic-image-local --features metal --example dit_run 2>&1 | grep -E "^error|Finished" -A5
echo "===== split, $(date +%H:%M:%S)"
PARITY_FIXTURES=$HOME/semantic-ref/fixtures DIT_RUN_AB_SPLIT=1 \
  DIT_RUN_AB_LORA=/Applications/Data/Models/Loras/krea2_reid_rank32.safetensors \
  ./target/release/examples/dit_run "$N" 2 128 f32 2>&1 | grep -E "round|rror|panick"
echo "===== ab (refs), $(date +%H:%M:%S)"
PARITY_FIXTURES=$HOME/semantic-ref/fixtures \
  DIT_RUN_AB_LORA=/Applications/Data/Models/Loras/krea2_reid_rank32.safetensors \
  ./target/release/examples/dit_run "$N" 1 128 f32 2>&1 | grep -E "round|prefill|rror|panick"
echo "===== e2e, $(date +%H:%M:%S)"
bash scripts/mac/ref_e2e.sh
echo "===== all done"
