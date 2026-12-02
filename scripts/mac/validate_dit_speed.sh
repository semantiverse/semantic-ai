#!/bin/bash
# Batched Mac validation of the DiT speed round (MLP weight-slab tiling, terminal-step A/B).
#
# Run from the repo root on the Mac (one heavy job at a time, no sleep):
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/validate_dit_speed.sh
#
# Each stage waits until a local `semantic-image serve` on :8080 (if any) is idle. Output:
# target/image-samples/validate-dit-<time>.log, A/B PNGs in target/image-samples/skip-ab/.
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
DIT="$M/DiffusionModels/Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf"
TE=$M/TextEncoders/qwen3vl_4b_fp8_scaled.safetensors
TOK=$M/TextEncoders/qwen3vl_tokenizer.json
VAE=$M/VAE/qwen_image_vae.safetensors
export PARITY_FIXTURES=$HOME/semantic-ref/fixtures KREA2_DIT="$DIT" PARITY_DEVICE=metal
OUT=target/image-samples
mkdir -p "$OUT/skip-ab"
LOG=$OUT/validate-dit-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1

# Waits while the local server (if running) has a job running or queued.
wait_idle() {
  while true; do
    h=$(curl -sf --max-time 5 localhost:8080/health) || break
    if echo "$h" | grep -Eq '"busy":true|"queued":[1-9]'; then
      echo "server busy, waiting..."; sleep 30
    else
      break
    fi
  done
  memory_pressure | tail -1
}
step() { echo; echo "===== $* ($(date +%H:%M:%S))"; wait_idle; }

step build
cargo build --release -p semantic-image-local --features metal \
  --example dit_bench --example dit_run --example skip_ab \
  --test parity_dit --test dit_krea2 2>&1 | grep -E "^error|Finished" -A5

step "metal unit tests"
cargo test -q --release -p semantic-image-local --features metal --test dit_krea2 2>&1 \
  | grep -E "test result|panicked" -A3
./target/release/examples/dit_bench metal check

step "parity vs ComfyUI (tap fix; default = slab MLP; chunked MLP for comparison)"
PARITY_DIT_CONFIGS=q4-f32,q4f16-f32,q4f16-f16,chunks \
  cargo test -q --release -p semantic-image-local --features metal --test parity_dit \
  -- --ignored --nocapture 2>&1 | grep -E "^q|^a|^c|  out|block(0|1|14|27) |context|panicked|test result"

step "per-op split at L=4352: Q4_0 unpack + f16 GEMM per projection, SDPA f16/f32, elementwise"
./target/release/examples/dit_bench metal dense
./target/release/examples/dit_bench metal sdpa
./target/release/examples/dit_bench metal ops

step "one block: token-chunked MLP (before) vs weight-slab MLP (after)"
for i in 1 2; do
  SEMANTIC_DIT_MLP_SLABS=0 SEMANTIC_DIT_MLP_CHUNK=512 ./target/release/examples/dit_bench metal block32
  ./target/release/examples/dit_bench metal block32
done

step "full model, 1024², 3 steps: before (chunked MLP) vs after (slab MLP), alternating"
for i in 1 2; do
  for v in before after; do
    case $v in
      before) env="SEMANTIC_DIT_MLP_SLABS=0 SEMANTIC_DIT_MLP_CHUNK=512" ;;
      after) env="" ;;
    esac
    echo "-- $v"
    env $env /usr/bin/time -l ./target/release/examples/dit_run "$DIT" 3 128 f32 2>&1 \
      | grep -E "load:|prepare:|step|peak metal|peak memory"
    sleep 8
  done
done

step "terminal-step A/B: quality preset 1024², 4 prompts x 2 seeds"
./target/release/examples/skip_ab "$DIT" "$TE" "$TOK" "$VAE" "$OUT/skip-ab" 1550003098,7

echo; echo "===== done ($(date +%H:%M:%S)), log: $LOG"
