#!/bin/bash
# Krea2 Turbo speed checks: native vs converted GGUF, guidance cost, CLI breakdown, guidance
# truncation A/B.
#   nohup ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/turbo_speed.sh &
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
EXTRA=${EXTRA_DIT:-}  # optional: a second (converted) Krea 2 Turbo GGUF, e.g. a community finetune
PRESET=${PRESET:-krea2turbo-turbo}
NATIVE=$(ls ~/.cache/huggingface/hub/models--molbal--krea2-gguf/snapshots/*/krea2_turbo_bf16-Q4_0.gguf | head -1)
TE=$M/TextEncoders/qwen3vl_4b_fp8_scaled.safetensors
TOK=$M/TextEncoders/qwen3vl_tokenizer.json
VAE=$M/VAE/qwen_image_vae.safetensors
OUT=$PWD/target/image-samples
mkdir -p $OUT/cfg-trunc
LOG=$OUT/turbo-cli-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1
wait_idle() {
  while h=$(curl -sf --max-time 5 localhost:8080/health) && echo "$h" | grep -Eq '"busy":true|"queued":[1-9]'; do
    echo "server busy, waiting ($(date +%H:%M:%S))"; sleep 30
  done
  echo "-- $(date +%H:%M:%S) $(memory_pressure | tail -1) | $(sysctl -n vm.swapusage) | wired $(vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}')"
}
step() { echo; echo "===== $*"; wait_idle; }
cargo build --release -p semantic-image-cli --features metal 2>&1 | grep -E "^error|Finished" -A5
P="A casual smartphone photo of a young woman laughing in a kitchen, morning light"
cli() { /usr/bin/time -l ./target/release/semantic-image --device metal --models-dir $M generate "$P" \
  --offline --te qwen3vl_4b_fp8_scaled.safetensors --seed 42 -o $OUT/turbo-speed --no-sidecar "$@" 2>&1 \
  | grep -vE "^\s+[0-9]+ +(involuntary|voluntary|block|messages|signals|page|swaps|instructions|cycles|average)" | tail -30; sleep 8; }
step "CLI $PRESET, cfg 1"
cli --preset $PRESET
step "CLI $PRESET, cfg 1.1 + negative"
cli --preset $PRESET --cfg 1.1 -n "blurry, low quality, deformed, watermark, text"
step "CLI $PRESET, cfg 1.1 + negative, guidance for the first half"
cli --preset $PRESET --cfg 1.1 -n "blurry, low quality, deformed, watermark, text" --cfg-until 0.5
echo "===== done, log: $LOG"
