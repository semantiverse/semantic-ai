#!/bin/bash
# Reference path on Metal: the Metal-vs-CPU unit tests (ref prefill, cached attention, f16
# LoRA side path), then DiT per-step cost with the real ReID adapter and 0/1/3 isolated refs on
# Krea2 Turbo Q4_0 and optionally a second converted Turbo GGUF (EXTRA_DIT), with peak memory.
#   nohup ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/ref_bench.sh &
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
EXTRA=${EXTRA_DIT:-}  # optional: a second (converted) Krea 2 Turbo GGUF, e.g. a community finetune
NATIVE=$(ls ~/.cache/huggingface/hub/models--molbal--krea2-gguf/snapshots/*/krea2_turbo_bf16-Q4_0.gguf | head -1)
REID=$M/Loras/krea2_reid_rank32.safetensors
export PARITY_FIXTURES=$HOME/semantic-ref/fixtures
OUT=$PWD/target/image-samples
mkdir -p $OUT
LOG=$OUT/ref-bench-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1
wait_idle() {
  while h=$(curl -sf --max-time 5 localhost:8080/health) && echo "$h" | grep -Eq '"busy":true|"queued":[1-9]'; do
    echo "server busy, waiting ($(date +%H:%M:%S))"; sleep 30
  done
  echo "-- $(date +%H:%M:%S) $(memory_pressure | tail -1) | $(sysctl -n vm.swapusage)"
}
step() { echo; echo "===== $*"; wait_idle; }
cargo build --release -p semantic-image-local --features metal --example dit_run --test dit_krea2 2>&1 | grep -E "^error|Finished" -A5

step "metal unit tests (dit_krea2)"
cargo test -q --release -p semantic-image-local --features metal --test dit_krea2 -- --nocapture 2>&1 \
  | grep -E "refs on metal|test result|panicked" -A3

run() { # model label env...
  local model=$1 label=$2; shift 2
  step "$label"
  env "$@" /usr/bin/time -l ./target/release/examples/dit_run "$model" 3 128 f32 2>&1 \
    | grep -E "lora|load:|prepare:|ref prefill|step [0-9]|peak metal|footprint after|maximum resident|peak memory footprint"
  sleep 8
}
for m in NATIVE ${EXTRA:+EXTRA}; do
  run "${!m}" "$m, no LoRA, no refs"
  run "${!m}" "$m, ReID, no refs" DIT_RUN_LORA=$REID
  run "${!m}" "$m, ReID, 1 ref (384²)" DIT_RUN_LORA=$REID DIT_RUN_REFS=1
  run "${!m}" "$m, ReID, 3 refs (384²)" DIT_RUN_LORA=$REID DIT_RUN_REFS=3
done
echo "===== done, log: $LOG"
