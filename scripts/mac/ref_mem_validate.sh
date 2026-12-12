#!/bin/bash
# Reference-cache memory (TODO.md "Character references" / "Memory"): the ReID K/V used to sit
# in freed 16-64 MiB scratch buffers of candle's Metal pool (106 MB of tensors pinning
# 1.34 GB, peak footprint 10.6 vs 8.6 GB). The prefill now compacts them into exact-size
# buffers (`memory::compact`). This checks:
#   1. the Metal unit test: a small tensor in a freed 64 MiB scratch buffer, compacted;
#   2. DIT_RUN_PREFILL_MEM: Metal allocated bytes and the buffers the cache holds, after an
#      uncompacted and a compacted prefill (expect ~106 MB of tensors holding ~1.3 GB
#      uncompacted vs ~106 MB compacted, and ~1.2 GB less allocated with the cache alive);
#   3. peak footprint at 1024², ReID, without a reference, with one uncompacted (the old
#      behaviour) and with one compacted (expect ~8.6, ~10.6 and ~8.7 GB).
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -s -i bash scripts/mac/ref_mem_validate.sh
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
MODEL=${DIT:-$(ls ~/.cache/huggingface/hub/models--molbal--krea2-gguf/snapshots/*/krea2_turbo_bf16-Q4_0.gguf | head -1)}
REID=$M/Loras/krea2_reid_rank32.safetensors
OUT=$PWD/target/image-samples
mkdir -p "$OUT"
LOG=$OUT/ref-mem-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1
wait_idle() {
  while h=$(curl -sf --max-time 5 localhost:8080/health) && echo "$h" | grep -Eq '"busy":true|"queued":[1-9]'; do
    echo "server busy, waiting ($(date +%H:%M:%S))"; sleep 30
  done
  echo "-- $(date +%H:%M:%S) $(memory_pressure | tail -1) | $(sysctl -n vm.swapusage)"
}
step() { echo; echo "===== $*"; wait_idle; }
cargo build --release -p semantic-image-local --features metal --example dit_run --lib --tests 2>&1 \
  | grep -E "^error|Finished" -A5

step "metal unit test: compaction out of a pooled scratch buffer"
cargo test -q --release -p semantic-image-local --features metal --lib \
  memory::tests::compact_releases_pooled_scratch_on_metal -- --ignored --nocapture 2>&1 \
  | grep -E "small|metal allocated|after dropping|test result|panicked" -A3
cargo test -q --release -p semantic-image-local --features metal --test dit_krea2 reference -- --nocapture 2>&1 \
  | grep -E "test result|panicked" -A3

step "prefill memory: uncompacted vs compacted cache (ReID, 1 ref 384²)"
DIT_RUN_LORA=$REID DIT_RUN_PREFILL_MEM=1 ./target/release/examples/dit_run "$MODEL" 3 128 f32 2>&1 \
  | grep -E "cache|before|after"
sleep 8

run() { # label env...
  local label=$1; shift
  step "$label"
  env "$@" /usr/bin/time -l ./target/release/examples/dit_run "$MODEL" 3 128 f32 2>&1 \
    | grep -E "load:|ref prefill|step [0-9]|peak metal|footprint after|maximum resident|peak memory footprint"
  sleep 8
}
run "ReID, no refs" DIT_RUN_LORA=$REID
run "ReID, 1 ref, uncompacted (old)" DIT_RUN_LORA=$REID DIT_RUN_REFS=1 DIT_RUN_REF_UNCOMPACTED=1
run "ReID, 1 ref, compacted" DIT_RUN_LORA=$REID DIT_RUN_REFS=1
echo "===== done, log: $LOG"
