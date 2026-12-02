#!/usr/bin/env bash
# One timing run of the ANE spike (ANE_SPIKE.md) on the test Mac. Synthetic weights only.
# Run it only when the Mac is free (nothing else heavy on the GPU/ANE, no ComfyUI):
#   ssh user@192.168.0.36 'bash ~/work/ANE/repo/crates/semantic-image-local/scripts/ane_spike.sh'
# Peak extra RAM: ~0.6 GB (fp16 weight + package + Core ML's copy); the GPU leg adds ~0.3 GB.
set -euo pipefail
source ~/.cargo/env
ROOT=~/work/ANE
REPO=$ROOT/repo
export CARGO_TARGET_DIR=$ROOT/target
OUT=$ROOT/pkgs
LOG=$ROOT/logs/ane_spike_$(date +%Y%m%d_%H%M%S).log
mkdir -p "$ROOT/logs" "$OUT"

cd "$REPO"
cargo build --release -p semantic-image-local --features ane,metal --example ane_gemm
BIN=$CARGO_TARGET_DIR/release/examples/ane_gemm

run() { echo "### $*" | tee -a "$LOG"; /usr/bin/time -l "$BIN" --out "$OUT" "$@" 2>&1 \
          | grep -v -E '^ +[0-9]+ +(page|block|voluntary|involuntary|signals|messages|swaps|instructions|cycles)' \
          | tee -a "$LOG"; rm -rf "$OUT"/*; }

{ echo "## $(date)"; sw_vers; sysctl -n machdep.cpu.brand_string; memory_pressure | tail -1; } | tee -a "$LOG"

# 1. Smoke: does each hand-written model compile, land on the ANE, and compute the right thing?
for mode in linear conv dynamic q4; do
  run --mode "$mode" --m 256 --k 512 --n 1024 --iters 5 --plan
done

# 2. Krea2 MLP gate/up-sized GEMM: [M x 6144] . [6144 x 16384], fp16, const weights.
run --mode linear --m 512,1024,2048 --iters 10 --plan
run --mode conv   --m 1024,2048     --iters 10 --plan
# 3. Same with weights as a per-call input (no resident ANE copy) and as exact Q4_0 int4.
run --mode dynamic --m 1024 --iters 5 --plan
run --mode q4      --m 1024 --iters 10 --plan
# 3b. Down-projection shape (K = 16384, worst case for fp16 accumulation).
run --mode linear  --m 1024 --k 16384 --n 6144 --iters 10 --plan
run --mode dynamic --m 1024 --k 16384 --n 6144 --iters 5
# 4. Contention: ANE and a candle f16 GPU GEMM at the same time (best const layout).
run --mode linear --m 1024 --iters 5 --gpu-load
run --mode conv   --m 1024 --iters 5 --gpu-load
# 5. Same model with units=gpu, as a Core ML-on-GPU baseline.
run --mode linear --m 1024 --iters 5 --units gpu

echo "log: $LOG"
