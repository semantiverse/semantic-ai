#!/bin/bash
# Memory soak of the real server: back-to-back jobs over different model sets, reporting per
# job the server's footprint just after the job and when idle, the swap delta and the memory
# pressure. Target: idle footprint < ~1.5 GB after every job, no swap growth.
#
#   ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/memory_soak.sh [STEPS]
#
# STEPS (default: each preset's own) caps the steps per job to make the soak faster; memory
# per stage does not depend on it. BIN, PORT, MODELS and JOBS can be overridden.
set -u
cd "$(dirname "$0")/../.."
BIN=${BIN:-./target/release/semantic-image}
PORT=${PORT:-8090}
MODELS=${MODELS:-/Applications/Data/Models}
JOBS=${JOBS:-"krea2turbo-turbo stableyogi-quality anima-quality krea2turbo-turbo stableyogi-quality"}
STEPS=${1:-}
OUT=target/memory-soak
mkdir -p $OUT
LOG=$OUT/soak-$(date +%Y%m%d-%H%M).log
exec > >(tee "$LOG") 2>&1

swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
pressure() { sysctl -n kern.memorystatus_vm_pressure_level; }
free_pct() { memory_pressure | tail -1 | grep -oE '[0-9]+%'; }
fp() { footprint -p $PID 2>/dev/null | grep -E 'phys_footprint:|phys_footprint_peak:' | awk '{print $2 $3}' | tr '\n' ' '; }

RUST_LOG=info $BIN serve --listen 127.0.0.1:$PORT --models-dir $MODELS > $OUT/serve.log 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
for i in $(seq 120); do curl -s 127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
SWAP0=$(swap_mb)
echo "start: footprint $(fp)| swap ${SWAP0} MB | pressure $(pressure) | free $(free_pct)"
printf "%-3s %-26s %-6s %-7s %-34s %-34s %-12s %-4s %s\n" "#" model http secs "footprint after (cur peak)" "footprint idle +20s" "swap delta" "pl" free
n=0
for m in $JOBS; do
  n=$((n + 1))
  steps=""; [ -n "$STEPS" ] && steps=",\"steps\":$STEPS"
  t=$(date +%s)
  code=$(curl -s -o /dev/null -w "%{http_code}" 127.0.0.1:$PORT/v1/images/generations \
    -H 'content-type: application/json' \
    -d "{\"prompt\":\"a red fox in the snow, soak $n\",\"model\":\"$m\",\"seed\":$n$steps}")
  secs=$(( $(date +%s) - t ))
  after=$(fp)
  sleep 20
  idle=$(fp)
  delta=$(echo "$(swap_mb) - $SWAP0" | bc)
  printf "%-3s %-26s %-6s %-7s %-34s %-34s %-12s %-4s %s\n" $n $m $code $secs "$after" "$idle" "${delta} MB" "$(pressure)" "$(free_pct)"
done
echo "health memory: $(curl -s 127.0.0.1:$PORT/health | python3 -c 'import json,sys; print(json.load(sys.stdin).get("memory"))')"
grep -E "idle:|not enough free memory|waiting for memory|job (failed|done)" $OUT/serve.log | tail -20
echo "log: $LOG"
