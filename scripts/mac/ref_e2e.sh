#!/bin/bash
# End-to-end character reference check with the CLI: make a synthetic character with a
# Krea 2 Turbo checkpoint (PRESET, default krea2turbo: `<PRESET>-turbo` / `<PRESET>-reference`), then 3 new scenes with that image as the single ReID reference, and the same 3
# prompts without it. Writes target/image-samples/ref-e2e/ (PNGs, logs, prompts.md).
#   nohup ~/work/bin/flock ~/work/gpu.lock caffeinate -i bash scripts/mac/ref_e2e.sh &
set -u
cd "$(dirname "$0")/../.."
source ~/.cargo/env
M=/Applications/Data/Models
PRESET=${PRESET:-krea2turbo}
OUT=$PWD/target/image-samples/ref-e2e
mkdir -p $OUT/tmp
cargo build --release -p semantic-image-cli --features metal 2>&1 | grep -E "^error|Finished" -A5
BIN=./target/release/semantic-image
MD=$OUT/prompts.md
echo "# Reference end-to-end check ($(date '+%Y-%m-%d %H:%M'), M2 Pro 16 GB, Metal)" > $MD
echo >> $MD
echo "| file | prompt | seed | settings | time |" >> $MD
echo "|---|---|---|---|---|" >> $MD
wait_idle() {
  while h=$(curl -sf --max-time 5 localhost:8080/health) && echo "$h" | grep -Eq '"busy":true|"queued":[1-9]'; do
    echo "server busy, waiting ($(date +%H:%M:%S))"; sleep 30
  done
}
gen() { # name seed preset prompt [args...]
  local name=$1 seed=$2 preset=$3 prompt=$4; shift 4
  wait_idle
  rm -f $OUT/tmp/*
  local t0=$(date +%s)
  /usr/bin/time -l $BIN --device metal --models-dir $M generate "$prompt" --offline \
    --te qwen3vl_4b_fp8_scaled.safetensors --preset $preset --seed $seed -o $OUT/tmp "$@" \
    > $OUT/$name.log 2>&1
  local rc=$? t=$(( $(date +%s) - t0 ))
  local png=$(ls $OUT/tmp/*.png 2>/dev/null | head -1)
  if [ -n "$png" ]; then mv "$png" $OUT/$name.png; mv "${png%.png}.json" $OUT/$name.json 2>/dev/null; fi
  local peak=$(awk '/peak memory footprint/ {printf "%.1f GB", $1/1e9}' $OUT/$name.log)
  echo "$name: rc $rc, ${t}s, peak $peak"
  echo "| $name.png | $prompt | $seed | $preset $* | ${t} s (peak footprint $peak)$( [ $rc = 0 ] || echo ", FAILED rc $rc, see $name.log") |" >> $MD
  sleep 8
}
gen character 7 $PRESET-turbo "Studio portrait photo of a woman in her late twenties, short red bob haircut, green eyes, freckles, wearing a yellow raincoat, neutral background"
P1="The woman is sitting in a café reading a book, side view"
P2="The woman is riding a bicycle through a city street at night, full body"
P3="Close-up of the woman laughing on a beach at sunset"
i=1
for p in "$P1" "$P2" "$P3"; do
  gen scene$i-ref 42 $PRESET-reference "$p" --reference-image $OUT/character.png
  gen scene$i-noref 42 $PRESET-turbo "$p"
  i=$((i+1))
done
rmdir $OUT/tmp 2>/dev/null
echo "done: $OUT"
