# Testing on the Mac

The image crates are developed on Linux and validated on an Apple Silicon Mac (M2 Pro, 16 GB) over ssh. These rules came out of real failures.

## Rules
- **Real model weights only on the Mac.** The Linux dev box runs only CPU unit tests with tiny synthetic fixtures (`crates/semantic-image-local/tests/data/`). Tests must never download real weights there.
- **One GPU job at a time.** Wrap every heavy command (generation, conversion, benchmark, and also release builds, which disturb timings) in the shared lock:
  ```sh
  ~/work/bin/flock ~/work/gpu.lock caffeinate -s -i <cmd>
  ```
  The server takes the same lock per job (`serve --gpu-lock ~/work/gpu.lock`), so agent jobs and user requests never overlap. Concurrent jobs caused out-of-memory failures and heavy swapping, and made per-step timings swing between 23.7 and 42 s.
- **Benchmark on an idle Mac.** Close ComfyUI/Stability Matrix (they held ~15 GB of swap while idle) and anything using the Neural Engine (it wired ~10 GB during the ANE experiments).
- **Prevent sleep with `caffeinate -s -i`, not `-i` alone.** With `-i` alone the Mac still cycles through dark wake and sleep (~10 s awake, 6–11 s asleep), freezing the process. `generate` and `serve` now hold the assertions themselves (`keep_awake` in main.rs), but wrapper scripts should still use `-s`.
- **Sync code with `rsync -a --checksum`, or touch the changed files.** `rsync -a` keeps the source modification times, so cargo on the Mac can skip files that changed and build stale code.
- **The server writes no generated data to disk.** Start it with logs to `/dev/null`:
  ```sh
  cd ~/work/server && nohup ~/work/server/pocket-voice-rs/target/release/semantic-image serve \
    --listen 0.0.0.0:8080 --models-dir /Applications/Data/Models --gpu-lock ~/work/gpu.lock \
    > /dev/null 2>&1 &
  ```
  Before restarting it, wait until `/health` is not busy.
- **Civitai downloads** need `CIVITAI_TOKEN` in the Mac's environment. Never write the token into the repo, logs or docs.

## Scripts
- `validate_dit_speed.sh`, `turbo_speed.sh`, `turbo_cli.sh`: DiT and preset timings.
- `memory_soak.sh`, `soak.sh`: back-to-back server jobs: idle footprint, swap, admission.
- `upscale_bench.sh`, `upscale_e2e.sh`: upscaler timings and generate-small-then-upscale comparisons (`PRESET` env var).
- `ref_bench.sh`, `ref_e2e.sh`, `lora_ab.sh`, `reference_validate.sh`: reference (ReID) mode. `ref_mem_validate.sh`: the reference cache's Metal memory (compaction).
- `cache_ab.sh`: step-caching quality A/B.
- `cfg_check*.sh`: cfg/negative-prompt checks against ComfyUI.
- `private/` (git-ignored): scripts for models in the private catalog.

Python reference fixtures run against the Mac's ComfyUI install: `scripts/reference/image/`.
