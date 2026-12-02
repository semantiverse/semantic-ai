#!/usr/bin/env bash
# Generates the Krea 2 txt2img reference fixtures (see README.md in this directory) with
# ComfyUI's own Python modules.
#
#   scripts/reference/image/generate_image.sh <output dir> [stage ...]
#
# Stages (default: all, in this order): tokens sampler te vae e2e dit
#   tokens, sampler  need no weights
#   te               needs KREA2_TE  (qwen3vl_4b_fp8_scaled.safetensors or the bf16 one)
#   vae              needs KREA2_VAE (qwen_image_vae.safetensors)
#   e2e              needs all three; runs the 1024² workflow on the default device (MPS on a Mac)
#                    with the flags of the reference ComfyUI server, and a 256² 2-step CPU f32 run
#   dit              needs KREA2_DIT (the Krea2 GGUF) and te.safetensors; CPU f32, ~16 GB RAM is enough
#                    because the GGUF is memory-mapped and dequantized one layer at a time
#
# ComfyUI: set COMFYUI_DIR (and optionally COMFY_PYTHON) to use an existing install with
# ComfyUI-GGUF under custom_nodes/, e.g. on the Mac:
#   COMFYUI_DIR=/Applications/Data/Packages/ComfyUI \
#   COMFY_PYTHON=/Applications/Data/Packages/ComfyUI/venv/bin/python \
#   KREA2_DIT=".../Ultra Realistic by Stable Yogi Krea2 V1.5 Civ Q4_0 C95.gguf" \
#   KREA2_TE=.../qwen3vl_4b_fp8_scaled.safetensors KREA2_VAE=.../qwen_image_vae.safetensors \
#   scripts/reference/image/generate_image.sh ~/semantic-ref/fixtures
# Without COMFYUI_DIR, ComfyUI and ComfyUI-GGUF are cloned at the pinned revisions into
# <output dir>/.comfy and a uv venv with CPU torch is created in <output dir>/.venv.
set -euo pipefail

out=$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${1:?usage: $0 <output directory> [stage ...]}")
shift
here=$(cd "$(dirname "$0")" && pwd)
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(tokens sampler te vae e2e dit)

# Revisions the fixtures were generated with.
comfy_rev=a277b5bf213e8a44fa34817b7770b54f86ef4cea   # ComfyUI v0.46.0
gguf_rev=6ea2651e7df66d7585f6ffee804b20e92fb38b8a    # ComfyUI-GGUF

mkdir -p "$out"
if [ -z "${COMFYUI_DIR:-}" ]; then
    COMFYUI_DIR=$out/.comfy/ComfyUI
    if [ ! -d "$COMFYUI_DIR" ]; then
        git clone -q https://github.com/comfyanonymous/ComfyUI "$COMFYUI_DIR"
        git -C "$COMFYUI_DIR" checkout -q "$comfy_rev"
        git clone -q https://github.com/city96/ComfyUI-GGUF "$COMFYUI_DIR/custom_nodes/ComfyUI-GGUF"
        git -C "$COMFYUI_DIR/custom_nodes/ComfyUI-GGUF" checkout -q "$gguf_rev"
    fi
    if [ ! -d "$out/.venv" ]; then
        uv venv -q -p 3.12 "$out/.venv"
        VIRTUAL_ENV=$out/.venv uv pip install -q --index-url https://download.pytorch.org/whl/cpu \
            --extra-index-url https://pypi.org/simple torch torchvision torchaudio
        VIRTUAL_ENV=$out/.venv uv pip install -q -r "$COMFYUI_DIR/requirements.txt" gguf psutil
    fi
    COMFY_PYTHON=$out/.venv/bin/python
fi
py=(env PYTHONDONTWRITEBYTECODE=1 "${COMFY_PYTHON:-python3}" "$here/krea2_ref.py" --comfy "$COMFYUI_DIR" --out "$out")
[ -n "${KREA2_DIT:-}" ] && py+=(--dit "$KREA2_DIT")
[ -n "${KREA2_TE:-}" ] && py+=(--te "$KREA2_TE")
[ -n "${KREA2_VAE:-}" ] && py+=(--vae "$KREA2_VAE")

for stage in "${stages[@]}"; do
    echo "== $stage" >&2
    case $stage in
        e2e)
            "${py[@]}" e2e --size 1024 --steps 10
            "${py[@]}" e2e --size 256 --steps 2 --cpu
            ;;
        vae) "${py[@]}" vae --latent-from "$out/e2e_1024.safetensors" ;;
        dit) "${py[@]}" dit --size 256 --sigma 0.7 --layers 2 ;;
        *) "${py[@]}" "$stage" ;;
    esac
done
