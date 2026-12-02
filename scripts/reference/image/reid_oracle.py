#!/usr/bin/env python3
"""ReID oracle: runs the ReID ComfyUI graph in-process and dumps its intermediates for the Rust
parity check (`examples/reference_parity.rs`, `scripts/mac/reference_validate.sh`).

The graph is the author's `workflow/krea2_reid_comfyui.json` (yijunwang2/krea2-reid @ da2d32b):

    LoadImage -> ImageScaleToTotalPixels(area, 0.140625 MP, 16)
    UNETLoader -> LoraLoaderModelOnly(krea2_reid_rank32, 1.0) -> Krea2OstrisEditModelPatch(kv_cache)
    CLIPLoader(qwen3vl_4b, krea2) + VAELoader(qwen_image_vae)
    TextEncodeKrea2OstrisEdit(clip, vae, image, prompt) -> FluxKontextMultiReferenceLatentMethod
        (index_timestep_zero)        (negative: same with "", unused at cfg 1)
    EmptyLatentImage(1024, 1024) -> KSampler(seed, 8, cfg 1, euler, simple) -> VAEDecode

Run it with ComfyUI's own Python (its venv has torch + MPS), never modifying the ComfyUI install:

    /Applications/Data/Packages/ComfyUI/venv/bin/python scripts/reference/image/reid_oracle.py \
        --image face.png --prompt "the same woman hiking" --out ~/semantic-ref/reid/face \
        --unet /path/to/krea2_turbo_bf16-Q4_0.gguf --clip qwen3vl_4b_fp8_scaled.safetensors

Needs (see README.md in this directory):
- ostris/ComfyUI-Krea2-Ostris-Edit @ 7756566 cloned into ~/semantic-ref/custom_nodes (registered
  as an extra custom-node path here; ComfyUI itself is not touched);
- ComfyUI-GGUF (already installed) when --unet is a GGUF, so Comfy and Rust use the same Q4_0
  weights (exact-weight parity); a safetensors UNet (int8 ConvRot) works too but then the DiT
  comparison includes quantization differences;
- krea2_reid_rank32.safetensors in the models directory's Loras/ (or --lora-dir).

Outputs in --out (safetensors are f32, CPU):
    inputs.json            prompt, seed, sizes, sigmas, files, versions
    pixels.safetensors     scaled reference image [1, H, W, 3] (ImageScaleToTotalPixels output)
    vision.safetensors     every hooked module output of the vision tower (merger, deepstack)
    cond.safetensors       the positive conditioning tensor and the tensors of its dict
                           (reference_latents.*)
    steps.safetensors      per model call: x_i, sigma_i, denoised_i (and noise)
    ref_kv.safetensors     tensors found in the Ostris patch's K/V cache (best effort)
    result.png             the decoded image
"""

import argparse
import asyncio
import inspect
import json
import os
import sys
import time


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comfy", default=os.environ.get("COMFY", "/Applications/Data/Packages/ComfyUI"))
    p.add_argument("--models", default="/Applications/Data/Models")
    p.add_argument("--custom-nodes", default=os.path.expanduser("~/semantic-ref/custom_nodes"))
    p.add_argument("--image", required=True, help="the reference image")
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, default=17072027)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--size", default="1024x1024")
    p.add_argument("--unet", required=True, help="a file name in DiffusionModels/ or a path (GGUF or safetensors)")
    p.add_argument("--clip", default="qwen3vl_4b_fp8_scaled.safetensors")
    p.add_argument("--vae", default="qwen_image_vae.safetensors")
    p.add_argument("--lora", default="krea2_reid_rank32.safetensors")
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--no-kv-cache", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--max-kv-tensors", type=int, default=64)
    return p.parse_args()


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.comfy)
    os.chdir(a.comfy)
    sys.argv = [sys.argv[0]]  # ComfyUI parses its own CLI args on import
    import torch
    import numpy as np
    from PIL import Image, ImageOps
    from safetensors.torch import save_file
    import folder_paths

    # The models and our custom nodes, without touching ComfyUI's config.
    for kind, sub in [("diffusion_models", "DiffusionModels"), ("unet", "DiffusionModels"),
                      ("unet_gguf", "DiffusionModels"), ("text_encoders", "TextEncoders"),
                      ("clip", "TextEncoders"), ("vae", "VAE"), ("loras", "Loras")]:
        folder_paths.add_model_folder_path(kind, os.path.join(a.models, sub))
    if os.path.isdir(a.custom_nodes):
        folder_paths.add_model_folder_path("custom_nodes", a.custom_nodes)
    unet_name = a.unet
    if os.path.sep in a.unet:  # a path: register its directory
        folder_paths.add_model_folder_path("diffusion_models", os.path.dirname(a.unet))
        folder_paths.add_model_folder_path("unet", os.path.dirname(a.unet))
        folder_paths.add_model_folder_path("unet_gguf", os.path.dirname(a.unet))
        unet_name = os.path.basename(a.unet)

    import nodes
    init = nodes.init_extra_nodes
    if "init_custom_nodes" in inspect.signature(init).parameters:
        r = init(init_custom_nodes=True)
    else:
        r = init()
    if inspect.iscoroutine(r):
        asyncio.run(r)
    M = nodes.NODE_CLASS_MAPPINGS
    for need in ["Krea2OstrisEditModelPatch", "TextEncodeKrea2OstrisEdit"]:
        if need not in M:
            sys.exit(f"missing node {need}: clone ostris/ComfyUI-Krea2-Ostris-Edit into {a.custom_nodes}")

    def run(name, by_type=None, **by_name):
        """Runs a node, filling inputs by name, else by type (CLIP, VAE, MODEL, IMAGE, ...),
        else their defaults. Works for classic and V3 nodes."""
        cls = M[name]
        spec = cls.INPUT_TYPES()
        args = {}
        for section in ("required", "optional"):
            for key, s in spec.get(section, {}).items():
                t = s[0] if isinstance(s, (list, tuple)) else s
                opts = s[1] if isinstance(s, (list, tuple)) and len(s) > 1 and isinstance(s[1], dict) else {}
                if key in by_name:
                    args[key] = by_name[key]
                elif isinstance(t, str) and by_type and t in by_type:
                    args[key] = by_type[t]
                elif "default" in opts:
                    args[key] = opts["default"]
                elif section == "required":
                    sys.exit(f"{name}: no value for input {key!r} ({t})")
        if hasattr(cls, "FUNCTION"):
            out = getattr(cls(), cls.FUNCTION)(**args)
        else:
            out = cls.execute(**args)
        if inspect.iscoroutine(out):
            out = asyncio.run(out)
        return getattr(out, "result", out)

    t0 = time.time()
    # Loaders.
    if unet_name.endswith(".gguf"):
        if "UnetLoaderGGUF" not in M:
            sys.exit("a GGUF UNet needs ComfyUI-GGUF")
        model = run("UnetLoaderGGUF", unet_name=unet_name)[0]
    else:
        model = run("UNETLoader", unet_name=unet_name, weight_dtype="default")[0]
    model = run("LoraLoaderModelOnly", {"MODEL": model}, lora_name=a.lora, strength_model=a.lora_strength)[0]
    model = run("Krea2OstrisEditModelPatch", {"MODEL": model, "BOOLEAN": not a.no_kv_cache})[0]
    clip = run("CLIPLoader", clip_name=a.clip, type="krea2", device="default")[0]
    vae = run("VAELoader", vae_name=a.vae)[0]

    # The reference: LoadImage semantics (EXIF transpose, RGB, alpha dropped), then the scale.
    img = ImageOps.exif_transpose(Image.open(a.image)).convert("RGB")
    image = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0)[None]
    scaled = run("ImageScaleToTotalPixels", {"IMAGE": image}, upscale_method="area", megapixels=0.140625,
                 resolution_steps=16)[0]
    save_file({"source": image.contiguous(), "scaled": scaled.float().contiguous()},
              os.path.join(a.out, "pixels.safetensors"))

    # Hooks on the vision tower: every module whose name ends in visual / merger / deepstack.
    vision = {}
    hooks = []
    root = clip.cond_stage_model
    for name, mod in root.named_modules():
        leaf = name.split(".")[-1]
        if leaf in ("visual", "merger") or "deepstack" in name and name.split(".")[-1].isdigit():
            def hook(m, i, o, name=name):
                outs = o if isinstance(o, (list, tuple)) else [o]
                for k, t in enumerate(outs):
                    if torch.is_tensor(t):
                        vision[f"{name}.{k}"] = t.detach().float().cpu().contiguous()
                    elif isinstance(t, (list, tuple)):
                        for j, u in enumerate(t):
                            if torch.is_tensor(u):
                                vision[f"{name}.{k}.{j}"] = u.detach().float().cpu().contiguous()
            hooks.append(mod.register_forward_hook(hook))
    print(f"hooked {len(hooks)} vision modules")

    positive = run("TextEncodeKrea2OstrisEdit", {"CLIP": clip, "VAE": vae, "IMAGE": scaled, "STRING": a.prompt})[0]
    negative = run("TextEncodeKrea2OstrisEdit", {"CLIP": clip, "VAE": vae, "IMAGE": scaled, "STRING": ""})[0]
    for h in hooks:
        h.remove()
    positive = run("FluxKontextMultiReferenceLatentMethod", {"CONDITIONING": positive},
                   reference_latents_method="index_timestep_zero")[0]
    negative = run("FluxKontextMultiReferenceLatentMethod", {"CONDITIONING": negative},
                   reference_latents_method="index_timestep_zero")[0]
    save_file(vision, os.path.join(a.out, "vision.safetensors"))

    cond_tensors = {"cond": positive[0][0].detach().float().cpu().contiguous()}
    meta = {}
    for k, v in positive[0][1].items():
        if torch.is_tensor(v):
            cond_tensors[k] = v.detach().float().cpu().contiguous()
        elif isinstance(v, (list, tuple)) and v and all(torch.is_tensor(x) for x in v):
            for j, x in enumerate(v):
                cond_tensors[f"{k}.{j}"] = x.detach().float().cpu().contiguous()
        else:
            meta[k] = repr(v)[:200]
    save_file(cond_tensors, os.path.join(a.out, "cond.safetensors"))

    # Every model call: input, sigma, denoised (chained with any existing wrapper).
    steps = {}
    calls = [0]
    opts = model.model_options
    prev = opts.get("model_function_wrapper")

    def wrapper(apply_model, args):
        out = prev(apply_model, args) if prev else apply_model(args["input"], args["timestep"], **args["c"])
        i = calls[0]
        steps[f"x_{i}"] = args["input"].detach().float().cpu().contiguous()
        steps[f"sigma_{i}"] = args["timestep"].detach().float().cpu().contiguous()
        steps[f"denoised_{i}"] = out.detach().float().cpu().contiguous()
        calls[0] += 1
        return out

    model = model.clone()
    model.set_model_unet_function_wrapper(wrapper)

    import comfy.sample
    w, h = (int(v) for v in a.size.split("x"))
    latent = run("EmptyLatentImage", width=w, height=h, batch_size=1)[0]
    noise = comfy.sample.prepare_noise(latent["samples"], a.seed)
    steps["noise"] = noise.float().contiguous()
    t1 = time.time()
    out = nodes.common_ksampler(model, a.seed, a.steps, 1.0, "euler", "simple", positive, negative, latent, denoise=1.0)[0]
    sample_s = time.time() - t1
    save_file(steps, os.path.join(a.out, "steps.safetensors"))
    decoded = run("VAEDecode", {"VAE": vae, "LATENT": out})[0]
    Image.fromarray((decoded[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(
        os.path.join(a.out, "result.png"))

    # The Ostris patch's reference K/V (best effort: tensors reachable from the patch objects).
    kv, seen = {}, set()

    def walk(obj, path, depth):
        if len(kv) >= a.max_kv_tensors or depth > 5 or id(obj) in seen:
            return
        seen.add(id(obj))
        if torch.is_tensor(obj):
            if obj.numel() > 1000:
                kv[path] = obj.detach().float().cpu().contiguous()
            return
        items = []
        if isinstance(obj, dict):
            items = list(obj.items())
        elif isinstance(obj, (list, tuple)):
            items = list(enumerate(obj))
        elif hasattr(obj, "__dict__") and not inspect.ismodule(obj):
            items = list(vars(obj).items())
        for k, v in items:
            walk(v, f"{path}.{k}", depth + 1)

    for k, v in opts.items():
        if "cache" in str(k).lower() or "kv" in str(k).lower() or k in ("transformer_options", "patches", "patches_replace"):
            walk(v, f"model_options.{k}", 0)
    for name, v in getattr(model, "attachments", {}).items():
        walk(v, f"attachments.{name}", 0)
    if kv:
        save_file({k: v for k, v in kv.items() if "cache" in k.lower() or "kv" in k.lower() or "ref" in k.lower()} or kv,
                  os.path.join(a.out, "ref_kv.safetensors"))

    sigmas = [float(steps[f"sigma_{i}"].flatten()[0]) for i in range(calls[0])]
    json.dump({
        "prompt": a.prompt, "seed": a.seed, "steps": a.steps, "size": [w, h], "image": os.path.abspath(a.image),
        "unet": a.unet, "clip": a.clip, "vae": a.vae, "lora": a.lora, "lora_strength": a.lora_strength,
        "kv_cache": not a.no_kv_cache, "model_calls": calls[0], "sigmas": sigmas,
        "scaled_size": list(scaled.shape), "cond_meta": meta, "vision_keys": sorted(vision),
        "kv_keys": sorted(kv)[:200], "sample_seconds": sample_s, "total_seconds": time.time() - t0,
        "torch": torch.__version__,
    }, open(os.path.join(a.out, "inputs.json"), "w"), indent=1)
    print(f"done: {calls[0]} model calls, sampling {sample_s:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
