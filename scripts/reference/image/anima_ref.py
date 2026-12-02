"""Anima reference fixtures, computed with ComfyUI's own modules (in-process, no server).

    python anima_ref.py --comfy <ComfyUI dir> --out <dir> cond --te <qwen_3_06b_base.safetensors> --dit <anima.safetensors>
    python anima_ref.py ... dit --dit <anima.safetensors> [--size 512]     (needs cond.safetensors in --out)
    python anima_ref.py ... e2e --dit ... --te ... --vae <qwen_image_vae.safetensors> \
        [--size 832x1216 --steps 28 --cfg 5 --sampler er_sde --scheduler beta --negative "..."]

`cond` and `dit` run on the CPU in float32. `cond.safetensors`: per prompt `p{i}.qwen` (the
Qwen3-0.6B last hidden state, `[1, L, 1024]`), `p{i}.t5_ids` (I64), `p{i}.t5_weights`,
`p{i}.context` (`Anima.preprocess_text_embeds`: the LLM adapter output times the weights,
padded to 512). `dit.safetensors`: `x` (`[1, 16, h, w]` model space), `sigmas`, and `v{j}` the
raw DiT output (velocity) for prompt 0 at `sigmas[j]`. `e2e` runs the whole workflow with
ComfyUI's default device and settings and saves the PNG and timings (for speed comparisons;
seeds differ from ours).
"""

import argparse
import json
import os
import sys
import time

PROMPTS = [
    "masterpiece, best quality, score_7, safe, 1girl, solo, long hair, red eyes, school uniform, "
    "cherry blossoms, smile, looking at viewer",
    "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts",
    "a (red fox:1.3) sitting in ((deep)) snow, @artist name, \\(series\\)",
]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def setup_comfy(comfy_dir, comfy_args):
    comfy_dir = os.path.realpath(comfy_dir)
    sys.path.insert(0, comfy_dir)
    os.chdir(comfy_dir)
    import comfy.options
    comfy.options.enable_args_parsing()
    argv, sys.argv = sys.argv, [os.path.join(comfy_dir, "main.py")] + comfy_args
    try:
        import comfy.cli_args  # noqa: F401
    finally:
        sys.argv = argv
    import torch
    torch.manual_seed(0)


def cpu_f32():
    return ["--cpu", "--force-fp32", "--fp32-unet", "--fp32-vae", "--fp32-text-enc",
            "--disable-smart-memory"]


def save(path, tensors, meta):
    import torch
    from safetensors.torch import save_file
    out = {}
    for k, v in tensors.items():
        v = v.detach().to("cpu")
        if v.is_floating_point():
            v = v.to(torch.float32)
        out[k] = v.contiguous()
    save_file(out, path, metadata={k: json.dumps(v) for k, v in meta.items()})
    log("wrote", path)


def load_dit(path):
    import comfy.model_management
    import comfy.sd
    mp = comfy.sd.load_diffusion_model(path)
    comfy.model_management.load_models_gpu([mp])
    return mp


def load_te(path):
    import comfy.sd
    import folder_paths
    return comfy.sd.load_clip(ckpt_paths=[path],
                              embedding_directory=folder_paths.get_folder_paths("embeddings"),
                              clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)


def cmd_cond(a):
    import torch
    clip = load_te(a.te)
    mp = load_dit(a.dit)
    dm = mp.model.diffusion_model
    out = {}
    for i, p in enumerate(PROMPTS):
        tokens = clip.tokenize(p)
        enc = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
        qwen = enc["cond"].float()
        ids = enc["t5xxl_ids"]
        w = enc["t5xxl_weights"].float()
        with torch.no_grad():
            ctx = dm.preprocess_text_embeds(qwen, ids.unsqueeze(0).long(),
                                            t5xxl_weights=w.unsqueeze(0).unsqueeze(-1))
        out[f"p{i}.qwen"] = qwen
        out[f"p{i}.t5_ids"] = ids.long()
        out[f"p{i}.t5_weights"] = w
        out[f"p{i}.context"] = ctx
        log(p[:40], tuple(qwen.shape), tuple(ctx.shape))
    save(os.path.join(a.out, "cond.safetensors"), out,
         {"prompts": PROMPTS, "te": os.path.basename(a.te), "dit": os.path.basename(a.dit)})


def cmd_dit(a):
    import torch
    from safetensors.torch import load_file
    cond = load_file(os.path.join(a.out, "cond.safetensors"))
    mp = load_dit(a.dit)
    dm = mp.model.diffusion_model
    w, h = parse_size(a.size)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 16, h // 8, w // 8, generator=g)
    sigmas = [0.95, 0.5, 0.1]
    out = {"x": x, "sigmas": torch.tensor(sigmas, dtype=torch.float64)}
    for j, s in enumerate(sigmas):
        t = time.time()
        with torch.no_grad():
            v = dm(x.unsqueeze(2), torch.tensor([s]), cond["p0.context"])
        out[f"v{j}"] = v.squeeze(2)
        log(f"sigma {s}: {time.time() - t:.1f} s")
    save(os.path.join(a.out, "dit.safetensors"), out,
         {"size": [w, h], "dit": os.path.basename(a.dit)})


def parse_size(s):
    if "x" in s:
        w, h = s.split("x")
        return int(w), int(h)
    return int(s), int(s)


def cmd_e2e(a):
    import numpy as np
    import torch
    from PIL import Image
    import nodes
    w, h = parse_size(a.size)
    t0 = time.time()
    import comfy.sd
    import comfy.utils
    clip = load_te(a.te)
    mp = comfy.sd.load_diffusion_model(a.dit)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae))
    pos = nodes.CLIPTextEncode().encode(clip, a.prompt)[0]
    neg = nodes.CLIPTextEncode().encode(clip, a.negative)[0]
    latent = nodes.EmptyLatentImage().generate(w, h, 1)[0]
    t1 = time.time()
    samples = nodes.KSampler().sample(mp, a.seed, a.steps, a.cfg, a.sampler, a.scheduler,
                                      pos, neg, latent)[0]
    t2 = time.time()
    img = nodes.VAEDecode().decode(vae, samples)[0]
    t3 = time.time()
    arr = (img[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    path = os.path.join(a.out, f"comfy_{w}x{h}_{a.steps}_{a.sampler}_{a.scheduler}.png")
    Image.fromarray(arr).save(path)
    timing = {"load_encode_s": t1 - t0, "sample_s": t2 - t1, "decode_s": t3 - t2,
              "total_s": t3 - t0, "per_step_s": (t2 - t1) / a.steps}
    log(json.dumps(timing))
    with open(path + ".json", "w") as f:
        json.dump({**vars(a), **timing}, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", choices=["cond", "dit", "e2e"])
    ap.add_argument("--te")
    ap.add_argument("--dit")
    ap.add_argument("--vae")
    ap.add_argument("--size", default="512")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--sampler", default="er_sde")
    ap.add_argument("--scheduler", default="beta")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=PROMPTS[0])
    ap.add_argument("--negative", default=PROMPTS[1])
    a = ap.parse_args()
    a.out = os.path.realpath(a.out)
    for k in ("te", "dit", "vae"):
        if getattr(a, k):
            setattr(a, k, os.path.realpath(getattr(a, k)))
    os.makedirs(a.out, exist_ok=True)
    setup_comfy(a.comfy, [] if a.cmd == "e2e" else cpu_f32())
    {"cond": cmd_cond, "dit": cmd_dit, "e2e": cmd_e2e}[a.cmd](a)


if __name__ == "__main__":
    main()
