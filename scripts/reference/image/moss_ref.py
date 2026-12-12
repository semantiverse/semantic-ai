"""MOSS-Image reference fixtures, computed with ComfyUI's own modules (in-process, no server).
Needs a ComfyUI with native MOSS-Image support (PR #17095, v0.46+).

    python moss_ref.py --comfy <ComfyUI dir> --out <dir> tokens
    python moss_ref.py ... cond --te <qwen3.5_9b_int8_convrot.safetensors>
    python moss_ref.py ... dit --dit <moss_image_sft_int8_convrot.safetensors> [--size 512] \
        [--lora <lora.safetensors>]                                  (needs cond.safetensors)
    python moss_ref.py ... vae --vae <flux2-vae_small.safetensors>   (needs dit.safetensors)
    python moss_ref.py ... e2e --dit ... --te ... --vae ... [--size 1024 --steps 25 --cfg 2.5 \
        --sampler er_sde --scheduler simple --skip-layers 22 --skip-end 0.5 --lora ... --seed 0]

`tokens` needs no weights. `cond`, `dit` and `vae` run on the CPU in float32 (the int8 ConvRot
weights stay int8 in ComfyUI and are dequantized per layer; ComfyUI's default int8 path, which
also quantizes the activations (W8A8), is turned off). With a LoRA, ComfyUI patches the
dequantized weight and stores it quantized again. Files:

- `tokens.safetensors`: per prompt `p{i}.ids` (I64, the template included: what the text
  encoder runs on). The prompts are in the `prompts` metadata.
- `cond.safetensors`: per prompt `p{i}.ids` and `p{i}.cond` (`[1, T, 4096]`, the Qwen3.5-9B
  last hidden state after the final norm, ComfyUI `layer="last"`).
- `dit.safetensors`: `x` (`[1, 128, h, w]`, sampler space), `sigmas`, `v{j}` the raw DiT
  output (velocity) for prompt 0 at `sigmas[j]`, `vu` the output for prompt 1 (the negative)
  at `sigmas[0]` with block 22 skipped (SkipLayerGuidanceDiTSimple's patch), and with
  `--lora` the outputs with the LoRA at strength 1: `vl{j}` applied exactly (unmerged, f32
  forward hooks) and `vlc{j}` with ComfyUI's own patching.
- `vae.safetensors`: `z` (`[1, 128, h, w]`, sampler space), `image` (`[1, 3, 16h, 16w]` in
  [0, 1], ComfyUI `VAE.decode`), `enc_in` (an image in [0, 1]) and `enc_out` (`VAE.encode`).

`e2e` runs the whole workflow with ComfyUI's default device and settings and saves the PNG and
timings (for speed comparisons; seeds differ from ours).
"""

import argparse
import json
import os
import sys
import time

PROMPTS = [
    'A wide view of a small corner cafe on a rainy evening, warm light spilling from the window '
    'onto the wet pavement. A chalkboard by the door reads "FRESH BREAD DAILY" in hand-lettered '
    'white chalk. A woman in a yellow raincoat holds a paper cup, shot on a 35mm camera.',
    "",
    "  一只橘猫坐在窗台上 \\(sunlight\\), (cozy:1.2) room\n\nwith a sign: \"OPEN 24H\" 🐈  ",
    '{"summary":{"caption":"A poster"},"items":[{"label":"text","caption":"title","text":"MOSS",'
    '"bbox":[-400,-300,-200,300]}],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}',
]

SKIP_LAYER = 22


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


def comfy_rev():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def save(path, tensors, meta):
    import torch
    from safetensors.torch import save_file
    out = {}
    for k, v in tensors.items():
        v = v.detach().to("cpu")
        if v.is_floating_point():
            v = v.to(torch.float32)
        out[k] = v.contiguous()
    meta = {**meta, "comfy": comfy_rev()}
    save_file(out, path, metadata={k: json.dumps(v) for k, v in meta.items()})
    log("wrote", path)


def token_ids(tokens):
    import torch
    (key, batches), = tokens.items()
    ids = [t[0] for batch in batches for t in batch]
    return torch.tensor(ids, dtype=torch.int64)


def load_te(path):
    import comfy.sd
    import folder_paths
    return comfy.sd.load_clip(ckpt_paths=[path],
                              embedding_directory=folder_paths.get_folder_paths("embeddings"),
                              clip_type=comfy.sd.CLIPType.MOSS_IMAGE)


def full_precision(model):
    """Quantized (int8 ConvRot) layers dequantize their weight and multiply in the compute
    dtype instead of ComfyUI's default W8A8 `_int_mm` (which also quantizes the activations,
    and is very slow on the CPU): the reference is then the checkpoint's weights in f32."""
    n = 0
    for m in model.modules():
        if getattr(m, "quant_format", None) is not None:
            m._full_precision_mm_config = True
            m._full_precision_mm = True
            n += 1
    log(f"{n} quantized layers run in full precision")


def load_dit(path, lora=None):
    import comfy.model_management
    import comfy.sd
    import comfy.utils
    mp = comfy.sd.load_diffusion_model(path)
    full_precision(mp.model)
    if lora:
        mp, _ = comfy.sd.load_lora_for_models(mp, None, comfy.utils.load_torch_file(lora), 1.0, 0)
    comfy.model_management.load_models_gpu([mp])
    return mp


def cmd_tokens(a):
    from comfy.text_encoders.moss_image import MOSSImageTokenizer
    tok = MOSSImageTokenizer()
    out = {}
    for i, p in enumerate(PROMPTS):
        out[f"p{i}.ids"] = token_ids(tok.tokenize_with_weights(p))
        log(repr(p[:40]), len(out[f"p{i}.ids"]))
    save(os.path.join(a.out, "tokens.safetensors"), out, {"prompts": PROMPTS})


def cmd_cond(a):
    clip = load_te(a.te)
    out = {}
    for i, p in enumerate(PROMPTS):
        t = time.time()
        tokens = clip.tokenize(p)
        enc = clip.encode_from_tokens(tokens, return_dict=True)
        out[f"p{i}.ids"] = token_ids(tokens)
        out[f"p{i}.cond"] = enc["cond"].float()
        log(repr(p[:40]), tuple(enc["cond"].shape), f"{time.time() - t:.1f} s")
    save(os.path.join(a.out, "cond.safetensors"), out,
         {"prompts": PROMPTS, "te": os.path.basename(a.te)})


def skip_options(layers):
    """The transformer options of SkipLayerGuidanceDiTSimple's uncond pass."""
    def skip(args, extra):
        return {"img": args["img"]}
    return {"patches_replace": {"dit": {("single_block", i): skip for i in layers}}}


def side_lora(dm, path, strength=1.0):
    """Applies a kohya/PEFT LoRA unmerged, in f32, with forward hooks: `y += s * up(down(x))`
    with `s = strength * alpha / rank`; q/k/v targets of a fused `proj.qkv` add to its row
    slices (as `comfy/lora.py` maps them). An exact reference for the LoRA math, unlike
    ComfyUI's patching of quantized weights (merged, then quantized again)."""
    import re
    import comfy.utils
    sd = comfy.utils.load_torch_file(path)
    pairs = {}
    for k in sd:
        m = re.match(r"^(?:model\.)?(?:diffusion_model\.)?(.*)\.(lora_down|lora_A)\.weight$", k)
        if m:
            base, kind = m.group(1), m.group(2)
            up = k.replace(kind, "lora_up" if kind == "lora_down" else "lora_B")
            alpha = sd.get(k.replace(f".{kind}.weight", ".alpha"))
            pairs[base] = (sd[k].float(), sd[up].float(), alpha)
    modules = dict(dm.named_modules())
    hooks = {}
    for base, (down, up, alpha) in pairs.items():
        rank = down.shape[0]
        scale = strength * (float(alpha) / rank if alpha is not None else 1.0)
        name, sl = base, None
        if name not in modules:
            head, tail = name.rsplit(".", 1)
            if tail in ("q", "k", "v") and head + ".qkv" in modules:
                d = up.shape[0]
                i = "qkv".index(tail)
                name, sl = head + ".qkv", (i * d, (i + 1) * d)
            else:
                log("LoRA target not found:", base)
                continue
        hooks.setdefault(name, []).append((down, up, scale, sl))

    def make(entries):
        def hook(module, inputs, output):
            x = inputs[0].float()
            out = output.float().clone()
            for down, up, scale, sl in entries:
                delta = (x @ down.t()) @ up.t() * scale
                if sl is None:
                    out += delta
                else:
                    out[..., sl[0]:sl[1]] += delta
            return out.to(output.dtype)
        return hook

    for name, entries in hooks.items():
        modules[name].register_forward_hook(make(entries))
    log(f"side-path LoRA on {len(hooks)} linears ({len(pairs)} pairs)")


def cmd_dit(a):
    import torch
    from safetensors.torch import load_file
    cond = load_file(os.path.join(a.out, "cond.safetensors"))
    w, h = parse_size(a.size)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 128, h // 16, w // 16, generator=g)
    sigmas = [0.95, 0.5, 0.1]
    out = {"x": x, "sigmas": torch.tensor(sigmas, dtype=torch.float64)}

    def run(dm, s, ctx, opts=None):
        t = time.time()
        with torch.no_grad():
            v = dm(x, torch.tensor([s]), ctx, transformer_options=opts or {})
        log(f"sigma {s}: {time.time() - t:.1f} s")
        return v

    mp = load_dit(a.dit)
    dm = mp.model.diffusion_model
    for j, s in enumerate(sigmas):
        out[f"v{j}"] = run(dm, s, cond["p0.cond"])
    out["vu"] = run(dm, sigmas[0], cond["p1.cond"], skip_options([SKIP_LAYER]))
    meta = {"size": [w, h], "dit": os.path.basename(a.dit), "skip_layers": [SKIP_LAYER]}
    if a.lora:
        # `vl{j}`: the LoRA applied exactly (unmerged, f32); `vlc{j}`: ComfyUI's own LoRA
        # patching (merged into the dequantized weight and quantized again).
        side_lora(dm, a.lora)
        for j, s in enumerate(sigmas):
            out[f"vl{j}"] = run(dm, s, cond["p0.cond"])
        del mp, dm
        import comfy.model_management
        comfy.model_management.unload_all_models()
        mp = load_dit(a.dit, a.lora)
        dm = mp.model.diffusion_model
        for j, s in enumerate(sigmas):
            out[f"vlc{j}"] = run(dm, s, cond["p0.cond"])
        meta["lora"] = os.path.basename(a.lora)
    save(os.path.join(a.out, "dit.safetensors"), out, meta)


def cmd_vae(a):
    import torch
    import comfy.sd
    import comfy.utils
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae))
    g = torch.Generator().manual_seed(1)
    w, h = parse_size(a.size)
    z = torch.randn(1, 128, h // 16, w // 16, generator=g)
    t = time.time()
    img = vae.decode(z)  # [B, H, W, 3] in [0, 1]
    log(f"decode: {time.time() - t:.1f} s")
    image = img.reshape(1, h, w, 3).permute(0, 3, 1, 2)
    # A smooth test image to encode.
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    enc_in = torch.stack([xx, yy, 0.5 + 0.5 * torch.sin(6.28 * xx * yy)], 0).unsqueeze(0)
    t = time.time()
    enc_out = vae.encode(enc_in.permute(0, 2, 3, 1))
    log(f"encode: {time.time() - t:.1f} s")
    save(os.path.join(a.out, f"vae_{os.path.splitext(os.path.basename(a.vae))[0]}.safetensors"),
         {"z": z, "image": image, "enc_in": enc_in, "enc_out": enc_out},
         {"size": [w, h], "vae": os.path.basename(a.vae)})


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
    import comfy.sd
    import comfy.utils
    w, h = parse_size(a.size)
    t0 = time.time()
    clip = load_te(a.te)
    mp = comfy.sd.load_diffusion_model(a.dit)
    if a.lora:
        mp, _ = comfy.sd.load_lora_for_models(mp, None, comfy.utils.load_torch_file(a.lora), 1.0, 0)
    if a.skip_layers and a.cfg != 1.0:
        from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
        r = SkipLayerGuidanceDiTSimple.execute(mp, 0.0, a.skip_end, double_layers="",
                                               single_layers=a.skip_layers)
        mp = r.result[0] if hasattr(r, "result") else r[0]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae))
    pos = nodes.CLIPTextEncode().encode(clip, a.prompt)[0]
    neg = nodes.CLIPTextEncode().encode(clip, a.negative)[0]
    latent = {"samples": torch.zeros(1, 128, h // 16, w // 16)}
    t1 = time.time()
    samples = nodes.KSampler().sample(mp, a.seed, a.steps, a.cfg, a.sampler, a.scheduler,
                                      pos, neg, latent)[0]
    t2 = time.time()
    img = nodes.VAEDecode().decode(vae, samples)[0]
    t3 = time.time()
    arr = (img[0].detach().cpu().float().numpy() * 255).clip(0, 255).astype(np.uint8)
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
    ap.add_argument("cmd", choices=["tokens", "cond", "dit", "vae", "e2e"])
    ap.add_argument("--te")
    ap.add_argument("--dit")
    ap.add_argument("--vae")
    ap.add_argument("--lora")
    ap.add_argument("--size", default="512")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--sampler", default="er_sde")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--skip-layers", default=str(SKIP_LAYER))
    ap.add_argument("--skip-end", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=PROMPTS[0])
    ap.add_argument("--negative", default="")
    a = ap.parse_args()
    a.out = os.path.realpath(a.out)
    for k in ("te", "dit", "vae", "lora"):
        if getattr(a, k):
            setattr(a, k, os.path.realpath(getattr(a, k)))
    os.makedirs(a.out, exist_ok=True)
    setup_comfy(a.comfy, [] if a.cmd == "e2e" else cpu_f32())
    {"tokens": cmd_tokens, "cond": cmd_cond, "dit": cmd_dit, "vae": cmd_vae,
     "e2e": cmd_e2e}[a.cmd](a)


if __name__ == "__main__":
    main()
