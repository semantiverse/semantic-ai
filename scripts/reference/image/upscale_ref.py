#!/usr/bin/env python3
"""Reference fixtures for the upscalers (`crates/semantic-image-local/src/upscale.rs`).

The networks are loaded by spandrel, the library ComfyUI uses for upscale models, from state
dicts with the official Real-ESRGAN key names (basicsr `RRDBNet`, `SRVGGNetCompact`), so the
fixture checks our reading of the official checkpoints, not a re-implementation.

    # tiny random networks (no downloads, a few hundred KB): the fixture of the unit test
    python upscale_ref.py tiny crates/semantic-image-local/tests/data/upscale_tiny.safetensors

    # a real checkpoint on an image (f32, CPU): input and raw model output
    python upscale_ref.py real RealESRGAN_x2plus.safetensors photo.png out.safetensors

Run it with ComfyUI's venv (torch + spandrel), e.g. on the Mac:
    /Applications/Data/Packages/ComfyUI/venv/bin/python -I upscale_ref.py tiny out.safetensors

Fixture layout (all f32): `<case>.w.<official key>` the weights, `<case>.x` the input
`[1, 3, H, W]` in [0, 1], `<case>.y` the raw (unclamped) network output.
"""

import json
import sys

import torch
from safetensors.torch import load_file, save_file
from spandrel import ModelLoader


def rrdb_state(scale, blocks, nf, gc, gen):
    sd = {}

    def conv(name, o, i):
        std = (1.0 / (9 * i)) ** 0.5
        sd[f"{name}.weight"] = torch.randn(o, i, 3, 3, generator=gen) * std
        sd[f"{name}.bias"] = torch.randn(o, generator=gen) * 0.05

    u = 4 // scale
    conv("conv_first", nf, 3 * u * u)
    for b in range(blocks):
        for r in (1, 2, 3):
            for k in range(1, 6):
                conv(f"body.{b}.rdb{r}.conv{k}", nf if k == 5 else gc, nf + (k - 1) * gc)
    for n in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
        conv(n, nf, nf)
    conv("conv_last", 3, nf)
    return sd


def compact_state(scale, convs, nf, gen):
    sd = {}

    def conv(idx, o, i):
        std = (1.0 / (9 * i)) ** 0.5
        sd[f"body.{idx}.weight"] = torch.randn(o, i, 3, 3, generator=gen) * std
        sd[f"body.{idx}.bias"] = torch.randn(o, generator=gen) * 0.05

    conv(0, nf, 3)
    for i in range(convs):
        conv(2 + 2 * i, nf, nf)
    conv(2 + 2 * convs, 3 * scale * scale, nf)
    for i in range(convs + 1):
        sd[f"body.{2 * i + 1}.weight"] = torch.randn(nf, generator=gen) * 0.1 + 0.25
    return sd


def run(sd, x):
    desc = ModelLoader(device="cpu").load_from_state_dict(dict(sd))
    model = desc.model.float().eval()
    with torch.no_grad():
        return model(x), desc


def tiny(out):
    gen = torch.Generator().manual_seed(1234)
    cases = {
        # spandrel fixes the growth channels at 32 (as in every released ESRGAN model).
        "rrdb_x4": (rrdb_state(4, 1, 8, 32, gen), (20, 24)),
        "rrdb_x2": (rrdb_state(2, 1, 8, 32, gen), (24, 20)),
        "compact_x4": (compact_state(4, 4, 16, gen), (18, 22)),
    }
    tensors, meta = {}, {}
    for name, (sd, (h, w)) in cases.items():
        x = torch.rand(1, 3, h, w, generator=gen)
        y, desc = run(sd, x)
        meta[name] = {"arch": desc.architecture.name, "scale": desc.scale}
        for k, v in sd.items():
            tensors[f"{name}.w.{k}"] = v.contiguous()
        tensors[f"{name}.x"] = x
        tensors[f"{name}.y"] = y.contiguous()
        print(name, desc.architecture.name, "scale", desc.scale, tuple(y.shape))
    save_file(tensors, out, metadata={"cases": json.dumps(meta), "torch": torch.__version__})


def real(weights, image, out):
    from PIL import Image
    import numpy as np

    sd = load_file(weights) if weights.endswith(".safetensors") else torch.load(weights, map_location="cpu")
    for key in ("params_ema", "params"):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
    img = np.asarray(Image.open(image).convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).contiguous()
    y, desc = run(sd, x)
    print(desc.architecture.name, "scale", desc.scale, tuple(y.shape))
    save_file({"x": x, "y": y.contiguous()}, out, metadata={"arch": desc.architecture.name})


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "tiny" and len(sys.argv) == 3:
        tiny(sys.argv[2])
    elif mode == "real" and len(sys.argv) == 5:
        real(*sys.argv[2:])
    else:
        sys.exit(__doc__)
