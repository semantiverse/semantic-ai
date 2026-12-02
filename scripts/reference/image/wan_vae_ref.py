"""Reference outputs of the Wan 2.1 VAE decoder, from ComfyUI's `comfy/ldm/wan/vae.py`.

Fixtures for crates/semantic-image-local/tests/wan_vae.rs. Needs torch, einops, safetensors and
numpy, plus a ComfyUI checkout (tested at 77a66bf383752e8de414fded865bbe72d27e7e7f). Only
`comfy/ldm/wan/vae.py` is loaded; the rest of Comfy is stubbed, and the causal 3D convolutions
take the general path (explicit zero frames, full 3D kernel) instead of Comfy's single-frame
shortcut, so the fixtures check the Rust 2D reduction independently.

    python -I wan_vae_ref.py <ComfyUI> tiny <out.safetensors>
    python -I wan_vae_ref.py <ComfyUI> real <qwen_image_vae.safetensors> <out.safetensors>

`tiny` builds a random dim=2 VAE and stores its weights (BF16) next to the inputs and outputs.
`real` decodes fixed random latents with the real weights at 256x256 and 512x512, and encodes
the decoded images again.

Every fixture holds `latent*` (the sampler's latent space, `[1, 16, h, w]`), `raw*` (the
decoder output before `process_output`), `image*` (`clamp((raw + 1) / 2, 0, 1)`) and the
encoder's `enc_latent*` (posterior mean after `process_in`) of `enc_image` (tiny) or `image*`
(real), all f32.
"""

import importlib.util
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
       3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]


class Conv3d(nn.Conv3d):
    """`comfy.ops` Conv3d; `autopad="causal_zero"` is done the long way."""

    def forward(self, x, autopad=None):
        if autopad == "causal_zero" and self._padding > 0:
            pad = torch.zeros_like(x[:, :, :1]).repeat(1, 1, self._padding, 1, 1)
            x = torch.cat([pad, x], 2)
        return super().forward(x)


def attention(q, k, v):
    b, c, h, w = q.shape
    q, k, v = (t.reshape(b, 1, c, -1).transpose(2, 3) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(2, 3).reshape(b, c, h, w)


def load_wan_vae(comfy_root):
    ops = types.SimpleNamespace(Conv2d=nn.Conv2d, Conv3d=Conv3d)
    stubs = {
        "comfy": types.ModuleType("comfy"),
        "comfy.ops": types.ModuleType("comfy.ops"),
        "comfy.ldm": types.ModuleType("comfy.ldm"),
        "comfy.ldm.modules": types.ModuleType("comfy.ldm.modules"),
        "comfy.ldm.modules.diffusionmodules": types.ModuleType("d"),
        "comfy.ldm.modules.diffusionmodules.model": types.ModuleType("m"),
    }
    stubs["comfy.ops"].disable_weight_init = ops
    stubs["comfy"].ops = stubs["comfy.ops"]
    model = stubs["comfy.ldm.modules.diffusionmodules.model"]
    model.vae_attention = lambda: attention
    model.torch_cat_if_needed = lambda xs, dim: torch.cat(
        [x for x in xs if x is not None and x.shape[dim] > 0], dim)
    sys.modules.update(stubs)
    spec = importlib.util.spec_from_file_location("wan_vae", f"{comfy_root}/comfy/ldm/wan/vae.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def decode(vae, latent):
    mean = torch.tensor(MEAN).view(1, 16, 1, 1)
    std = torch.tensor(STD).view(1, 16, 1, 1)
    z = latent * std + mean
    raw = vae.decode(z[:, :, None])[:, :, 0]
    return raw, torch.clamp((raw + 1.0) / 2.0, 0.0, 1.0)


@torch.no_grad()
def encode(vae, image):
    """`VAE.encode` with `vae_encode_crop_pixels`, `process_input` and Wan21 `process_in`."""
    h, w = image.shape[2:]
    image = image[:, :, (h % 8) // 2:(h % 8) // 2 + h // 8 * 8, (w % 8) // 2:(w % 8) // 2 + w // 8 * 8]
    mu = vae.encode(image[:, :, None] * 2.0 - 1.0)[:, :, 0]
    mean = torch.tensor(MEAN).view(1, 16, 1, 1)
    std = torch.tensor(STD).view(1, 16, 1, 1)
    return (mu - mean) / std


@torch.no_grad()
def main():
    comfy_root, mode = sys.argv[1], sys.argv[2]
    wan = load_wan_vae(comfy_root)
    torch.manual_seed(0)
    out = {}
    if mode == "tiny":
        vae = wan.WanVAE(dim=2, z_dim=16, temperal_downsample=[False, True, True]).eval()
        for name, p in vae.named_parameters():
            if name.endswith("gamma"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            else:
                fan_in = p[0].numel() if p.dim() > 1 else 4
                p.copy_(torch.randn_like(p) / fan_in ** 0.5)
            # Stored as BF16 like the real file; the reference uses the rounded values.
            p.copy_(p.to(torch.bfloat16).float())
        sd = {k: v.to(torch.bfloat16).contiguous() for k, v in vae.state_dict().items()}
        out.update(sd)
        latent = torch.randn(1, 16, 6, 5)
        raw, image = decode(vae, latent)
        out.update(latent=latent, raw=raw, image=image)
        # 52x41 is cropped to 48x40.
        enc_image = torch.rand(1, 3, 52, 41)
        out.update(enc_image=enc_image, enc_latent=encode(vae, enc_image))
        save_file(out, sys.argv[3])
    elif mode == "real":
        vae = wan.WanVAE(dim=96, z_dim=16, temperal_downsample=[False, True, True]).eval()
        sd = {k: v.float() for k, v in load_file(sys.argv[3]).items()}
        missing, unexpected = vae.load_state_dict(sd, strict=False)
        assert not [k for k in missing if "time_conv" not in k], missing
        for size in (32, 64):
            latent = torch.randn(1, 16, size, size)
            raw, image = decode(vae, latent)
            px = size * 8
            out.update({f"latent_{px}": latent, f"raw_{px}": raw, f"image_{px}": image})
            # Encode the decoded image back (a natural-looking input).
            out[f"enc_latent_{px}"] = encode(vae, image)
        save_file(out, sys.argv[4])
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
