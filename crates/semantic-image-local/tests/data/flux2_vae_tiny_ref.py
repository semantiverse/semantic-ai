"""Tiny random-weight FLUX.2 VAE fixture from diffusers' `AutoencoderKLFlux2` (CPU, f32):

    python -I crates/semantic-image-local/tests/data/flux2_vae_tiny_ref.py \
        crates/semantic-image-local/tests/data/flux2_vae_tiny_ref.safetensors [REAL_LDM_HEADER.json]

Writes:
- `diffusers.*`: the weights (f16) in diffusers key names (like `flux2-vae_small.safetensors`),
  including random BatchNorm running statistics;
- `ldm.*`: the same weights in the ldm/ComfyUI key names (like `flux2-vae.safetensors`),
  renamed with the inverse of diffusers' `convert_ldm_vae_checkpoint`; the script checks that
  diffusers' converter maps them back to exactly the diffusers state dict;
- `ref.latent` `[1, 128, 3, 4]` (sampler space) and `ref.image` `[1, 3, 48, 64]` in [0, 1]:
  the decode exactly as `pipeline_moss_image.py` does it (BN denorm, unpatchify, decode,
  clamp, `VaeImageProcessor.postprocess`);
- `ref.input` `[1, 3, 48, 64]` in [0, 1] and `ref.encoded` `[1, 128, 3, 4]`: the encode as
  diffusers' `Flux2Pipeline._encode_vae_image` does it (posterior mode, patchify, BN
  normalize) of `2 * input - 1`.

With the safetensors header of the real ldm file (as JSON, `{name: {dtype, shape}}`), also
checks that the ldm names follow its layout (block indices replaced by N).
"""

import json
import re
import sys

import torch
from diffusers import AutoencoderKLFlux2
from diffusers.loaders.single_file_utils import (
    DIFFUSERS_TO_LDM_MAPPING,
    convert_ldm_vae_checkpoint,
)
from safetensors.torch import save_file

out = sys.argv[1]
torch.manual_seed(0)

config = dict(
    block_out_channels=[8, 16, 16, 16],
    decoder_block_out_channels=[8, 8, 16, 16],
    layers_per_block=1,
    norm_num_groups=4,
    latent_channels=32,
)
vae = AutoencoderKLFlux2(**config).eval()
with torch.no_grad():
    for name, p in vae.named_parameters():
        fan_in = max(1, p[0].numel()) if p.dim() > 1 else 1
        if name.endswith("weight") and p.dim() > 1:
            p.copy_(torch.randn_like(p) / fan_in**0.5)
        elif "norm" in name and name.endswith("weight"):
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        else:
            p.copy_(0.1 * torch.randn_like(p))
    vae.bn.running_mean.copy_(0.5 * torch.randn(128))
    vae.bn.running_var.copy_(0.5 + torch.rand(128) * 2.0)
    # The weights are stored in f16 (fixture size); the references use the same values.
    for t in list(vae.parameters()) + [vae.bn.running_mean, vae.bn.running_var]:
        t.copy_(t.half().float())
sd = {k: v.contiguous() for k, v in vae.state_dict().items()}


# ---- diffusers -> ldm names: the inverse of `convert_ldm_vae_checkpoint`'s rules ----------
levels = len(vae.config.up_block_types)
attn_parts = {"group_norm": "norm", "to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "proj_out"}
top_level = {d: l for d, l in DIFFUSERS_TO_LDM_MAPPING["vae"].items()}
# ComfyUI's FLUX.2 VAE file keeps the 1x1 quant convs inside the encoder and decoder.
comfy_quant = {"quant_conv": "encoder.quant_conv", "post_quant_conv": "decoder.post_quant_conv"}


def to_ldm(name):
    if name in top_level:
        ldm = top_level[name]
        for src, dst in comfy_quant.items():
            if ldm.startswith(src + "."):
                ldm = dst + ldm[len(src):]
        return ldm
    if name.startswith("bn."):
        return name
    if m := re.match(r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.*)", name):
        rest = m[3].replace("conv_shortcut", "nin_shortcut")
        return f"encoder.down.{m[1]}.block.{m[2]}.{rest}"
    if m := re.match(r"encoder\.down_blocks\.(\d+)\.downsamplers\.0\.(.*)", name):
        return f"encoder.down.{m[1]}.downsample.{m[2]}"
    if m := re.match(r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.*)", name):
        rest = m[3].replace("conv_shortcut", "nin_shortcut")
        return f"decoder.up.{levels - 1 - int(m[1])}.block.{m[2]}.{rest}"
    if m := re.match(r"decoder\.up_blocks\.(\d+)\.upsamplers\.0\.(.*)", name):
        return f"decoder.up.{levels - 1 - int(m[1])}.upsample.{m[2]}"
    if m := re.match(r"(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.*)", name):
        rest = m[3].replace("conv_shortcut", "nin_shortcut")
        return f"{m[1]}.mid.block_{int(m[2]) + 1}.{rest}"
    if m := re.match(r"(encoder|decoder)\.mid_block\.attentions\.0\.(.*)\.(weight|bias)", name):
        return f"{m[1]}.mid.attn_1.{attn_parts[m[2]]}.{m[3]}"
    raise ValueError(f"no ldm name for {name}")


ldm = {}
for name, t in sd.items():
    if name.endswith("num_batches_tracked"):
        continue
    t2 = t
    if ".attentions." in name and name.endswith("weight") and t.dim() == 2:
        t2 = t[:, :, None, None]  # ldm attention projections are 1x1 convs
    ldm[to_ldm(name)] = t2.clone().contiguous()

# Diffusers' converter (which expects the quant convs at the top level) maps the ldm names
# back to exactly the diffusers state dict.
back_in = {k: v for k, v in ldm.items()}
for src, dst in comfy_quant.items():
    for p in ("weight", "bias"):
        back_in[f"{src}.{p}"] = back_in.pop(f"{dst}.{p}")
back = convert_ldm_vae_checkpoint(back_in, dict(vae.config))
expected = {k: v for k, v in sd.items() if not k.startswith("bn.")}
assert set(back) == set(expected), set(back) ^ set(expected)
for k in expected:
    assert torch.equal(back[k], expected[k]), k

if len(sys.argv) > 2:
    real = json.load(open(sys.argv[2]))
    norm = lambda names: {re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", n)) for n in names}
    real_names = norm(n for n in real if n != "__metadata__" and "num_batches" not in n)
    ours = norm(ldm)
    assert ours <= real_names, sorted(ours - real_names)
    print("ldm names match the real header's layout")

# ---- references -------------------------------------------------------------------------
latent = torch.randn(1, 128, 3, 4)
image_in = torch.rand(1, 3, 48, 64)
with torch.no_grad():
    # pipeline_moss_image.py, decode.
    z = latent.to(dtype=vae.dtype)
    bn = vae.bn
    eps = vae.config.batch_norm_eps
    z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    images = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
    image = (images / 2 + 0.5).clamp(0, 1)  # VaeImageProcessor.postprocess (denormalize)

    # Flux2Pipeline._encode_vae_image of the preprocessed image (2 x - 1).
    x = 2.0 * image_in - 1.0
    lat = vae.encode(x).latent_dist.mode()
    bs, ch, hh, ww = lat.shape
    lat = lat.view(bs, ch, hh // 2, 2, ww // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(bs, ch * 4, hh // 2, ww // 2)
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    encoded = (lat - mean) / std

tensors = {f"diffusers.{k}": v.half() for k, v in sd.items() if not k.endswith("num_batches_tracked")}
tensors.update({f"ldm.{k}": v.half() for k, v in ldm.items()})
tensors.update({
    "ref.latent": latent,
    "ref.image": image.contiguous(),
    "ref.input": image_in,
    "ref.encoded": encoded.contiguous(),
})
save_file(tensors, out, metadata={"config": json.dumps(config)})
print(f"wrote {len(tensors)} tensors, image {tuple(image.shape)}, encoded {tuple(encoded.shape)}")
