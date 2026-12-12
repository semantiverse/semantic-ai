"""Tiny random-weight MOSS-Image DiT fixture from the official class (`MOSSImageTransformer` in
OpenMOSS's `pipeline_moss_image.py`, HF `OpenMOSS-Team/MOSS-Image-Base`):

    python moss_tiny_ref.py <dir with pipeline_moss_image.py> \
        <repo>/crates/semantic-image-local/tests/data/moss_tiny_ref.safetensors

Needs torch, diffusers >= 0.38 and transformers >= 5.3 (the module imports them).

Writes, all CPU:
- the model weights under their official names (no prefix, separate `proj.q/k/v`), rounded to
  bf16 and stored as BF16 (the reference runs in f32 on the rounded values), and the
  `rope.bands` buffer (F32, ignored by loaders);
- `ref.*`: inputs and expected outputs (f32):
  - `ref.x` `[1, 128, 6, 8]`, `ref.context` `[1, 7, 48]`, `ref.sigmas` `[3]`, and
    `ref.v{i}`: the velocity at `sigmas[i]`;
  - the guided pair at `sigmas[1]`: `ref.neg_context` `[1, 4, 48]` and `ref.v_uncond_skip`,
    the negative branch with block 1 skipped (`skip_layers=[1]`);
- `lora1.*`: a kohya LoRA (`diffusion_model.` prefix, rank 4, `alpha` 2, BF16 factors) on every block's
  `proj.{q,k,v,o,ffn_up_gate,ffn_down}` and on `text_embedder.blocks.0.qkv`;
  `lora2.*`: a PEFT LoRA (`transformer.` prefix, rank 2, no alpha) on `layers.2.proj.q` and
  `layers.0.proj.ffn_down`; `ref.v_lora` is the velocity at `sigmas[0]` with both merged into
  the weights at strengths `ref.lora_strengths` (f32 merge, `W + s * alpha / rank * up @ down`).
"""

import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, sys.argv[1])
from pipeline_moss_image import MOSSImageTransformer  # noqa: E402

out = sys.argv[2]
torch.manual_seed(0)

model = MOSSImageTransformer(dim=64, ffn_dim=64, num_heads=2, num_layers=3, text_dim=48,
                             freq_dim=256, latent_channels=128, rope_base=10000.0).eval()

weights = {}
state = {}
for name, p in model.state_dict().items():
    if name == "rope.bands":
        weights[name] = p.clone()
        state[name] = p.clone()
        continue
    if "norm" in name:
        v = 1.0 + 0.3 * torch.randn(p.shape)
    elif name.endswith(".bias"):
        v = 0.1 * torch.randn(p.shape)
    else:
        v = 0.7 * torch.randn(p.shape) / p.shape[1] ** 0.5
    v = v.to(torch.bfloat16)
    weights[name] = v
    state[name] = v.float()
model.load_state_dict(state)


def velocity(m, x, ctx, sigma, skip=None):
    t = torch.tensor([1000.0 * sigma], dtype=torch.float32)
    with torch.no_grad():
        return m(x, t, ctx, skip_layers=skip, return_dict=False)[0].float()


x = torch.randn(1, 128, 6, 8)
context = torch.randn(1, 7, 48)
neg = torch.randn(1, 4, 48)
sigmas = [0.93, 0.5, 0.12]
refs = {
    "ref.x": x,
    "ref.context": context,
    "ref.neg_context": neg,
    "ref.sigmas": torch.tensor(sigmas, dtype=torch.float32),
}
for i, s in enumerate(sigmas):
    refs[f"ref.v{i}"] = velocity(model, x, context, s)
refs["ref.v_uncond_skip"] = velocity(model, x, neg, sigmas[1], skip=[1])

# LoRAs, merged into a copy of the weights for the expected output.
lora = {}
merged = {k: v.clone() for k, v in state.items()}
strengths = [0.8, 1.5]


def add_lora(tag, key, target, rank, alpha, strength, peft):
    w = merged[target + ".weight"]
    # bf16 values, stored as BF16; merged in f32.
    down = (torch.randn(rank, w.shape[1]) / w.shape[1] ** 0.5).bfloat16()
    up = (torch.randn(w.shape[0], rank) / rank ** 0.5).bfloat16()
    if peft:
        lora[f"{tag}.{key}.lora_A.weight"] = down
        lora[f"{tag}.{key}.lora_B.weight"] = up
        scale = strength
    else:
        lora[f"{tag}.{key}.lora_down.weight"] = down
        lora[f"{tag}.{key}.lora_up.weight"] = up
        lora[f"{tag}.{key}.alpha"] = torch.tensor(float(alpha))
        scale = strength * alpha / rank
    merged[target + ".weight"] = w + scale * (up.float() @ down.float())


for i in range(3):
    for p in ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]:
        t = f"layers.{i}.proj.{p}"
        add_lora("lora1", "diffusion_model." + t, t, 4, 2.0, strengths[0], False)
t = "text_embedder.blocks.0.qkv"
add_lora("lora1", "diffusion_model." + t, t, 4, 2.0, strengths[0], False)
for t in ["layers.2.proj.q", "layers.0.proj.ffn_down"]:
    add_lora("lora2", "transformer." + t, t, 2, None, strengths[1], True)
model.load_state_dict(merged)
refs["ref.v_lora"] = velocity(model, x, context, sigmas[0])
refs["ref.lora_strengths"] = torch.tensor(strengths, dtype=torch.float32)

tensors = {**weights, **{k: v.contiguous() for k, v in refs.items()}, **lora}
save_file({k: v.contiguous() for k, v in tensors.items()}, out)
print(f"wrote {len(tensors)} tensors to {out}")
for i in range(3):
    print(f"v{i} rms {refs[f'ref.v{i}'].pow(2).mean().sqrt():.3f}")
print(f"lora change {((refs['ref.v_lora'] - refs['ref.v0']).norm() / refs['ref.v0'].norm()):.3f}")
print(f"skip change {((refs['ref.v_uncond_skip'] - refs['ref.v1']).norm() / refs['ref.v1'].norm()):.3f}")
