"""Writes qwen3vl_tiny_ref.safetensors: a tiny random Qwen3-VL (transformers `Qwen3VLModel`,
F16-rounded weights under their HF names `visual.*`, `language_model.*`) and its outputs for
two images of different aspect ratio in one prompt.

    python -I qwen3vl_tiny_ref.py out.safetensors   # torch, transformers >= 5, safetensors

Saved besides the weights:
- `img{i}.pixels` F32 [3, H, W] in [-1, 1] (patch 4, so grids 4x6 and 6x4)
- `img{i}.embeds`, `img{i}.deepstack{j}`: the vision tower's merged / DeepStack features
- `input_ids` I64 [L], `positions` I64 [3, L] (get_rope_index)
- `in.{k}`: the input of text layer k (k = 0..layers; `in.{layers}` = last layer output),
  i.e. Comfy's intermediates, which include the DeepStack additions
- `hs.{k}`: transformers' `hidden_states[k]` (layer outputs before the DeepStack addition)
"""

import sys

import torch
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLModel

VS, VE, PAD = 249, 248, 250
LAYERS = 3


def patchify(chw, patch, merge, temporal=2):
    c, h, w = chw.shape
    x = chw.unsqueeze(0).repeat(temporal, 1, 1, 1)  # [T, C, H, W]
    gh, gw = h // patch, w // patch
    x = x.reshape(1, temporal, c, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(gh * gw, c * temporal * patch * patch), [1, gh, gw]


def main():
    torch.manual_seed(0)
    cfg = Qwen3VLConfig(
        text_config=dict(
            vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=LAYERS,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6,
            rope_parameters={"rope_type": "default", "rope_theta": 5_000_000.0,
                             "mrope_section": [6, 5, 5], "mrope_interleaved": True},
        ),
        vision_config=dict(
            depth=3, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=4,
            temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=64,
            num_position_embeddings=64, deepstack_visual_indexes=[0, 1, 2],
        ),
        image_token_id=PAD, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    model = Qwen3VLModel(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("norm.weight", "norm1.weight", "norm2.weight")) or ".norm." in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "pos_embed" in name:
                p.copy_(0.5 * torch.randn_like(p))
            else:
                p.copy_(0.15 * torch.randn_like(p))
            p.copy_(p.half().float())

    images = [torch.rand(3, 16, 24) * 2 - 1, torch.rand(3, 24, 16) * 2 - 1]
    pv, grids = zip(*(patchify(im, 4, 2) for im in images))
    pixel_values = torch.cat(pv)
    grid_thw = torch.tensor(grids)
    n_tok = [g[1] * g[2] // 4 for g in grids]
    ids = [10, 11, 12, VS] + [PAD] * n_tok[0] + [VE, 13, 14, VS] + [PAD] * n_tok[1] + [VE, 15, 16, 17]
    input_ids = torch.tensor([ids])
    mm = (input_ids == PAD).int()

    out = {}
    with torch.no_grad():
        vis = model.visual(pixel_values, grid_thw=grid_thw, return_dict=True)
        split = [n for n in n_tok]
        for i, e in enumerate(torch.split(vis.pooler_output, split)):
            out[f"img{i}.embeds"] = e.float().contiguous()
        for j, ds in enumerate(vis.deepstack_features):
            for i, e in enumerate(torch.split(ds, split)):
                out[f"img{i}.deepstack{j}"] = e.float().contiguous()

        inputs = {}
        for k, layer in enumerate(model.language_model.layers):
            layer.register_forward_pre_hook(
                lambda m, args, kwargs, k=k: inputs.__setitem__(k, (args[0] if args else kwargs["hidden_states"]).detach().clone()),
                with_kwargs=True,
            )
        last = {}
        model.language_model.layers[-1].register_forward_hook(
            lambda m, a, o: last.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().clone())
        )
        res = model(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grid_thw,
                    mm_token_type_ids=mm, output_hidden_states=True)
        pos, _ = model.get_rope_index(input_ids, mm_token_type_ids=mm, image_grid_thw=grid_thw)

    for k in range(LAYERS):
        out[f"in.{k}"] = inputs[k][0].float().contiguous()
        out[f"hs.{k}"] = res.hidden_states[k][0].float().contiguous()
    # The last layer's output plus nothing (no DeepStack after layer 2 when LAYERS == 3? it is
    # added: DeepStack 2 follows layer 2), so record the layer output and the final input.
    out[f"in.{LAYERS}.pre_ds"] = last["h"][0].float().contiguous()
    out["input_ids"] = input_ids[0].clone()
    out["positions"] = pos[:, 0].clone()
    for i, im in enumerate(images):
        out[f"img{i}.pixels"] = im.contiguous()
    for k, v in model.state_dict().items():
        out[k] = v.half().contiguous()
    save_file(out, sys.argv[1])


if __name__ == "__main__":
    main()
