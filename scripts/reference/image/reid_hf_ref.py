"""The transformers (>= 5; ReID trained with 5.5.3 via ai-toolkit 0.10.22) side of the ReID text
conditioning: a Qwen3VLModel with the full vision tower and the first 3 text layers, weights from
ComfyUI's qwen3vl_4b_fp8_scaled.safetensors (BF16 vision, fp8 x weight_scale text, all as f32),
run on the inputs of reid_te.safetensors (reid_te_ref.py). CPU float32.

    python -I reid_hf_ref.py --te qwen3vl_4b_fp8_scaled.safetensors --fixtures <dir>

Writes <dir>/reid_hf.safetensors, for the case c1 (both images):
- `ids` I64 [L]: the expanded sequence (one <|image_pad|> per merged cell), `positions` [3, L]
- `img{i}.embeds`, `img{i}.deepstack{j}`: the vision tower outputs
- `hs.{k}`  [L, 2560]: `hidden_states[k]` (k = 0..3), what the ReID pipeline stacks
- `in.{k}`  [L, 2560]: inputs of text layers 0..2 (DeepStack included, ComfyUI's convention)
"""

import argparse
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLModel

LAYERS = 3
PAD, VS, VE = 151655, 151652, 151653


def patchify(chw, patch=16, merge=2, temporal=2):
    c, h, w = chw.shape
    x = chw.unsqueeze(0).repeat(temporal, 1, 1, 1)
    gh, gw = h // patch, w // patch
    x = x.reshape(1, temporal, c, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(gh * gw, c * temporal * patch * patch), [1, gh, gw]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--te", required=True)
    p.add_argument("--fixtures", required=True)
    a = p.parse_args()
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=151936, hidden_size=2560, intermediate_size=9728,
                         num_hidden_layers=LAYERS, num_attention_heads=32, num_key_value_heads=8,
                         head_dim=128, rms_norm_eps=1e-6, max_position_embeddings=262144,
                         rope_parameters={"rope_type": "default", "rope_theta": 5_000_000.0,
                                          "mrope_section": [24, 20, 20], "mrope_interleaved": True}),
        vision_config=dict(depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16,
                           patch_size=16, temporal_patch_size=2, spatial_merge_size=2,
                           out_hidden_size=2560, num_position_embeddings=2304,
                           deepstack_visual_indexes=[5, 11, 17], hidden_act="gelu_pytorch_tanh"),
        image_token_id=PAD, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    model = Qwen3VLModel(cfg)
    sd = {}
    with safe_open(a.te, "pt") as f:
        keys = set(f.keys())
        for k in keys:
            if k.endswith((".comfy_quant", ".weight_scale")):
                continue
            if k.startswith("model.visual."):
                sd["visual." + k[len("model.visual."):]] = f.get_tensor(k).float()
            elif k.startswith("model.layers."):
                if int(k.split(".")[2]) >= LAYERS:
                    continue
                t = f.get_tensor(k).float()
                scale = k[: -len("weight")] + "weight_scale"
                if k.endswith(".weight") and scale in keys:
                    t = t * f.get_tensor(scale).float()
                sd["language_model." + k[len("model."):]] = t
            elif k in ("model.embed_tokens.weight", "model.norm.weight"):
                sd["language_model." + k[len("model."):]] = f.get_tensor(k).float()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    model = model.float().eval()

    fx = safe_open(os.path.join(a.fixtures, "reid_te.safetensors"), "pt")
    comfy_ids = fx.get_tensor("c1.ids").tolist()
    pixel_values, grids = [], []
    for i in range(2):
        rgb = fx.get_tensor(f"img{i}.rgb").float() / 255.0  # [H, W, 3]
        chw = (rgb.permute(2, 0, 1) - 0.5) / 0.5
        pv, g = patchify(chw)
        pixel_values.append(pv)
        grids.append(g)
    pixel_values = torch.cat(pixel_values)
    grid_thw = torch.tensor(grids)
    ids, img = [], 0
    for t in comfy_ids:
        if t == -1:
            ids += [PAD] * (grids[img][1] * grids[img][2] // 4)
            img += 1
        else:
            ids.append(t)
    input_ids = torch.tensor([ids])
    mm = (input_ids == PAD).int()

    out = {}
    inputs = {}
    for k, layer in enumerate(model.language_model.layers):
        layer.register_forward_pre_hook(
            lambda m, args, kwargs, k=k: inputs.__setitem__(k, (args[0] if args else kwargs["hidden_states"]).detach().clone()),
            with_kwargs=True)
    with torch.inference_mode():
        vis = model.visual(pixel_values, grid_thw=grid_thw, return_dict=True)
        split = [g[1] * g[2] // 4 for g in grids]
        for i, e in enumerate(torch.split(vis.pooler_output, split)):
            out[f"img{i}.embeds"] = e
        for j, ds in enumerate(vis.deepstack_features):
            for i, e in enumerate(torch.split(ds, split)):
                out[f"img{i}.deepstack{j}"] = e
        res = model(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grid_thw,
                    mm_token_type_ids=mm, output_hidden_states=True)
        pos, _ = model.get_rope_index(input_ids, mm_token_type_ids=mm, image_grid_thw=grid_thw)
    for k in range(LAYERS + 1):
        out[f"hs.{k}"] = res.hidden_states[k][0]
    for k in range(LAYERS):
        out[f"in.{k}"] = inputs[k][0]
    out["ids"] = input_ids[0]
    out["positions"] = pos[:, 0]
    out = {k: v.detach().contiguous().clone() for k, v in out.items()}
    import transformers
    save_file(out, os.path.join(a.fixtures, "reid_hf.safetensors"),
              metadata={"transformers": transformers.__version__, "te_file": os.path.basename(a.te)})
    # Where ComfyUI's vision path differs from transformers (both f32 compute).
    rl = lambda x, y: float((x.float() - y.float()).norm() / y.float().norm())
    for i in range(2):
        print(f"img{i} embeds: comfy vs transformers rel L2 {rl(fx.get_tensor(f'img{i}.embeds'), out[f'img{i}.embeds']):.2e}")
    if "img1.vis.pos_embed" in fx.keys() and hasattr(model.visual, "fast_pos_embed_interpolate"):
        with torch.inference_mode():
            hf_pos = model.visual.fast_pos_embed_interpolate(grid_thw[1:])
        print(f"img1 pos_embed: comfy ({fx.metadata().get('pos_embed_dtype')}) vs transformers rel L2 "
              f"{rl(fx.get_tensor('img1.vis.pos_embed'), hf_pos):.2e}")
        with torch.inference_mode():
            pe = model.visual.patch_embed(pixel_values[grid_thw[0].prod():])
        print(f"img1 patch_embed: comfy vs transformers rel L2 {rl(fx.get_tensor('img1.vis.patch_embed'), pe):.2e}")
    print("wrote reid_hf.safetensors", {k: tuple(v.shape) for k, v in out.items() if k.startswith("hs")})


if __name__ == "__main__":
    main()
