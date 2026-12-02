"""Reference fixtures for the Krea 2 ReID text conditioning with reference images, from
ComfyUI's own Qwen3-VL path, exactly as the ReID ComfyUI graph builds it
(`TextEncodeKrea2OstrisEdit`, ostris/ComfyUI-Krea2-Ostris-Edit@7756566: "Picture {i}: <|vision_start|>
<|image_pad|><|vision_end|>" markers + prompt, Krea 2 template, `clip.tokenize(..., images=...)`,
`clip.encode_from_tokens_scheduled`). CPU float32.

    python -I reid_te_ref.py --comfy <ComfyUI dir> --te qwen3vl_4b_fp8_scaled.safetensors --out <dir>

Writes <dir>/reid_te.safetensors:
- `img{i}.rgb`        U8 [H, W, 3]: the reference images (synthetic, sides multiples of 32, so the
                       Qwen2-VL resize inside ComfyUI is the identity): img0 384x384, img1 448x320
- `img{i}.embeds`     [n_i, 2560] main merger output; `img{i}.deepstack{j}` [n_i, 2560]
- `c{k}.ids`          I64 [L]: token ids with -1 where ComfyUI inserts image i's embeddings
- `c{k}.cond`         [1, L', 12, 2560]: the conditioning (system prefix trimmed)
  for the cases c0 = [img0], c1 = [img0, img1]; prompts in the metadata.
- `c{k}.layer{0,1}_in` [1, Lfull, 2560]: inputs of text layers 0 and 1 (embeddings with the image
  features; layer-0 output plus DeepStack 0), to check the DeepStack tap convention.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import krea2_ref as kr  # noqa: E402

PROMPT = "a polished portrait of the same person, wearing a red suit, standing in a glass gallery"
CASES = [[0], [0, 1]]


def synthetic(h, w, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    y = torch.linspace(0, 1, h)[:, None, None]
    x = torch.linspace(0, 1, w)[None, :, None]
    base = torch.cat([0.5 + 0.4 * torch.sin(6 * x + 3 * y), 0.5 + 0.4 * torch.cos(5 * y - 2 * x),
                      0.3 + 0.6 * x * y], dim=-1).expand(h, w, 3)
    noise = torch.rand(h, w, 3, generator=g) * 0.2 - 0.1
    return ((base + noise).clamp(0, 1) * 255).round().to(torch.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--te", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.te, a.out = os.path.realpath(a.te), os.path.realpath(a.out)
    os.makedirs(a.out, exist_ok=True)
    kr.setup_comfy(a.comfy, kr.cpu_f32())
    import torch
    import comfy.sd
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE

    clip = comfy.sd.load_clip(ckpt_paths=[a.te], clip_type=comfy.sd.CLIPType.KREA2,
                              model_options={"load_device": torch.device("cpu"),
                                             "offload_device": torch.device("cpu")})
    llama = kr.find_llama(clip.cond_stage_model)
    visual = next(m for _n, m in clip.cond_stage_model.named_modules() if type(m).__name__ == "Qwen3VLVisionModel")
    kr.log("vision dtypes:", sorted({str(p.dtype) for p in visual.parameters()}))

    rgb = [synthetic(384, 384, 1), synthetic(448, 320, 2)]
    tensors = {f"img{i}.rgb": im for i, im in enumerate(rgb)}
    vis_out = []
    visual.register_forward_hook(lambda m, i, o: vis_out.append(o))
    # Vision intermediates of the last image encoded (img1 in the last case).
    vis_mid = {}
    for name, mod in [("patch_embed", visual.patch_embed), ("block0", visual.blocks[0]),
                      ("block5", visual.blocks[5]), ("block23", visual.blocks[23])]:
        mod.register_forward_hook(lambda m, i, o, name=name: vis_mid.__setitem__(name, o.detach().float().clone()))
    orig_pos = visual.fast_pos_embed_interpolate
    def pos_hook(grid):
        out = orig_pos(grid)
        vis_mid["pos_embed"] = out.detach().float().clone()
        vis_mid["pos_embed_dtype"] = str(out.dtype)
        return out
    visual.fast_pos_embed_interpolate = pos_hook
    layer_in = {}
    for li in (0, 1):
        llama.layers[li].register_forward_pre_hook(
            lambda m, args, kwargs, li=li: layer_in.__setitem__(li, (args[0] if args else kwargs["x"]).detach().float().clone()),
            with_kwargs=True)

    meta = {"prompt": PROMPT, "cases": CASES, "te_file": os.path.basename(a.te), **kr.comfy_rev(a.comfy)}
    for k, case in enumerate(CASES):
        images = [(rgb[i].float() / 255.0).unsqueeze(0) for i in case]  # [1, H, W, 3] in [0, 1]
        image_prompt = "".join(f"Picture {j + 1}: <|vision_start|><|image_pad|><|vision_end|>" for j in range(len(case)))
        tokens = clip.tokenize(image_prompt + PROMPT, images=images, llama_template=KREA2_TEMPLATE)
        ids = [int(t[0]) if isinstance(t[0], (int, float)) else -1 for t in tokens["qwen3vl_4b"][0]]
        vis_out.clear()
        t0 = time.time()
        with torch.inference_mode():
            cond = clip.encode_from_tokens_scheduled(tokens)[0][0]
        kr.log(f"c{k}: {len(ids)} ids, cond {tuple(cond.shape)}, {time.time() - t0:.1f}s")
        b, seq, flat = cond.shape
        tensors[f"c{k}.ids"] = torch.tensor(ids, dtype=torch.int64)
        tensors[f"c{k}.cond"] = cond.reshape(b, seq, 12, 2560)
        for li, v in layer_in.items():
            tensors[f"c{k}.layer{li}_in"] = v
        if k == len(CASES) - 1:
            meta["pos_embed_dtype"] = vis_mid.pop("pos_embed_dtype")
            for name, v in vis_mid.items():
                tensors[f"img{case[-1]}.vis.{name}"] = v
            meta["vision_out_dtype"] = str(vis_out[-1][0].dtype)
            for j, (merged, deepstack) in zip(case, vis_out):
                tensors[f"img{j}.embeds"] = merged
                for d, f in enumerate(deepstack):
                    tensors[f"img{j}.deepstack{d}"] = f
    kr.save(os.path.join(a.out, "reid_te.safetensors"), tensors, meta)


if __name__ == "__main__":
    main()
