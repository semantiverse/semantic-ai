"""Tiny random-weight Anima fixture from ComfyUI's own classes (run with ComfyUI's venv):

    cd /Applications/Data/Packages/ComfyUI
    ./venv/bin/python <repo>/crates/semantic-image-local/tests/data/anima_tiny_ref.py \
        <repo>/crates/semantic-image-local/tests/data/anima_tiny_ref.safetensors

Writes the weights of a tiny `MiniTrainDIT` + `LLMAdapter` (ComfyUI key names, prefix
`model.diffusion_model.`) with inputs and expected outputs (`ref.*`): the adapter context
(`Anima.preprocess_text_embeds`) and the DiT output at two sigmas, all f32 on the CPU.
Also writes `anima_tokens_ref.json` next to it: ComfyUI's `AnimaTokenizer` on a few prompts.
"""

import json
import os
import sys

sys.path.insert(0, os.getcwd())
import torch
from safetensors.torch import save_file

import comfy.ops
from comfy.ldm.anima.model import LLMAdapter
from comfy.ldm.cosmos.predict2 import MiniTrainDIT

out = sys.argv[1]
torch.manual_seed(0)
ops = comfy.ops.disable_weight_init

dit = MiniTrainDIT(
    max_img_h=240, max_img_w=240, max_frames=128, in_channels=16, out_channels=16,
    patch_spatial=2, patch_temporal=1, concat_padding_mask=True, model_channels=48,
    num_blocks=2, num_heads=4, mlp_ratio=4.0, crossattn_emb_channels=16,
    pos_emb_cls="rope3d", pos_emb_learnable=True, pos_emb_interpolation="crop",
    min_fps=1, max_fps=30, use_adaln_lora=True, adaln_lora_dim=8,
    rope_h_extrapolation_ratio=4.0, rope_w_extrapolation_ratio=4.0,
    rope_t_extrapolation_ratio=1.0, extra_per_block_abs_pos_emb=False,
    rope_enable_fps_modulation=False, dtype=torch.float32, operations=ops,
)
adapter = LLMAdapter(source_dim=16, target_dim=16, model_dim=16, num_layers=2, num_heads=2,
                     dtype=torch.float32, operations=ops)
adapter.embed = ops.Embedding(64, 16, dtype=torch.float32)

weights = {}
for prefix, module in [("", dit), ("llm_adapter.", adapter)]:
    for name, p in module.state_dict().items():
        if "norm" in name and name.endswith("weight"):
            v = 1.0 + 0.3 * torch.randn(p.shape)
        else:
            v = 0.25 * torch.randn(p.shape)
        weights["model.diffusion_model." + prefix + name] = v
dit.load_state_dict({k[len("model.diffusion_model."):]: v for k, v in weights.items()
                     if not k.startswith("model.diffusion_model.llm_adapter.")}, strict=False)
adapter.load_state_dict({k[len("model.diffusion_model.llm_adapter."):]: v for k, v in weights.items()
                         if k.startswith("model.diffusion_model.llm_adapter.")})
dit.eval()
adapter.eval()

with torch.no_grad():
    source = torch.randn(1, 5, 16)
    ids = torch.tensor([[3, 17, 42, 9, 63, 0, 1]])
    tw = torch.tensor([1.0, 1.0, 1.2, 1.2, 0.8, 1.0, 1.0])
    ctx = adapter(source, ids) * tw.view(1, -1, 1)
    ctx = torch.nn.functional.pad(ctx, (0, 0, 0, 512 - ctx.shape[1]))
    x = torch.randn(1, 16, 8, 12)
    refs = {"ref.source": source, "ref.ids": ids[0].float(), "ref.weights": tw,
            "ref.context": ctx, "ref.x": x}
    for i, sigma in enumerate([0.7, 0.2]):
        v = dit(x.unsqueeze(2), torch.tensor([sigma]), ctx)
        refs[f"ref.v{i}"] = v.squeeze(2)
        refs[f"ref.sigma{i}"] = torch.tensor([sigma])

save_file({**weights, **{k: v.contiguous() for k, v in refs.items()}}, out)
print("wrote", out, len(weights), "weights")

# Tokenizer reference.
from comfy.text_encoders.anima import AnimaTokenizer

import tempfile

# ComfyUI's loaders pass the embeddings directory; an unknown `embedding:name` is then dropped.
tok = AnimaTokenizer(embedding_directory=tempfile.mkdtemp())
prompts = [
    "masterpiece, best quality, score_7, 1girl, solo, smile",
    "a (red:1.3) fox \\(animal\\) in ((deep)) snow,  two  spaces",
    "@artist name, year 2025, newest\nsecond line embedding:foo bar",
    "",
    "Ünïcödé ｆｕｌｌｗｉｄｔｈ 日本語 café",
]
cases = []
for p in prompts:
    t = tok.tokenize_with_weights(p)
    cases.append({
        "prompt": p,
        "qwen": [int(a[0]) for a in t["qwen3_06b"][0]],
        "t5": [int(a[0]) for a in t["t5xxl"][0]],
        "t5_weights": [float(a[1]) for a in t["t5xxl"][0]],
    })
path = os.path.join(os.path.dirname(out), "anima_tokens_ref.json")
with open(path, "w") as f:
    json.dump(cases, f, indent=1, ensure_ascii=False)
print("wrote", path)
