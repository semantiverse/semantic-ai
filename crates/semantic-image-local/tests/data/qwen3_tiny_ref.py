"""Writes qwen3_tiny_ref.safetensors: a tiny random Qwen3 text model (Hugging Face names, F16
weights) with the hidden states `transformers`' Qwen3Model computes for fixed token ids.

    python -I qwen3_tiny_ref.py out.safetensors   # needs torch, transformers >= 4.51, safetensors

Saved: the model's tensors under `model.` (as ComfyUI names them), `input_ids` (I64 [L]) and
`hidden.{k}` (F32 [L, hidden]) for k = 0..num_layers, where hidden.{num_layers} is the output of
the last layer *before* the final norm (Krea 2 taps are pre-norm).
"""

import sys

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3Model

LAYERS = 3


def main():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        rope_theta=5_000_000.0,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        attention_bias=False,
    )
    model = Qwen3Model(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))
            # Round to f16 so the stored weights are exactly what was run.
            p.copy_(p.half().float())

    ids = torch.tensor([[(i * 37 + 11) % 128 for i in range(40)]])
    last = {}
    model.layers[-1].register_forward_hook(
        lambda m, i, o: last.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach())
    )
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)
    tensors = {f"model.{k}": v.half().contiguous() for k, v in model.state_dict().items()}
    tensors["input_ids"] = ids[0].clone()
    for k in range(LAYERS):
        tensors[f"hidden.{k}"] = out.hidden_states[k][0].float().contiguous()
    tensors[f"hidden.{LAYERS}"] = last["h"][0].float().contiguous()
    save_file(tensors, sys.argv[1])


if __name__ == "__main__":
    main()
