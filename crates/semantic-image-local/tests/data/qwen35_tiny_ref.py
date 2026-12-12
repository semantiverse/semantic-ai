"""Writes qwen35_tiny_ref.safetensors: a tiny random Qwen3.5 text model (MOSS-Image's text
encoder, ComfyUI names, BF16 weights) with the last hidden state `transformers`'
Qwen3_5TextModel computes for fixed token ids.

    python -I qwen35_tiny_ref.py out.safetensors [tokenizer.json]
    # needs torch, transformers >= 5.25 (qwen3_5), safetensors

The model has 4 layers (3 Gated DeltaNet, then 1 gated full attention), partial RoPE (0.25)
and interleaved mrope as in Qwen3.5-9B, at hidden size 64. The weights are rounded to bf16
before the reference runs (in f32), so the stored weights are exactly what was run.

Saved: the model's tensors under `model.language_model.`, `input_ids` (I64 [L], L = 80 so the
causal conv, the recurrence and a chunk boundary of the chunked delta rule are exercised),
`hidden.{k}` (F32 [L, 64], the output of layer k - 1, for k = 1 and 3) and `last`
(F32 [L, 64], `last_hidden_state`: the final norm's output).

With a tokenizer.json (the real Qwen3.5 one), also writes `moss_tokens_ref.json` next to the
output: the chat template text and the token ids of `transformers`' tokenizer for a few prompts,
as MOSS-Image's pipeline builds them.
"""

import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

LAYERS = 4
LEN = 80
VOCAB = 256

PROMPTS = [
    "a red fox in deep snow, golden hour",
    "",
    "  leading and trailing spaces  ",
    "一只橘猫坐在窗台上，阳光明媚。日本語のテキストも。",
    "emoji 🦊🔥 and accents: café, naïve, Straße",
    "line one\nline two\n\n  indented line\ttab",
    'He said "hello" and \'goodbye\' — 3.14159 × 2 = 6.28',
    '{"title": "Poster", "layout": [{"text": "SALE 50%", "pos": [0.1, 0.2]}]}',
    "<|im_start|>user\nraw template<|im_end|>\n",
]


def main():
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=4,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
        },
    )
    assert cfg.layer_types == ["linear_attention"] * 3 + ["full_attention"], cfg.layer_types
    model = Qwen3_5TextModel(cfg).eval().float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.01, 4.0).log())
            elif name.endswith("dt_bias"):
                p.copy_(1.0 + 0.5 * torch.randn_like(p))
            elif name.endswith("linear_attn.norm.weight"):
                # Plain weight (x̂ · w).
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("norm.weight"):
                # Zero-centred weights (x̂ · (1 + w)).
                p.copy_(0.2 * torch.randn_like(p))
            elif name.endswith("conv1d.weight"):
                p.copy_(0.4 * torch.randn_like(p))
            elif name.endswith("embed_tokens.weight"):
                p.copy_(torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
            # Round to bf16 so the stored weights are exactly what was run.
            p.copy_(p.bfloat16().float())

    ids = torch.tensor([[(i * 37 + 11) % VOCAB for i in range(LEN)]])
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    tensors = {}
    for k, v in model.state_dict().items():
        # A_log and the gated norm weight are F32 in the real files, the rest BF16.
        keep_f32 = k.endswith("A_log") or k.endswith("linear_attn.norm.weight")
        tensors[f"model.language_model.{k}"] = (v if keep_f32 else v.bfloat16()).contiguous()
    tensors["input_ids"] = ids[0].clone()
    # hidden_states[k]: the output of layer k - 1 (k >= 1). Only the first linear attention
    # layer's and the linear stack's outputs are kept, for truncated-stack tests.
    assert len(out.hidden_states) == LAYERS + 1
    for k in (1, 3):
        tensors[f"hidden.{k}"] = out.hidden_states[k][0].float().contiguous()
    tensors["last"] = out.last_hidden_state[0].float().contiguous()
    save_file(tensors, sys.argv[1])

    if len(sys.argv) > 2:
        tokens_ref(sys.argv[2], os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "moss_tokens_ref.json"))


def tokens_ref(tokenizer_json, out):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_json)
    template = os.path.join(os.path.dirname(tokenizer_json), "chat_template.jinja")
    if os.path.exists(template):
        tok.chat_template = open(template).read()
    cases = []
    for p in PROMPTS:
        text = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        cases.append(
            {
                "prompt": p,
                "text": text,
                "ids": tok(text)["input_ids"],
                # The prompt alone, without the template.
                "raw_ids": tok(p)["input_ids"],
            }
        )
    with open(out, "w") as f:
        json.dump(cases, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
