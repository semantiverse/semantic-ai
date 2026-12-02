"""Writes the tokenizer golden test data:

- qwen2_tokenizer_golden.json: token ids from Hugging Face `tokenizers` for the test prompts.
- qwen2_tokenizer_trimmed.json: a tokenizer.json holding only the merges whose result occurs in
  the test prompts (in their original rank order) and the tokens they use. BPE on any superset
  of the merges it applies gives the same result, so this encodes the prompts exactly like the
  full 7 MB file.

    curl -sSfLO https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/resolve/main/tokenizer.json
    uv run --no-project --with tokenizers==0.22.1 python -I qwen2_tokenizer_golden.py tokenizer.json .
"""

import json
import os
import sys
import unicodedata

from tokenizers import Tokenizer

TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}"
    "<|im_end|>\n<|im_start|>assistant\n"
)

PROMPTS = [
    "a photo of a cat",
    "A majestic lion standing on a rocky cliff at sunset, 4k, ultra-detailed, (cinematic lighting:1.2)",
    "It's a DOG'S life; we'll see what they've done... I'M sure YOU'D agree!",
    "Price: $1,024.50 -- 100% off?!  12:30pm 2024-11-30 0x1F",
    "  leading and trailing spaces   ",
    "tabs\tand\nnew\r\nlines\n\n\nend\n",
    "Café, naïve, Zürich, São Paulo, Ångström, ﬁ ligature, é combining",
    "日本語のテキスト、中文提示词，한국어 프롬프트",
    "emoji 🐱🚀👩‍👩‍👧 and symbols ©®™ → ≥ ∑ «quotes» „Anführung“",
    "Ελληνικά, русский текст, עברית, العربية, हिन्दी",
    "<think>not special</think> <|im_end|> inline <|endoftext|>",
    "code: fn main() { println!(\"hi\"); } // ok\n    indented",
    "",
    " ",
    "a nbsp em space　ideographic",
]


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def trimmed(path, texts):
    with open(path) as f:
        full = json.load(f)
    byte_map = bytes_to_unicode()
    level = [
        "".join(byte_map[b] for b in unicodedata.normalize("NFC", t).encode()) for t in texts
    ]
    vocab = full["model"]["vocab"]
    merges = []
    for m in full["model"]["merges"]:
        a, b = m.split(" ") if isinstance(m, str) else m
        if any(a + b in t for t in level):
            merges.append(f"{a} {b}")
    keep = set(byte_map.values())
    for m in merges:
        a, b = m.split(" ")
        keep.update((a, b, a + b))
    full["model"]["vocab"] = {t: i for t, i in vocab.items() if t in keep}
    full["model"]["merges"] = merges
    return full


# The Krea 2 ReID recipe (krea2-reid pipeline.py `_encode_single_prompt`): prefix + one marker
# per image + prompt, tokenized, then the suffix tokenized separately and appended.
REID_PREFIX = TEMPLATE.split("{}")[0]
REID_SUFFIX = TEMPLATE.split("{}")[1]
REID = [
    ("A casual smartphone photo of a red fox sitting in a snowy forest, natural light", 1),
    ("The same woman, now wearing a red coat, walking through Paris at night.", 3),
    ("", 2),
]


def main():
    tok = Tokenizer.from_file(sys.argv[1])
    out = sys.argv[2]
    cases = []
    for p in PROMPTS:
        cases.append({"text": p, "ids": tok.encode(p, add_special_tokens=False).ids})
        full = TEMPLATE.format(p)
        cases.append({"text": full, "ids": tok.encode(full, add_special_tokens=False).ids})
    reid = []
    for p, n in REID:
        markers = "".join(f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>" for i in range(n))
        head = tok.encode(REID_PREFIX + markers + p, add_special_tokens=False).ids
        ids = head + tok.encode(REID_SUFFIX, add_special_tokens=False).ids
        text = REID_PREFIX + markers + p + REID_SUFFIX
        assert ids == tok.encode(text, add_special_tokens=False).ids
        reid.append({"prompt": p, "images": n, "text": text, "ids": ids})
    with open(os.path.join(out, "qwen2_tokenizer_trimmed.json"), "w") as f:
        texts = [c["text"] for c in cases] + [c["text"] for c in reid]
        json.dump(trimmed(sys.argv[1], texts), f, ensure_ascii=False)
    with open(os.path.join(out, "reid_tokens_golden.json"), "w") as f:
        f.write('{"tokenizer": "Qwen/Qwen3-VL-4B-Instruct tokenizer.json", "cases": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in reid))
        f.write("\n]}\n")
    with open(os.path.join(out, "qwen2_tokenizer_golden.json"), "w") as f:
        f.write('{"tokenizer": "Qwen/Qwen3-VL-4B-Instruct tokenizer.json", "cases": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in cases))
        f.write("\n]}\n")


if __name__ == "__main__":
    main()
