#!/usr/bin/env python3
"""Regenerate embedding and reranking fixtures with torch 2.10.0+cpu and transformers 4.51.3."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    PreTrainedTokenizerFast,
)

MODELS = {
    "arctic-embed-m-v2.0": (
        "Snowflake/snowflake-arctic-embed-m-v2.0",
        "95c2741480856aa9666782eb4afe11959938017f",
    ),
    "gte-multilingual-base": (
        "Alibaba-NLP/gte-multilingual-base",
        "6dde5e2ebcac02a5459a3cf310346901fa1dc8ff",
    ),
    "gte-multilingual-reranker-base": (
        "Alibaba-NLP/gte-multilingual-reranker-base",
        "9ba3cad4568fc0c9299265c963d1eb11df23840d",
    ),
    "multilingual-e5-small": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    ),
    "mmarco-mMiniLMv2-L12-H384": (
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "1427fd652930e4ba29e8149678df786c240d8825",
    ),
}
CODE_REVISION = "40ced75c3017eb27626c9d4ea981bde21a2662f4"
RETRIEVAL = [
    "How do solar panels generate electricity?",
    "Solar cells convert sunlight into electrical energy.",
    "Wie erzeugen Solarmodule Strom?",
    "太阳能电池将光能转化为电能。",
    "تحول الخلايا الشمسية ضوء الشمس إلى كهرباء.",
    "猫" * 2000,
]
QUERY = RETRIEVAL[0]
DOCUMENTS = [
    "Good insulation reduces the energy needed to heat a house.",
    RETRIEVAL[3],
    "Photovoltaic cells produce a current when illuminated by sunlight.",
    "The first step in baking a loaf is mixing the flour with water.",
]


@torch.inference_mode()
def generate(model_id):
    repo, revision = MODELS[model_id]
    arctic = model_id.startswith("arctic")
    e5 = model_id == "multilingual-e5-small"
    mmarco = model_id == "mmarco-mMiniLMv2-L12-H384"
    reranker = "reranker" in model_id or mmarco
    config_path = hf_hub_download(repo, "config.json", revision=revision)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(repo, "tokenizer.json", revision=revision),
        pad_token="<pad>",
    )
    kwargs = dict(revision=revision, trust_remote_code=not (e5 or mmarco))
    if arctic or e5 or mmarco:
        config = AutoConfig.from_pretrained(repo, **kwargs)
    else:
        # The pinned checkpoints store the native linear parameters. The original
        # Alibaba implementation expresses the same frequencies as fixed NTK RoPE.
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        config_type = get_class_from_dynamic_module(
            "Alibaba-NLP/new-impl--configuration.NewConfig",
            repo,
            code_revision=CODE_REVISION,
        )
        values = json.loads(Path(config_path).read_text())
        del values["rope_parameters"]
        config = config_type(**values, rope_theta=20000, rope_scaling={"type": "ntk", "factor": 8})
        config.auto_map = {
            "AutoModel": "Alibaba-NLP/new-impl--modeling.NewModel",
            "AutoModelForSequenceClassification": (
                "Alibaba-NLP/new-impl--modeling.NewForSequenceClassification"
            ),
        }
        kwargs["code_revision"] = CODE_REVISION

    if not (e5 or mmarco):
        config.unpad_inputs = False
        config.use_memory_efficient_attention = False
    cls = AutoModelForSequenceClassification if reranker else AutoModel
    if not reranker:
        kwargs["add_pooling_layer"] = False
    model, loading = cls.from_pretrained(
        repo, config=config, torch_dtype=torch.float32, output_loading_info=True, **kwargs
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise RuntimeError(f"Incomplete reference checkpoint: {loading}")
    model.eval()
    if reranker:
        documents = DOCUMENTS
        limits = {}
        if mmarco:
            documents = DOCUMENTS + ["Le pain est fait de farine et d'eau. " * 120]
            limits = dict(truncation="only_second", max_length=512)
        pairs = tokenizer([QUERY] * len(documents), documents, padding=True,
                          return_tensors="pt", **limits)
        logits = model(input_ids=pairs.input_ids, attention_mask=pairs.attention_mask).logits.flatten()
        # mMARCO's repository sets Identity as the default CrossEncoder activation.
        # Apply sigmoid explicitly to compare the Rust API's scores.
        return dict(query=QUERY, documents=documents, logits=logits.tolist(),
                    scores=logits.sigmoid().tolist())

    if e5:
        roles = ["query" if i in (0, 2) else "document" for i in range(len(RETRIEVAL))]
        prompted = [
            ("query: " if role == "query" else "passage: ") + text
            for role, text in zip(roles, RETRIEVAL)
        ]
        inputs = tokenizer(prompted, padding=True, truncation=True, max_length=512,
                           return_tensors="pt")
        hidden = model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
        mask = inputs.attention_mask.bool().unsqueeze(-1)
        pooled = hidden.last_hidden_state.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
        vectors = torch.nn.functional.normalize(pooled)
        return dict(embeddings=[
            dict(text=text, role=role, vector=[round(x, 6) for x in vector.tolist()])
            for text, role, vector in zip(RETRIEVAL, roles, vectors)
        ])

    embeddings = []
    for index, text in enumerate(RETRIEVAL):
        role = "query" if arctic and index in (0, 2) else "document"
        inputs = tokenizer(
            "query: " + text if role == "query" else text,
            truncation=True, max_length=2048, return_tensors="pt",
        )
        hidden = model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
        vector = torch.nn.functional.normalize(hidden.last_hidden_state[:, 0]).squeeze(0)
        embeddings.append(dict(text=text, role=role, vector=[round(x, 3) for x in vector.tolist()]))
    return dict(embeddings=embeddings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(__file__).resolve().parents[1] / "crates/semantic-embed-local/tests/data/parity"
    output.mkdir(parents=True, exist_ok=True)
    for model_id in (args.model,) if args.model else MODELS:
        print(f"Generating {model_id}", flush=True)
        fixture = generate(model_id)
        (output / f"{model_id}.json").write_text(
            json.dumps(fixture, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
