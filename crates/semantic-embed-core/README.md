# semantic-embed-core

Model metadata and text preparation for local embedding and reranking.

| Registry ID | Role | License | Dimensions | Query prefix | Document prefix | CPU class | Context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `arctic-embed-m-v2.0` | Default embedder | Apache-2.0 | 768 or 256 | `query: ` | None | mGTE | 8,192 |
| `gte-multilingual-base` | Embedder | Apache-2.0 | 128–768 | None | None | mGTE | 8,192 |
| `gte-multilingual-reranker-base` | Higher-quality reranker | Apache-2.0 | Single score | None | None | mGTE | 8,192 |
| `multilingual-e5-small` | Embedder | MIT | 384 fixed | `query: ` | `passage: ` | Fast | 512 |
| `mmarco-mMiniLMv2-L12-H384` | Default reranker | Apache-2.0 | Single score | None | None | Fast | 512 |

All models are multilingual. Each registry ID pins a Hugging Face revision.
Changes to the model's weights, tokenizer, pooling, or prompts require a new ID.

```rust,no_run
use semantic_embed_core::{
    DEFAULT_EMBEDDER, EmbedError, InputType, ModelFiles, ModelSource,
    TextTokenizer, TruncationPolicy, find,
};

fn main() -> Result<(), EmbedError> {
    let spec = find(DEFAULT_EMBEDDER)?;
    let files = ModelFiles::resolve(spec, &ModelSource::Hub)?;
    let tokenizer = TextTokenizer::from_file(&files.tokenizer, spec, spec.default_max_tokens)?;
    let queries = tokenizer.encode(
        &["How does a search index work?"],
        InputType::Query,
        TruncationPolicy::Truncate,
    )?;
    println!("{} tokens, truncated: {}", queries[0].ids.len(), queries[0].truncated);
    Ok(())
}
```

The default `hub` feature reuses the Hugging Face cache and downloads missing
files. It uses `HF_HOME` for the cache root and `HF_TOKEN` or the Hugging Face
CLI login for authentication. Use `ModelSource::Dir` for a directory containing
`config.json`, `tokenizer.json`, and `model.safetensors`. `ModelFiles::cached`
checks availability locally. The `hub` feature can be disabled for local-only use.

Use `InputType::Raw` for text already formatted by the caller. Token counts
include special tokens. Encodings report truncation per item and leave padding
to the caller. `plan_batches` groups indices by descending token length within
a padded-token budget. For reranking, `encode_pairs` keeps pairs that fit intact.
For overflowing pairs it reserves up to a quarter of the limit for the query,
lets the query use any extra space left by a short document, and gives the
document the remaining content budget.

`config::gte::GteConfig` reads the encoder config and exposes normalized RoPE
frequencies through `rope_spec()?.inv_freq()`. Its tensor prefix is a loader
hint. Use the tensor names in the weight file to verify it. Inference callers
use `ModelSpec::validate_dims` before using `truncate_dims`.

`config::EncoderConfig` reads the architecture selected by the registry and
sets the checkpoint context cap. BERT indexes positions from zero. XLM-R uses
the padding index for padding and starts live positions at the next index.
