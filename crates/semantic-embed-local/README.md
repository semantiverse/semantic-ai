# semantic-embed-local

Local multilingual mGTE embedding and pairwise reranking using Candle. The default
`hub` feature downloads the registry's pinned artifacts. Set
`LoadOptions::source` to `ModelSource::Dir` for directories containing
`config.json`, `tokenizer.json`, and `model.safetensors`. For custom model
descriptors, use `from_files`. The `cuda` and `metal` features enable their
respective devices via `device(DeviceKind::Cuda(index))` or
`device(DeviceKind::Metal)`.

```rust
use semantic_embed_local::{
    CrossEncoder, DEFAULT_EMBEDDER, DEFAULT_RERANKER, EmbedError, EmbedOptions,
    InputType, LoadOptions, RerankOptions, TextEmbedder,
};

fn search() -> Result<(), EmbedError> {
    let query = "How do solar panels generate electricity?";
    let documents = ["Solar cells convert sunlight into electricity.", "How to bake bread."];
    let options = LoadOptions::default();
    {
        let embedder = TextEmbedder::load(DEFAULT_EMBEDDER, &options)?;
        let corpus = embedder.embed(&documents, &EmbedOptions {
            input_type: InputType::Document, ..Default::default()
        })?;
        let queries = embedder.embed(&[query], &EmbedOptions {
            input_type: InputType::Query, ..Default::default()
        })?;
        // Store corpus.vectors and retrieve candidates with queries.vectors.
        assert_eq!(corpus.vectors[0].len(), queries.vectors[0].len());
    }
    let reranker = CrossEncoder::load(DEFAULT_RERANKER, &options)?;
    let ranking = reranker.rerank(query, &documents, &RerankOptions {
        top_n: Some(1), ..Default::default()
    })?;
    println!("{:?}", ranking.results);
    Ok(())
}
```

Embedding results preserve input order. Reranking results contain candidate
indices, sigmoid scores, and logits, ordered by descending score with ties
broken by input index. Both APIs report token usage after truncation and the
indices of truncated inputs. Use `TruncationPolicy::Error` to reject inputs
that exceed the active context. `info()` reports the effective embedding
limit, and `tokenizer()` can count tokens before truncation.

For services with their own scheduler, tokenize with the loaded model's
`tokenizer()`, group items with `plan_batches`, and call `embed_encoded` or
`score_encoded` once per planned batch. These methods return results in batch
order. Embedding limits are in `info()`, and reranker limits are available
through `batch_limits()`. Both default to a 4,096 padded-token budget, which
can be set with `LoadOptions::max_batch_tokens`. A single input above that
budget can run alone within the tokenizer's context limit.

Inference is synchronous. In an async service, run calls on blocking threads
behind a process-wide semaphore to serialize forwards across models. Candle
reads `CANDLE_NUM_THREADS` and `RAYON_NUM_THREADS` when initializing its CPU
pools. Set thread limits in the application before the first tensor operation.

## Semantic spaces

Use text for both query and document modalities, cosine distance, and normalized
vectors. Keep one model ID and dimension per space.

| Model ID | Dimensions | Query template | Document template |
| --- | --- | --- | --- |
| `arctic-embed-m-v2.0` | 768 default, 256 for a smaller index | `query: {text}` | None |
| `gte-multilingual-base` | 768 default, any integer from 128 to 768 | None | None |

Set `dimensions_override` for a non-default dimension and pass that dimension
in `EmbedOptions::dims`. Use `InputType::Raw` when Semantic already applied
the space template. Use `info().max_batch_items` and
`info().max_input_chars` for descriptor limits. The character limit is
advisory. Report actual truncation from the results.

Use `gte-multilingual-reranker-base` to rerank retrieved text candidates.
Pass the query and candidates directly, and map each result to its index and
score for Semantic's reranker interface.

## Benchmarks

See [CPU embedding benchmarks](BENCHMARKS.md) for reproduction commands,
measured throughput, and Semantic CPU reranking guidance.

## Reference parity

Offline tests use `test-util` to write small random checkpoints and exercise
the same loader. The ignored tests download real checkpoints and can be run
in separate processes to keep memory usage low.

```sh
for model in arctic gte reranker; do
    CARGO_BUILD_JOBS=3 cargo test -p semantic-embed-local "parity_${model}" -- --ignored --nocapture --test-threads=2
done
```

Run `python scripts/embed_parity.py` from the workspace with the Python dependencies
listed in its docstring to regenerate the reference fixtures.
