# semantic-embed-local

Local multilingual embedding and pairwise reranking using Candle. The default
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
indices, sigmoid scores, and logits, ordered by descending logit with ties
broken by input index. Compare scores only within the same reranker and tune
thresholds separately for each model. Both APIs report token usage after
truncation and the indices of truncated inputs. Use `TruncationPolicy::Error`
to reject inputs that exceed the active context. `info()` reports the effective
embedding limit, and `tokenizer()` can count tokens before truncation.

For services with their own scheduler, tokenize with the loaded model's
`tokenizer()`, group items with `plan_batches`, and call `embed_encoded` or
`logits_encoded` once per planned batch. These methods return results in batch
order. Use `score_encoded` when you only need sigmoid scores. Embedding limits
are in `info()`, and reranker limits are available through `batch_limits()`.
Both default to a 4,096 padded-token budget, which can be set with
`LoadOptions::max_batch_tokens`. A single input above that budget can run alone
within the tokenizer's context limit.

Inference is synchronous. In an async service, run calls on blocking threads
behind a process-wide semaphore to serialize forwards across models. Candle
reads `CANDLE_NUM_THREADS` and `RAYON_NUM_THREADS` when initializing its CPU
pools. Set thread limits in the application before the first tensor operation.

## Fast CPU models

The [model registry](../semantic-embed-core/README.md) lists licenses, dimensions,
and prompts. The fast CPU tier uses 12-layer, 384-hidden BERT-family checkpoints
with XLM-R Unigram tokenizers and a 512-token limit. See the [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small/blob/614241f622f53c4eeff9890bdc4f31cfecc418b3/README.md)
and [mMARCO model card](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/blob/1427fd652930e4ba29e8149678df786c240d8825/README.md).

- `multilingual-e5-small` averages the final states over visible tokens and
  normalizes the vector. The tokenizer pads with ID 1, while the BERT config
  lists ID 0. Inference uses the tokenizer's padding ID, a length-based mask,
  and zero-based absolute positions. The checkpoint has 250,037 word embedding
  rows and the tokenizer has 250,002 entries.
- `mmarco-mMiniLMv2-L12-H384` uses XLM-R positions with padding index 1 and
  classifies the first token with a dense layer, tanh, and a scalar projection.
  The pinned sentence-transformers config defaults to identity on the logit.
  This crate applies sigmoid to map logits to the (0, 1) range. Floating-point
  scores can round to an endpoint.

## Semantic spaces

Use text for both query and document modalities, cosine distance, and normalized
vectors. Keep one model ID and dimension per space.

| Model ID | Dimensions | Query template | Document template |
| --- | --- | --- | --- |
| `arctic-embed-m-v2.0` | 768 default, 256 for a smaller index | `query: {text}` | None |
| `gte-multilingual-base` | 768 default, any integer from 128 to 768 | None | None |
| `multilingual-e5-small` | 384 fixed | `query: {text}` | `passage: {text}` |

Set `dimensions_override` for a non-default dimension and pass that dimension
in `EmbedOptions::dims`. Use `InputType::Raw` when Semantic already applied
the space template. Use `info().max_batch_items` and
`info().max_input_chars` for descriptor limits. The character limit is
advisory. Report actual truncation from the results.

Use `arctic-embed-m-v2.0` for the default embedding space or
`multilingual-e5-small` for higher CPU throughput. For CPU reranking, start with
10–20 candidates using the default `mmarco-mMiniLMv2-L12-H384`. Choose
`gte-multilingual-reranker-base` when ranking quality takes priority over latency.
Pass the query and candidates directly and preserve the returned order when
mapping results to Semantic's indices and scores.

## Benchmarks

See [CPU embedding benchmarks](BENCHMARKS.md) for reproduction commands,
measured throughput, and Semantic CPU reranking guidance.

## Reference parity

Offline tests use `test-util` to write small random checkpoints and exercise
the same loader. The ignored tests download real checkpoints and can be run
in separate processes to keep memory usage low.

```sh
export CARGO_BUILD_JOBS=3
for model in arctic gte reranker e5_small mmarco; do
    nix --extra-experimental-features 'nix-command flakes' develop --command \
        cargo test --offline --quiet --message-format=short --release -p semantic-embed-local \
        "parity_${model}" -- --ignored --nocapture --test-threads=2
done
```

Run `python scripts/embed_parity.py` from the workspace with the Python dependencies
listed in its docstring to regenerate the reference fixtures.
