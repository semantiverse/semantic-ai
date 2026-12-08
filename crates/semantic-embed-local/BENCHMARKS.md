# CPU embedding benchmarks

`semantic-embed bench` loads one pinned checkpoint from the Hugging Face cache
or `--model-dir`. Timings include tokenization, inference, and result processing
through the public embedding and reranking APIs. The seeded multilingual
corpus has exactly 256 tokens per document, including special tokens.
Reranking used 271 tokens per query/document pair.

Each timed sample records the 1-, 5-, and 15-minute Linux load averages.
The JSON report includes CPU and thread counts, checkpoint load time, and
resident memory (Linux `VmRSS`) immediately after load. JSON includes p50 and
max, with nearest-rank p95 available for at least 20 samples. The text report
labels the tail as max for smaller samples.

## Reproduce the interleaved comparison

Run one model per process, with five adjacent pairs per workload. The
worker order alternates by block. Each Arctic invocation warms up five
queries and one bulk batch, then collects 30 queries and two bulk batches
of 16 documents. Each reranker invocation warms up once per candidate
count and collects two samples per count.

```sh
export CARGO_BUILD_JOBS=3
nix --extra-experimental-features 'nix-command flakes' develop --command \
  cargo build --offline --release -p semantic-embed-cli
bin=target/release/semantic-embed
for block in 1 2 3 4 5; do
  order="4 8"
  if [ $((block % 2)) -eq 0 ]; then order="8 4"; fi
  for model in arctic rerank; do
    for threads in $order; do
      if [ "$model" = arctic ]; then
        "$bin" --threads "$threads" bench --samples 2 --query-samples 30 \
          --batch-tokens 4096 --json > "$model-$threads-$block.json"
      else
        "$bin" --threads "$threads" bench --model gte-multilingual-reranker-base \
          --samples 2 --rerank-candidates 10,20 --json > "$model-$threads-$block.json"
      fi
    done
  done
done
```

Omit `--batch-tokens 4096` to sweep 2,048, 4,096, and 8,192 padded tokens.
Add `--sustained` to measure a 64-document request split within the largest
budget. For the other embedder use `--model gte-multilingual-base --workload bulk`.
The Rust example shares the runner:

```sh
RAYON_NUM_THREADS=8 CANDLE_NUM_THREADS=8 CARGO_BUILD_JOBS=3 \
  nix --extra-experimental-features 'nix-command flakes' develop --command \
  cargo run --offline --release -p semantic-embed-local --features bench \
  --example embed_bench -- arctic-embed-m-v2.0
```

## Shared-VM results

The release runs used a KVM VM exposing eight vCPUs from an AMD Ryzen 9 9950X.
Both `nproc` and `available_parallelism()` reported 8. Latency summaries pool
the timed samples across the five blocks. Loads are the medians of the
corresponding per-sample 1-, 5-, and 15-minute averages. They include the
benchmark's own activity.

| Workload | Samples per setting | 4 workers | 4-worker load | 8 workers | 8-worker load |
| --- | ---: | ---: | --- | ---: | --- |
| Arctic query p50 / p95 (ms) | 150 | 47.71 / 71.14 | 6.68 / 4.47 / 4.86 | 40.42 / 63.55 | 7.03 / 4.70 / 4.93 |
| Arctic bulk at 4,096 tokens, p50 / max (s per 16 docs) | 10 | 4.37 / 4.94 | 6.87 / 4.57 / 4.89 | 3.79 / 4.58 | 7.60 / 4.90 / 5.00 |
| Rerank 10, p50 / max (s) | 10 | 2.83 / 4.51 | 7.50 / 5.12 / 5.07 | 2.51 / 2.78 | 5.94 / 5.49 / 5.19 |
| Rerank 20, p50 / max (s) | 10 | 6.00 / 8.64 | 7.10 / 5.29 / 5.12 | 5.70 / 6.92 | 6.23 / 5.77 / 5.29 |

Observed paired speedups are the four-worker median divided by the
eight-worker median within each block.

| Workload | Paired speedups, in block order |
| --- | --- |
| Arctic query | 1.63×, 1.24×, 1.05×, 0.92×, 0.97× |
| Arctic bulk | 1.15×, 1.25×, 1.13×, 0.98×, 1.23× |
| Rerank 10 | 1.12×, 1.13×, 1.07×, 1.13×, 1.51× |
| Rerank 20 | 0.95×, 1.35×, 1.07×, 1.10×, 1.09× |

Differences within block-to-block noise are inconclusive. The Arctic
query, bulk, and 20-candidate rerank results each reversed direction in
at least one block. The eight-worker setting was faster in every
10-candidate block and had a lower median one-minute load on that
workload. The comparison also changes the worker count and activates the
short-query kernel at eight workers, so it cannot isolate the kernel's
contribution.

## Runtime defaults and CPU budgets

The runtime defaults are 4,096 padded tokens and 64 items per forward.
The CLI defaults to physical cores capped by
`std::thread::available_parallelism()`. These measurements use one
token budget and do not establish an optimum for batch limits.

This VM encoded about 3.7–4.2 Arctic chunks/s at 256 tokens per chunk
(roughly 940–1,080 tokens/s). Chunking and database writes add their own
time. For Semantic's CPU reranker, start with at most 10 candidates when
the request has a several-second budget. The observed median was 2.51–2.83 s
for 10 and 5.70–6.00 s for 20. For tighter budgets, reduce the candidate
count or serve the first-stage ranking. Treat these figures as shared-VM
planning numbers. Measure on the target laptop before setting a latency
budget.
