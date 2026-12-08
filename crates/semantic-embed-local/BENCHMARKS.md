# CPU embedding benchmarks

`semantic-embed bench` loads one pinned checkpoint from the Hugging Face cache
or `--model-dir`. It runs the public embedding and reranking APIs, so timings
include tokenization, the forward pass, and normal result processing. It uses
a seeded multilingual corpus trimmed with the model's tokenizer. The bulk
sweep uses exactly 256 tokens per document, including special tokens. With
`--sustained`, the 64-document case is processed in two forwards at the
8,192-token budget.
Reranking uses 256-token documents plus a short query and pair separators.

The JSON output includes warm-run percentiles, every timed sample's Linux
uptime load averages (1, 5 and 15 minutes), CPU and thread counts, checkpoint
load time, and resident memory (Linux `VmRSS`) immediately after load. The median throughput
is calculated from the median elapsed time. The query benchmark warms up five
times and uses 40 timed calls by default. Bulk and reranking warm up once per
case and take three timed calls. With three samples, nearest-rank p95 is
the largest observed time.

## Reproduce

From the repository root with the three pinned models in the cache:

```sh
export CARGO_BUILD_JOBS=3
nix --extra-experimental-features 'nix-command flakes' develop --command \
  cargo build --offline --release -p semantic-embed-cli
bin=target/release/semantic-embed
for threads in default 4 8; do
  set --
  if [ "$threads" != default ]; then set -- --threads "$threads"; fi
  if [ "$threads" = 8 ]; then
    "$bin" "$@" bench --model arctic-embed-m-v2.0 --sustained --json
  else
    "$bin" "$@" bench --model arctic-embed-m-v2.0 --json
  fi
  "$bin" "$@" bench --model gte-multilingual-base --workload bulk --json
  "$bin" "$@" bench --model gte-multilingual-reranker-base --json
done
```

Add `--sustained` to an embedder run to measure 64 documents. The example uses
the same runner. Set Candle's thread count before inference:

```sh
RAYON_NUM_THREADS=8 CANDLE_NUM_THREADS=8 CARGO_BUILD_JOBS=3 \
  nix --extra-experimental-features 'nix-command flakes' develop --command \
  cargo run --offline --release -p semantic-embed-local --features bench \
  --example embed_bench -- arctic-embed-m-v2.0
```

## Short-query tuning

Two interleaved release runs per implementation and thread setting used
40 samples each after five warm-ups. Values are the medians of the two
run-level percentiles. The Arctic query encoded to 18 tokens. Each binary ran
`semantic-embed --threads <4|8> bench --workload query --json`. The baseline
used Candle for every projection with the same benchmark runner.

| Workers | Candle p50 / p95 (ms) | Direct kernel p50 / p95 (ms) | Start load range (1 / 5 / 15 min) |
| ---: | ---: | ---: | --- |
| 4 | 66.4 / 85.0 | 68.5 / 84.1 | 4.45–4.98 / 6.56–6.74 / 6.02–6.07 |
| 8 | 60.5 / 80.1 | 49.3 / 58.4 | 4.26–4.87 / 6.47–6.53 / 6.00–6.01 |

The retained path uses AVX2/FMA for contiguous f32 projections of at most
24 token rows when the Rayon pool has at least eight workers. It streams the
existing weights in parallel by output channel and reuses each vector load
across a block of input rows. The paired eight-worker measurements improved
p50 by 18% and p95 by 27%. The four-worker measurements motivated keeping
Candle's general projection path at smaller pool sizes.

A second eight-worker comparison after the final release build measured
33.27 / 36.53 ms with Candle and 28.84 / 33.08 ms with the direct kernel
(p50 / p95). Start loads were 4.25–4.66 / 6.84–7.01 / 6.71–6.76.

Storing transposed weights at load was slower. In an earlier interleaved
eight-worker comparison, p50 rose from 106 ms to 144 ms. The two
implementations started at loads of 6.65–7.89 / 7.55–7.84 / 6.23–6.27.
The direct kernel reads checkpoint weights in place with scratch space
proportional to the projection output.

## Shared-VM results

Release build on a KVM VM exposing eight vCPUs from an AMD Ryzen 9 9950X.
Both `nproc` and `available_parallelism()` reported 8 in every run.
The two eight-worker columns are independent runs. Shared-host activity
varied, and the uptime averages include the benchmark's own CPU demand.
Bulk cells show docs/s and tokens/s. Reranking used 271 tokens per pair.

| Workload | 4 workers | 8 workers | Default (8) |
| --- | ---: | ---: | ---: |
| Arctic query (ms, p50 / p95) | 93.36 / 131.69 | 133.87 / 163.98 | 46.02 / 57.90 |
| Arctic bulk, 8 docs / 2,048 tokens | 1.68 / 430 | 3.53 / 903 | 2.80 / 716 |
| Arctic bulk, 16 docs / 4,096 tokens | 1.36 / 348 | 3.58 / 916 | 3.41 / 874 |
| Arctic bulk, 32 docs / 8,192 tokens | 1.73 / 443 | 4.06 / 1040 | 2.89 / 741 |
| mGTE bulk, 8 docs / 2,048 tokens | 1.44 / 369 | 4.26 / 1091 | 3.08 / 787 |
| mGTE bulk, 16 docs / 4,096 tokens | 1.73 / 443 | 3.26 / 836 | 3.77 / 965 |
| mGTE bulk, 32 docs / 8,192 tokens | 1.88 / 481 | 3.81 / 976 | 3.71 / 949 |
| Arctic bulk, 64 docs / 8,192 tokens¹ | — | 3.21 / 822 | — |
| Rerank 10 (s, p50 / p95) | 5.79 / 6.64 | 2.35 / 2.42 | 3.84 / 4.18 |
| Rerank 20 (s, p50 / p95) | 12.22 / 12.66 | 6.27 / 6.67 | 6.59 / 6.75 |
| Rerank 50 (s, p50 / p95) | 28.19 / 36.14 | 18.21 / 19.68 | 15.28 / 16.11 |

¹ The 64-document request used two forwards. Reproduce the explicit
eight-worker run with `--sustained`.

### Load during measurements

Cells contain the median of the per-sample 1-, 5-, and 15-minute uptime
averages. Use `--json` for the individual sample times and load triples.

| Workload | 4 workers | 8 workers | Default (8) |
| --- | ---: | ---: | ---: |
| Arctic query | 7.56 / 6.57 / 6.08 | 6.28 / 6.11 / 6.05 | 3.80 / 5.63 / 5.74 |
| Arctic bulk, 8 docs / 2,048 tokens | 7.02 / 6.49 / 6.06 | 6.23 / 6.11 / 6.05 | 4.29 / 5.70 / 5.76 |
| Arctic bulk, 16 docs / 4,096 tokens | 7.01 / 6.54 / 6.09 | 7.37 / 6.36 / 6.14 | 5.02 / 5.81 / 5.79 |
| Arctic bulk, 32 docs / 8,192 tokens | 7.20 / 6.65 / 6.16 | 8.25 / 6.67 / 6.24 | 5.60 / 5.87 / 5.82 |
| mGTE bulk, 8 docs / 2,048 tokens | 6.14 / 6.48 / 6.13 | 8.25 / 7.23 / 6.50 | 5.64 / 5.86 / 5.82 |
| mGTE bulk, 16 docs / 4,096 tokens | 6.30 / 6.48 / 6.15 | 8.91 / 7.41 / 6.57 | 5.51 / 5.82 / 5.80 |
| mGTE bulk, 32 docs / 8,192 tokens | 5.56 / 6.30 / 6.10 | 9.83 / 7.72 / 6.69 | 5.64 / 5.84 / 5.81 |
| Arctic bulk, 64 docs / 8,192 tokens¹ | — | 8.66 / 7.04 / 6.40 | — |
| Rerank 10 | 5.61 / 6.21 / 6.08 | 9.72 / 7.89 / 6.78 | 5.87 / 5.88 / 5.82 |
| Rerank 20 | 5.44 / 6.12 / 6.06 | 9.53 / 7.93 / 6.81 | 6.73 / 6.08 / 5.89 |
| Rerank 50 | 5.01 / 5.86 / 5.97 | 10.26 / 8.44 / 7.04 | 7.58 / 6.49 / 6.04 |

| Model | Threads | Start load (1 / 5 / 15 min) | Load time (s) | RSS (MiB) |
| --- | ---: | --- | ---: | ---: |
| Arctic | 4 | 7.95 / 6.63 / 6.10 | 1.49 | 1461 |
| Arctic | 8 | 6.42 / 6.13 / 6.06 | 5.62 | 1462 |
| Arctic | 8 (default) | 3.69 / 5.64 / 5.74 | 1.32 | 1462 |
| mGTE | 4 | 6.24 / 6.51 / 6.14 | 1.78 | 1108 |
| mGTE | 8 | 8.71 / 7.31 / 6.52 | 1.08 | 1107 |
| mGTE | 8 (default) | 5.64 / 5.87 / 5.82 | 1.90 | 1108 |
| Reranker | 4 | 6.31 / 6.38 / 6.14 | 2.87 | 1108 |
| Reranker | 8 | 10.00 / 7.89 / 6.76 | 0.92 | 1108 |
| Reranker | 8 (default) | 5.91 / 5.89 / 5.83 | 1.78 | 1108 |

## Defaults and deployment

Keep the runtime's 4,096 padded-token budget and 64-item ceiling. The
4,096-token case fit 16 documents per forward and gave the best throughput
for both models at the default worker count. Explicit eight-worker runs
favored 8,192 for Arctic and 2,048 for mGTE. Doubling the token budget
increased the duration of a forward, which matters while interactive
queries are waiting for bulk work. The 64-item ceiling only constrains
batches of shorter texts at this budget. The 256-token sweep gives no
evidence for a tighter item ceiling.

The CLI chooses the number of physical cores capped by
`std::thread::available_parallelism()`. It selected eight workers on the
VM, and the explicit four-worker runs were slower on this host. Shared
load varied between runs. On a constrained container, the cap lets the
default respect CPU affinity and quota. A release smoke test restricted
to four CPUs selected four workers. Use `--threads` for an explicit override.

For Semantic ingestion, budget around **3–4 model-encoded chunks/s**
(roughly **750–1,000 tokens/s**) with eight workers and 256-token chunks on
this VM. Chunking and database writes add their own time. Arctic's f32
word-table gather moves roughly 0.75 MiB of row data per chunk, so the
throughput work focused on batching and worker count.

For Semantic's CPU reranker, start with **at most 10 candidates** for a
request with a several-second latency budget. If the budget is tighter,
reduce the candidate count further or serve the first-stage ranking.
At the default worker count, 20 candidates took 6.59 s and 50 took 15.28 s
at the median. Reserve those wider passes for asynchronous work.

### Ryzen 7 7840HS estimate

For the 8-core/16-thread laptop, start with eight physical-core workers.
A planning estimate for an otherwise idle machine is **3–6 chunks/s**
(**0.8–1.5k tokens/s**), **35–65 ms Arctic query p50**, and **2.5–4 s to
rerank 10** or **4–7 s to rerank 20**. These ranges extrapolate the VM's
eight-worker measurements with up to roughly 1.5× higher throughput as
contention falls and allow for differences in laptop memory bandwidth
and sustained CPU power. The laptop itself was unavailable for testing.

## Checkpoint parity

At eight workers, minimum cosine against the reference was 0.99996719 for
Arctic and 0.99996701 for mGTE. The reranker reproduced the reference order
with maximum absolute score delta 0.00000030. The three checkpoints were
tested in separate processes.
