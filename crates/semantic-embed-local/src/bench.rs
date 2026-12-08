//! Cached-checkpoint benchmarks using the public embedding and reranking paths.

use std::{fs, hint::black_box, time::Instant};

use serde::Serialize;

use crate::{
    CrossEncoder, EmbedError, EmbedOptions, InputType, LoadOptions, ModelFiles, ModelKind,
    RerankOptions, TextEmbedder, TextTokenizer, TruncationPolicy, find,
};

const QUERY: &str = "How do urban trees help cool streets during the summer?";
const MAX_SWEEP_TOKENS: usize = 8192;

#[derive(Clone, Copy, Debug, Default)]
pub enum Workload {
    #[default]
    All,
    Bulk,
    Query,
}

#[derive(Clone, Debug)]
pub struct BenchSpec {
    /// Checkpoint and runtime limits. For embedders, the largest sweep budget
    /// replaces the load-time padded-token limit.
    pub load: LoadOptions,
    pub workload: Workload,
    /// Document length including special tokens, counted before pairing.
    pub doc_tokens: usize,
    /// Timed samples per bulk and reranking case.
    pub samples: usize,
    /// Timed single-query samples after warm-up (at least 30).
    pub query_samples: usize,
    /// Padded token budgets for the embedding sweep.
    pub batch_tokens: Vec<usize>,
    /// Include a 64-document request at the largest sweep budget.
    pub sustained: bool,
    pub rerank_candidates: Vec<usize>,
}

impl Default for BenchSpec {
    fn default() -> Self {
        Self {
            load: LoadOptions::default(),
            workload: Workload::All,
            doc_tokens: 256,
            samples: 3,
            query_samples: 40,
            batch_tokens: vec![2048, 4096, 8192],
            sustained: false,
            rerank_candidates: vec![10, 20, 50],
        }
    }
}

#[derive(Debug, Serialize)]
pub struct BenchReport {
    pub model: &'static str,
    pub device: String,
    pub threads: usize,
    pub nproc: Option<usize>,
    pub available_parallelism: Option<usize>,
    pub cpu_model: Option<String>,
    pub load_seconds: f64,
    pub load_average: Option<[f64; 3]>,
    pub resident_kib: Option<u64>,
    pub measurements: Vec<Measurement>,
}

#[derive(Debug, Serialize)]
pub struct Measurement {
    pub workload: &'static str,
    pub items: usize,
    pub max_batch_tokens: usize,
    pub tokens_per_item: usize,
    pub p50_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p95_ms: Option<f64>,
    pub max_ms: f64,
    pub docs_per_second: Option<f64>,
    pub tokens_per_second: Option<f64>,
    pub samples: Vec<Sample>,
}

#[derive(Debug, Serialize)]
pub struct Sample {
    pub milliseconds: f64,
    /// The same 1-, 5-, and 15-minute averages reported by Linux uptime.
    pub load_average: Option<[f64; 3]>,
}

/// Runs one model at a time without downloading artifacts. The caller configures
/// Candle's thread count before initializing inference.
pub fn run(id: &str, bench: &BenchSpec) -> Result<BenchReport, EmbedError> {
    let model = find(id)?;
    if bench.samples == 0
        || bench.query_samples < 30
        || !(8..=512).contains(&bench.doc_tokens)
        || bench.batch_tokens.is_empty()
        || bench
            .batch_tokens
            .iter()
            .any(|&budget| !(bench.doc_tokens..=MAX_SWEEP_TOKENS).contains(&budget))
        || !(1..=64).contains(&bench.load.max_batch_items)
        || !(1..=MAX_SWEEP_TOKENS).contains(&bench.load.max_batch_tokens)
    {
        return Err(EmbedError::InvalidInput(
            "benchmark requires 8–512 doc tokens, 1–64 batch items, budgets up to 8192 tokens, positive samples and at least 30 query samples".into(),
        ));
    }
    if model.kind == ModelKind::Reranker
        && (!matches!(bench.workload, Workload::All)
            || bench.rerank_candidates.is_empty()
            || bench
                .rerank_candidates
                .iter()
                .any(|count| !(1..=50).contains(count)))
    {
        return Err(EmbedError::InvalidInput(
            "select the all workload and 1–50 candidates per reranking case".into(),
        ));
    }
    let files = ModelFiles::cached(model, &bench.load.source)
        .ok_or_else(|| EmbedError::Config(format!("model files for {id} are missing locally")))?;
    let mut report = BenchReport {
        model: model.id,
        device: format!("{:?}", bench.load.device),
        threads: candle_core::utils::get_num_threads(),
        nproc: command_output("nproc", &[]).and_then(|value| value.parse().ok()),
        available_parallelism: std::thread::available_parallelism().ok().map(usize::from),
        cpu_model: proc_field("/proc/cpuinfo", "model name")
            .or_else(|| command_output("sysctl", &["-n", "machdep.cpu.brand_string"])),
        load_seconds: 0.0,
        load_average: load_average(),
        resident_kib: None,
        measurements: Vec::new(),
    };
    let start = Instant::now();
    match model.kind {
        ModelKind::Embedder => {
            let mut load = bench.load.clone();
            // The sweep sets a per-case forward size below this hard cap.
            load.max_batch_tokens = *bench.batch_tokens.iter().max().expect("validated budgets");
            let embedder = TextEmbedder::from_files(model, &files, &load)?;
            report.loaded(start);
            if matches!(bench.workload, Workload::All | Workload::Query) {
                let opts = EmbedOptions {
                    input_type: InputType::Query,
                    truncation: TruncationPolicy::Error,
                    ..EmbedOptions::default()
                };
                let tokens = embedder.tokenizer().count_tokens(QUERY, InputType::Query)?;
                report.measurements.push(measure(
                    "query",
                    1,
                    load.max_batch_tokens,
                    tokens,
                    5,
                    bench.query_samples,
                    || embedder.embed(&[QUERY], &opts),
                )?);
            }
            if matches!(bench.workload, Workload::All | Workload::Bulk) {
                let opts = EmbedOptions {
                    input_type: InputType::Document,
                    truncation: TruncationPolicy::Error,
                    ..EmbedOptions::default()
                };
                let corpus = corpus(embedder.tokenizer(), opts.input_type, bench.doc_tokens, 64)?;
                let docs: Vec<_> = corpus.iter().map(String::as_str).collect();
                for &budget in &bench.batch_tokens {
                    let forward_items = (budget / bench.doc_tokens).min(load.max_batch_items);
                    let items = forward_items.min(docs.len());
                    report.measurements.push(measure(
                        "bulk",
                        items,
                        budget,
                        bench.doc_tokens,
                        1,
                        bench.samples,
                        || embedder.embed(&docs[..items], &opts),
                    )?);
                }
                if bench.sustained {
                    // Compare sustained throughput over 64 inputs within the memory cap.
                    report.measurements.push(measure(
                        "bulk",
                        docs.len(),
                        load.max_batch_tokens,
                        bench.doc_tokens,
                        1,
                        bench.samples,
                        || embedder.embed(&docs, &opts),
                    )?);
                }
            }
        }
        ModelKind::Reranker => {
            let reranker = CrossEncoder::from_files(model, &files, &bench.load)?;
            report.loaded(start);
            let corpus = corpus(
                reranker.tokenizer(),
                InputType::Raw,
                bench.doc_tokens,
                *bench
                    .rerank_candidates
                    .iter()
                    .max()
                    .expect("validated candidates"),
            )?;
            let docs: Vec<_> = corpus.iter().map(String::as_str).collect();
            let tokens =
                reranker
                    .tokenizer()
                    .encode_pairs(QUERY, &docs[..1], TruncationPolicy::Error)?[0]
                    .ids
                    .len();
            for &items in &bench.rerank_candidates {
                report.measurements.push(measure(
                    "rerank",
                    items,
                    bench.load.max_batch_tokens,
                    tokens,
                    1,
                    bench.samples,
                    || {
                        reranker.rerank(
                            QUERY,
                            &docs[..items],
                            &RerankOptions {
                                truncation: TruncationPolicy::Error,
                                ..RerankOptions::default()
                            },
                        )
                    },
                )?);
            }
        }
    }
    Ok(report)
}

impl BenchReport {
    fn loaded(&mut self, start: Instant) {
        self.load_seconds = start.elapsed().as_secs_f64();
        self.resident_kib = proc_field("/proc/self/status", "VmRSS")
            .and_then(|value| value.split_whitespace().next()?.parse().ok());
    }
}

fn measure<T>(
    workload: &'static str,
    items: usize,
    max_batch_tokens: usize,
    tokens_per_item: usize,
    warmup: usize,
    count: usize,
    mut run: impl FnMut() -> Result<T, EmbedError>,
) -> Result<Measurement, EmbedError> {
    for _ in 0..warmup {
        black_box(run()?);
    }
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let load_average = load_average();
        let start = Instant::now();
        black_box(run()?);
        samples.push(Sample {
            milliseconds: start.elapsed().as_secs_f64() * 1000.0,
            load_average,
        });
    }
    let mut times: Vec<_> = samples.iter().map(|sample| sample.milliseconds).collect();
    times.sort_unstable_by(f64::total_cmp);
    let p50_ms = (times[(count - 1) / 2] + times[count / 2]) / 2.0;
    let docs_per_second = (workload == "bulk").then(|| items as f64 * 1000.0 / p50_ms);
    Ok(Measurement {
        workload,
        items,
        max_batch_tokens,
        tokens_per_item,
        p50_ms,
        p95_ms: (count >= 20).then(|| times[count - count / 20 - 1]),
        max_ms: times[count - 1],
        docs_per_second,
        tokens_per_second: docs_per_second.map(|rate| rate * tokens_per_item as f64),
        samples,
    })
}

fn corpus(
    tokenizer: &TextTokenizer,
    input_type: InputType,
    tokens: usize,
    count: usize,
) -> Result<Vec<String>, EmbedError> {
    const PASSAGES: [&str; 6] = [
        "Street trees create shade and lower summer temperatures by releasing moisture.",
        "Die Stadt pflanzt Bäume entlang der Straße, um mehr Schatten zu schaffen.",
        "Los árboles de la ciudad refrescan el aire y protegen a los peatones.",
        "城市树木可以降低地表温度并为行人提供阴凉。",
        "Les parcs et les arbres réduisent la chaleur dans les quartiers résidentiels.",
        "街路樹は夏の日差しを遮り、歩道の温度を下げます。",
    ];
    let overhead = tokenizer.count_tokens("", input_type)?;
    let target = tokens.checked_sub(overhead).ok_or_else(|| {
        EmbedError::InvalidInput("document token target is too small for the model's prompt".into())
    })?;
    let lengths = PASSAGES
        .iter()
        .map(|passage| {
            tokenizer
                .count_tokens(passage, input_type)
                .map(|size| size.saturating_sub(overhead).max(1))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut seed = 42u64;
    (0..count)
        .map(|_| {
            let mut text = String::new();
            let mut estimated = 0;
            while estimated < target {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let index = (seed >> 32) as usize % PASSAGES.len();
                text.push_str(PASSAGES[index]);
                text.push(' ');
                estimated += lengths[index];
            }
            // Search word boundaries, then verify the exact count with the model tokenizer.
            let boundaries: Vec<_> = std::iter::once(0)
                .chain(text.match_indices(' ').map(|(index, _)| index))
                .collect();
            let (mut low, mut high) = (0, boundaries.len());
            while low + 1 < high {
                let middle = (low + high) / 2;
                if tokenizer.count_tokens(&text[..boundaries[middle]], input_type)? <= tokens {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            text.truncate(boundaries[low]);
            // "tree" fills the gap one token at a time in the supported tokenizers.
            let missing = tokens - tokenizer.count_tokens(&text, input_type)?;
            text.push_str(&" tree".repeat(missing));
            if tokenizer.count_tokens(&text, input_type)? != tokens {
                return Err(EmbedError::Config(
                    "could not trim benchmark corpus to exact token length".into(),
                ));
            }
            Ok(text)
        })
        .collect()
}

fn proc_field(path: &str, key: &str) -> Option<String> {
    fs::read_to_string(path).ok()?.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        (field.trim() == key).then(|| value.trim().to_owned())
    })
}

fn load_average() -> Option<[f64; 3]> {
    let raw = fs::read_to_string("/proc/loadavg").ok()?;
    let mut fields = raw.split_whitespace();
    Some([
        fields.next()?.parse().ok()?,
        fields.next()?.parse().ok()?,
        fields.next()?.parse().ok()?,
    ])
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}
