use std::path::Path;

use clap::ValueEnum;
use semantic_embed_local::{
    DEFAULT_EMBEDDER, DeviceKind, LoadOptions,
    bench::{self, BenchSpec, Workload},
    device,
};

#[derive(clap::Args)]
pub(crate) struct Args {
    #[arg(long, default_value = DEFAULT_EMBEDDER)]
    model: String,
    /// For embedding models, choose the workload to run.
    #[arg(long, value_enum, default_value = "all")]
    workload: Selection,
    #[arg(long, default_value_t = 256)]
    doc_tokens: usize,
    #[arg(long, default_value_t = 3)]
    samples: usize,
    #[arg(long, default_value_t = 40)]
    query_samples: usize,
    /// Padded token budgets for the bulk sweep.
    #[arg(long, value_delimiter = ',', default_value = "2048,4096,8192")]
    batch_tokens: Vec<usize>,
    /// Also measure a 64-document request split within the largest token budget.
    #[arg(long)]
    sustained: bool,
    /// Padded token budget for reranking. Defaults to the runtime budget.
    #[arg(long)]
    rerank_batch_tokens: Option<usize>,
    /// Candidate counts for the reranker sweep.
    #[arg(long, value_delimiter = ',', default_value = "10,20,50")]
    rerank_candidates: Vec<usize>,
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Selection {
    All,
    Bulk,
    Query,
}

pub(crate) fn run(
    args: Args,
    model_dir: Option<&Path>,
    kind: DeviceKind,
) -> Result<(), anyhow::Error> {
    let mut load = LoadOptions {
        source: super::source(model_dir, &args.model),
        device: device(kind)?,
        ..LoadOptions::default()
    };
    if let Some(budget) = args.rerank_batch_tokens {
        load.max_batch_tokens = budget;
    }
    let report = bench::run(
        &args.model,
        &BenchSpec {
            load,
            workload: match args.workload {
                Selection::All => Workload::All,
                Selection::Bulk => Workload::Bulk,
                Selection::Query => Workload::Query,
            },
            doc_tokens: args.doc_tokens,
            samples: args.samples,
            query_samples: args.query_samples,
            batch_tokens: args.batch_tokens,
            sustained: args.sustained,
            rerank_candidates: args.rerank_candidates,
        },
    )?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "{} on {} ({}, {} threads, nproc {:?}, load {:?})",
            report.model,
            report.cpu_model.as_deref().unwrap_or("unknown CPU"),
            report.device,
            report.threads,
            report.nproc,
            report.load_average,
        );
        println!(
            "Loaded in {:.3} s, RSS {:?} KiB",
            report.load_seconds, report.resident_kib
        );
        for row in report.measurements {
            let (tail_label, tail) = row.p95_ms.map_or(("max", row.max_ms), |p95| ("p95", p95));
            print!(
                "{} x{} ({} tokens/item, {}-token budget): p50 {:.2} ms, {tail_label} {tail:.2} ms",
                row.workload, row.items, row.tokens_per_item, row.max_batch_tokens, row.p50_ms,
            );
            if let Some((docs, tokens)) = row.docs_per_second.zip(row.tokens_per_second) {
                print!(", {docs:.2} docs/s, {tokens:.0} tokens/s");
            }
            println!();
        }
    }
    Ok(())
}
