use std::{
    io::{self, BufRead, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use anyhow::bail;
use clap::{Parser, Subcommand, ValueEnum};
use semantic_embed_local::{
    CrossEncoder, DEFAULT_EMBEDDER, DEFAULT_RERANKER, DeviceKind, EmbedOptions, InputType,
    LoadOptions, ModelFiles, ModelKind, ModelSource, RerankOptions, TextEmbedder, device, find,
    registry,
};
use serde_json::json;

mod bench;
mod serve;

#[derive(Parser)]
#[command(name = "semantic-embed", version, about)]
struct Cli {
    /// CPU threads, defaulting to physical cores capped by available parallelism.
    #[arg(long, global = true, env = "SEMANTIC_EMBED_THREADS")]
    threads: Option<NonZeroUsize>,
    /// Inference device (cpu, cuda, cuda:INDEX, or metal).
    #[arg(long, global = true, env = "SEMANTIC_EMBED_DEVICE", default_value = "cpu", value_parser = parse_device)]
    device: DeviceKind,
    /// Read checkpoints from MODEL_DIR/<model-id>.
    #[arg(long, global = true, env = "SEMANTIC_EMBED_MODEL_DIR")]
    model_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List models and cache status, or fetch pinned checkpoints.
    Models {
        #[arg(long, conflicts_with = "fetch_defaults")]
        fetch: Option<String>,
        #[arg(long)]
        fetch_defaults: bool,
    },
    /// Embed arguments or stdin lines and write JSONL.
    Embed {
        #[arg(long, default_value = DEFAULT_EMBEDDER)]
        model: String,
        #[arg(long, value_enum, default_value = "raw")]
        input_type: Role,
        #[arg(long)]
        dims: Option<u32>,
        #[arg(long)]
        max_tokens: Option<NonZeroUsize>,
        text: Vec<String>,
    },
    /// Rank arguments or stdin lines against a query and write a JSON array.
    Rerank {
        #[arg(long)]
        query: String,
        #[arg(long, default_value = DEFAULT_RERANKER)]
        model: String,
        #[arg(long)]
        top_n: Option<usize>,
        documents: Vec<String>,
    },
    /// Benchmark a cached model in release mode.
    Bench(bench::Args),
    /// Serve the local HTTP API. With no model flags, serve Arctic and mMARCO MiniLM.
    Serve(serve::Args),
}

#[derive(Clone, Copy, ValueEnum)]
enum Role {
    Raw,
    Query,
    Document,
}

impl From<Role> for InputType {
    fn from(role: Role) -> Self {
        match role {
            Role::Raw => Self::Raw,
            Role::Query => Self::Query,
            Role::Document => Self::Document,
        }
    }
}

fn parse_device(value: &str) -> Result<DeviceKind, String> {
    match value {
        "cpu" => Ok(DeviceKind::Cpu),
        "metal" => Ok(DeviceKind::Metal),
        "cuda" => Ok(DeviceKind::Cuda(0)),
        _ => value
            .strip_prefix("cuda:")
            .and_then(|index| index.parse().ok())
            .map(DeviceKind::Cuda)
            .ok_or_else(|| "expected cpu, cuda, cuda:INDEX, or metal".into()),
    }
}

fn source(dir: Option<&Path>, id: &str) -> ModelSource {
    match dir {
        Some(dir) => ModelSource::Dir(dir.join(id)),
        None => ModelSource::Hub,
    }
}

fn kind_name(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Embedder => "embedder",
        ModelKind::Reranker => "reranker",
    }
}

fn main() -> Result<(), anyhow::Error> {
    let cli = Cli::parse();
    let threads = cli
        .threads
        .map_or_else(
            || {
                let physical = num_cpus::get_physical().max(1);
                std::thread::available_parallelism()
                    .map_or(physical, |available| physical.min(available.get()))
            },
            NonZeroUsize::get,
        )
        .to_string();
    // SAFETY: this is before initialization of tracing, Candle, and the Tokio runtime.
    unsafe {
        std::env::set_var("RAYON_NUM_THREADS", &threads);
        std::env::set_var("CANDLE_NUM_THREADS", &threads);
    }
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(io::stderr)
        .init();

    let model_dir = cli.model_dir.as_deref();
    match cli.command {
        Command::Models {
            fetch,
            fetch_defaults,
        } => models(model_dir, fetch.as_deref(), fetch_defaults),
        Command::Embed {
            model,
            input_type,
            dims,
            max_tokens,
            text,
        } => {
            let texts = read_inputs(text)?;
            find(&model)?.validate_dims(dims)?;
            let embedder = TextEmbedder::load(
                &model,
                &LoadOptions {
                    source: source(model_dir, &model),
                    device: device(cli.device)?,
                    max_tokens: max_tokens.map(NonZeroUsize::get),
                    ..LoadOptions::default()
                },
            )?;
            let result = embedder.embed(
                &texts.iter().map(String::as_str).collect::<Vec<_>>(),
                &EmbedOptions {
                    input_type: input_type.into(),
                    dims,
                    ..EmbedOptions::default()
                },
            )?;
            let mut out = io::BufWriter::new(io::stdout().lock());
            let mut truncated = result.truncated.into_iter().peekable();
            for (index, (embedding, tokens)) in
                result.vectors.into_iter().zip(result.tokens).enumerate()
            {
                serde_json::to_writer(
                    &mut out,
                    &json!({
                        "index": index,
                        "tokens": tokens,
                        "truncated": truncated.next_if_eq(&index).is_some(),
                        "embedding": embedding,
                    }),
                )?;
                writeln!(out)?;
            }
            out.flush()?;
            Ok(())
        }
        Command::Rerank {
            query,
            model,
            top_n,
            documents,
        } => {
            let documents = read_inputs(documents)?;
            let reranker = CrossEncoder::load(
                &model,
                &LoadOptions {
                    source: source(model_dir, &model),
                    device: device(cli.device)?,
                    ..LoadOptions::default()
                },
            )?;
            let result = reranker.rerank(
                &query,
                &documents.iter().map(String::as_str).collect::<Vec<_>>(),
                &RerankOptions {
                    top_n,
                    ..RerankOptions::default()
                },
            )?;
            let ranked: Vec<_> = result
                .results
                .into_iter()
                .map(|item| {
                    json!({
                        "index": item.index,
                        "relevance_score": item.score,
                        "document": {"text": documents[item.index]},
                    })
                })
                .collect();
            let mut out = io::BufWriter::new(io::stdout().lock());
            serde_json::to_writer(&mut out, &ranked)?;
            writeln!(out)?;
            out.flush()?;
            Ok(())
        }
        Command::Bench(args) => bench::run(args, model_dir, cli.device),
        Command::Serve(args) => serve::run(args, model_dir, cli.device),
    }
}

fn read_inputs(inputs: Vec<String>) -> Result<Vec<String>, anyhow::Error> {
    let inputs = if inputs.is_empty() {
        io::stdin().lock().lines().collect::<Result<_, _>>()?
    } else {
        inputs
    };
    if inputs.is_empty() {
        bail!("provide at least one argument or stdin line");
    }
    Ok(inputs)
}

fn models(dir: Option<&Path>, fetch: Option<&str>, defaults: bool) -> Result<(), anyhow::Error> {
    let ids = if let Some(id) = fetch {
        vec![id]
    } else if defaults {
        vec![DEFAULT_EMBEDDER, DEFAULT_RERANKER]
    } else {
        for spec in registry() {
            let cached = ModelFiles::cached(spec, &source(dir, spec.id)).is_some();
            println!(
                "{}\t{}\t{}\t{}\t{}",
                spec.id,
                kind_name(spec.kind),
                spec.dims,
                spec.license,
                if cached { "cached" } else { "missing" },
            );
        }
        return Ok(());
    };
    for id in ids {
        let files = ModelFiles::resolve(find(id)?, &source(dir, id))?;
        println!("{id}\t{}", files.weights.display());
    }
    Ok(())
}
