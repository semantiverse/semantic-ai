//! Run with `RAYON_NUM_THREADS=8 cargo run --release -p semantic-embed-local
//! --features bench --example embed_bench -- [model-id]`.

use semantic_embed_local::{
    DEFAULT_EMBEDDER,
    bench::{BenchSpec, run},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_EMBEDDER.to_owned());
    let report = run(&model, &BenchSpec::default())?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
