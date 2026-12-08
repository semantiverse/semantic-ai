//! Model metadata and text preparation for local embedding and reranking.

pub mod batch;
pub mod config;
mod error;
mod hub;
pub mod registry;
pub mod source;
pub mod text;
pub mod vector;

pub use batch::plan_batches;
pub use error::EmbedError;
pub use registry::{
    Architecture, DEFAULT_EMBEDDER, DEFAULT_RERANKER, Metric, ModelKind, ModelSpec, MrlDims,
    Pooling, Prompts, find, registry,
};
pub use source::{ModelFiles, ModelSource};
pub use text::{Encoded, InputType, TextTokenizer, TruncationPolicy};
pub use vector::{encode_base64_f32, l2_normalize, truncate_dims};
