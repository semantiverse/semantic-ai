//! The parts of semantic-image that do not depend on a tensor library: model configurations,
//! the Qwen2 byte-level BPE tokenizer, prompt templates, noise schedules and sampler
//! coefficients, architecture detection from tensor names, PNG output and model file
//! resolution.

mod error;
mod meta;

pub mod config;
pub mod gguf_meta;
pub mod hub;
pub mod image_io;
pub mod prompt;
pub mod reference;
pub mod sampler_coeffs;
pub mod schedule;
pub mod tokenizer;
pub mod unigram;
pub mod workflow;

pub use error::{Error, Result};
pub use meta::TensorMeta;
