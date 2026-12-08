//! Synchronous local embedding and reranking on Candle.

pub use candle_core::Device;
pub use semantic_embed_core::*;

pub use embedder::{EmbedOptions, EmbedderInfo, Embeddings, TextEmbedder};
pub use reranker::{CrossEncoder, Ranked, RerankOptions, Reranking};

mod embedder;
mod nn;
mod reranker;
mod runtime;

#[cfg(feature = "bench")]
pub mod bench;

#[cfg(feature = "test-util")]
pub mod testing;

/// Selects a device for local inference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceKind {
    #[default]
    Cpu,
    Cuda(usize),
    Metal,
}

/// Opens the requested device. CUDA and Metal require their respective build features.
pub fn device(kind: DeviceKind) -> Result<Device, EmbedError> {
    match kind {
        DeviceKind::Cpu => Ok(Device::Cpu),
        DeviceKind::Cuda(index) => Device::new_cuda(index).map_err(config_error),
        DeviceKind::Metal => Device::new_metal(0).map_err(config_error),
    }
}

/// Model source, device, and batching settings shared by both model types.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub source: ModelSource,
    pub device: Device,
    /// Defaults to the registry limit for routine use, capped by the model context.
    pub max_tokens: Option<usize>,
    pub max_batch_items: usize,
    /// Padded tokens per forward. An item above budget runs alone.
    pub max_batch_tokens: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            source: ModelSource::Hub,
            device: Device::Cpu,
            max_tokens: None,
            max_batch_items: 64,
            max_batch_tokens: 4096,
        }
    }
}

fn config_error(error: candle_core::Error) -> EmbedError {
    EmbedError::Config(error.to_string())
}

fn inference_error(error: candle_core::Error) -> EmbedError {
    EmbedError::Inference(error.to_string())
}
