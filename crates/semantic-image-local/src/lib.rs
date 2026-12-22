//! Local text-to-image in pure Rust, on [candle]: Krea 2 with the Qwen3-VL text encoder and the
//! Wan 2.1 VAE.
//!
//! [candle]: https://github.com/huggingface/candle

mod device;
mod error;
#[cfg(feature = "metal")]
mod metal_util;

pub mod anima;
pub mod attention;
pub mod convert;
pub mod dit;
pub mod exec;
pub mod inpaint;
pub mod lora;
pub mod memory;
pub mod model;
pub mod moss;
pub mod pipeline;
pub mod reference;
pub mod sampler;
pub mod te;
pub mod upscale;
pub mod vae;
pub mod weights;

#[cfg(any(test, feature = "test-util"))]
pub mod test_util;

pub use candle_core::{DType, Device, Tensor};
pub use device::DeviceKind;
pub use error::{Error, Result};
pub use lora::LoraSpec;
pub use model::{
    Cond, Decoder, Denoiser, Encoder, LatentFormat, PredictionKind, RefMethod, StepCache,
    TextEncoder,
};
pub use pipeline::{
    BoxDecoder, BoxDenoiser, BoxEncoder, BoxTextEncoder, CancelToken, DEFAULT_MASK_BLUR,
    DenoiseInputs, GenerateRequest, InitImage, InpaintMask, KeepLoaded, Krea2Loader, ModelLoader,
    ModelPaths, MultiRes, MultiResMode, PipelineOptions, Preview, PreviewSink, Progress,
    SamplingPlan, Stage, Txt2Img, detect_family, latent_preview, loader_for,
};
pub use reference::{
    BoxVisionEncoder, ModelIds, RefCache, RefKv, ReferenceRecipe, VisionEncoder, VisionFeatures,
};
pub use sampler::{
    LatentUpscale, NoiseSource, ReplayNoise, SamplerKind, SeededNoise, TerminalCapture,
    TerminalStep,
};
pub use semantic_image_core::image_io::RgbImage;
pub use semantic_image_core::schedule::Scheduler;
pub use upscale::Upscale;
