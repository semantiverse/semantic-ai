//! Kyutai Pocket TTS and Kyutai STT on [burn](https://burn.dev), an alternative to the candle
//! implementation in `semantic-voice-local` with the same API shape, for evaluation.
//!
//! Model code uses burn's device-dispatched `Tensor` API (burn 0.22 has no backend type
//! parameter: the [`Device`] picks the backend at run time), so it runs on any burn backend.
//! On the flex CPU backend the hot single-row streaming operations take the shared CPU kernels
//! of [`semantic_voice_core::kernels`].

#![allow(clippy::large_enum_variant)]

mod error;
mod kernels;
mod nn;
mod weights;

#[cfg(feature = "vulkan")]
pub mod gpu;

#[doc(hidden)]
#[cfg(feature = "flex")]
pub mod micro;

pub mod stt;
pub mod tts;

pub use burn::tensor::Device;
pub use error::{Error, Result};
pub use semantic_voice_core::{Audio, Resampler, Tokenizer, resample};

/// The default device: burn's flex CPU backend.
#[cfg(feature = "flex")]
pub fn default_device() -> Device {
    Device::flex()
}
