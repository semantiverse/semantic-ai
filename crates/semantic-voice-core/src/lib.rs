//! The parts of semantic-voice that do not depend on a tensor library, shared by the candle
//! (`semantic-voice-local`) and burn (`semantic-voice-burn`) implementations: the SentencePiece
//! tokenizer, audio decoding and resampling, model configurations, text preparation, the text
//! side of streaming recognition, and model file resolution.

mod audio;
mod error;

pub mod codec;
pub mod hub;
pub mod kernels;
pub mod stt;
pub mod text;
pub mod tokenizer;
pub mod tts_config;
pub mod voices;

pub use audio::{Audio, Resampler, resample};
pub use error::{Error, Result};
pub use tokenizer::Tokenizer;
