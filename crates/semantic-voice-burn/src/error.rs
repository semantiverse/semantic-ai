/// Errors returned by this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("tensor error: {0}")]
    Tensor(String),

    #[error("weights error: {0}")]
    Weights(String),

    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid model configuration: {0}")]
    Config(String),

    #[error("could not fetch {path}: {reason}")]
    Download { path: String, reason: String },

    #[error("audio error: {0}")]
    Audio(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error(
        "voice cloning needs the gated model weights: accept the terms at \
         https://huggingface.co/kyutai/pocket-tts and set HF_TOKEN, or use a predefined voice"
    )]
    VoiceCloningUnavailable,
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub(crate) fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    pub(crate) fn invalid_input(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    pub(crate) fn weights(msg: impl Into<String>) -> Self {
        Self::Weights(msg.into())
    }
}

impl From<semantic_voice_core::Error> for Error {
    fn from(err: semantic_voice_core::Error) -> Self {
        use semantic_voice_core::Error as E;
        match err {
            E::Io(e) => Self::Io(e),
            E::Config(e) => Self::Config(e),
            E::Download { path, reason } => Self::Download { path, reason },
            E::Audio(e) => Self::Audio(e),
            E::Tokenizer(e) => Self::Tokenizer(e),
            E::InvalidInput(e) => Self::InvalidInput(e),
            E::VoiceCloningUnavailable => Self::VoiceCloningUnavailable,
        }
    }
}

impl From<safetensors::SafeTensorError> for Error {
    fn from(err: safetensors::SafeTensorError) -> Self {
        Self::Weights(err.to_string())
    }
}
