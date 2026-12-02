/// Errors returned by this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("tensor error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid model configuration: {0}")]
    Config(String),

    #[error("could not fetch {path}: {reason}")]
    Download { path: String, reason: String },

    #[error("invalid weight file {path}: {reason}")]
    Weights { path: String, reason: String },

    #[error("tensor {0:?} not found in the weights")]
    MissingTensor(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("image error: {0}")]
    Image(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    /// Not enough free memory for a stage, even after releasing caches and waiting.
    #[error("not enough free memory: {0}")]
    OutOfMemory(String),

    #[error("cancelled")]
    Cancelled,
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    pub fn invalid_input(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    pub fn unsupported(msg: impl Into<String>) -> Self {
        Self::Unsupported(msg.into())
    }
}

impl From<semantic_image_core::Error> for Error {
    fn from(err: semantic_image_core::Error) -> Self {
        use semantic_image_core::Error as E;
        match err {
            E::Io(e) => Self::Io(e),
            E::Config(e) => Self::Config(e),
            E::Download { path, reason } => Self::Download { path, reason },
            E::Tokenizer(e) => Self::Tokenizer(e),
            E::Image(e) => Self::Image(e),
            E::InvalidInput(e) => Self::InvalidInput(e),
        }
    }
}
