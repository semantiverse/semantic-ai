/// Errors from preparing and running an embedding or reranking model.
#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("unknown model {0:?}")]
    UnknownModel(String),

    #[error("invalid model configuration: {0}")]
    Config(String),

    #[error("could not fetch {path}: {reason}")]
    Download { path: String, reason: String },

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    #[error("inference failed: {0}")]
    Inference(String),
}
