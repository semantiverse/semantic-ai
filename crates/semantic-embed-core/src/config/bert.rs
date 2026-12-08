//! Configuration for BERT-family encoders with learned absolute positions.

use std::{fs::File, io::BufReader, path::Path};

use serde::Deserialize;

use crate::EmbedError;

/// How an encoder indexes its learned position embeddings.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum PositionIds {
    #[serde(rename = "bert")]
    ZeroBased,
    #[serde(rename = "xlm-roberta")]
    PaddingOffset,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub pad_token_id: u32,
    pub layer_norm_eps: f64,
    #[serde(rename = "model_type")]
    pub position_ids: PositionIds,
    hidden_act: String,
    position_embedding_type: Option<String>,
}

impl BertConfig {
    pub fn from_file(path: &Path) -> Result<Self, EmbedError> {
        let config: Self = serde_json::from_reader(BufReader::new(File::open(path)?))
            .map_err(|error| EmbedError::Config(format!("{}: {error}", path.display())))?;
        if config.hidden_size == 0
            || config.num_attention_heads == 0
            || !config
                .hidden_size
                .is_multiple_of(config.num_attention_heads)
            || config.type_vocab_size == 0
        {
            return Err(EmbedError::Config(
                "invalid BERT attention dimensions or token-type vocabulary".into(),
            ));
        }
        if config.hidden_act != "gelu"
            || config
                .position_embedding_type
                .as_deref()
                .unwrap_or("absolute")
                != "absolute"
        {
            return Err(EmbedError::Config(
                "BERT encoder requires GELU and learned absolute positions".into(),
            ));
        }
        Ok(config)
    }

    /// The number of input positions that fit the learned position table.
    pub fn max_tokens(&self) -> usize {
        match self.position_ids {
            PositionIds::ZeroBased => self.max_position_embeddings,
            PositionIds::PaddingOffset => self
                .max_position_embeddings
                .saturating_sub(self.pad_token_id as usize)
                .saturating_sub(1),
        }
    }
}
