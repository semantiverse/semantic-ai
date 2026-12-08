//! Resolves pinned Hub artifacts or a caller-provided model directory.

use std::path::PathBuf;

use crate::{EmbedError, ModelSpec, hub::HubFile};

#[derive(Clone, Debug)]
pub enum ModelSource {
    /// The repository and revision from the model descriptor.
    Hub,
    /// A directory containing config.json, tokenizer.json and model.safetensors.
    Dir(PathBuf),
}

#[derive(Clone, Debug)]
pub struct ModelFiles {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub weights: PathBuf,
}

const CONFIG: &str = "config.json";
const TOKENIZER: &str = "tokenizer.json";
const WEIGHTS: &str = "model.safetensors";

impl ModelFiles {
    /// Resolves the model files, downloading missing Hub artifacts when needed.
    pub fn resolve(spec: &ModelSpec, source: &ModelSource) -> Result<ModelFiles, EmbedError> {
        let resolve = |file: &'static str| match source {
            ModelSource::Hub => hub_file(spec, file).fetch(),
            ModelSource::Dir(dir) => {
                let path = dir.join(file);
                if path.is_file() {
                    Ok(path)
                } else {
                    Err(EmbedError::Download {
                        path: path.display().to_string(),
                        reason: "expected a local file".into(),
                    })
                }
            }
        };
        Ok(Self {
            config: resolve(CONFIG)?,
            tokenizer: resolve(TOKENIZER)?,
            weights: resolve(WEIGHTS)?,
        })
    }

    /// Returns the files if all are available locally, without any network access.
    pub fn cached(spec: &ModelSpec, source: &ModelSource) -> Option<ModelFiles> {
        match source {
            ModelSource::Dir(_) => Self::resolve(spec, source).ok(),
            ModelSource::Hub => Some(Self {
                config: hub_file(spec, CONFIG).cached()?,
                tokenizer: hub_file(spec, TOKENIZER).cached()?,
                weights: hub_file(spec, WEIGHTS).cached()?,
            }),
        }
    }
}

fn hub_file<'a>(spec: &'a ModelSpec, file: &'static str) -> HubFile<'a> {
    HubFile {
        repo: spec.repo,
        revision: spec.revision,
        file,
    }
}
