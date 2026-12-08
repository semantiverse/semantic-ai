//! Hugging Face cache and downloads, adapted from the HF part of semantic-voice-core::hub.

use std::path::PathBuf;

use crate::EmbedError;

pub(crate) struct HubFile<'a> {
    pub repo: &'a str,
    pub revision: &'a str,
    pub file: &'a str,
}

impl HubFile<'_> {
    fn display(&self) -> String {
        format!("hf://{}/{}@{}", self.repo, self.file, self.revision)
    }

    #[cfg(feature = "hub")]
    fn repo(&self) -> hf_hub::Repo {
        hf_hub::Repo::with_revision(
            self.repo.into(),
            hf_hub::RepoType::Model,
            self.revision.into(),
        )
    }

    #[cfg(feature = "hub")]
    pub fn cached(&self) -> Option<PathBuf> {
        let cache = hf_hub::Cache::from_env();
        let repo = self.repo();
        if self.revision.len() == 40 && self.revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            // A snapshot populated through another ref need not have a refs/<sha> entry.
            let path = cache
                .path()
                .join(repo.folder_name())
                .join("snapshots")
                .join(self.revision)
                .join(self.file);
            return path.is_file().then_some(path);
        }
        cache
            .repo(repo)
            .get(self.file)
            .filter(|path| path.is_file())
    }

    #[cfg(not(feature = "hub"))]
    pub fn cached(&self) -> Option<PathBuf> {
        None
    }

    #[cfg(feature = "hub")]
    pub fn fetch(&self) -> Result<PathBuf, EmbedError> {
        use hf_hub::api::sync::ApiBuilder;

        if let Some(path) = self.cached() {
            return Ok(path);
        }

        let err = |reason: String| EmbedError::Download {
            path: self.display(),
            reason,
        };
        let mut builder = ApiBuilder::from_env();
        if let Ok(token) = std::env::var("HF_TOKEN")
            && !token.is_empty()
        {
            builder = builder.with_token(Some(token));
        }
        let api = builder.build().map_err(|e| err(e.to_string()))?;
        tracing::debug!("fetching {}", self.display());
        api.repo(self.repo())
            .get(self.file)
            .map_err(|e| err(e.to_string()))
    }

    #[cfg(not(feature = "hub"))]
    pub fn fetch(&self) -> Result<PathBuf, EmbedError> {
        Err(EmbedError::Download {
            path: self.display(),
            reason: "built without the `hub` feature, use local files".into(),
        })
    }
}
