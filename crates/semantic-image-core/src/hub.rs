//! Resolution of model file references (local paths, `hf://`, `civitai://`) to local paths.
//!
//! References:
//! - a local path;
//! - `hf://<owner>/<repo>/<file>[@<revision>]`: a Hugging Face Hub file, cached in the standard
//!   Hugging Face cache, with a token from `HF_TOKEN` or the Hugging Face CLI login (the same
//!   syntax and code as `semantic-voice-core::hub`);
//! - `civitai://<versionId>[?fileId=<id>][&name=<file name>][&sha256=<hex>][&host=<host>]`: a
//!   Civitai model file, downloaded with HTTP range resume to
//!   `$XDG_CACHE_HOME/semantic/models/civitai/<versionId>/<name>` and verified against the
//!   SHA-256 if given. A token is read from `CIVITAI_TOKEN`, for files Civitai gates. The
//!   API host is `host`, else `CIVITAI_HOST`, else `civitai.com` with `civitai.red` (the same
//!   API: `/api/download/models/<versionId>?fileId=<id>`, a 307 to a presigned storage URL
//!   with the token) tried next when the first cannot be reached.
//!
//! This is a copy of the voice crates' hub module plus the Civitai downloader, rather than a
//! shared crate, so the voice crates stay untouched (plan §4).

use std::fs::File;
#[cfg(feature = "hub")]
use std::fs::{self, OpenOptions};
use std::io::Read;
#[cfg(feature = "hub")]
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::{Error, Result};

/// A file in a Hugging Face model repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubFile {
    pub repo: String,
    pub file: String,
    pub revision: Option<String>,
}

impl HubFile {
    /// Parses `hf://owner/repo/path/to/file[@revision]`.
    pub fn parse(reference: &str) -> Option<Self> {
        let rest = reference.strip_prefix("hf://")?;
        let (path, revision) = match rest.rsplit_once('@') {
            Some((path, revision)) => (path, Some(revision.to_string())),
            None => (rest, None),
        };
        let mut parts = path.splitn(3, '/');
        let owner = parts.next()?;
        let name = parts.next()?;
        let file = parts.next()?;
        Some(Self {
            repo: format!("{owner}/{name}"),
            file: file.to_string(),
            revision,
        })
    }

    fn display(&self) -> String {
        match &self.revision {
            Some(revision) => format!("hf://{}/{}@{revision}", self.repo, self.file),
            None => format!("hf://{}/{}", self.repo, self.file),
        }
    }

    #[cfg(feature = "hub")]
    fn repo(&self) -> hf_hub::Repo {
        use hf_hub::{Repo, RepoType};
        match &self.revision {
            Some(revision) => {
                Repo::with_revision(self.repo.clone(), RepoType::Model, revision.clone())
            }
            None => Repo::model(self.repo.clone()),
        }
    }

    /// The file if it is already in the Hugging Face cache.
    #[cfg(feature = "hub")]
    pub fn cached(&self) -> Option<PathBuf> {
        hf_hub::Cache::from_env().repo(self.repo()).get(&self.file)
    }

    #[cfg(not(feature = "hub"))]
    pub fn cached(&self) -> Option<PathBuf> {
        None
    }

    #[cfg(feature = "hub")]
    pub fn fetch(&self) -> Result<PathBuf> {
        use hf_hub::api::sync::ApiBuilder;

        let err = |reason: String| Error::Download {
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
            .get(&self.file)
            .map_err(|e| err(e.to_string()))
    }

    #[cfg(not(feature = "hub"))]
    pub fn fetch(&self) -> Result<PathBuf> {
        Err(no_hub(&self.display()))
    }
}

#[cfg(not(feature = "hub"))]
fn no_hub(path: &str) -> Error {
    Error::Download {
        path: path.to_string(),
        reason: "built without the `hub` feature, use local files".into(),
    }
}

/// A file of a Civitai model version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CivitaiFile {
    pub version_id: u64,
    pub file_id: Option<u64>,
    /// The cached file's name; defaults to `model-<versionId>[-<fileId>]`.
    pub name: Option<String>,
    /// The expected SHA-256, hex (any case).
    pub sha256: Option<String>,
    /// The API host (`civitai.com`, `civitai.red`); see [`Self::hosts`].
    pub host: Option<String>,
}

/// The Civitai hosts tried in order when neither a reference nor `CIVITAI_HOST` names one.
pub const CIVITAI_HOSTS: [&str; 2] = ["civitai.com", "civitai.red"];

fn valid_host(host: &str) -> bool {
    !host.is_empty()
        && host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
}

impl CivitaiFile {
    /// Parses `civitai://<versionId>[?fileId=<id>][&name=<name>][&sha256=<hex>]`. The name is
    /// percent-decoded.
    pub fn parse(reference: &str) -> Option<Self> {
        let rest = reference.strip_prefix("civitai://")?;
        let (id, query) = rest.split_once('?').unwrap_or((rest, ""));
        let mut file = Self {
            version_id: id.trim_end_matches('/').parse().ok()?,
            file_id: None,
            name: None,
            sha256: None,
            host: None,
        };
        for pair in query.split('&').filter(|p| !p.is_empty()) {
            let (key, value) = pair.split_once('=')?;
            match key {
                "fileId" => file.file_id = Some(value.parse().ok()?),
                "name" => file.name = Some(percent_decode(value)?),
                "sha256" => file.sha256 = Some(value.to_ascii_lowercase()),
                "host" if valid_host(value) => file.host = Some(value.to_ascii_lowercase()),
                _ => return None,
            }
        }
        if file
            .name
            .as_deref()
            .is_some_and(|n| n.is_empty() || n.contains(['/', '\\']) || n == "..")
        {
            return None;
        }
        Some(file)
    }

    /// The API hosts to try, in order: the reference's `host`, else `CIVITAI_HOST`, else
    /// [`CIVITAI_HOSTS`].
    pub fn hosts(&self) -> Vec<String> {
        let env = std::env::var("CIVITAI_HOST")
            .ok()
            .map(|h| {
                h.trim()
                    .trim_start_matches("https://")
                    .trim_end_matches('/')
                    .to_string()
            })
            .filter(|h| valid_host(h));
        match self.host.clone().or(env) {
            Some(host) => vec![host],
            None => CIVITAI_HOSTS.iter().map(|h| h.to_string()).collect(),
        }
    }

    /// The download URL of the Civitai API on the first host.
    pub fn url(&self) -> String {
        self.url_on(&self.hosts()[0])
    }

    /// The download URL of the Civitai API on `host`.
    pub fn url_on(&self, host: &str) -> String {
        let mut url = format!("https://{host}/api/download/models/{}", self.version_id);
        if let Some(file_id) = self.file_id {
            url.push_str(&format!("?fileId={file_id}"));
        }
        url
    }

    /// Downloads to `dest` from each host in turn until one can be reached.
    fn download_any_host(
        &self,
        dest: &Path,
        options: &DownloadOptions,
        progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<()> {
        let hosts = self.hosts();
        let mut last = None;
        for (i, host) in hosts.iter().enumerate() {
            match download(&self.url_on(host), dest, options, progress) {
                Err(Error::Download { reason, path })
                    if i + 1 < hosts.len() && unreachable_host(&reason) =>
                {
                    tracing::warn!("{path}: {reason}; trying {}", hosts[i + 1]);
                    last = Some(Error::Download { reason, path });
                }
                result => return result,
            }
        }
        Err(last.unwrap_or_else(|| Error::config("no Civitai host")))
    }

    fn display(&self) -> String {
        format!("civitai://{}", self.version_id)
    }

    /// Where the file is cached.
    pub fn cache_path(&self) -> PathBuf {
        let name = match (&self.name, self.file_id) {
            (Some(name), _) => name.clone(),
            (None, Some(file_id)) => format!("model-{}-{file_id}", self.version_id),
            (None, None) => format!("model-{}", self.version_id),
        };
        cache_dir()
            .join("civitai")
            .join(self.version_id.to_string())
            .join(name)
    }

    /// The file if it is fully downloaded (and was verified, when a hash is pinned).
    pub fn cached(&self) -> Option<PathBuf> {
        let path = self.cache_path();
        path.is_file().then_some(path)
    }

    /// Downloads the file unless it is cached, resuming a partial download.
    pub fn fetch(&self, progress: &mut dyn FnMut(DownloadProgress)) -> Result<PathBuf> {
        if let Some(path) = self.cached() {
            return Ok(path);
        }
        let token = std::env::var("CIVITAI_TOKEN")
            .ok()
            .filter(|t| !t.is_empty());
        let options = DownloadOptions {
            bearer: token,
            sha256: self.sha256.clone(),
        };
        let path = self.cache_path();
        self.download_any_host(&path, &options, progress)
            .map_err(|e| match e {
                Error::Download { reason, .. } => Error::Download {
                    path: self.display(),
                    reason,
                },
                e => e,
            })?;
        Ok(path)
    }
}

fn percent_decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                let hex = std::str::from_utf8(bytes.get(i + 1..i + 3)?).ok()?;
                out.push(u8::from_str_radix(hex, 16).ok()?);
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

/// The directory of downloaded non-Hugging-Face models: `$XDG_CACHE_HOME/semantic/models`
/// (or the platform cache directory).
pub fn cache_dir() -> PathBuf {
    #[cfg(feature = "hub")]
    let base = dirs::cache_dir();
    #[cfg(not(feature = "hub"))]
    let base = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from);
    base.unwrap_or_else(|| PathBuf::from(".cache"))
        .join("semantic")
        .join("models")
}

/// A parsed model file reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelRef {
    Local(PathBuf),
    Hf(HubFile),
    Civitai(CivitaiFile),
}

impl ModelRef {
    pub fn parse(reference: &str) -> Result<Self> {
        let parsed = if reference.starts_with("hf://") {
            HubFile::parse(reference).map(Self::Hf)
        } else if reference.starts_with("civitai://") {
            CivitaiFile::parse(reference).map(Self::Civitai)
        } else {
            return Ok(Self::Local(PathBuf::from(reference)));
        };
        parsed.ok_or_else(|| Error::config(format!("malformed model reference {reference:?}")))
    }

    /// The local file if it exists without downloading.
    pub fn cached(&self) -> Option<PathBuf> {
        match self {
            Self::Local(path) => path.exists().then(|| path.clone()),
            Self::Hf(file) => file.cached(),
            Self::Civitai(file) => file.cached(),
        }
    }

    /// The local file, downloading it if needed.
    pub fn fetch(&self, progress: &mut dyn FnMut(DownloadProgress)) -> Result<PathBuf> {
        match self {
            Self::Local(path) if path.exists() => Ok(path.clone()),
            Self::Local(path) => Err(Error::Download {
                path: path.display().to_string(),
                reason: "file not found".into(),
            }),
            Self::Hf(file) => file.fetch(),
            Self::Civitai(file) => file.fetch(progress),
        }
    }
}

impl ModelRef {
    /// Downloads the file to `dest` (not into a cache), resuming a partial `<dest>.part` and
    /// verifying a pinned SHA-256. Hugging Face files come from `HF_ENDPOINT` (default
    /// `https://huggingface.co`) with `HF_TOKEN`, Civitai files with `CIVITAI_TOKEN`.
    pub fn download_to(
        &self,
        dest: &Path,
        progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<()> {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|e| !e.is_empty())
            .unwrap_or_else(|| "https://huggingface.co".into());
        self.download_to_with(dest, &endpoint, progress)
    }

    fn download_to_with(
        &self,
        dest: &Path,
        hf_endpoint: &str,
        progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<()> {
        let token = |var: &str| std::env::var(var).ok().filter(|t| !t.is_empty());
        let (url, options) = match self {
            Self::Local(path) => {
                return Err(Error::Download {
                    path: path.display().to_string(),
                    reason: "a local file cannot be downloaded".into(),
                });
            }
            Self::Hf(file) => (
                file.url(hf_endpoint),
                DownloadOptions {
                    bearer: token("HF_TOKEN"),
                    sha256: None,
                },
            ),
            Self::Civitai(file) => {
                let options = DownloadOptions {
                    bearer: token("CIVITAI_TOKEN"),
                    sha256: file.sha256.clone(),
                };
                return file.download_any_host(dest, &options, progress);
            }
        };
        download(&url, dest, &options, progress)
    }
}

impl HubFile {
    /// The file's download URL on a Hub endpoint.
    pub fn url(&self, endpoint: &str) -> String {
        format!(
            "{}/{}/resolve/{}/{}",
            endpoint.trim_end_matches('/'),
            self.repo,
            self.revision.as_deref().unwrap_or("main"),
            self.file
        )
    }
}

/// Whether a download error means the host could not be reached or served nothing (a
/// connection failure, 5xx, 451), so another mirror may work; not for auth, missing files,
/// interrupted transfers or hash mismatches.
fn unreachable_host(reason: &str) -> bool {
    match reason.strip_prefix("HTTP ") {
        Some(rest) => rest.starts_with('5') || rest.starts_with("451"),
        None => {
            !(reason.contains("SHA-256")
                || reason.contains("rerun to resume")
                || reason.contains("too many redirects"))
        }
    }
}

/// Resolves a file reference to a local path, downloading it if needed.
pub fn resolve(reference: &str) -> Result<PathBuf> {
    ModelRef::parse(reference)?.fetch(&mut |_| {})
}

/// Progress of a download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Bytes on disk, including those of a resumed earlier download.
    pub downloaded: u64,
    /// The total size, if the server sent it.
    pub total: Option<u64>,
    /// Set once, while the finished file is being hashed.
    pub verifying: bool,
}

/// Options of [`download`].
#[derive(Debug, Clone, Default)]
pub struct DownloadOptions {
    /// Sent as `Authorization: Bearer` to the first host only (not to redirect targets, which
    /// are presigned storage URLs on Civitai).
    pub bearer: Option<String>,
    /// The expected SHA-256 (hex). On a mismatch the file is deleted and an error returned.
    pub sha256: Option<String>,
}

/// The SHA-256 of a file, lower-case hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Downloads `url` to `dest` over HTTP(S), following redirects.
///
/// Data goes to `<dest>.part` first; an existing `.part` file is resumed with a `Range`
/// request. The file is renamed to `dest` once it is complete and its hash checked.
#[cfg(feature = "hub")]
pub fn download(
    url: &str,
    dest: &Path,
    options: &DownloadOptions,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<()> {
    let err = |reason: String| Error::Download {
        path: url.to_string(),
        reason,
    };
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut part = dest.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);

    // A stalled connection (Wi-Fi drop, dead CDN node) must fail rather than hang forever; a
    // rerun resumes the partial file.
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(120))
        .build();
    let mut offset = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let mut target = url.to_string();
    let mut auth = options.bearer.clone();
    let mut response = None;
    for _ in 0..10 {
        let mut request = agent.get(&target);
        if let Some(token) = &auth {
            request = request.set("Authorization", &format!("Bearer {token}"));
        }
        if offset > 0 {
            request = request.set("Range", &format!("bytes={offset}-"));
        }
        let resp = match request.call() {
            Ok(resp) => resp,
            // The partial file is already complete (or larger than the remote file).
            Err(ureq::Error::Status(416, _)) if offset > 0 => {
                tracing::debug!("range not satisfiable, restarting {url}");
                fs::remove_file(&part)?;
                offset = 0;
                continue;
            }
            Err(ureq::Error::Status(code, resp)) => {
                let body = resp.into_string().unwrap_or_default();
                let body: String = body.chars().take(300).collect();
                let hint = match code {
                    401 | 403 if url.contains("://civitai.") => {
                        " (this file may need a Civitai API token in CIVITAI_TOKEN)"
                    }
                    _ => "",
                };
                return Err(err(format!("HTTP {code}{hint}: {body}")));
            }
            Err(e) => return Err(err(e.to_string())),
        };
        if (300..400).contains(&resp.status()) {
            let location = resp
                .header("Location")
                .ok_or_else(|| err(format!("HTTP {} without Location", resp.status())))?;
            target = join_url(&target, location);
            // Do not leak the token to the storage host.
            auth = None;
            continue;
        }
        response = Some(resp);
        break;
    }
    let resp = response.ok_or_else(|| err("too many redirects".into()))?;

    let resumed = resp.status() == 206;
    if !resumed {
        offset = 0;
    }
    let total = match resumed {
        true => resp
            .header("Content-Range")
            .and_then(|r| r.rsplit_once('/'))
            .and_then(|(_, total)| total.parse().ok()),
        false => resp.header("Content-Length").and_then(|l| l.parse().ok()),
    };
    if resumed {
        tracing::info!("resuming {url} at {offset} bytes");
    }
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(&part)?;
    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut downloaded = offset;
    let mut last_report = 0;
    progress(DownloadProgress {
        downloaded,
        total,
        verifying: false,
    });
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(err(format!("{e} (rerun to resume)"))),
        };
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        if downloaded - last_report >= 16 << 20 {
            last_report = downloaded;
            progress(DownloadProgress {
                downloaded,
                total,
                verifying: false,
            });
        }
    }
    file.flush()?;
    drop(file);
    if let Some(total) = total
        && downloaded != total
    {
        return Err(err(format!(
            "incomplete download, {downloaded} of {total} bytes (rerun to resume)"
        )));
    }
    if let Some(expected) = &options.sha256 {
        progress(DownloadProgress {
            downloaded,
            total,
            verifying: true,
        });
        let actual = sha256_file(&part)?;
        if !actual.eq_ignore_ascii_case(expected) {
            fs::remove_file(&part)?;
            return Err(err(format!(
                "SHA-256 mismatch: expected {expected}, got {actual}; the partial file was deleted"
            )));
        }
    }
    fs::rename(&part, dest)?;
    Ok(())
}

#[cfg(not(feature = "hub"))]
pub fn download(
    url: &str,
    _dest: &Path,
    _options: &DownloadOptions,
    _progress: &mut dyn FnMut(DownloadProgress),
) -> Result<()> {
    Err(no_hub(url))
}

/// Resolves a `Location` header against the request URL.
#[cfg(feature = "hub")]
fn join_url(base: &str, location: &str) -> String {
    if location.contains("://") {
        return location.to_string();
    }
    let scheme_end = base.find("://").map(|i| i + 3).unwrap_or(0);
    let host_end = base[scheme_end..]
        .find('/')
        .map(|i| scheme_end + i)
        .unwrap_or(base.len());
    match location.starts_with('/') {
        true => format!("{}{location}", &base[..host_end]),
        false => {
            let dir_end = base
                .rfind('/')
                .filter(|&i| i >= host_end)
                .unwrap_or(host_end);
            format!("{}/{location}", &base[..dir_end])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_hub_references() {
        let file = HubFile::parse("hf://kyutai/pocket-tts/languages/english/model.safetensors@abc")
            .unwrap();
        assert_eq!(file.repo, "kyutai/pocket-tts");
        assert_eq!(file.file, "languages/english/model.safetensors");
        assert_eq!(file.revision.as_deref(), Some("abc"));
        assert!(HubFile::parse("hf://kyutai").is_none());
        assert!(HubFile::parse("/tmp/model.safetensors").is_none());
    }

    #[test]
    fn parse_civitai_references() {
        let file = CivitaiFile::parse(
            "civitai://3479238?fileId=3398448&name=Stable%20Yogi%20Q4_0.gguf&sha256=11CFAB",
        )
        .unwrap();
        assert_eq!(file.version_id, 3479238);
        assert_eq!(file.file_id, Some(3398448));
        assert_eq!(file.name.as_deref(), Some("Stable Yogi Q4_0.gguf"));
        assert_eq!(file.sha256.as_deref(), Some("11cfab"));
        assert_eq!(
            file.url(),
            "https://civitai.com/api/download/models/3479238?fileId=3398448"
        );
        assert!(
            file.cache_path()
                .ends_with("civitai/3479238/Stable Yogi Q4_0.gguf")
        );
        let bare = CivitaiFile::parse("civitai://12").unwrap();
        assert_eq!(bare.url(), "https://civitai.com/api/download/models/12");
        assert!(bare.cache_path().ends_with("civitai/12/model-12"));
        assert!(CivitaiFile::parse("civitai://x").is_none());
        assert!(CivitaiFile::parse("civitai://1?name=../x").is_none());
        assert!(CivitaiFile::parse("civitai://1?bogus=1").is_none());
        let red = CivitaiFile::parse("civitai://3349494?fileId=3236645&host=civitai.red").unwrap();
        assert_eq!(red.hosts(), ["civitai.red"]);
        assert_eq!(
            red.url(),
            "https://civitai.red/api/download/models/3349494?fileId=3236645"
        );
        assert!(CivitaiFile::parse("civitai://1?host=a/b").is_none());
        assert!(unreachable_host("HTTP 503: down"));
        assert!(unreachable_host("connection refused"));
        assert!(!unreachable_host("HTTP 401: Unauthorized"));
        assert!(!unreachable_host("SHA-256 mismatch: expected a, got b"));

        assert!(matches!(
            ModelRef::parse("/a/b.gguf").unwrap(),
            ModelRef::Local(_)
        ));
        assert!(matches!(
            ModelRef::parse("civitai://5").unwrap(),
            ModelRef::Civitai(_)
        ));
        assert!(ModelRef::parse("hf://x").is_err());
    }

    #[cfg(feature = "hub")]
    #[test]
    fn join_urls() {
        assert_eq!(join_url("https://a.b/x/y?q", "https://c/d"), "https://c/d");
        assert_eq!(join_url("https://a.b/x/y", "/z"), "https://a.b/z");
        assert_eq!(join_url("https://a.b/x/y", "z"), "https://a.b/x/z");
    }

    /// A one-request-at-a-time HTTP server: `/start` redirects to `/data`, which serves `body`
    /// with range support. Counts the requests that carried an Authorization header to /data.
    #[cfg(feature = "hub")]
    fn serve(body: Vec<u8>, requests: usize) -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut log = vec![];
            for _ in 0..requests {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let path = line.split_whitespace().nth(1).unwrap().to_string();
                let mut range = None;
                let mut auth = false;
                loop {
                    let mut h = String::new();
                    reader.read_line(&mut h).unwrap();
                    if h.trim().is_empty() {
                        break;
                    }
                    let lower = h.to_ascii_lowercase();
                    if let Some(r) = lower.strip_prefix("range: bytes=") {
                        range = Some(r.trim().trim_end_matches('-').parse::<usize>().unwrap());
                    }
                    auth |= lower.starts_with("authorization:");
                }
                log.push(format!("{path} range={range:?} auth={auth}"));
                if path == "/start" {
                    write!(
                        stream,
                        "HTTP/1.1 307 Temporary Redirect\r\nLocation: /data\r\nContent-Length: 0\r\n\r\n"
                    )
                    .unwrap();
                    continue;
                }
                match range {
                    Some(start) => {
                        write!(
                            stream,
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\nContent-Length: {}\r\n\r\n",
                            body.len() - 1,
                            body.len(),
                            body.len() - start
                        )
                        .unwrap();
                        stream.write_all(&body[start..]).unwrap();
                    }
                    None => {
                        write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                            body.len()
                        )
                        .unwrap();
                        stream.write_all(&body).unwrap();
                    }
                }
            }
            log
        });
        (base, handle)
    }

    #[cfg(feature = "hub")]
    #[test]
    fn hub_files_download_to_a_path() {
        let file = HubFile::parse("hf://org/repo/dir/model.gguf@rev").unwrap();
        assert_eq!(
            file.url("https://hf.example/"),
            "https://hf.example/org/repo/resolve/rev/dir/model.gguf"
        );
        let body: Vec<u8> = (0..5000u32).map(|i| i as u8).collect();
        let (base, server) = serve(body.clone(), 1);
        let dir = std::env::temp_dir().join(format!("semantic-image-hubdl-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let dest = dir.join("DiffusionModels/model.gguf");
        let reference = ModelRef::parse("hf://org/repo/model.gguf").unwrap();
        reference
            .download_to_with(&dest, &base, &mut |_| {})
            .unwrap();
        let log = server.join().unwrap();
        assert_eq!(log.len(), 1);
        assert!(
            log[0].starts_with("/org/repo/resolve/main/model.gguf range=None"),
            "{log:?}"
        );
        assert_eq!(fs::read(&dest).unwrap(), body);
        assert!(
            ModelRef::Local(dest.clone())
                .download_to(&dest, &mut |_| {})
                .is_err()
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(feature = "hub")]
    #[test]
    fn download_resume_and_verify() {
        let body: Vec<u8> = (0..100_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let sha = {
            let mut h = Sha256::new();
            h.update(&body);
            h.finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let dir = std::env::temp_dir().join(format!("semantic-image-hub-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("model.bin");
        // A partial earlier download.
        fs::write(dir.join("model.bin.part"), &body[..30_000]).unwrap();

        let (base, server) = serve(body.clone(), 2);
        let options = DownloadOptions {
            bearer: Some("secret".into()),
            sha256: Some(sha.to_uppercase()),
        };
        let mut reports = vec![];
        download(&format!("{base}/start"), &dest, &options, &mut |p| {
            reports.push(p)
        })
        .unwrap();
        let log = server.join().unwrap();
        assert_eq!(
            log,
            [
                "/start range=Some(30000) auth=true",
                "/data range=Some(30000) auth=false"
            ]
        );
        assert_eq!(fs::read(&dest).unwrap(), body);
        assert!(!dir.join("model.bin.part").exists());
        assert_eq!(reports[0].downloaded, 30_000);
        assert_eq!(reports[0].total, Some(100_000));
        assert!(reports.last().unwrap().verifying);

        // A wrong hash deletes the download.
        let (base, server) = serve(body.clone(), 1);
        let bad = DownloadOptions {
            bearer: None,
            sha256: Some("00".into()),
        };
        let dest2 = dir.join("other.bin");
        let e = download(&format!("{base}/data"), &dest2, &bad, &mut |_| {}).unwrap_err();
        assert!(e.to_string().contains("SHA-256 mismatch"), "{e}");
        server.join().unwrap();
        assert!(!dest2.exists() && !dir.join("other.bin.part").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
