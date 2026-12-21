//! The served presets and their state (ready, downloading, not downloaded, failed), and the
//! model downloads.
//!
//! A preset whose files are missing is still accepted: its job downloads the files first (a
//! phase of the job, with progress), then runs. A file being downloaded already (by another
//! job or the startup downloads) is waited for, not downloaded twice. There are no fallback
//! models: a model id always means that model.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use axum::http::StatusCode;
use semantic_image_core::hub::DownloadProgress;
use semantic_image_local::ModelPaths;
use serde_json::{Value, json};

use super::ApiError;
use crate::presets::{ModelFile, Preset};

/// The state of one preset.
#[derive(Debug, Clone, PartialEq)]
pub enum PresetState {
    /// Servable with `model_set`, whose diffusion model is `dit` (a file name).
    Ready { model_set: usize, dit: String },
    /// Its files are being downloaded (by a job or at startup).
    Downloading,
    /// Its files are missing; a job for it downloads them first.
    Missing { download_gb: f32 },
    /// Not servable.
    Failed { error: String },
}

/// The progress of one file download.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Transfer {
    pub file: String,
    pub downloaded: u64,
    pub total: Option<u64>,
    /// Bytes per second over this download so far.
    pub speed: f64,
    pub verifying: bool,
    /// `Some` once finished: `Ok` or the error.
    pub finished: Option<Result<(), String>>,
}

impl Transfer {
    pub fn percent(&self) -> Option<f64> {
        self.total
            .filter(|&t| t > 0)
            .map(|t| (100.0 * self.downloaded as f64 / t as f64 * 10.0).round() / 10.0)
    }

    /// Seconds left at the current speed.
    pub fn eta(&self) -> Option<f64> {
        let total = self.total?;
        (self.speed > 0.0).then(|| total.saturating_sub(self.downloaded) as f64 / self.speed)
    }

    pub fn json(&self) -> Value {
        json!({
            "file": self.file,
            "downloaded": self.downloaded,
            "total": self.total,
            "percent": self.percent(),
            "speed_bps": self.speed.round(),
            "eta_s": self.eta().map(|e| e.round()),
            "verifying": self.verifying,
        })
    }
}

/// A download in progress, shared by everyone waiting for the file.
#[derive(Debug, Default)]
struct Shared {
    state: Mutex<Transfer>,
    changed: Condvar,
}

#[derive(Debug, Default)]
struct Downloads {
    /// By file reference.
    active: HashMap<String, Arc<Shared>>,
    done: Vec<String>,
    failed: Vec<(String, String)>,
}

/// Downloads one model file, reporting progress.
pub type DownloadFn<'a> =
    dyn Fn(&ModelFile, &mut dyn FnMut(DownloadProgress)) -> anyhow::Result<()> + 'a;

/// The presets of a server.
#[derive(Debug)]
pub struct Registry {
    presets: Vec<&'static Preset>,
    states: Mutex<Vec<PresetState>>,
    model_sets: Mutex<Vec<ModelPaths>>,
    downloads: Mutex<Downloads>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Registry {
    /// Presets in their initial state, all failed until set.
    pub fn new(presets: Vec<&'static Preset>) -> Self {
        let states = presets
            .iter()
            .map(|_| PresetState::Failed {
                error: "not resolved".into(),
            })
            .collect();
        Self {
            presets,
            states: Mutex::new(states),
            model_sets: Mutex::default(),
            downloads: Mutex::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.presets.len()
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.presets.iter().map(|p| p.name).collect()
    }

    /// A preset by id (`<model>-<mode>`), by model id (its default mode, or its first served
    /// mode) or by an old alias (`quality`, `fast`, ...).
    pub fn find(&self, name: &str) -> Option<usize> {
        let name = crate::presets::aliases()
            .iter()
            .find(|(alias, _)| *alias == name)
            .map_or(name, |(_, target)| *target);
        let by = |f: &dyn Fn(&Preset) -> bool| self.presets.iter().position(|p| f(p));
        by(&|p| p.name == name)
            .or_else(|| by(&|p| p.model == name && p.default_mode))
            .or_else(|| by(&|p| p.model == name))
    }

    pub fn preset(&self, i: usize) -> &'static Preset {
        self.presets[i]
    }

    pub fn state(&self, i: usize) -> PresetState {
        lock(&self.states)[i].clone()
    }

    pub fn set_state(&self, i: usize, state: PresetState) {
        lock(&self.states)[i] = state;
    }

    /// The index of a model set, added unless an identical one exists (presets sharing their
    /// files share one pipeline).
    pub fn add_model_set(&self, paths: ModelPaths) -> usize {
        let mut sets = lock(&self.model_sets);
        match sets.iter().position(|p| *p == paths) {
            Some(i) => i,
            None => {
                sets.push(paths);
                sets.len() - 1
            }
        }
    }

    /// The pipeline slot of a model set (a workflow's resolved files): an existing one with
    /// the same files, or a new one. Only one model set is resident at a time (the worker
    /// releases the others).
    pub fn intern(&self, paths: ModelPaths) -> usize {
        self.add_model_set(paths)
    }

    /// Marks preset `i` ready with these files.
    pub fn set_ready(&self, i: usize, paths: ModelPaths) -> usize {
        let dit = paths
            .dit
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let model_set = self.add_model_set(paths);
        self.set_state(i, PresetState::Ready { model_set, dit });
        model_set
    }

    pub fn model_paths(&self, set: usize) -> Option<ModelPaths> {
        lock(&self.model_sets).get(set).cloned()
    }

    /// Whether any preset is servable now or may become so.
    pub fn any_usable(&self) -> bool {
        lock(&self.states)
            .iter()
            .any(|s| !matches!(s, PresetState::Failed { .. }))
    }

    /// What a job for preset `i` runs on: `Some(model set)` when ready, `None` when its files
    /// must be downloaded first (by the job), or a 503 if it cannot run at all.
    pub fn job_target(&self, i: usize) -> Result<Option<usize>, ApiError> {
        match self.state(i) {
            PresetState::Ready { model_set, .. } => Ok(Some(model_set)),
            PresetState::Downloading | PresetState::Missing { .. } => Ok(None),
            PresetState::Failed { error } => Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "the model {:?} is not available: {error}",
                    self.presets[i].name
                ),
            )
            .code("model_unavailable")),
        }
    }

    /// Makes preset `i` ready: downloads each of `missing` (or waits for a download of it
    /// already running), reporting progress, then resolves its files. On failure the preset
    /// goes back to not downloaded (a partial file stays for resuming) and the error is
    /// returned.
    pub fn ensure(
        &self,
        i: usize,
        missing: Vec<ModelFile>,
        download: &DownloadFn<'_>,
        resolve: &dyn Fn() -> Result<ModelPaths, String>,
        report: &mut dyn FnMut(&Transfer),
    ) -> Result<usize, String> {
        if let PresetState::Ready { model_set, .. } = self.state(i) {
            return Ok(model_set);
        }
        let download_gb = missing.iter().map(|f| f.size_gb).sum();
        self.set_state(i, PresetState::Downloading);
        for file in &missing {
            if let Err(e) = self.fetch(file, download, report) {
                self.set_state(i, PresetState::Missing { download_gb });
                return Err(e);
            }
        }
        match resolve() {
            Ok(paths) => Ok(self.set_ready(i, paths)),
            Err(e) => {
                self.set_state(i, PresetState::Missing { download_gb });
                Err(e)
            }
        }
    }

    /// Downloads a file, or waits for the download of it that is already running.
    pub fn fetch(
        &self,
        file: &ModelFile,
        download: &DownloadFn<'_>,
        report: &mut dyn FnMut(&Transfer),
    ) -> Result<(), String> {
        let label = file.local_names[0].to_string();
        let (shared, owner) = {
            let mut d = lock(&self.downloads);
            if d.done.iter().any(|f| *f == file.reference) {
                return Ok(());
            }
            match d.active.get(file.reference) {
                Some(shared) => (shared.clone(), false),
                None => {
                    let shared = Arc::new(Shared::default());
                    lock(&shared.state).file = label.clone();
                    d.active.insert(file.reference.to_string(), shared.clone());
                    (shared, true)
                }
            }
        };
        if !owner {
            // Someone else downloads it: follow their progress.
            let mut state = lock(&shared.state);
            loop {
                report(&state);
                if let Some(result) = &state.finished {
                    return result.clone();
                }
                state = shared
                    .changed
                    .wait_timeout(state, std::time::Duration::from_millis(500))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        }
        tracing::info!("downloading {label} ({:.1} GB)", file.size_gb);
        let started = Instant::now();
        let mut first: Option<u64> = None;
        let result = download(file, &mut |p| {
            let mut state = lock(&shared.state);
            let base = *first.get_or_insert(p.downloaded);
            let secs = started.elapsed().as_secs_f64();
            state.downloaded = p.downloaded;
            state.total = p.total;
            state.verifying = p.verifying;
            if secs > 0.5 {
                state.speed = (p.downloaded - base) as f64 / secs;
            }
            report(&state);
            shared.changed.notify_all();
        })
        .map_err(|e| format!("downloading {label}: {e:#}"));
        {
            let mut state = lock(&shared.state);
            state.finished = Some(result.clone());
            report(&state);
        }
        shared.changed.notify_all();
        let mut d = lock(&self.downloads);
        d.active.remove(file.reference);
        match &result {
            Ok(()) => {
                tracing::info!("downloaded {label}");
                d.done.push(file.reference.to_string());
            }
            Err(e) => {
                tracing::warn!("{e}");
                d.failed.push((label, e.clone()));
            }
        }
        result
    }

    /// The download of the first file still running, if any.
    fn active(&self) -> Option<Transfer> {
        let d = lock(&self.downloads);
        d.active.values().next().map(|s| lock(&s.state).clone())
    }

    /// The OpenAI model object of preset `i`, with this server's status fields.
    pub fn model_json(&self, i: usize) -> Value {
        let p = self.presets[i];
        let mut v = json!({
            "id": p.name,
            "object": "model",
            "created": 0,
            "owned_by": "semantic-image",
            // The catalog model and its mode (the id is `<model>-<mode>`).
            "model": p.model,
            "model_name": p.model_name,
            "model_description": p.model_description,
            "mode": p.mode,
            "default_mode": p.default_mode,
            "discovered": p.discovered,
            "description": p.description,
            "family": p.family.name(),
            "loras": p.loras.iter().map(|(l, s)| json!({"file": l.local_names[0], "strength": s})).collect::<Vec<_>>(),
            // What a request without overrides uses (for clients such as the web UI).
            "defaults": {
                "width": p.width,
                "height": p.height,
                "negative_prompt": p.negative,
                // An example in the model's style, for an empty prompt field (not applied).
                "prompt": p.example_prompt,
                "steps": p.steps,
                "cfg": p.cfg,
                "sampler": p.sampler.name(),
                "scheduler": p.scheduler.name(),
                "multires": p.multires.map(|(size, steps)| json!({"size": size, "steps": steps})),
                "shift": p.shift,
                "prompt_prefix": p.prompt_prefix,
            },
            "dit": p.dit.local_names[0],
            // Reference images (character consistency): how many this mode takes.
            // Inpainting with an edit LoRA: an init image and a mask (`/v1/images/edits`).
            "inpaint": p.inpaint_mode().then(|| json!({
                "method": "edit",
                "description": "Repaints the masked area of the image from the prompt (describe \
                    what should be there, or the whole image); the rest is kept pixel for pixel.",
            })),
            "reference": p.reference.filter(|_| p.takes_references()).map(|r| json!({
                "recipe": r.recipe,
                // One character; several images are views of that same character.
                "characters": 1,
                "description": "1-3 photos of ONE character. Describe the new scene in the \
                    prompt and refer to the character naturally (\"the woman\", \"he\"); the \
                    photos are numbered \"Picture 1...\" in the template automatically. More \
                    than one photo = more views of the same character (experimental). Optional \
                    crop per image.",
                "max_images": r.max_images,
                "validated_images": r.validated_images,
                // More views than validated work but are experimental.
                "experimental_above": r.validated_images,
                "adapter": r.adapter.local_names[0],
                "vision": r.vision.local_names[0],
            })),
        });
        let extra = match self.state(i) {
            PresetState::Ready { dit, .. } => json!({"status": "ready", "dit": dit}),
            PresetState::Downloading => json!({
                "status": "downloading",
                "download": self.active().map(|t| t.json()),
            }),
            PresetState::Missing { download_gb } => {
                json!({"status": "missing", "download_gb": download_gb})
            }
            PresetState::Failed { error } => json!({"status": "failed", "error": error}),
        };
        let obj = v.as_object_mut().expect("an object");
        for (k, val) in extra.as_object().expect("an object") {
            obj.insert(k.clone(), val.clone());
        }
        v
    }

    /// The downloads, for `/health`.
    pub fn downloads_json(&self) -> Value {
        let d = lock(&self.downloads);
        json!({
            "active": d.active.values().map(|s| lock(&s.state).json()).collect::<Vec<_>>(),
            "done": d.done,
            "failed": d.failed.iter().map(|(f, e)| json!({"file": f, "error": e})).collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    fn paths(dit: &str) -> ModelPaths {
        ModelPaths {
            dit: dit.into(),
            text_encoder: "te.gguf".into(),
            tokenizer: None,
            t5_tokenizer: None,
            loras: Vec::new(),
            vae: "vae.safetensors".into(),
            reference: None,
        }
    }

    #[test]
    fn ensure_downloads_once_and_shares() {
        let list: Vec<_> = ["krea2turbo-turbo", "krea2turbo-fast", "krea2raw"]
            .iter()
            .map(|n| presets::preset(n).unwrap())
            .collect();
        let turbo = list[0].dit;
        let registry = Arc::new(Registry::new(list.clone()));
        for i in 0..3 {
            registry.set_state(i, PresetState::Missing { download_gb: 8.3 });
        }
        assert_eq!(registry.job_target(0).unwrap(), None);

        // Two jobs need the same file at once: one downloads, the other waits for it.
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let download = {
            let calls = calls.clone();
            let gate = gate.clone();
            move |_: &ModelFile, progress: &mut dyn FnMut(DownloadProgress)| {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                progress(DownloadProgress {
                    downloaded: 50,
                    total: Some(100),
                    verifying: false,
                });
                let (lock_, cv) = &*gate;
                let mut open = lock(lock_);
                while !*open {
                    open = cv.wait(open).unwrap();
                }
                progress(DownloadProgress {
                    downloaded: 100,
                    total: Some(100),
                    verifying: false,
                });
                Ok(())
            }
        };
        let r2 = registry.clone();
        let d2 = download.clone();
        let other = std::thread::spawn(move || {
            let mut seen = vec![];
            let set = r2.ensure(1, vec![turbo], &d2, &|| Ok(paths("turbo.gguf")), &mut |t| {
                seen.push(t.downloaded)
            });
            (set, seen)
        });
        // Wait until the other thread's download runs, then attach to it.
        while registry.active().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(matches!(registry.state(1), PresetState::Downloading));
        assert_eq!(registry.model_json(1)["download"]["percent"], 50.0);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                *lock(&gate.0) = true;
                gate.1.notify_all();
            })
        };
        let mut seen = vec![];
        let set = registry
            .ensure(
                0,
                vec![turbo],
                &download,
                &|| Ok(paths("turbo.gguf")),
                &mut |t| seen.push(t.downloaded),
            )
            .unwrap();
        opener.join().unwrap();
        let (other_set, _) = other.join().unwrap();
        assert_eq!(other_set.unwrap(), set);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(seen.contains(&100), "{seen:?}");
        assert_eq!(registry.job_target(0).unwrap(), Some(set));
        // Done files are not fetched again.
        assert!(registry.fetch(&turbo, &download, &mut |_| {}).is_ok());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // A failed download: the job fails, the preset is downloadable again.
        let raw = list[2].dit;
        let err = registry
            .ensure(
                2,
                vec![raw],
                &|_, _| Err(anyhow::anyhow!("network down")),
                &|| Ok(paths("raw.gguf")),
                &mut |_| {},
            )
            .unwrap_err();
        assert!(err.contains("network down"), "{err}");
        assert!(matches!(registry.state(2), PresetState::Missing { .. }));
        assert_eq!(registry.downloads_json()["failed"][0]["error"], err);
    }
}
