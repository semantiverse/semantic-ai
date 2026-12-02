//! The single generation worker: one thread owns the pipelines and runs jobs in order.
//!
//! Pipelines are keyed by model set (deduplicated model files), not by preset: presets that
//! share files (`fast` and `turbo`) share one pipeline and its loaded models. A panic inside
//! a job drops that pipeline (its state is unknown), fails the job and keeps the worker
//! running.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use semantic_image_local::{CancelToken, Error, GenerateRequest, Progress, RgbImage, Txt2Img};
use tokio::sync::{mpsc, oneshot};

/// Creates the pipeline of a model set (by index), on the worker thread.
pub type PipelineFactory = Box<dyn FnMut(usize) -> anyhow::Result<Txt2Img> + Send>;

/// Makes a preset (by index) ready, downloading its missing files with progress events, and
/// returns its model set.
/// `loras` are merged into the preset's model (a separate model set).
pub type EnsureFn = Box<
    dyn FnMut(
            usize,
            &[semantic_image_local::LoraSpec],
            &mut dyn FnMut(JobEvent),
        ) -> Result<usize, Error>
        + Send,
>;

/// Downloads a file a job needs besides its model set (the upscaler), reporting the transfer
/// as [`JobEvent::Download`]s.
pub type Prefetch = Box<dyn Fn(&mut dyn FnMut(JobEvent)) -> Result<(), Error> + Send + Sync>;

/// One request: `n` images of one preset.
pub struct Job {
    /// The preset's model set, or `None` if its files must be downloaded first.
    pub model_set: Option<usize>,
    pub preset: usize,
    /// LoRAs of the request, merged on top of the preset's (`model_set` is then `None`).
    pub loras: Vec<semantic_image_local::LoraSpec>,
    /// Files to download before the job runs (a missing upscaler).
    pub prefetch: Option<Prefetch>,
    pub req: GenerateRequest,
    pub n: u32,
    pub cancel: CancelToken,
    pub reply: oneshot::Sender<Result<Vec<RgbImage>, Error>>,
    /// The job's place in submission order (see [`Stats::serving`]).
    pub ticket: u64,
    /// Live progress for streaming clients.
    pub events: Option<mpsc::UnboundedSender<JobEvent>>,
    /// Send step previews with the events.
    pub preview: bool,
    /// A user workflow (or `wf-*` preset), compiled and with its images: run instead of
    /// `req` (WORKFLOW_GRAPH_PLAN.md §9).
    pub workflow: Option<Box<WorkflowJob>>,
}

/// A compiled workflow and its input images.
pub struct WorkflowJob {
    pub ops: semantic_image_core::workflow::OpGraph,
    pub inputs: semantic_image_local::exec::Inputs,
}

/// Progress of a running job, with seconds since it started.
#[derive(Debug, Clone)]
pub enum JobEvent {
    Started,
    Progress {
        progress: Progress,
        elapsed: f64,
    },
    /// Image `index` of the batch is done.
    Image {
        index: u32,
        image: RgbImage,
    },
    /// A model file is being downloaded for this job.
    Download(super::registry::Transfer),
    /// A live preview of a step's denoised prediction (only with [`Job::preview`]).
    Preview(semantic_image_local::Preview),
    /// Waiting for the GPU lock (`serve --gpu-lock`): another process is using the GPU.
    WaitingForGpu,
}

/// An exclusive advisory lock (`flock`) on a file, held while a job uses the GPU, so that the
/// server and other GPU jobs (benchmark scripts using `flock(1)` on the same file) take turns.
pub struct GpuLock {
    path: std::path::PathBuf,
}

/// The held lock; dropping it releases the lock.
pub struct GpuLockGuard(std::fs::File);

impl GpuLock {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Takes the lock, calling `waiting` once if it is held by another process and checking
    /// `cancel` while waiting.
    pub fn acquire(
        &self,
        cancel: &CancelToken,
        waiting: &mut dyn FnMut(),
    ) -> Result<GpuLockGuard, Error> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| Error::Config(format!("GPU lock {}: {e}", self.path.display())))?;
        let mut announced = false;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(GpuLockGuard(file)),
                Err(std::fs::TryLockError::WouldBlock) => {
                    if !announced {
                        tracing::info!("waiting for the GPU lock {}", self.path.display());
                        waiting();
                        announced = true;
                    }
                    cancel.check()?;
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
                Err(std::fs::TryLockError::Error(e)) => {
                    return Err(Error::Config(format!(
                        "GPU lock {}: {e}",
                        self.path.display()
                    )));
                }
            }
        }
    }
}

impl Drop for GpuLockGuard {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// The worker's state and counters, for `/health`, logs and tests.
#[derive(Debug, Default)]
pub struct Stats {
    pub started: AtomicU64,
    pub completed: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    /// Jobs that panicked (each also counted as failed).
    pub panicked: AtomicU64,
    /// A job is running.
    pub busy: AtomicBool,
    /// The worker thread has exited (it should not while the server runs).
    pub stopped: AtomicBool,
    /// The ticket of the last job taken from the queue (run or skipped).
    pub serving: AtomicU64,
    /// Tickets of the jobs waiting in the queue, with their estimated duration in seconds
    /// (0 if unknown). A cancelled job leaves at once, before the worker skips it.
    pub waiting: std::sync::Mutex<std::collections::BTreeMap<u64, f64>>,
    /// The running job's estimated remaining seconds, when it was estimated (streaming jobs
    /// only).
    pub running_eta: std::sync::Mutex<Option<(f64, std::time::Instant)>>,
}

impl Stats {
    pub fn enqueue(&self, ticket: u64, estimate: f64) {
        self.waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(ticket, estimate);
    }

    pub fn dequeue(&self, ticket: u64) {
        self.waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ticket);
    }

    pub fn set_running_eta(&self, eta: Option<f64>) {
        *self.running_eta.lock().unwrap_or_else(|e| e.into_inner()) =
            eta.map(|e| (e, std::time::Instant::now()));
    }

    /// The running job's estimated remaining seconds now (0 if unknown).
    pub fn running_left(&self) -> f64 {
        match *self.running_eta.lock().unwrap_or_else(|e| e.into_inner()) {
            Some((eta, at)) => (eta - at.elapsed().as_secs_f64()).max(0.0),
            None => 0.0,
        }
    }

    /// `(jobs ahead of `ticket` still waiting, their estimated seconds)`.
    pub fn ahead_of(&self, ticket: u64) -> (u64, f64) {
        let waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        waiting
            .range(..ticket)
            .fold((0, 0.0), |(n, s), (_, e)| (n + 1, s + e))
    }
}

/// Starts the worker thread with a queue of `capacity` waiting jobs (the running one not
/// counted). The thread exits when all senders are dropped.
#[cfg(test)]
pub fn spawn(
    factory: PipelineFactory,
    ensure: EnsureFn,
    model_sets: usize,
    capacity: usize,
    stats: Arc<Stats>,
) -> (mpsc::Sender<Job>, std::thread::JoinHandle<()>) {
    spawn_with_lock(factory, ensure, model_sets, capacity, stats, None)
}

/// [`spawn`], holding `gpu_lock` (if any) while each job runs on the GPU.
pub fn spawn_with_lock(
    mut factory: PipelineFactory,
    mut ensure: EnsureFn,
    model_sets: usize,
    capacity: usize,
    stats: Arc<Stats>,
    gpu_lock: Option<GpuLock>,
) -> (mpsc::Sender<Job>, std::thread::JoinHandle<()>) {
    let (tx, mut rx) = mpsc::channel::<Job>(capacity.max(1));
    let handle = std::thread::Builder::new()
        .name("image-worker".into())
        .spawn(move || {
            /// Marks the worker stopped however the thread ends.
            struct Stopped(Arc<Stats>);
            impl Drop for Stopped {
                fn drop(&mut self) {
                    self.0.stopped.store(true, Ordering::SeqCst);
                    self.0.busy.store(false, Ordering::SeqCst);
                }
            }
            let _stopped = Stopped(stats.clone());
            let mut pipelines: Vec<Option<Txt2Img>> = (0..model_sets).map(|_| None).collect();
            while let Some(job) = rx.blocking_recv() {
                stats.serving.fetch_max(job.ticket, Ordering::SeqCst);
                stats.dequeue(job.ticket);
                if job.cancel.is_cancelled() || job.reply.is_closed() {
                    stats.cancelled.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                stats.started.fetch_add(1, Ordering::Relaxed);
                stats.busy.store(true, Ordering::SeqCst);
                let started = Instant::now();
                let result = match catch_unwind(AssertUnwindSafe(|| {
                    run(
                        &mut factory,
                        &mut ensure,
                        &mut pipelines,
                        &job,
                        gpu_lock.as_ref(),
                    )
                })) {
                    Ok(result) => result,
                    Err(panic) => {
                        let message = panic
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| panic.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".into());
                        tracing::error!("job panicked: {message}; dropping its pipeline");
                        stats.panicked.fetch_add(1, Ordering::Relaxed);
                        // The pipeline may be inconsistent: drop it (and survive a panic in
                        // its drop), the next job loads it again.
                        let slot = job
                            .model_set
                            .and_then(|set| pipelines.get_mut(set))
                            .and_then(Option::take);
                        let _ = catch_unwind(AssertUnwindSafe(move || drop(slot)));
                        Err(Error::Image(format!("internal error: {message}")))
                    }
                };
                match &result {
                    Ok(_) => {
                        stats.completed.fetch_add(1, Ordering::Relaxed);
                        tracing::info!("job done in {:.1?}", started.elapsed());
                    }
                    Err(Error::Cancelled) => {
                        stats.cancelled.fetch_add(1, Ordering::Relaxed);
                        tracing::info!("job cancelled after {:.1?}", started.elapsed());
                    }
                    Err(e) => {
                        stats.failed.fetch_add(1, Ordering::Relaxed);
                        tracing::warn!("job failed: {e}");
                    }
                }
                // Give memory back before idling: models not kept, the device's buffer pool,
                // freed host pages.
                let mut status = None;
                for p in pipelines.iter_mut().flatten() {
                    status = Some(p.release_idle());
                }
                if let Some(s) = status {
                    let gb = semantic_image_local::memory::gb;
                    tracing::info!(
                        "released: footprint {:.2} GB (falling while Metal frees), Metal allocated \
                         {:.2} GB, {:.1} GB free, pressure {}",
                        gb(s.footprint.unwrap_or(0)),
                        gb(s.metal_allocated.unwrap_or(0)),
                        gb(s.available.unwrap_or(0)),
                        s.pressure_name().unwrap_or("-"),
                    );
                }
                stats.busy.store(false, Ordering::SeqCst);
                let _ = job.reply.send(result);
            }
        })
        .expect("spawning the worker thread");
    (tx, handle)
}

fn run(
    factory: &mut PipelineFactory,
    ensure: &mut EnsureFn,
    pipelines: &mut Vec<Option<Txt2Img>>,
    job: &Job,
    gpu_lock: Option<&GpuLock>,
) -> Result<Vec<RgbImage>, Error> {
    let send_event = |event: JobEvent| {
        if let Some(events) = &job.events {
            let _ = events.send(event);
        }
    };
    if job.events.is_some() {
        send_event(JobEvent::Started);
    }
    // A model not downloaded yet: download it first, as part of this job.
    let model_set = match job.model_set {
        Some(set) => set,
        None => ensure(job.preset, &job.loras, &mut |e| send_event(e))?,
    };
    if let Some(prefetch) = &job.prefetch {
        prefetch(&mut |e| send_event(e))?;
    }
    // The GPU lock, held until this function returns (downloads above do not need it).
    let _gpu = match gpu_lock {
        Some(lock) => Some(lock.acquire(&job.cancel, &mut || send_event(JobEvent::WaitingForGpu))?),
        None => None,
    };
    // Model sets are added at runtime (presets whose downloads finished).
    if model_set >= pipelines.len() {
        pipelines.resize_with(model_set + 1, || None);
    }
    // Only one model set may be resident: release the others first.
    for (i, p) in pipelines.iter_mut().enumerate() {
        if i != model_set
            && let Some(p) = p
        {
            p.unload()?;
        }
    }
    let pipeline = match &mut pipelines[model_set] {
        Some(p) => p,
        slot => slot.insert(
            factory(model_set).map_err(|e| Error::Config(format!("loading the models: {e:#}")))?,
        ),
    };
    if let (true, Some(events)) = (job.preview, &job.events) {
        let events = events.clone();
        pipeline.set_preview(Some(Box::new(move |p| {
            let _ = events.send(JobEvent::Preview(p));
        })));
    }
    let mut images = Vec::with_capacity(job.n as usize);
    let started = Instant::now();
    let send = |event: JobEvent| {
        if let Some(events) = &job.events {
            let _ = events.send(event);
        }
    };
    let mut progress = |p: Progress| {
        if let Progress::Step { i, n, sigma } = p {
            tracing::debug!("step {}/{n} sigma {sigma:.4}", i + 1);
        }
        send(JobEvent::Progress {
            progress: p,
            elapsed: started.elapsed().as_secs_f64(),
        });
    };
    let mut on_image = |index, image: RgbImage| {
        if job.events.is_some() {
            send(JobEvent::Image {
                index,
                image: image.clone(),
            });
        }
        images.push(image);
        Ok(())
    };
    let result = match &job.workflow {
        Some(w) => pipeline.run_ops(&w.ops, &w.inputs, &mut progress, &job.cancel, &mut on_image),
        None => pipeline.generate_batch(&job.req, job.n, &mut progress, &job.cancel, &mut on_image),
    };
    pipeline.set_preview(None);
    result?;
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_lock_waits_for_other_holders_and_releases() {
        let path = std::env::temp_dir().join(format!("gpu-lock-test-{}", std::process::id()));
        // Another process (here: another open file description) holds the lock.
        let other = std::fs::File::create(&path).unwrap();
        other.lock().unwrap();
        let lock = GpuLock::new(&path);
        let waited = Arc::new(AtomicBool::new(false));
        let w = waited.clone();
        let handle = std::thread::spawn(move || {
            let guard = lock
                .acquire(&CancelToken::new(), &mut || w.store(true, Ordering::SeqCst))
                .unwrap();
            drop(guard);
        });
        std::thread::sleep(std::time::Duration::from_millis(600));
        assert!(waited.load(Ordering::SeqCst));
        assert!(!handle.is_finished());
        other.unlock().unwrap();
        handle.join().unwrap();
        // Released: the other holder gets it again at once.
        other.try_lock().unwrap();
        other.unlock().unwrap();

        // Cancelling while waiting stops the wait.
        other.lock().unwrap();
        let cancel = CancelToken::new();
        cancel.cancel();
        let r = GpuLock::new(&path).acquire(&cancel, &mut || {});
        assert!(matches!(r, Err(Error::Cancelled)));
        let _ = std::fs::remove_file(&path);
    }
}
