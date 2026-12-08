//! Single inference thread, with priority checked at every forward.
use std::{
    collections::{HashMap, HashSet, VecDeque, hash_map::Entry},
    io,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex, PoisonError},
    thread,
};

use semantic_embed_local::{EmbedError, Encoded, InputType, plan_batches};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use super::models::{Model, Target};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Operation {
    Embed { role: InputType, dims: u32 },
    Rerank,
}

pub(super) enum Output {
    Vector(Vec<f32>),
    Logit(f32),
}

pub(super) enum Reply {
    Complete(Vec<Output>),
    Failed(Failure),
}

#[derive(Clone)]
pub(super) enum Failure {
    Input(String),
    Internal,
}

pub(super) struct Job {
    target: Arc<Target>,
    operation: Operation,
    inputs: Vec<Encoded>,
    done: oneshot::Sender<Reply>,
    slot: Option<OwnedSemaphorePermit>,
}

impl Job {
    pub fn new(
        target: Arc<Target>,
        operation: Operation,
        inputs: Vec<Encoded>,
    ) -> (Self, oneshot::Receiver<Reply>) {
        let (done, receiver) = oneshot::channel();
        (
            Self {
                target,
                operation,
                inputs,
                done,
                slot: None,
            },
            receiver,
        )
    }

    fn finish(mut self, reply: Reply) {
        drop(self.slot.take());
        let _ = self.done.send(reply);
    }

    fn is_interactive(&self) -> bool {
        self.operation == Operation::Rerank || self.inputs.len() <= 8
    }

    fn coalesces_with(&self, other: &Self) -> bool {
        self.target.spec.id == other.target.spec.id && self.operation == other.operation
    }
}

pub(super) struct Queue(Arc<Shared>);

struct Shared {
    capacity: usize,
    slots: Arc<Semaphore>,
    #[cfg(test)]
    submitted: tokio::sync::Notify,
    lanes: Mutex<Lanes>,
    ready: Condvar,
}

#[derive(Default)]
struct Lanes {
    interactive: VecDeque<Job>,
    bulk: VecDeque<Job>,
}

impl Lanes {
    fn prune(&mut self) {
        self.interactive.retain(|job| !job.done.is_closed());
        self.bulk.retain(|job| !job.done.is_closed());
    }

    fn take_bulk(&mut self) -> Option<Vec<Job>> {
        self.bulk.retain(|job| !job.done.is_closed());
        let first = self.bulk.pop_front()?;
        let mut jobs = vec![first];
        let mut rest = VecDeque::new();
        while let Some(job) = self.bulk.pop_front() {
            if jobs[0].coalesces_with(&job) {
                jobs.push(job);
            } else {
                rest.push_back(job);
            }
        }
        self.bulk = rest;
        Some(jobs)
    }
}

impl Queue {
    fn new(capacity: usize) -> Self {
        Self(Arc::new(Shared {
            capacity,
            slots: Arc::new(Semaphore::new(capacity)),
            #[cfg(test)]
            submitted: tokio::sync::Notify::new(),
            lanes: Mutex::default(),
            ready: Condvar::new(),
        }))
    }

    pub fn capacity(&self) -> usize {
        self.0.capacity
    }

    pub fn check_available(&self) -> Result<(), SubmitError> {
        let mut lanes = self.0.lanes.lock().unwrap_or_else(PoisonError::into_inner);
        lanes.prune();
        if self.is_closed() {
            Err(SubmitError::Closed)
        } else if self.0.slots.available_permits() == 0 {
            Err(SubmitError::Full)
        } else {
            Ok(())
        }
    }

    pub fn is_closed(&self) -> bool {
        self.0.slots.is_closed()
    }

    pub fn close(&self) {
        self.0.close();
    }

    pub fn try_submit(&self, mut job: Job) -> Result<(), SubmitError> {
        let mut lanes = self.0.lanes.lock().unwrap_or_else(PoisonError::into_inner);
        lanes.prune();
        job.slot = Some(self.0.slots.clone().try_acquire_owned()?);
        if job.is_interactive() {
            lanes.interactive.push_back(job);
        } else {
            lanes.bulk.push_back(job);
        }
        self.0.ready.notify_one();
        #[cfg(test)]
        self.0.submitted.notify_one();
        Ok(())
    }

    #[cfg(test)]
    pub async fn submitted(&self) {
        self.0.submitted.notified().await;
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.0.close();
    }
}

impl Shared {
    fn close(&self) {
        let mut lanes = self.lanes.lock().unwrap_or_else(PoisonError::into_inner);
        self.slots.close();
        lanes.interactive.clear();
        lanes.bulk.clear();
        self.ready.notify_one();
    }
}

#[derive(Debug)]
pub(super) enum SubmitError {
    Full,
    Closed,
}

impl From<tokio::sync::TryAcquireError> for SubmitError {
    fn from(error: tokio::sync::TryAcquireError) -> Self {
        match error {
            tokio::sync::TryAcquireError::NoPermits => Self::Full,
            tokio::sync::TryAcquireError::Closed => Self::Closed,
        }
    }
}

pub(super) type Loaded = Arc<Mutex<HashSet<&'static str>>>;

pub(super) struct Worker {
    pub queue: Queue,
    pub startup: oneshot::Receiver<Result<(), EmbedError>>,
    pub thread: thread::JoinHandle<()>,
}

// Close the queue if initialization fails or the worker exits unexpectedly.
struct CloseOnExit(Arc<Shared>);

impl Drop for CloseOnExit {
    fn drop(&mut self) {
        self.0.close();
    }
}

pub(super) fn spawn(
    capacity: usize,
    preload: Vec<Arc<Target>>,
    loaded: Loaded,
) -> io::Result<Worker> {
    let queue = Queue::new(capacity);
    let shared = queue.0.clone();
    let (ready, startup) = oneshot::channel();
    let thread = thread::Builder::new()
        .name("embedding-inference".into())
        .spawn(move || {
            let _guard = CloseOnExit(shared.clone());
            let mut backend = Local {
                models: HashMap::new(),
                loaded,
            };
            let result = preload
                .iter()
                .try_for_each(|target| backend.load_safely(target));
            let started = result.is_ok();
            if ready.send(result).is_ok() && started {
                run(&shared, &mut backend);
            }
        })?;
    Ok(Worker {
        queue,
        startup,
        thread,
    })
}

pub(super) trait Backend {
    fn limits(&mut self, target: &Target) -> Result<(usize, usize), EmbedError>;
    fn forward(
        &mut self,
        target: &Target,
        operation: Operation,
        inputs: &[Encoded],
    ) -> Result<Vec<Output>, EmbedError>;

    fn reset(&mut self, _target: &Target) {}
}

struct Local {
    models: HashMap<&'static str, Model>,
    loaded: Loaded,
}

impl Local {
    fn load_safely(&mut self, target: &Target) -> Result<(), EmbedError> {
        if let Entry::Vacant(entry) = self.models.entry(target.spec.id) {
            let model = catch_unwind(AssertUnwindSafe(|| target.load()))
                .map_err(|_| EmbedError::Inference("model load panicked".into()))??;
            entry.insert(model);
            self.loaded.lock().unwrap().insert(target.spec.id);
        }
        Ok(())
    }
}

impl Backend for Local {
    fn limits(&mut self, target: &Target) -> Result<(usize, usize), EmbedError> {
        self.load_safely(target)?;
        Ok(match &self.models[target.spec.id] {
            Model::Embedder(model) => {
                let info = model.info();
                (info.max_batch_items, info.max_batch_tokens)
            }
            Model::Reranker(model) => model.batch_limits(),
        })
    }

    fn forward(
        &mut self,
        target: &Target,
        operation: Operation,
        inputs: &[Encoded],
    ) -> Result<Vec<Output>, EmbedError> {
        self.load_safely(target)?;
        match (&self.models[target.spec.id], operation) {
            (Model::Embedder(model), Operation::Embed { dims, .. }) => Ok(model
                .embed_encoded(inputs, Some(dims))?
                .into_iter()
                .map(Output::Vector)
                .collect()),
            (Model::Reranker(model), Operation::Rerank) => Ok(model
                .logits_encoded(inputs)?
                .into_iter()
                .map(Output::Logit)
                .collect()),
            _ => Err(EmbedError::Inference("job/model kind mismatch".into())),
        }
    }

    fn reset(&mut self, target: &Target) {
        self.models.remove(target.spec.id);
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(target.spec.id);
    }
}

fn run(shared: &Shared, backend: &mut impl Backend) {
    let mut bulk = None::<Work>;
    let mut interactive = None::<Work>;

    loop {
        // Keep any partially processed bulk set parked while interactive jobs are ready.
        let mut lanes = shared.lanes.lock().unwrap_or_else(PoisonError::into_inner);
        if shared.slots.is_closed() {
            return;
        }
        if let Some(work) = &mut interactive {
            drop(lanes);
            if work.step(backend) {
                interactive = None;
            }
        } else if let Some(job) = lanes.interactive.pop_front() {
            drop(lanes);
            interactive = Work::new(vec![job], backend);
        } else if let Some(work) = &mut bulk {
            drop(lanes);
            if work.step(backend) {
                bulk = None;
            }
        } else if let Some(jobs) = lanes.take_bulk() {
            drop(lanes);
            bulk = Work::new(jobs, backend);
        } else {
            drop(
                shared
                    .ready
                    .wait(lanes)
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }
    }
}

struct Pending {
    job: Job,
    remaining: usize,
    outputs: Vec<Option<Output>>,
}

struct Work {
    target: Arc<Target>,
    operation: Operation,
    jobs: Vec<Option<Pending>>,
    batches: VecDeque<Vec<(usize, usize)>>,
}

impl Work {
    fn new(mut jobs: Vec<Job>, backend: &mut impl Backend) -> Option<Self> {
        jobs.retain(|job| !job.done.is_closed());
        let target = jobs.first()?.target.clone();
        let operation = jobs[0].operation;
        let (max_items, max_tokens) = match backend.limits(&target) {
            Ok(limits) => limits,
            Err(error) => {
                tracing::error!(%error, model = target.spec.id, "model load failed");
                for job in jobs {
                    job.finish(Reply::Failed(Failure::Internal));
                }
                return None;
            }
        };
        // Loading can be expensive. A disconnect during the load should skip planning too.
        jobs.retain(|job| !job.done.is_closed());
        let mut locations = Vec::new();
        let mut lengths = Vec::new();
        for (request, job) in jobs.iter().enumerate() {
            for (index, input) in job.inputs.iter().enumerate() {
                locations.push((request, index));
                lengths.push(input.ids.len());
            }
        }
        let batches = plan_batches(&lengths, max_items, max_tokens)
            .into_iter()
            .map(|batch| batch.into_iter().map(|index| locations[index]).collect())
            .collect();
        let jobs = jobs
            .into_iter()
            .map(|job| {
                let remaining = job.inputs.len();
                Some(Pending {
                    job,
                    remaining,
                    outputs: std::iter::repeat_with(|| None).take(remaining).collect(),
                })
            })
            .collect();
        Some(Self {
            target,
            operation,
            jobs,
            batches,
        })
    }

    /// Take at most one forward, dropping inputs whose response receivers closed.
    fn step(&mut self, backend: &mut impl Backend) -> bool {
        for pending in &mut self.jobs {
            if pending.as_ref().is_some_and(|p| p.job.done.is_closed()) {
                *pending = None;
            }
        }
        while let Some(batch) = self.batches.pop_front() {
            let (locations, inputs): (Vec<_>, Vec<_>) = batch
                .into_iter()
                .filter_map(|(request, index)| {
                    let pending = self.jobs[request].as_mut()?;
                    let input = &mut pending.job.inputs[index];
                    Some((
                        (request, index),
                        Encoded {
                            ids: std::mem::take(&mut input.ids),
                            truncated: input.truncated,
                        },
                    ))
                })
                .unzip();
            if inputs.is_empty() {
                continue;
            }

            let result = catch_unwind(AssertUnwindSafe(|| {
                backend.forward(&self.target, self.operation, &inputs)
            }))
            .unwrap_or_else(|_| {
                backend.reset(&self.target);
                Err(EmbedError::Inference("model forward panicked".into()))
            });
            match result {
                Ok(outputs) => {
                    for ((request, index), output) in locations.into_iter().zip(outputs) {
                        let pending = self.jobs[request].as_mut().unwrap();
                        pending.outputs[index] = Some(output);
                        pending.remaining -= 1;
                        if pending.remaining == 0 {
                            let pending = self.jobs[request].take().unwrap();
                            let output = pending.outputs.into_iter().map(Option::unwrap).collect();
                            pending.job.finish(Reply::Complete(output));
                        }
                    }
                }
                Err(EmbedError::InvalidInput(_) | EmbedError::Tokenizer(_))
                    if locations
                        .iter()
                        .any(|(request, _)| *request != locations[0].0) =>
                {
                    // Retry each job separately. Return to the scheduler between retries
                    // so newly arrived interactive work retains priority.
                    let mut retries = vec![Vec::new(); self.jobs.len()];
                    for ((request, index), input) in locations.into_iter().zip(inputs) {
                        self.jobs[request].as_mut().unwrap().job.inputs[index] = input;
                        retries[request].push((request, index));
                    }
                    for batch in retries.into_iter().rev().filter(|batch| !batch.is_empty()) {
                        self.batches.push_front(batch);
                    }
                }
                Err(error) => {
                    let failure = match error {
                        EmbedError::InvalidInput(message) | EmbedError::Tokenizer(message) => {
                            Failure::Input(message)
                        }
                        error => {
                            tracing::error!(%error, model = self.target.spec.id, "model forward failed");
                            Failure::Internal
                        }
                    };
                    for (request, _) in locations {
                        if let Some(pending) = self.jobs[request].take() {
                            pending.job.finish(Reply::Failed(failure.clone()));
                        }
                    }
                }
            }
            return self.batches.is_empty();
        }
        true
    }
}

#[cfg(test)]
pub(super) fn gated(
    capacity: usize,
    loaded: Loaded,
) -> (Queue, std::sync::mpsc::Sender<()>, thread::JoinHandle<()>) {
    let queue = Queue::new(capacity);
    let shared = queue.0.clone();
    let (release, gate) = std::sync::mpsc::channel();
    let thread = thread::spawn(move || {
        if gate
            .recv_timeout(std::time::Duration::from_secs(10))
            .is_ok()
        {
            run(
                &shared,
                &mut Local {
                    models: HashMap::new(),
                    loaded,
                },
            );
        }
    });
    (queue, release, thread)
}

#[cfg(test)]
pub(super) fn spawn_test(
    capacity: usize,
    mut backend: impl Backend + Send + 'static,
) -> (Arc<Queue>, thread::JoinHandle<()>) {
    let queue = Arc::new(Queue::new(capacity));
    let shared = queue.0.clone();
    let thread = thread::spawn(move || {
        let _guard = CloseOnExit(shared.clone());
        run(&shared, &mut backend);
    });
    (queue, thread)
}

#[cfg(test)]
mod tests;
