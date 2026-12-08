use std::{sync::mpsc, time::Duration};

use super::super::tests::checkpoints;

use super::*;

const TIMEOUT: Duration = Duration::from_secs(10);

struct Controlled {
    calls: mpsc::Sender<Vec<u32>>,
    resume: mpsc::Receiver<()>,
}

impl Backend for Controlled {
    fn limits(&mut self, _: &Target) -> Result<(usize, usize), EmbedError> {
        Ok((16, 16))
    }

    fn forward(
        &mut self,
        _: &Target,
        _: Operation,
        inputs: &[Encoded],
    ) -> Result<Vec<Output>, EmbedError> {
        let ids: Vec<_> = inputs.iter().map(|input| input.ids[0]).collect();
        self.calls.send(ids.clone()).unwrap();
        self.resume.recv_timeout(TIMEOUT).unwrap();
        Ok(ids
            .into_iter()
            .map(|id| Output::Vector(vec![id as f32]))
            .collect())
    }
}

fn job(
    target: &Arc<Target>,
    ids: impl IntoIterator<Item = u32>,
    dims: u32,
) -> (Job, oneshot::Receiver<Reply>) {
    Job::new(
        target.clone(),
        Operation::Embed {
            role: InputType::Raw,
            dims,
        },
        ids.into_iter()
            .map(|id| Encoded {
                ids: vec![id],
                truncated: false,
            })
            .collect(),
    )
}

async fn vectors(response: oneshot::Receiver<Reply>) -> Vec<f32> {
    let Reply::Complete(outputs) = tokio::time::timeout(TIMEOUT, response)
        .await
        .unwrap()
        .unwrap()
    else {
        panic!("inference failed");
    };
    outputs
        .into_iter()
        .map(|output| {
            let Output::Vector(vector) = output else {
                panic!("expected a vector")
            };
            vector[0]
        })
        .collect()
}

#[tokio::test]
async fn bulk_coalesces_by_key_and_yields_to_interactive_between_forwards() {
    let queue = Queue::new(4);
    let (_dir, targets) = checkpoints();
    let target = &targets[0];
    let (first, first_reply) = job(target, 11..20, 768);
    let (second, second_reply) = job(target, 21..30, 768);
    let (other_dims, other_reply) = job(target, 31..40, 256);
    let (cancelled, cancelled_reply) = job(target, [50], 768);
    for pending in [first, second, other_dims, cancelled] {
        queue.try_submit(pending).unwrap();
    }
    drop(cancelled_reply);

    let (calls, events) = mpsc::channel();
    let (resume, permit) = mpsc::channel();
    let shared = queue.0.clone();
    let worker = thread::spawn(move || {
        run(
            &shared,
            &mut Controlled {
                calls,
                resume: permit,
            },
        )
    });

    assert_eq!(
        events.recv_timeout(TIMEOUT).unwrap(),
        (11..20).chain(21..28).collect::<Vec<_>>(),
    );
    assert!(matches!(queue.check_available(), Ok(())));
    let (query, query_reply) = job(target, [99], 768);
    queue.try_submit(query).unwrap();
    assert!(matches!(queue.check_available(), Err(SubmitError::Full)));
    resume.send(()).unwrap();
    assert_eq!(events.recv_timeout(TIMEOUT).unwrap(), [99]);

    // The cancelled request had pending items in the parked, coalesced batch set.
    drop(second_reply);
    resume.send(()).unwrap();
    assert_eq!(
        events.recv_timeout(TIMEOUT).unwrap(),
        (31..40).collect::<Vec<_>>()
    );
    resume.send(()).unwrap();

    assert_eq!(vectors(query_reply).await, [99.0]);
    assert_eq!(
        vectors(first_reply).await,
        (11..20).map(|id| id as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        vectors(other_reply).await,
        (31..40).map(|id| id as f32).collect::<Vec<_>>()
    );
    drop(queue);
    worker.join().unwrap();
}

struct FailFirst(bool);

impl Backend for FailFirst {
    fn limits(&mut self, _: &Target) -> Result<(usize, usize), EmbedError> {
        Ok((8, 8))
    }

    fn forward(
        &mut self,
        _: &Target,
        _: Operation,
        inputs: &[Encoded],
    ) -> Result<Vec<Output>, EmbedError> {
        if std::mem::take(&mut self.0) {
            return Err(EmbedError::Inference("failed forward".into()));
        }
        Ok(inputs
            .iter()
            .map(|input| Output::Vector(vec![input.ids[0] as f32]))
            .collect())
    }
}

#[tokio::test]
async fn failed_forward_leaves_other_coalesced_jobs_running() {
    let (_dir, targets) = checkpoints();
    let (first, first_reply) = job(&targets[0], 11..20, 32);
    let (second, second_reply) = job(&targets[0], 21..30, 32);
    let mut backend = FailFirst(true);
    let mut work = Work::new(vec![first, second], &mut backend).unwrap();
    while !work.step(&mut backend) {}

    assert!(matches!(
        tokio::time::timeout(TIMEOUT, first_reply)
            .await
            .unwrap()
            .unwrap(),
        Reply::Failed(Failure::Internal)
    ));
    assert_eq!(
        vectors(second_reply).await,
        (21..30).map(|id| id as f32).collect::<Vec<_>>()
    );
}

struct PanickingLocal {
    local: Local,
    panic_next: bool,
}

impl Backend for PanickingLocal {
    fn limits(&mut self, target: &Target) -> Result<(usize, usize), EmbedError> {
        self.local.limits(target)?;
        Ok((8, 512))
    }

    fn forward(
        &mut self,
        target: &Target,
        operation: Operation,
        inputs: &[Encoded],
    ) -> Result<Vec<Output>, EmbedError> {
        assert!(
            !std::mem::take(&mut self.panic_next),
            "injected forward panic"
        );
        self.local.forward(target, operation, inputs)
    }

    fn reset(&mut self, target: &Target) {
        self.local.reset(target);
    }
}

#[tokio::test]
async fn panic_evicts_model_and_next_batch_reloads_it() {
    let (_dir, targets) = checkpoints();
    let target = &targets[0];
    let (first, failed) = job(target, [5; 9], 32);
    let (second, recovered) = job(target, [6; 9], 32);
    let loaded = Loaded::default();
    let mut backend = PanickingLocal {
        local: Local {
            models: HashMap::new(),
            loaded: loaded.clone(),
        },
        panic_next: true,
    };
    let mut work = Work::new(vec![first, second], &mut backend).unwrap();
    assert!(loaded.lock().unwrap().contains(target.spec.id));
    assert!(!work.step(&mut backend));
    assert!(matches!(
        tokio::time::timeout(TIMEOUT, failed)
            .await
            .unwrap()
            .unwrap(),
        Reply::Failed(Failure::Internal)
    ));
    assert!(!loaded.lock().unwrap().contains(target.spec.id));
    assert!(!work.step(&mut backend));
    assert!(loaded.lock().unwrap().contains(target.spec.id));
    assert!(work.step(&mut backend));
    let outputs = vectors(recovered).await;
    assert_eq!(outputs.len(), 9);
    assert!(outputs.into_iter().all(f32::is_finite));
}
