use std::{sync::mpsc, time::Duration};

use semantic_embed_local::{DEFAULT_EMBEDDER, LoadOptions, find};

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
    let target = Arc::new(Target::new(
        find(DEFAULT_EMBEDDER).unwrap(),
        None,
        &LoadOptions::default(),
    ));
    let (first, first_reply) = job(&target, 11..20, 768);
    let (second, second_reply) = job(&target, 21..30, 768);
    let (other_dims, other_reply) = job(&target, 31..40, 256);
    let (cancelled, cancelled_reply) = job(&target, [50], 768);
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
    let (query, query_reply) = job(&target, [99], 768);
    queue.try_submit(query).unwrap();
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
