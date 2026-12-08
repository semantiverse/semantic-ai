use semantic_embed_local::{
    CrossEncoder, EmbedError, LoadOptions, ModelFiles, ModelSpec, RerankOptions, TruncationPolicy,
    testing::{TinyGte, TinyHead, tiny_bert_model},
};

use super::common::{RERANK, XLM_R_RERANK, close};

#[test]
fn reranking_preserves_scores_across_order_and_batch_splitting_and_reports_usage() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<CrossEncoder>();

    let (_dir, files) = TinyGte {
        head: TinyHead::Classify,
        prefix_new: true,
        ..TinyGte::default()
    }
    .temp_model()
    .unwrap();
    let (_xlm_r_dir, xlm_r) = tiny_bert_model(true).unwrap();
    for (spec, files) in [(&RERANK, &files), (&XLM_R_RERANK, &xlm_r)] {
        check_reranking_batches(spec, files);
    }
}

fn check_reranking_batches(spec: &'static ModelSpec, files: &ModelFiles) {
    // Includes both a truncated pair that uses the last available position
    // and shorter pairs that are right-padded in the mixed-length batch.
    let documents = ["c", "a b c d e f a b c d", "d e", "c"];
    let query = "a b";
    let options = RerankOptions::default();
    let batched = CrossEncoder::from_files(spec, files, &LoadOptions::default()).unwrap();
    let base = batched.rerank(query, &documents, &options).unwrap();
    assert_eq!(base.tokens, 7 + 12 + 8 + 7);
    assert_eq!(base.truncated, [1]);
    let idx = |i| {
        base.results
            .iter()
            .position(|result| result.index == i)
            .unwrap()
    };
    assert!(idx(0) < idx(3));
    assert_ne!(base.results[0].score, base.results[3].score);

    for pair in base.results.windows(2) {
        assert!(pair[0].logit >= pair[1].logit);
    }
    for item in &base.results {
        close(&[item.score], &[1.0 / (1.0 + (-item.logit).exp())]);
    }

    let serial = CrossEncoder::from_files(
        spec,
        files,
        &LoadOptions {
            max_batch_items: 1,
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let perm = [2, 0, 3, 1];
    let reordered = perm.map(|i| documents[i]);
    let encoded = batched
        .tokenizer()
        .encode_pairs(query, &reordered, options.truncation)
        .unwrap();
    let scores = batched.score_encoded(&encoded).unwrap();
    let expected_scores = perm.map(|index| base.results[idx(index)].score);
    close(&scores, &expected_scores);
    assert!(matches!(
        serial.score_encoded(&encoded),
        Err(EmbedError::InvalidInput(_))
    ));
    let result = serial.rerank(query, &reordered, &options).unwrap();
    assert_eq!(result.tokens, base.tokens);
    assert_eq!(result.truncated, [3]);
    for item in result.results {
        let original = &base.results[idx(perm[item.index])];
        close(&[item.score, item.logit], &[original.score, original.logit]);
    }
    for top_n in [0, 2, documents.len() + 1] {
        let top = batched
            .rerank(
                query,
                &documents,
                &RerankOptions {
                    top_n: Some(top_n),
                    ..options.clone()
                },
            )
            .unwrap();
        assert_eq!(top.tokens, base.tokens);
        assert_eq!(top.truncated, base.truncated);
        assert_eq!(
            top.results
                .iter()
                .map(|item| item.index)
                .collect::<Vec<_>>(),
            base.results
                .iter()
                .take(top_n)
                .map(|item| item.index)
                .collect::<Vec<_>>()
        );
    }
    assert!(matches!(
        serial.rerank(
            query,
            &documents,
            &RerankOptions {
                truncation: TruncationPolicy::Error,
                ..options.clone()
            }
        ),
        Err(EmbedError::InvalidInput(_))
    ));
    let empty = serial.rerank(query, &[], &options).unwrap();
    assert_eq!(empty.tokens, 0);
    assert!(empty.results.is_empty() && empty.truncated.is_empty());
}
