use semantic_embed_local::{
    EmbedError, EmbedOptions, InputType, LoadOptions, ModelFiles, ModelSpec, TextEmbedder,
    TruncationPolicy, l2_normalize,
    testing::{TinyGte, TinyRope, set_attention_score_budget, tiny_bert_model},
};

use super::common::{BERT_EMBED, EMBED, close};

#[test]
fn embeddings_preserve_input_order_and_are_invariant_to_padding_and_prefix() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<TextEmbedder>();

    let (_plain_dir, plain) = TinyGte {
        rope: TinyRope::Legacy,
        ..TinyGte::default()
    }
    .temp_model()
    .unwrap();
    let (_prefixed_dir, prefixed) = TinyGte {
        prefix_new: true,
        rope: TinyRope::Native,
        ..TinyGte::default()
    }
    .temp_model()
    .unwrap();
    let (_bert_dir, bert) = tiny_bert_model(false).unwrap();
    check_embedding_batches(
        &EMBED,
        &plain,
        &[
            (&plain, 128, None),
            (&plain, 10, None),
            (&prefixed, 128, None),
            (&plain, 128, Some(288)),
        ],
    );
    check_embedding_batches(
        &BERT_EMBED,
        &bert,
        &[
            (&bert, 128, None),
            (&bert, 10, None),
            (&bert, 128, Some(288)),
        ],
    );
}

fn check_embedding_batches(
    spec: &'static ModelSpec,
    single_files: &ModelFiles,
    cases: &[(&ModelFiles, usize, Option<usize>)],
) {
    let texts = ["b", "a d c e b f d", "", "a b"];
    let opts = EmbedOptions::default();
    let single = TextEmbedder::from_files(spec, single_files, &LoadOptions::default()).unwrap();
    let reference = texts.map(|text| single.embed(&[text], &opts).unwrap().vectors.remove(0));
    // The full batch contains mixed lengths. The tight budget splits it into several batches.
    for &(files, budget, score_budget) in cases {
        let mut model = TextEmbedder::from_files(
            spec,
            files,
            &LoadOptions {
                max_batch_tokens: budget,
                ..LoadOptions::default()
            },
        )
        .unwrap();
        if let Some(scores) = score_budget {
            // The four 9-token rows and four heads give two query rows per block.
            set_attention_score_budget(&mut model, scores);
        }
        let embeddings = model.embed(&texts, &opts).unwrap();
        assert_eq!(embeddings.tokens, [3, 9, 2, 4]);
        assert!(embeddings.truncated.is_empty());
        assert_eq!(embeddings.vectors.len(), texts.len());
        for (vector, expected) in embeddings.vectors.iter().zip(&reference) {
            assert_eq!(vector.len(), spec.dims as usize);
            close(vector, expected);
            let norm = vector.iter().map(|x| x * x).sum::<f32>();
            assert!((norm - 1.0).abs() <= 1e-5);
        }

        let encoded = model
            .tokenizer()
            .encode(&texts, opts.input_type, opts.truncation)
            .unwrap();
        let direct = model.embed_encoded(&encoded, None);
        if encoded.len() * 9 > model.info().max_batch_tokens {
            assert!(matches!(direct, Err(EmbedError::InvalidInput(_))));
        } else {
            for (vector, expected) in direct.unwrap().iter().zip(&reference) {
                close(vector, expected);
            }
        }
    }
    assert!(
        reference[0]
            .iter()
            .zip(&reference[1])
            .any(|(a, b)| (a - b).abs() > 1e-3)
    );
    let empty = single.embed(&[], &opts).unwrap();
    assert!(empty.vectors.is_empty() && empty.tokens.is_empty() && empty.truncated.is_empty());
}

#[test]
fn embedding_reports_truncation_and_normalizes_the_mrl_prefix() {
    let (_dir, files) = TinyGte::default().temp_model().unwrap();
    let model = TextEmbedder::from_files(
        &EMBED,
        &files,
        &LoadOptions {
            max_tokens: Some(5),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let docs = ["a", "a b c d e", "a b"];
    let opts = EmbedOptions {
        input_type: InputType::Query,
        ..EmbedOptions::default()
    };
    let full = model.embed(&docs, &opts).unwrap();
    let reduced = model
        .embed(
            &docs,
            &EmbedOptions {
                dims: Some(8),
                ..opts.clone()
            },
        )
        .unwrap();
    let encoded = model
        .tokenizer()
        .encode(&docs, opts.input_type, opts.truncation)
        .unwrap();
    let direct = model.embed_encoded(&encoded, Some(8)).unwrap();
    for (vector, expected) in direct.iter().zip(&reduced.vectors) {
        close(vector, expected);
    }
    let overlong = semantic_embed_local::Encoded {
        ids: vec![0; model.tokenizer().max_tokens() + 1],
        truncated: false,
    };
    assert!(matches!(
        model.embed_encoded(&[overlong], None),
        Err(EmbedError::InvalidInput(_))
    ));
    assert_eq!(full.tokens, [4, 5, 5]);
    assert_eq!(full.truncated, [1]);
    assert_eq!(reduced.tokens, full.tokens);
    assert_eq!(reduced.truncated, full.truncated);
    for (full, short) in full.vectors.iter().zip(&reduced.vectors) {
        let mut prefix = full[..8].to_vec();
        l2_normalize(&mut prefix);
        close(short, &prefix);
    }
    for options in [
        EmbedOptions {
            dims: Some(7),
            ..opts.clone()
        },
        EmbedOptions {
            truncation: TruncationPolicy::Error,
            ..opts
        },
    ] {
        assert!(matches!(
            model.embed(&docs, &options),
            Err(EmbedError::InvalidInput(_))
        ));
    }
}
