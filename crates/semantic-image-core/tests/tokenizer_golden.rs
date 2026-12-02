//! Golden token ids from Hugging Face `tokenizers` (see `data/qwen2_tokenizer_golden.py`).

use std::path::{Path, PathBuf};

use semantic_image_core::prompt::{KREA2_TEMPLATE_PREFIX_TOKENS, krea2_template_end};
use semantic_image_core::tokenizer::Qwen2Tokenizer;

#[derive(serde::Deserialize)]
struct Golden {
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn golden() -> Golden {
    serde_json::from_slice(&std::fs::read(data("qwen2_tokenizer_golden.json")).unwrap()).unwrap()
}

fn check(tok: &Qwen2Tokenizer) {
    let golden = golden();
    assert_eq!(golden.cases.len(), 30);
    for case in &golden.cases {
        assert_eq!(tok.encode(&case.text), case.ids, "text {:?}", case.text);
    }
}

#[test]
fn trimmed_vocabulary_matches_hf() {
    let tok = Qwen2Tokenizer::from_tokenizer_json(data("qwen2_tokenizer_trimmed.json")).unwrap();
    check(&tok);
}

#[test]
fn template_prefix_is_34_tokens() {
    let tok = Qwen2Tokenizer::from_tokenizer_json(data("qwen2_tokenizer_trimmed.json")).unwrap();
    for case in golden().cases {
        if case.text.starts_with("<|im_start|>system") {
            assert_eq!(
                krea2_template_end(&case.ids),
                KREA2_TEMPLATE_PREFIX_TOKENS,
                "{:?}",
                case.text
            );
            assert_eq!(tok.decode(&case.ids), case.text.as_str().nfc_str());
        }
    }
}

/// The full `tokenizer.json` of `Qwen/Qwen3-VL-4B-Instruct`, from `QWEN_TOKENIZER_JSON`.
#[test]
#[ignore = "needs QWEN_TOKENIZER_JSON"]
fn full_tokenizer_json_matches_hf() {
    let path = std::env::var("QWEN_TOKENIZER_JSON").expect("QWEN_TOKENIZER_JSON");
    let tok = Qwen2Tokenizer::from_tokenizer_json(path).unwrap();
    check(&tok);
}

trait NfcStr {
    fn nfc_str(&self) -> String;
}

impl NfcStr for str {
    fn nfc_str(&self) -> String {
        use unicode_normalization::UnicodeNormalization;
        self.nfc().collect()
    }
}

/// The ReID prompt with image markers (krea2-reid `pipeline.py`), against HF ids.
#[test]
fn reid_prompt_markers_match_hf() {
    use semantic_image_core::prompt::{
        IMAGE_PAD, VISION_END, VISION_START, expand_image_pads, reid_prompt,
    };
    let tok = Qwen2Tokenizer::from_tokenizer_json(data("qwen2_tokenizer_trimmed.json")).unwrap();
    let golden: serde_json::Value =
        serde_json::from_slice(&std::fs::read(data("reid_tokens_golden.json")).unwrap()).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for c in cases {
        let prompt = c["prompt"].as_str().unwrap();
        let n = c["images"].as_u64().unwrap() as usize;
        let expected: Vec<u32> = serde_json::from_value(c["ids"].clone()).unwrap();
        let text = reid_prompt(prompt, n);
        assert_eq!(text, c["text"].as_str().unwrap());
        let ids = tok.encode(&text);
        assert_eq!(ids, expected, "{prompt:?}");
        assert_eq!(ids.iter().filter(|&&t| t == IMAGE_PAD).count(), n);
        assert_eq!(ids.iter().filter(|&&t| t == VISION_START).count(), n);
        assert_eq!(ids.iter().filter(|&&t| t == VISION_END).count(), n);
        // The 34-token system prefix is unchanged by the images.
        assert_eq!(krea2_template_end(&ids), KREA2_TEMPLATE_PREFIX_TOKENS);
        // A 384² view: 12x12 merged cells.
        let grids = vec![(12, 12); n];
        let (expanded, spans) = expand_image_pads(&ids, &grids).unwrap();
        assert_eq!(expanded.len(), ids.len() + n * 143);
        assert_eq!(krea2_template_end(&expanded), KREA2_TEMPLATE_PREFIX_TOKENS);
        // "Picture 1: " follows the prefix; the first pad comes after `<|vision_start|>`.
        assert_eq!(expanded[spans[0].start - 1], VISION_START);
        assert_eq!(expanded[spans[n - 1].end()], VISION_END);
    }
}
