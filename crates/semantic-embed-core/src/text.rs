//! Tokenization, prompt application, and right truncation for mGTE models.

use std::{borrow::Cow, path::Path};

use tokenizers::{Encoding, PostProcessor, Tokenizer, TruncationDirection};

use crate::{EmbedError, ModelSpec, Prompts};

/// How the model's prompt is applied before tokenization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputType {
    /// Use the text as given.
    Raw,
    Query,
    Document,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TruncationPolicy {
    Truncate,
    Error,
}

#[derive(Debug)]
pub struct TextTokenizer {
    tokenizer: Tokenizer,
    prompts: Prompts,
    max_tokens: usize,
    pad_id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    /// Unpadded IDs, including the tokenizer's special tokens.
    pub ids: Vec<u32>,
    pub truncated: bool,
}

impl TextTokenizer {
    /// Loads a Hugging Face tokenizer JSON with padding and its saved truncation disabled.
    pub fn from_file(path: &Path, spec: &ModelSpec, max_tokens: usize) -> Result<Self, EmbedError> {
        if max_tokens == 0 || max_tokens > spec.max_tokens {
            return Err(EmbedError::InvalidInput(format!(
                "max_tokens must be in 1..={}",
                spec.max_tokens
            )));
        }
        let mut tokenizer = Tokenizer::from_file(path)
            .map_err(|error| EmbedError::Tokenizer(format!("{}: {error}", path.display())))?;
        let pad_id = tokenizer
            .get_padding()
            .map(|padding| padding.pad_id)
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .ok_or_else(|| EmbedError::Tokenizer("no padding token in tokenizer".into()))?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(tokenizer_error)?;
        let this = Self {
            tokenizer,
            prompts: spec.prompts,
            max_tokens,
            pad_id,
        };
        this.content_budget(false)?;
        Ok(this)
    }

    /// Encodes the texts in order, applying the selected role's prefix if configured.
    pub fn encode(
        &self,
        texts: &[&str],
        input: InputType,
        policy: TruncationPolicy,
    ) -> Result<Vec<Encoded>, EmbedError> {
        let budget = self.content_budget(false)?;
        let prefix = self.prefix(input);
        texts
            .iter()
            .map(|&text| {
                let text = prompted(text, prefix);
                let mut encoding = self.encode_content(&text)?;
                if let Some(prefix) = prefix
                    && encoding.len() > budget
                    && policy == TruncationPolicy::Truncate
                    && self.encode_content(prefix)?.len() > budget
                {
                    return Err(EmbedError::InvalidInput(
                        "max_tokens cannot fit the model prompt and special tokens".into(),
                    ));
                }
                let truncated = limit(&mut encoding, budget, policy, "text")?;
                self.finish(encoding, None, truncated)
            })
            .collect()
    }

    /// Encodes each query/document pair with the tokenizer's pair template.
    ///
    /// Pairs that fit the limit retain both sides in full. For an overflowing pair,
    /// the query gets up to a quarter of the total limit, plus any space the full
    /// document would leave available beyond that. The document gets the remaining
    /// content budget. Under the Error policy, only overflowing pairs are rejected.
    pub fn encode_pairs(
        &self,
        query: &str,
        docs: &[&str],
        policy: TruncationPolicy,
    ) -> Result<Vec<Encoded>, EmbedError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let budget = self.content_budget(true)?;
        let query = self.encode_content(query)?;
        docs.iter()
            .map(|doc| {
                let mut doc = self.encode_content(doc)?;
                let pair_len = query.len() + doc.len();
                if pair_len <= budget {
                    return self.finish(query.clone(), Some(doc), false);
                }
                if policy == TruncationPolicy::Error {
                    return Err(EmbedError::InvalidInput(format!(
                        "pair has {pair_len} content tokens but can fit {budget}"
                    )));
                }

                let mut query = query.clone();
                let query_budget = query
                    .len()
                    .min(self.max_tokens / 4)
                    .max(budget.saturating_sub(doc.len()))
                    .min(budget);
                limit(&mut query, query_budget, policy, "query")?;
                limit(&mut doc, budget - query.len(), policy, "document")?;
                self.finish(query, Some(doc), true)
            })
            .collect()
    }

    /// Counts prompted tokens, including special tokens, before truncation.
    pub fn count_tokens(&self, text: &str, input: InputType) -> Result<usize, EmbedError> {
        let text = prompted(text, self.prefix(input));
        self.tokenizer
            .encode_fast(text.as_ref(), true)
            .map(|encoding| encoding.len())
            .map_err(tokenizer_error)
    }

    /// The configured token limit, including special tokens.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// The ID to use when right-padding a batch.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    fn prefix(&self, input: InputType) -> Option<&'static str> {
        match input {
            InputType::Raw => None,
            InputType::Query => self.prompts.query,
            InputType::Document => self.prompts.document,
        }
    }

    fn content_budget(&self, pair: bool) -> Result<usize, EmbedError> {
        let special = self
            .tokenizer
            .get_post_processor()
            .map_or(0, |processor| processor.added_tokens(pair));
        self.max_tokens.checked_sub(special).ok_or_else(|| {
            EmbedError::InvalidInput(format!("max_tokens cannot fit {special} special tokens"))
        })
    }

    fn encode_content(&self, text: &str) -> Result<Encoding, EmbedError> {
        self.tokenizer
            .encode_fast(text, false)
            .map_err(tokenizer_error)
    }

    fn finish(
        &self,
        first: Encoding,
        second: Option<Encoding>,
        truncated: bool,
    ) -> Result<Encoded, EmbedError> {
        let encoding = self
            .tokenizer
            .post_process(first, second, true)
            .map_err(tokenizer_error)?;
        Ok(Encoded {
            ids: encoding.get_ids().to_vec(),
            truncated,
        })
    }
}

fn prompted<'a>(text: &'a str, prefix: Option<&str>) -> Cow<'a, str> {
    match prefix {
        Some(prefix) => Cow::Owned(format!("{prefix}{text}")),
        None => Cow::Borrowed(text),
    }
}

fn limit(
    encoding: &mut Encoding,
    budget: usize,
    policy: TruncationPolicy,
    side: &str,
) -> Result<bool, EmbedError> {
    if encoding.len() > budget && policy == TruncationPolicy::Error {
        return Err(EmbedError::InvalidInput(format!(
            "{side} has {} content tokens but can fit {budget}",
            encoding.len()
        )));
    }
    // Truncate each side independently before applying specials. This supports a
    // zero-token document and avoids merging overflow windows in the pair template.
    encoding.truncate(budget, 0, TruncationDirection::Right);
    Ok(!encoding.take_overflowing().is_empty())
}

fn tokenizer_error(error: tokenizers::Error) -> EmbedError {
    EmbedError::Tokenizer(error.to_string())
}

#[cfg(test)]
mod tests {
    use tokenizers::{
        PaddingParams, PaddingStrategy, TruncationParams, models::unigram::Unigram,
        pre_tokenizers::whitespace::WhitespaceSplit, processors::template::TemplateProcessing,
    };

    use super::*;
    use crate::{DEFAULT_EMBEDDER, find};

    fn fixture(max_tokens: usize) -> TextTokenizer {
        let vocab = [
            "<s>", "<pad>", "</s>", "<unk>", "query:", "doc:", "a", "b", "c",
        ];
        let model = Unigram::from(
            vocab
                .into_iter()
                .map(|token| (token.to_owned(), 0.0))
                .collect(),
            Some(3),
            false,
        )
        .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        tokenizer.with_post_processor(Some(
            TemplateProcessing::builder()
                .try_single("<s> $A </s>")
                .unwrap()
                .try_pair("<s> $A </s> </s> $B </s>")
                .unwrap()
                .special_tokens(vec![("<s>", 0), ("</s>", 2)])
                .build()
                .unwrap(),
        ));
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 6,
                direction: TruncationDirection::Left,
                ..Default::default()
            }))
            .unwrap();
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(12),
            pad_id: 1,
            pad_token: "<pad>".into(),
            ..Default::default()
        }));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).unwrap();
        let mut spec = find(DEFAULT_EMBEDDER).unwrap().clone();
        spec.prompts.document = Some("doc: ");
        TextTokenizer::from_file(&path, &spec, max_tokens).unwrap()
    }

    #[test]
    fn roles_apply_their_prompts_and_count_tokens_before_truncation() {
        let tokenizer = fixture(5);
        for (role, prefixed, prefix_tokens) in [
            (InputType::Raw, "a b", 0),
            (InputType::Query, "query: a b", 1),
            (InputType::Document, "doc: a b", 1),
        ] {
            let actual = tokenizer
                .encode(&["a b"], role, TruncationPolicy::Error)
                .unwrap();
            let expected = tokenizer
                .encode(&[prefixed], InputType::Raw, TruncationPolicy::Error)
                .unwrap();
            let raw_count = tokenizer.count_tokens("a b", InputType::Raw).unwrap();
            assert_eq!(actual[0].ids, expected[0].ids);
            assert_eq!(actual[0].ids.len(), raw_count + prefix_tokens);
            assert!(!actual[0].ids.contains(&tokenizer.pad_id()));
            assert!(!actual[0].truncated);
        }
        for policy in [TruncationPolicy::Truncate, TruncationPolicy::Error] {
            let empty = tokenizer.encode(&[""], InputType::Raw, policy).unwrap();
            assert_eq!(empty[0].ids, [0, 2]);
            assert!(!empty[0].truncated);
        }
    }

    #[test]
    fn right_truncation_keeps_the_prompt_and_the_trailing_special() {
        let tokenizer = fixture(5);
        let text = "a b c a b c";
        let result = tokenizer
            .encode(&[text, "a"], InputType::Query, TruncationPolicy::Truncate)
            .unwrap();
        let expected = tokenizer
            .encode(
                &["query: a b", "query: a"],
                InputType::Raw,
                TruncationPolicy::Error,
            )
            .unwrap();
        assert_eq!(result[0].ids, expected[0].ids);
        assert!(result[0].truncated);
        assert_eq!(result[1].ids, expected[1].ids);
        assert!(!result[1].truncated);
        assert_eq!(tokenizer.count_tokens(text, InputType::Query).unwrap(), 9);
        assert!(matches!(
            tokenizer.encode(&[text], InputType::Query, TruncationPolicy::Error),
            Err(EmbedError::InvalidInput(_))
        ));
    }

    #[test]
    fn truncation_rejects_a_prompt_that_cannot_fit_with_special_tokens() {
        let tokenizer = fixture(2);
        let raw = tokenizer
            .encode(&["a"], InputType::Raw, TruncationPolicy::Truncate)
            .unwrap();
        assert_eq!(raw[0].ids.len(), tokenizer.max_tokens());
        assert!(raw[0].truncated);
        for role in [InputType::Query, InputType::Document] {
            assert!(matches!(
                tokenizer.encode(&["a"], role, TruncationPolicy::Truncate),
                Err(EmbedError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn pairs_preserve_the_capped_query_and_use_the_remaining_budget_for_documents() {
        let tokenizer = fixture(8);
        let query = "a b";
        let long_doc = "c c c c c";
        let result = tokenizer
            .encode_pairs(query, &[long_doc, "c"], TruncationPolicy::Truncate)
            .unwrap();
        assert_eq!(result[0].ids, [0, 6, 7, 2, 2, 8, 8, 2]);
        assert!(result[0].truncated);
        assert_eq!(result[1].ids, [0, 6, 7, 2, 2, 8, 2]);
        assert!(!result[1].truncated);
        let longer_query = "a b a";
        let short_doc = "c";
        let fitting = tokenizer
            .encode_pairs(longer_query, &[short_doc], TruncationPolicy::Error)
            .unwrap();
        assert_eq!(fitting[0].ids, [0, 6, 7, 6, 2, 2, 8, 2]);
        assert!(!fitting[0].truncated);

        let very_long_query = "a b a b a b";
        let capped = tokenizer
            .encode_pairs(
                very_long_query,
                &[long_doc, short_doc],
                TruncationPolicy::Truncate,
            )
            .unwrap();
        assert_eq!(capped[0], result[0]);
        assert_eq!(capped[1].ids, fitting[0].ids);
        assert!(capped[1].truncated);
        assert!(matches!(
            tokenizer.encode_pairs(query, &[long_doc], TruncationPolicy::Error),
            Err(EmbedError::InvalidInput(_))
        ));
        let mixed = tokenizer
            .encode_pairs(
                longer_query,
                &[long_doc, short_doc],
                TruncationPolicy::Truncate,
            )
            .unwrap();
        assert_eq!(mixed, [result[0].clone(), fitting[0].clone()]);

        let tokenizer = fixture(5);
        let full_query = tokenizer
            .encode_pairs("a", &["c", ""], TruncationPolicy::Truncate)
            .unwrap();
        assert_eq!(full_query[0].ids, [0, 6, 2, 2, 2]);
        assert_eq!(full_query[0].ids, full_query[1].ids);
        assert!(full_query[0].truncated);
        assert!(!full_query[1].truncated);
    }
}
