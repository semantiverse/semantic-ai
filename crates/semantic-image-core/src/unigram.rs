//! The T5 SentencePiece (Unigram) tokenizer, as Hugging Face `tokenizers` runs a T5
//! `tokenizer.json` (`T5TokenizerFast`): Anima's LLM adapter embeds T5-XXL token ids.
//!
//! The pipeline of that file: special (added) tokens are split off first and matched on the
//! raw text; the rest is normalized (SentencePiece's precompiled charsmap, right strip, runs of
//! two or more spaces to `▁`), pre-tokenized by `Metaspace` (spaces become `▁`, a `▁` is
//! prepended at the start of the text, and pieces split before each `▁`) and segmented by
//! Viterbi over the piece scores. Characters without a piece become `<unk>`; consecutive ones
//! fuse into one. [`T5Tokenizer::encode`] returns the ids without the `</s>` the
//! post-processor appends (ComfyUI strips it per segment and appends one at the end).

use std::collections::HashMap;
use std::path::Path;

use crate::{Error, Result};

const SPACE: char = '\u{2581}';
/// `tokenizers`' penalty below the lowest piece score for unknown characters.
const UNK_PENALTY: f64 = 10.0;

/// A Unigram tokenizer from a T5 `tokenizer.json`.
pub struct T5Tokenizer {
    pieces: HashMap<String, (u32, f64)>,
    /// The longest piece, in chars.
    max_piece_chars: usize,
    unk_id: u32,
    unk_score: f64,
    eos_id: u32,
    pad_id: u32,
    precompiled: Option<spm_precompiled::Precompiled>,
    /// Special tokens, longest first.
    specials: Vec<(String, u32)>,
    vocab_size: usize,
}

impl T5Tokenizer {
    pub fn from_tokenizer_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = std::fs::read(path)
            .map_err(|e| Error::Tokenizer(format!("{}: {e}", path.display())))?;
        Self::from_tokenizer_json_bytes(&data)
            .map_err(|e| Error::Tokenizer(format!("{}: {e}", path.display())))
    }

    pub fn from_tokenizer_json_bytes(data: &[u8]) -> Result<Self> {
        let bad = |what: &str| Error::Tokenizer(format!("not a T5 tokenizer.json: {what}"));
        let json: serde_json::Value =
            serde_json::from_slice(data).map_err(|e| Error::Tokenizer(e.to_string()))?;
        let model = &json["model"];
        // Older files (`google-t5/t5-base`) omit the type; a Unigram vocab is (piece, score).
        let unigram = match model["type"].as_str() {
            Some(t) => t == "Unigram",
            None => model["vocab"][0][1].is_number(),
        };
        if !unigram {
            return Err(bad("the model is not Unigram"));
        }
        let vocab = model["vocab"].as_array().ok_or_else(|| bad("no vocab"))?;
        let mut pieces = HashMap::with_capacity(vocab.len());
        let mut max_piece_chars = 1;
        let mut min_score = f64::INFINITY;
        for (id, entry) in vocab.iter().enumerate() {
            let piece = entry[0].as_str().ok_or_else(|| bad("vocab entry"))?;
            let score = entry[1].as_f64().ok_or_else(|| bad("vocab score"))?;
            min_score = min_score.min(score);
            max_piece_chars = max_piece_chars.max(piece.chars().count());
            pieces
                .entry(piece.to_string())
                .or_insert((id as u32, score));
        }
        let unk_id = model["unk_id"].as_u64().ok_or_else(|| bad("no unk_id"))? as u32;
        let mut specials: Vec<(String, u32)> = json["added_tokens"]
            .as_array()
            .map(|tokens| {
                tokens
                    .iter()
                    .filter_map(|t| {
                        Some((t["content"].as_str()?.to_string(), t["id"].as_u64()? as u32))
                    })
                    .collect()
            })
            .unwrap_or_default();
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let id_of = |s: &str| -> Option<u32> {
            specials
                .iter()
                .find(|(t, _)| t == s)
                .map(|(_, id)| *id)
                .or_else(|| pieces.get(s).map(|(id, _)| *id))
        };
        let eos_id = id_of("</s>").ok_or_else(|| bad("no </s>"))?;
        let pad_id = id_of("<pad>").unwrap_or(0);

        // The normalizer: `Precompiled` (alone or first in a `Sequence`); the strip and the
        // space replacement that T5's files follow it with are applied in `normalize`.
        let normalizer = &json["normalizer"];
        let precompiled_json = match normalizer["type"].as_str() {
            Some("Precompiled") => Some(normalizer.clone()),
            Some("Sequence") => normalizer["normalizers"]
                .as_array()
                .and_then(|n| n.iter().find(|n| n["type"] == "Precompiled").cloned()),
            _ => None,
        };
        let precompiled = match precompiled_json {
            Some(j) => Some(
                serde_json::from_str::<spm_precompiled::Precompiled>(&j.to_string())
                    .map_err(|e| Error::Tokenizer(format!("precompiled charsmap: {e}")))?,
            ),
            None => None,
        };
        Ok(Self {
            vocab_size: vocab.len().max(
                specials
                    .iter()
                    .map(|(_, i)| *i as usize + 1)
                    .max()
                    .unwrap_or(0),
            ),
            pieces,
            max_piece_chars,
            unk_id,
            unk_score: min_score - UNK_PENALTY,
            eos_id,
            pad_id,
            precompiled,
            specials,
        })
    }

    /// `</s>`.
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    /// `<pad>`.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The ids of `text`, without the trailing `</s>`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        let mut at_start = true;
        while !rest.is_empty() {
            // The earliest special token, longest at that position.
            let found = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|pos| (pos, s.len(), *id)))
                .min_by_key(|&(pos, len, _)| (pos, std::cmp::Reverse(len)));
            let (plain, special) = match found {
                Some((pos, len, id)) => (&rest[..pos], Some((len, id, pos))),
                None => (rest, None),
            };
            self.encode_plain(plain, at_start, &mut ids);
            match special {
                Some((len, id, pos)) => {
                    ids.push(id);
                    rest = &rest[pos + len..];
                    at_start = false;
                }
                None => break,
            }
        }
        ids
    }

    /// The normalizer of T5's `tokenizer.json`.
    fn normalize(&self, text: &str) -> String {
        let text = match &self.precompiled {
            Some(p) => p.normalize_string(text),
            None => text.to_string(),
        };
        let text = text.trim_end();
        // `Replace(" {2,}", "▁")`.
        let mut out = String::with_capacity(text.len());
        let mut spaces = 0;
        for c in text.chars() {
            if c == ' ' {
                spaces += 1;
                continue;
            }
            match spaces {
                0 => {}
                1 => out.push(' '),
                _ => out.push(SPACE),
            }
            spaces = 0;
            out.push(c);
        }
        out
    }

    fn encode_plain(&self, text: &str, at_start: bool, ids: &mut Vec<u32>) {
        let normalized = self.normalize(text);
        if normalized.is_empty() {
            return;
        }
        // Metaspace: spaces to `▁`, `▁` prepended at the start of the input, split before
        // every `▁` (merged with the next piece).
        let mut s: String = normalized
            .chars()
            .map(|c| if c == ' ' { SPACE } else { c })
            .collect();
        if at_start && !s.starts_with(SPACE) {
            s.insert(0, SPACE);
        }
        let mut word = String::new();
        for c in s.chars() {
            if c == SPACE && !word.is_empty() {
                self.viterbi(&word, ids);
                word.clear();
            }
            word.push(c);
        }
        if !word.is_empty() {
            self.viterbi(&word, ids);
        }
    }

    /// The best segmentation of `word` (`tokenizers` `Unigram::encode_optimized`: on equal
    /// scores the first path found wins; a position without a one-char piece gets `<unk>`).
    fn viterbi(&self, word: &str, ids: &mut Vec<u32>) {
        let chars: Vec<(usize, char)> = word.char_indices().collect();
        let n = chars.len();
        let byte_at = |i: usize| chars.get(i).map(|(b, _)| *b).unwrap_or(word.len());
        // best[i]: (score, start char, id) of the best path ending at char i.
        let mut best: Vec<Option<(f64, usize, u32)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, 0));
        for start in 0..n {
            let Some((base, ..)) = best[start] else {
                continue;
            };
            let mut single = false;
            for len in 1..=self.max_piece_chars.min(n - start) {
                let end = start + len;
                let piece = &word[byte_at(start)..byte_at(end)];
                if let Some(&(id, score)) = self.pieces.get(piece) {
                    if len == 1 {
                        single = true;
                    }
                    let candidate = base + score;
                    if best[end].is_none_or(|(s, ..)| candidate > s) {
                        best[end] = Some((candidate, start, id));
                    }
                }
            }
            if !single {
                let candidate = base + self.unk_score;
                let end = start + 1;
                if best[end].is_none_or(|(s, ..)| candidate > s) {
                    best[end] = Some((candidate, start, self.unk_id));
                }
            }
        }
        let mut path = Vec::new();
        let mut end = n;
        while end > 0 {
            let (_, start, id) = best[end].expect("every position is reachable");
            path.push(id);
            end = start;
        }
        path.reverse();
        // Fuse runs of unknowns.
        for id in path {
            if id == self.unk_id && ids.last() == Some(&self.unk_id) {
                continue;
            }
            ids.push(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> T5Tokenizer {
        let json = serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<pad>"},
                {"id": 1, "content": "</s>"},
                {"id": 2, "content": "<unk>"},
            ],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Strip", "strip_left": false, "strip_right": true},
            ]},
            "model": {"type": "Unigram", "unk_id": 2, "vocab": [
                ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0],
                ["\u{2581}", -2.0], ["\u{2581}a", -1.0], ["\u{2581}cat", -3.0],
                ["c", -4.0], ["a", -4.0], ["t", -4.0], ["at", -2.5], ["\u{2581}c", -3.5],
                ["s", -4.0],
            ]},
        });
        T5Tokenizer::from_tokenizer_json_bytes(json.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn viterbi_and_specials() {
        let t = tiny();
        // ▁cat (-3) beats ▁c + at (-6) and ▁ c a t.
        assert_eq!(t.encode("cat"), [5]);
        assert_eq!(t.encode("a cat"), [4, 5]);
        // Runs of spaces collapse into one `▁`; trailing spaces are stripped.
        assert_eq!(t.encode("a  cat  "), [4, 5]);
        // Unknown characters fuse into one <unk>.
        assert_eq!(t.encode("cats"), [5, 11]);
        assert_eq!(t.encode("xyz"), [3, 2]);
        // Special tokens are matched on the raw text; no `▁` is prepended after them.
        assert_eq!(t.encode("cat</s>cat"), [5, 1, 6, 9]);
        assert_eq!(t.encode(""), Vec::<u32>::new());
        assert_eq!((t.eos_id(), t.pad_id()), (1, 0));
    }
}
