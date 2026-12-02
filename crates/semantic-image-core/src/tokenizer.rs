//! Qwen2 byte-level BPE tokenizer, from `tokenizer.json` or GGUF metadata (plan §4, §11).
//!
//! This reproduces Hugging Face's `Qwen2Tokenizer` / `tokenizers` pipeline for the Qwen2,
//! Qwen2.5 and Qwen3 vocabularies:
//!
//! 1. Added tokens (`<|im_start|>`, `<think>`, ...) are split out first, leftmost-longest.
//!    They are never normalized or merged.
//! 2. Every other segment is NFC-normalized and split by the Qwen2 pre-tokenizer regex.
//! 3. Each piece is mapped to GPT-2 byte-level characters and merged by BPE rank.
//!
//! No BOS/EOS tokens are added.

use std::collections::HashMap;
use std::path::Path;

use fancy_regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::{Error, Result};

/// The Qwen2 pre-tokenizer split pattern (`tokenizer.json` `pre_tokenizer`, llama.cpp
/// `LLAMA_VOCAB_PRE_TYPE_QWEN2`).
pub const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// `<|endoftext|>`.
pub const ENDOFTEXT: u32 = 151643;
/// `<|im_start|>`.
pub const IM_START: u32 = 151644;
/// `<|im_end|>`.
pub const IM_END: u32 = 151645;

/// GGUF `tokenizer.ggml.token_type` values that mark added (special) tokens.
const GGUF_TOKEN_CONTROL: i32 = 3;
const GGUF_TOKEN_USER_DEFINED: i32 = 4;

/// A byte-level BPE tokenizer with the Qwen2 pre-tokenizer.
#[derive(Debug)]
pub struct Qwen2Tokenizer {
    /// Byte-level token string to id.
    vocab: HashMap<String, u32>,
    /// Id to token string (byte-level for regular tokens, literal for added ones).
    id_to_token: HashMap<u32, String>,
    /// `(left, right)` to `(rank, merged id)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Added tokens, longest first.
    added: Vec<(String, u32)>,
    /// Whether some added token starts with this byte.
    added_first: [bool; 256],
    /// The id of each byte's byte-level character.
    byte_ids: [Option<u32>; 256],
    /// Inverse of the byte-level character map.
    char_to_byte: HashMap<char, u8>,
    pre: Regex,
}

/// GPT-2's reversible map from bytes to printable unicode characters.
fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u8 {
        let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        map[b as usize] = if printable {
            char::from(b)
        } else {
            let c = char::from_u32(256 + n).expect("valid code point");
            n += 1;
            c
        };
    }
    map
}

impl Qwen2Tokenizer {
    /// Builds the tokenizer from a byte-level vocabulary, merges as `"left right"` pairs in rank
    /// order, and the added tokens.
    pub fn new(
        vocab: HashMap<String, u32>,
        merges: impl IntoIterator<Item = (String, String)>,
        added: Vec<(String, u32)>,
        pattern: &str,
    ) -> Result<Self> {
        let pre = Regex::new(pattern)
            .map_err(|e| Error::Tokenizer(format!("invalid pre-tokenizer pattern: {e}")))?;
        let byte_chars = bytes_to_unicode();
        let mut byte_ids = [None; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, c) in byte_chars.iter().enumerate() {
            byte_ids[b] = vocab.get(c.to_string().as_str()).copied();
            char_to_byte.insert(*c, b as u8);
        }

        let mut merge_map = HashMap::new();
        for (rank, (left, right)) in merges.into_iter().enumerate() {
            let (Some(&l), Some(&r)) = (vocab.get(&left), vocab.get(&right)) else {
                continue;
            };
            let Some(&merged) = vocab.get(&format!("{left}{right}")) else {
                continue;
            };
            // The first (lowest-rank) occurrence of a pair wins, as in `tokenizers`.
            merge_map.entry((l, r)).or_insert((rank as u32, merged));
        }

        let mut id_to_token: HashMap<u32, String> =
            vocab.iter().map(|(t, &id)| (id, t.clone())).collect();
        let mut added = added;
        for (content, id) in &added {
            id_to_token.insert(*id, content.clone());
        }
        added.retain(|(content, _)| !content.is_empty());
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let mut added_first = [false; 256];
        for (content, _) in &added {
            added_first[content.as_bytes()[0] as usize] = true;
        }

        Ok(Self {
            vocab,
            id_to_token,
            merges: merge_map,
            added,
            added_first,
            byte_ids,
            char_to_byte,
            pre,
        })
    }

    /// Loads a Hugging Face `tokenizer.json` (BPE model, merges as strings or pairs).
    pub fn from_tokenizer_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = std::fs::read(path)?;
        Self::from_tokenizer_json_bytes(&data)
            .map_err(|e| Error::Tokenizer(format!("{}: {e}", path.display())))
    }

    /// Parses the contents of a `tokenizer.json`.
    pub fn from_tokenizer_json_bytes(data: &[u8]) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct File {
            model: Model,
            #[serde(default)]
            added_tokens: Vec<AddedToken>,
            #[serde(default)]
            pre_tokenizer: Option<serde_json::Value>,
        }
        #[derive(serde::Deserialize)]
        struct Model {
            #[serde(rename = "type")]
            kind: Option<String>,
            vocab: HashMap<String, u32>,
            merges: Vec<Merge>,
        }
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Merge {
            Joined(String),
            Pair(String, String),
        }
        #[derive(serde::Deserialize)]
        struct AddedToken {
            id: u32,
            content: String,
        }

        let file: File = serde_json::from_slice(data)
            .map_err(|e| Error::Tokenizer(format!("invalid tokenizer.json: {e}")))?;
        if let Some(kind) = &file.model.kind
            && kind != "BPE"
        {
            return Err(Error::Tokenizer(format!(
                "expected a BPE tokenizer, got {kind}"
            )));
        }
        let merges = file
            .model
            .merges
            .into_iter()
            .map(|m| match m {
                Merge::Joined(s) => split_merge(&s),
                Merge::Pair(a, b) => Ok((a, b)),
            })
            .collect::<Result<Vec<_>>>()?;
        let pattern = file
            .pre_tokenizer
            .as_ref()
            .and_then(find_split_regex)
            .unwrap_or_else(|| QWEN2_PATTERN.to_string());
        let added = file
            .added_tokens
            .into_iter()
            .map(|t| (t.content, t.id))
            .collect();
        Self::new(file.model.vocab, merges, added, &pattern)
    }

    /// Builds the tokenizer from GGUF metadata: `tokenizer.ggml.tokens`, `.merges` and the
    /// optional `.token_type`. Control and user-defined tokens become added tokens, except
    /// llama.cpp's `[PAD…]` vocabulary padding, which Hugging Face does not have.
    pub fn from_gguf(
        tokens: Vec<String>,
        merges: &[String],
        token_types: Option<&[i32]>,
    ) -> Result<Self> {
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut added = Vec::new();
        for (id, token) in tokens.into_iter().enumerate() {
            let id = id as u32;
            let kind = token_types.and_then(|t| t.get(id as usize)).copied();
            if matches!(kind, Some(GGUF_TOKEN_CONTROL | GGUF_TOKEN_USER_DEFINED)) {
                if !is_pad_placeholder(&token) {
                    added.push((token, id));
                }
            } else {
                vocab.insert(token, id);
            }
        }
        let merges = merges
            .iter()
            .map(|m| split_merge(m))
            .collect::<Result<Vec<_>>>()?;
        Self::new(vocab, merges, added, QWEN2_PATTERN)
    }

    /// The id of a token, given as its literal text (added tokens) or byte-level form.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|(t, _)| t == token)
            .map(|(_, id)| *id)
            .or_else(|| self.vocab.get(token).copied())
    }

    /// Number of distinct ids.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Encodes `text`, splitting out added tokens. No BOS/EOS is added.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match self.find_added(rest) {
                Some((start, len, id)) => {
                    self.encode_plain(&rest[..start], &mut ids);
                    ids.push(id);
                    rest = &rest[start + len..];
                }
                None => {
                    self.encode_plain(rest, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    /// Decodes ids to text, keeping added tokens. Unknown ids are skipped; invalid UTF-8 is
    /// replaced.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            let Some(token) = self.id_to_token.get(id) else {
                continue;
            };
            if self.added.iter().any(|(_, a)| a == id) {
                bytes.extend_from_slice(token.as_bytes());
                continue;
            }
            for c in token.chars() {
                match self.char_to_byte.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.to_string().as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The leftmost added token in `text`, the longest one at that position:
    /// `(byte offset, byte length, id)`.
    fn find_added(&self, text: &str) -> Option<(usize, usize, u32)> {
        let bytes = text.as_bytes();
        for (pos, _) in text.char_indices() {
            if !self.added_first[bytes[pos] as usize] {
                continue;
            }
            let tail = &bytes[pos..];
            if let Some((t, id)) = self
                .added
                .iter()
                .find(|(t, _)| tail.starts_with(t.as_bytes()))
            {
                return Some((pos, t.len(), *id));
            }
        }
        None
    }

    /// Normalizes, pre-tokenizes and BPE-encodes text that contains no added tokens.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let text: String = text.nfc().collect();
        let mut last = 0;
        for m in self.pre.find_iter(&text) {
            let Ok(m) = m else {
                // Backtracking limit: fall back to treating the rest as one piece.
                break;
            };
            if m.start() > last {
                self.bpe(&text[last..m.start()], out);
            }
            self.bpe(m.as_str(), out);
            last = m.end();
        }
        if last < text.len() {
            self.bpe(&text[last..], out);
        }
    }

    /// BPE over one pre-tokenized piece: repeatedly merges every occurrence of the
    /// lowest-rank pair, left to right.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<u32> = piece
            .bytes()
            .filter_map(|b| self.byte_ids[b as usize])
            .collect();
        loop {
            let best = symbols
                .windows(2)
                .filter_map(|w| self.merges.get(&(w[0], w[1])))
                .min_by_key(|(rank, _)| *rank)
                .copied();
            let Some((rank, merged)) = best else {
                break;
            };
            let mut next = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len()
                    && self
                        .merges
                        .get(&(symbols[i], symbols[i + 1]))
                        .is_some_and(|(r, _)| *r == rank)
                {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(symbols[i]);
                    i += 1;
                }
            }
            symbols = next;
        }
        out.extend_from_slice(&symbols);
    }
}

fn split_merge(merge: &str) -> Result<(String, String)> {
    merge
        .split_once(' ')
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .ok_or_else(|| Error::Tokenizer(format!("invalid merge {merge:?}")))
}

/// llama.cpp pads vocabularies with `[PAD<id>]` tokens.
fn is_pad_placeholder(token: &str) -> bool {
    token
        .strip_prefix("[PAD")
        .and_then(|t| t.strip_suffix(']'))
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The regex of a `Split` pre-tokenizer, possibly inside a `Sequence`.
fn find_split_regex(pre: &serde_json::Value) -> Option<String> {
    match pre.get("type")?.as_str()? {
        "Split" => pre
            .get("pattern")?
            .get("Regex")?
            .as_str()
            .map(str::to_string),
        "Sequence" => pre
            .get("pretokenizers")?
            .as_array()?
            .iter()
            .find_map(find_split_regex),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A toy vocabulary: all 256 byte tokens, plus merges for "hello" and " world".
    fn toy() -> Qwen2Tokenizer {
        let chars = bytes_to_unicode();
        let mut vocab: HashMap<String, u32> = chars
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32))
            .collect();
        let merges = [
            ("h", "e"),
            ("l", "l"),
            ("he", "ll"),
            ("hell", "o"),
            ("Ġ", "w"),
            ("o", "r"),
            ("Ġw", "or"),
            ("l", "d"),
            ("Ġwor", "ld"),
        ];
        for (a, b) in merges {
            let n = vocab.len() as u32;
            vocab.entry(format!("{a}{b}")).or_insert(n);
        }
        let merges = merges.iter().map(|(a, b)| (a.to_string(), b.to_string()));
        let added = vec![
            ("<|im_start|>".to_string(), 1000),
            ("<|im_end|>".to_string(), 1001),
        ];
        Qwen2Tokenizer::new(vocab, merges, added, QWEN2_PATTERN).unwrap()
    }

    #[test]
    fn byte_map_is_bijective() {
        let map = bytes_to_unicode();
        let set: std::collections::HashSet<_> = map.iter().collect();
        assert_eq!(set.len(), 256);
        assert_eq!(map[b' ' as usize], 'Ġ');
        assert_eq!(map[b'\n' as usize], 'Ċ');
    }

    #[test]
    fn toy_merges_and_added_tokens() {
        let tok = toy();
        let ids = tok.encode("<|im_start|>hello world<|im_end|>");
        assert_eq!(ids.len(), 4, "{ids:?}");
        assert_eq!(ids[0], 1000);
        assert_eq!(ids[1], tok.token_id("hello").unwrap());
        assert_eq!(ids[2], tok.token_id("Ġworld").unwrap());
        assert_eq!(ids[3], 1001);
        assert_eq!(tok.decode(&ids), "<|im_start|>hello world<|im_end|>");
        // Unmerged bytes round-trip, including multi-byte UTF-8 and NFC normalization.
        let text = "héllo, 世界! e\u{301}";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids), text.nfc().collect::<String>());
    }

    #[test]
    fn pre_tokenizer_pieces() {
        let re = Regex::new(QWEN2_PATTERN).unwrap();
        let pieces: Vec<_> = re
            .find_iter("It's 2024  ok?\n\nyes   ")
            .map(|m| m.unwrap().as_str())
            .collect();
        assert_eq!(
            pieces,
            [
                "It", "'s", " ", "2", "0", "2", "4", " ", " ok", "?\n\n", "yes", "   "
            ]
        );
    }

    #[test]
    fn pad_placeholders() {
        assert!(is_pad_placeholder("[PAD151669]"));
        assert!(!is_pad_placeholder("[PAD]"));
        assert!(!is_pad_placeholder("<think>"));
    }
}
