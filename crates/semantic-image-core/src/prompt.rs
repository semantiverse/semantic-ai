//! The Krea 2 prompt template and the template prefix to strip (plan §5.1).
//!
//! Mirrors ComfyUI's `Krea2Tokenizer` / `Qwen3VLTokenizer.tokenize_with_weights` and
//! `Krea2TEModel.encode_token_weights` (`comfy/text_encoders/krea2.py`, `qwen3vl.py`).

use crate::tokenizer::IM_START;

/// `KREA2_TEMPLATE`, with `{}` replaced by the prompt. Identical to Qwen-Image's.
pub const KREA2_TEMPLATE: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// Token count of the template before the prompt (`system` turn plus `<|im_start|>user\n`).
/// stable-diffusion.cpp hard-codes it as `prompt_template_encode_start_idx`.
pub const KREA2_TEMPLATE_PREFIX_TOKENS: usize = 34;

/// The hidden-state taps Krea 2 conditions on: `hidden_states[k]`, the input of layer `k`.
pub const KREA2_TAP_LAYERS: [usize; 12] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35];

/// Token id of `user`.
const USER: u32 = 872;
/// Token id of `\n`.
const NEWLINE: u32 = 198;

/// The text Comfy tokenizes for a Krea 2 prompt.
///
/// As in Comfy: escaped parentheses `\(` and `\)` lose their backslash (prompt weights are
/// disabled, so nothing else is parsed), and a prompt that already starts with `<|im_start|>`
/// is used as is, without the template. An empty prompt stays empty.
pub fn krea2_prompt(prompt: &str) -> String {
    let prompt = prompt.replace("\\)", ")").replace("\\(", "(");
    if prompt.starts_with("<|im_start|>") {
        prompt
    } else {
        KREA2_TEMPLATE.replace("{}", &prompt)
    }
}

/// The chat template of MOSS-Image's text encoder: the Qwen3.5 template with
/// `enable_thinking=True` and the generation prompt, which leaves an open think block
/// (ComfyUI `MOSSImageTokenizer`, the official `encode_prompt`).
pub const MOSS_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n";

/// The text ComfyUI tokenizes for a MOSS-Image prompt: the prompt trimmed and put into
/// [`MOSS_TEMPLATE`]; escaped parentheses `\(` / `\)` lose their backslash (prompt weights
/// are disabled, as for Krea 2). A prompt that already starts with `<|im_start|>` is used as
/// is. All tokens of the result condition the DiT (nothing is stripped).
pub fn moss_prompt(prompt: &str) -> String {
    let prompt = prompt.replace("\\)", ")").replace("\\(", "(");
    if prompt.starts_with("<|im_start|>") {
        prompt
    } else {
        MOSS_TEMPLATE.replace("{}", prompt.trim())
    }
}

/// The index of the first token to keep from the encoded sequence: after the second
/// `<|im_start|>` and the `user`, `\n` that follow it. For the Krea 2 template this is
/// [`KREA2_TEMPLATE_PREFIX_TOKENS`]. Everything after it, including the `<|im_end|>\n
/// <|im_start|>assistant\n` suffix, is kept.
///
/// Follows Comfy: the position of the last of (at most) the first two `<|im_start|>`, then
/// `+3` if `user`, `\n` follow and tokens remain after them. Without any `<|im_start|>`
/// nothing is stripped.
pub fn krea2_template_end(ids: &[u32]) -> usize {
    let Some(start) = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == IM_START)
        .take(2)
        .last()
        .map(|(i, _)| i)
    else {
        return 0;
    };
    if ids.len() > start + 3 && ids[start + 1] == USER && ids[start + 2] == NEWLINE {
        start + 3
    } else {
        start
    }
}

/// ComfyUI's prompt weighting (`comfy/sd1_clip.py` `token_weights`): `(text)` multiplies the
/// weight by 1.1 per nesting level, `(text:w)` sets it to `w`, and `\(`, `\)` are literal
/// parentheses. Returns the text segments with their weights, the escapes resolved.
pub fn comfy_weighted_segments(text: &str) -> Vec<(String, f64)> {
    let escaped = text.replace("\\)", "\0\u{1}").replace("\\(", "\0\u{2}");
    token_weights(&escaped, 1.0)
        .into_iter()
        .map(|(s, w)| (s.replace("\0\u{1}", ")").replace("\0\u{2}", "("), w))
        .collect()
}

/// `parse_parentheses`: top-level parenthesised groups and the text between them.
fn parse_parentheses(s: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut nesting = 0i64;
    for c in s.chars() {
        match c {
            '(' => {
                if nesting == 0 {
                    if !current.is_empty() {
                        result.push(std::mem::take(&mut current));
                    }
                    current.push('(');
                } else {
                    current.push(c);
                }
                nesting += 1;
            }
            ')' => {
                nesting -= 1;
                if nesting == 0 {
                    current.push(')');
                    result.push(std::mem::take(&mut current));
                } else {
                    current.push(c);
                }
            }
            _ => current.push(c),
        }
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

fn token_weights(s: &str, current: f64) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for x in parse_parentheses(s) {
        if x.len() >= 2 && x.starts_with('(') && x.ends_with(')') {
            let mut inner = &x[1..x.len() - 1];
            let mut weight = current * 1.1;
            if let Some(colon) = inner.rfind(':').filter(|&i| i > 0)
                && let Some(w) = parse_python_float(&inner[colon + 1..])
            {
                weight = w;
                inner = &inner[..colon];
            }
            out.extend(token_weights(inner, weight));
        } else {
            out.push((x, current));
        }
    }
    out
}

/// Python `float(s)` for the forms a prompt weight takes.
fn parse_python_float(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() || t.contains("__") || t.starts_with('_') || t.ends_with('_') {
        return None;
    }
    t.replace('_', "").parse().ok()
}

/// The words ComfyUI's `SDTokenizer.tokenize_with_weights` tokenizes separately for one
/// weighted segment: split before each `embedding:` that follows whitespace. Embeddings are
/// not supported, so an `embedding:<name>` word is dropped like a missing one in ComfyUI
/// (only its leftover text after the name is kept).
pub fn comfy_words(segment: &str) -> Vec<String> {
    const EMBEDDING: &str = "embedding:";
    let mut pieces: Vec<String> = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while let Some(pos) = segment[i..].find(EMBEDDING) {
        let at = i + pos;
        let after_space = segment[..at]
            .chars()
            .next_back()
            .is_some_and(char::is_whitespace);
        if at > 0 && after_space {
            pieces.push(segment[start..at].to_string());
            start = at;
        }
        i = at + EMBEDDING.len();
    }
    pieces.push(segment[start..].to_string());
    let mut words = Vec::new();
    for piece in pieces {
        if piece.is_empty() {
            continue;
        }
        if !piece.starts_with(EMBEDDING) {
            words.push(piece);
            continue;
        }
        let name = piece[EMBEDDING.len()..].trim_matches('\n');
        let leftover = embedding_leftover(name);
        if !leftover.is_empty() {
            words.push(leftover);
        }
    }
    words
}

/// What ComfyUI keeps of an `embedding:<name> rest` word when the embedding does not exist
/// (`_try_get_embedding`).
fn embedding_leftover(name: &str) -> String {
    let mut split = name.split_whitespace();
    let mut first = split.next().unwrap_or("").to_string();
    let mut leftover = split.collect::<Vec<_>>().join(" ");
    if let Some(m) = first.find(['<', '[']) {
        leftover = match leftover.is_empty() {
            true => first[m..].to_string(),
            false => format!("{} {leftover}", &first[m..]),
        };
        first.truncate(m);
    }
    let stripped = first.trim_matches(',');
    if stripped.len() < first.len() {
        // `"{} {}".format(embedding_name[len(stripped):], leftover)`.
        let tail: String = first.chars().skip(stripped.chars().count()).collect();
        return format!("{tail} {leftover}");
    }
    leftover
}

/// The token ids of an Anima prompt (`comfy/text_encoders/anima.py` `AnimaTokenizer`).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimaTokens {
    /// For Qwen3-0.6B: no template, no special tokens; the weights are ignored (ComfyUI sets
    /// them to 1). An empty prompt is one pad token (`min_length=1`).
    pub qwen: Vec<u32>,
    /// T5 ids for the LLM adapter, with a final `</s>`.
    pub t5: Vec<u32>,
    /// The prompt weight of each T5 id (the adapter output is multiplied by it).
    pub t5_weights: Vec<f32>,
}

/// Qwen's `<|endoftext|>`, Anima's pad token.
pub const ANIMA_QWEN_PAD: u32 = crate::tokenizer::ENDOFTEXT;

/// Tokenizes like ComfyUI's `AnimaTokenizer.tokenize_with_weights`: the weighted segments
/// ([`comfy_weighted_segments`]) split into words ([`comfy_words`]), each word tokenized on
/// its own by both tokenizers.
pub fn anima_tokenize(
    prompt: &str,
    qwen: &crate::tokenizer::Qwen2Tokenizer,
    t5: &crate::unigram::T5Tokenizer,
) -> AnimaTokens {
    let mut out = AnimaTokens {
        qwen: Vec::new(),
        t5: Vec::new(),
        t5_weights: Vec::new(),
    };
    for (segment, weight) in comfy_weighted_segments(prompt) {
        for word in comfy_words(&segment) {
            out.qwen.extend(qwen.encode(&word));
            let ids = t5.encode(&word);
            out.t5_weights
                .extend(std::iter::repeat_n(weight as f32, ids.len()));
            out.t5.extend(ids);
        }
    }
    if out.qwen.is_empty() {
        out.qwen.push(ANIMA_QWEN_PAD);
    }
    out.t5.push(t5.eos_id());
    out.t5_weights.push(1.0);
    out
}

/// `<|vision_start|>`.
pub const VISION_START: u32 = 151652;
/// `<|vision_end|>`.
pub const VISION_END: u32 = 151653;
/// `<|image_pad|>`: one per merged vision feature after [`expand_image_pads`].
pub const IMAGE_PAD: u32 = 151655;

/// The text before the reference-image markers of the Krea 2 ReID recipe: the Krea 2 system
/// turn and the opening of the user turn (the first [`KREA2_TEMPLATE_PREFIX_TOKENS`] tokens).
pub const REID_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
/// The text after the scene prompt.
pub const REID_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// The ReID prompt text with `images` reference images, as the ReID ComfyUI graph builds it
/// (`TextEncodeKrea2OstrisEdit`; the same text as `krea2-reid` `pipeline.py`
/// `_encode_single_prompt`): the prefix, `Picture {i}: <|vision_start|><|image_pad|>
/// <|vision_end|>` for i = 1.. with no separator, the prompt, the suffix. Like every ComfyUI
/// prompt, `\(` and `\)` lose their backslash. Each `<|image_pad|>` stands for one image
/// until [`expand_image_pads`].
pub fn reid_prompt(prompt: &str, images: usize) -> String {
    let mut text = String::from(REID_PREFIX);
    for i in 1..=images {
        text.push_str(&format!(
            "Picture {i}: <|vision_start|><|image_pad|><|vision_end|>"
        ));
    }
    text.push_str(&prompt.replace("\\)", ")").replace("\\(", "("));
    text.push_str(REID_SUFFIX);
    text
}

/// One image's run of `<|image_pad|>` tokens in an expanded sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    /// Index of the first pad token.
    pub start: usize,
    /// Merged grid rows and columns; the span is `grid_h * grid_w` tokens, row-major.
    pub grid_h: usize,
    pub grid_w: usize,
}

impl ImageSpan {
    pub fn len(&self) -> usize {
        self.grid_h * self.grid_w
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn end(&self) -> usize {
        self.start + self.len()
    }
}

/// Replaces the `i`-th single `<|image_pad|>` of `ids` by `grids[i].0 * grids[i].1` pads
/// (merged grid rows, columns). The number of pads must equal the number of images, and each
/// must sit between `<|vision_start|>` and `<|vision_end|>`.
pub fn expand_image_pads(
    ids: &[u32],
    grids: &[(usize, usize)],
) -> crate::Result<(Vec<u32>, Vec<ImageSpan>)> {
    let pads = ids.iter().filter(|&&t| t == IMAGE_PAD).count();
    if pads != grids.len() {
        return Err(crate::Error::invalid_input(format!(
            "{pads} image placeholders for {} images (prompts must not contain vision tokens)",
            grids.len()
        )));
    }
    let mut out = Vec::with_capacity(ids.len() + grids.iter().map(|(h, w)| h * w).sum::<usize>());
    let mut spans = Vec::with_capacity(grids.len());
    let mut next = grids.iter();
    for (i, &t) in ids.iter().enumerate() {
        if t != IMAGE_PAD {
            out.push(t);
            continue;
        }
        let framed = i > 0 && ids[i - 1] == VISION_START && ids.get(i + 1) == Some(&VISION_END);
        let &(grid_h, grid_w) = next.next().expect("counted");
        if !framed || grid_h == 0 || grid_w == 0 {
            return Err(crate::Error::invalid_input(
                "image placeholder outside <|vision_start|>…<|vision_end|> or empty image grid",
            ));
        }
        spans.push(ImageSpan {
            start: out.len(),
            grid_h,
            grid_w,
        });
        out.extend(std::iter::repeat_n(IMAGE_PAD, grid_h * grid_w));
    }
    Ok((out, spans))
}

/// Qwen3-VL multimodal RoPE positions `[t, h, w]` for a sequence of `len` tokens with image
/// `spans` (transformers `Qwen3VLModel.get_rope_index`, ComfyUI
/// `qwen2vl_mrope_position_ids`): text tokens count up on all three axes; the image cell
/// `(y, x)` of a span starting at text position `b` gets `(b, b + y, b + x)`, and the text after
/// it continues at `b + max(grid_h, grid_w)`.
pub fn mrope_positions(len: usize, spans: &[ImageSpan]) -> crate::Result<Vec<[u32; 3]>> {
    let mut out = Vec::with_capacity(len);
    let mut pos = 0u32;
    let mut i = 0;
    let mut spans = spans.iter().peekable();
    while i < len {
        if let Some(span) = spans.peek()
            && span.start == i
        {
            if span.end() > len {
                return Err(crate::Error::invalid_input("image span past the sequence"));
            }
            for y in 0..span.grid_h as u32 {
                for x in 0..span.grid_w as u32 {
                    out.push([pos, pos + y, pos + x]);
                }
            }
            pos += span.grid_h.max(span.grid_w) as u32;
            i = span.end();
            spans.next();
            continue;
        }
        out.push([pos; 3]);
        pos += 1;
        i += 1;
    }
    if spans.next().is_some() {
        return Err(crate::Error::invalid_input("image spans out of order"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comfy_weights() {
        let w = |s: &str| comfy_weighted_segments(s);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        let r = w("a (b) ((c)) (d:1.5) e");
        let texts: Vec<_> = r.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(texts, ["a ", "b", " ", "c", " ", "d", " e"]);
        assert!(close(r[1].1, 1.1) && close(r[3].1, 1.1 * 1.1) && close(r[5].1, 1.5));
        assert!(close(r[0].1, 1.0) && close(r[6].1, 1.0));
        // Escaped parentheses are literal; a non-numeric suffix keeps the colon.
        let r = w(r"name \(series\) (x:y)");
        assert_eq!(r[0], ("name (series) ".to_string(), 1.0));
        assert_eq!(r[1].0, "x:y");
        assert!(close(r[1].1, 1.1));
        // Nested explicit weights are absolute; unbalanced parentheses still parse.
        let r = w("((a:2):0.5)");
        assert_eq!(r, [("a".to_string(), 2.0)]);
        assert_eq!(w("(a"), [("(a".to_string(), 1.0)]);
        assert!(w("").is_empty());
    }

    #[test]
    fn comfy_word_split() {
        assert_eq!(comfy_words("a cat, a dog"), ["a cat, a dog"]);
        assert_eq!(comfy_words("a embedding:foo bar"), ["a ", "bar"]);
        assert_eq!(comfy_words("embedding:foo"), Vec::<String>::new());
        assert_eq!(comfy_words("xembedding:foo"), ["xembedding:foo"]);
        assert_eq!(comfy_words("a embedding:foo, b"), ["a ", ", b"]);
    }

    #[test]
    fn reid_markers_and_positions() {
        let text = reid_prompt("a fox", 2);
        assert!(text.starts_with(REID_PREFIX));
        assert!(text.contains(
            "user\nPicture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: \
             <|vision_start|><|image_pad|><|vision_end|>a fox<|im_end|>"
        ));
        // ids: text, vs, pad, ve, text, vs, pad, ve, text
        let ids = [
            7,
            VISION_START,
            IMAGE_PAD,
            VISION_END,
            8,
            VISION_START,
            IMAGE_PAD,
            VISION_END,
            9,
        ];
        let (ex, spans) = expand_image_pads(&ids, &[(2, 3), (1, 2)]).unwrap();
        assert_eq!(ex.len(), ids.len() - 2 + 6 + 2);
        assert_eq!(
            spans[0],
            ImageSpan {
                start: 2,
                grid_h: 2,
                grid_w: 3
            }
        );
        assert_eq!(
            spans[1],
            ImageSpan {
                start: 11,
                grid_h: 1,
                grid_w: 2
            }
        );
        assert!(ex[2..8].iter().all(|&t| t == IMAGE_PAD));
        let pos = mrope_positions(ex.len(), &spans).unwrap();
        assert_eq!(&pos[..2], &[[0; 3], [1; 3]]);
        // First image at b = 2: rows 2..4, cols 2..5.
        assert_eq!(pos[2], [2, 2, 2]);
        assert_eq!(pos[4], [2, 2, 4]);
        assert_eq!(pos[5], [2, 3, 2]);
        assert_eq!(pos[7], [2, 3, 4]);
        // Text after it continues at b + max(2, 3) = 5.
        assert_eq!(&pos[8..11], &[[5; 3], [6; 3], [7; 3]]);
        assert_eq!(&pos[11..13], &[[8, 8, 8], [8, 8, 9]]);
        assert_eq!(&pos[13..], &[[10; 3], [11; 3]]);
        // Mismatched counts and unframed pads are rejected.
        assert!(expand_image_pads(&ids, &[(1, 1)]).is_err());
        assert!(expand_image_pads(&[IMAGE_PAD], &[(1, 1)]).is_err());
        // Text only: plain positions.
        assert_eq!(
            mrope_positions(3, &[]).unwrap(),
            vec![[0; 3], [1; 3], [2; 3]]
        );
    }

    #[test]
    fn template() {
        let text = krea2_prompt(r"a \(cat\) (dog:1.2)");
        assert!(text.ends_with("user\na (cat) (dog:1.2)<|im_end|>\n<|im_start|>assistant\n"));
        assert_eq!(krea2_prompt("<|im_start|>raw"), "<|im_start|>raw");
        assert!(krea2_prompt("").contains("user\n<|im_end|>"));
    }

    #[test]
    fn template_end() {
        let ids = [
            IM_START, 1, 2, 3, IM_START, USER, NEWLINE, 7, 8, IM_START, 9,
        ];
        assert_eq!(krea2_template_end(&ids), 7);
        // `user\n` not followed by anything: Comfy keeps the `<|im_start|>`.
        assert_eq!(krea2_template_end(&[IM_START, USER, NEWLINE]), 0);
        assert_eq!(krea2_template_end(&[IM_START, 5, 6, 7]), 0);
        assert_eq!(krea2_template_end(&[1, 2]), 0);
    }

    #[test]
    fn moss_template() {
        assert_eq!(
            moss_prompt("  A cat on a mat.  "),
            "<|im_start|>user\nA cat on a mat.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert_eq!(
            moss_prompt(""),
            "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert_eq!(moss_prompt("<|im_start|>raw"), "<|im_start|>raw");
        assert!(moss_prompt("a \\(b\\)").contains("a (b)"));
    }
}
