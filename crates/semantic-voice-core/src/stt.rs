//! Kyutai STT: model configuration, recognition events and the text side of the stream,
//! everything that does not depend on a tensor library.

use serde::Deserialize;

use crate::codec::{MimiConfig, PadMode, ProjectedTransformerConfig, SeanetConfig};
use crate::hub::HubFile;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// `config.json` of the Kyutai STT model repositories.
#[derive(Debug, Clone, Deserialize)]
pub struct SttConfig {
    /// Audio codebook size.
    pub card: usize,
    /// Audio codebooks fed to the model.
    pub n_q: usize,
    pub dim: usize,
    pub text_card: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub hidden_scale: f64,
    pub context: usize,
    pub max_period: f64,
    pub extra_heads_num_heads: Option<usize>,
    pub extra_heads_dim: Option<usize>,
    pub stt_config: StreamingConfig,
    pub mimi_name: String,
    pub tokenizer_name: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamingConfig {
    /// How far the text stream lags behind the audio.
    pub audio_delay_seconds: f64,
    /// Silence fed before the audio, as during training.
    #[serde(default)]
    pub audio_silence_prefix_seconds: f64,
}

/// Mimi as trained for moshi (`mimi-pytorch-e351c8d8@125`).
pub fn mimi_config() -> MimiConfig {
    let seanet = SeanetConfig {
        dimension: 512,
        channels: 1,
        n_filters: 64,
        n_residual_layers: 1,
        ratios: vec![8, 6, 5, 4],
        kernel_size: 7,
        residual_kernel_size: 3,
        last_kernel_size: 3,
        dilation_base: 2,
        pad_mode: PadMode::Constant,
        compress: 2,
    };
    let transformer = ProjectedTransformerConfig {
        d_model: 512,
        input_dimension: 512,
        output_dimensions: vec![512],
        num_heads: 8,
        num_layers: 8,
        layer_scale: 0.01,
        context: 250,
        max_period: 10_000.0,
        dim_feedforward: 2048,
    };
    MimiConfig {
        sample_rate: 24_000,
        frame_rate: 12.5,
        encoder: seanet.clone(),
        decoder: seanet,
        encoder_transformer: transformer.clone(),
        decoder_transformer: transformer,
        inner_dim: 512,
        outer_dim: 512,
        exact_gelu: true,
    }
}

/// The published Kyutai STT models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SttModel {
    /// `kyutai/stt-1b-en_fr`: English and French, 0.5 s delay, with semantic VAD.
    #[default]
    EnFr1b,
    /// `kyutai/stt-2.6b-en`: English only, more accurate, 2.5 s delay.
    En2b6,
}

impl SttModel {
    pub fn hub_file(self, file: &str) -> HubFile {
        let (repo, revision) = match self {
            Self::EnFr1b => (
                "kyutai/stt-1b-en_fr-candle",
                "095e38f6242006a93c2541149b181988397f5c7c",
            ),
            Self::En2b6 => (
                "kyutai/stt-2.6b-en-candle",
                "8d380a4d647cd8f67b22e58f50424c8bf04c182b",
            ),
        };
        HubFile {
            repo: repo.into(),
            file: file.into(),
            revision: Some(revision.into()),
        }
    }
}

impl std::str::FromStr for SttModel {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "en_fr-1b" | "stt-1b-en_fr" | "1b" => Ok(Self::EnFr1b),
            "en-2.6b" | "stt-2.6b-en" | "2.6b" => Ok(Self::En2b6),
            _ => Err(Error::invalid_input(format!(
                "unknown STT model {s:?}, expected 1b or 2.6b"
            ))),
        }
    }
}

/// Something recognized in the audio.
#[derive(Debug, Clone, PartialEq)]
pub enum SttEvent {
    /// A word, starting `start` seconds into the stream. Its end follows in a [`SttEvent::WordEnd`].
    Word { text: String, start: f64 },
    /// The end of the last word, in seconds.
    WordEnd { end: f64 },
    /// Semantic voice activity, once per frame (80 ms) on models that have it: for several
    /// horizons, the probability that there is no more speech, i.e. that the turn ended.
    VoiceActivity {
        time: f64,
        pause_probabilities: Vec<f32>,
    },
}

/// Detects the ends of the speaker's turns from the [`SttEvent::VoiceActivity`] of a stream,
/// on models that have voice activity heads (the 1B one).
///
/// A turn ends when, after some words, the probability that the speaker is done stays above
/// a threshold for a number of consecutive frames. Call [`SttStream::flush`] then, to get the
/// turn's last words right away.
#[derive(Debug, Clone)]
pub struct TurnDetector {
    threshold: f32,
    frames: usize,
    /// Consecutive frames above the threshold.
    above: usize,
    /// Whether words came since the last end of turn.
    in_turn: bool,
}

impl Default for TurnDetector {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            frames: 1,
            above: 0,
            in_turn: false,
        }
    }
}

impl TurnDetector {
    /// The voice activity head used: its horizon is 2 seconds.
    const HEAD: usize = 2;

    pub fn new() -> Self {
        Self::default()
    }

    /// Probability of the end of the turn above which a frame counts (default 0.5). Higher
    /// values wait for more certainty.
    pub fn threshold(self, threshold: f32) -> Self {
        Self { threshold, ..self }
    }

    /// Consecutive frames (80 ms each) above the threshold that end a turn (default 1). More
    /// frames ignore short hesitations, at the cost of latency.
    pub fn frames(self, frames: usize) -> Self {
        Self {
            frames: frames.max(1),
            ..self
        }
    }

    /// Feeds an event of the stream; `true` when it ends the current turn.
    pub fn update(&mut self, event: &SttEvent) -> bool {
        match event {
            SttEvent::Word { .. } => {
                self.in_turn = true;
                false
            }
            SttEvent::WordEnd { .. } => false,
            SttEvent::VoiceActivity {
                pause_probabilities,
                ..
            } => {
                let pause = pause_probabilities
                    .get(Self::HEAD)
                    .is_some_and(|&p| p > self.threshold);
                self.above = if pause { self.above + 1 } else { 0 };
                if self.in_turn && self.above >= self.frames {
                    self.in_turn = false;
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// A word with its time span, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
}

impl Transcript {
    /// Assembles the words of a stream of events.
    pub fn from_events(events: &[SttEvent]) -> Self {
        let mut words: Vec<Word> = Vec::new();
        for event in events {
            match event {
                SttEvent::Word { text, start } => {
                    // Words sharing a segment end where the next one starts.
                    if let Some(previous) = words.last_mut()
                        && previous.end < *start
                    {
                        previous.end = *start;
                    }
                    words.push(Word {
                        text: text.clone(),
                        start: *start,
                        end: *start,
                    })
                }
                SttEvent::WordEnd { end } => {
                    if let Some(word) = words.last_mut() {
                        word.end = *end;
                    }
                }
                SttEvent::VoiceActivity { .. } => {}
            }
        }
        let text = words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Self { text, words }
    }
}

/// The text tokens that are not words.
const END_OF_PADDING: u32 = 0;
const PADDING: u32 = 3;
/// Model frame rate.
pub const FRAME_RATE: f64 = 12.5;

/// What the language model predicts for one step.
#[derive(Debug, Clone)]
pub struct Prediction {
    pub text_token: u32,
    /// Per extra head, the probability of its first class (for the VAD heads: no speech).
    pub extra_head_probabilities: Vec<f32>,
}

/// The text side of a stream: the language model inputs of each step, and words out of its
/// predictions.
#[derive(Debug, Clone)]
pub struct Recognizer {
    previous_text_token: Option<u32>,
    steps: usize,
    /// Text lags behind the audio by the model delay, after the silence prefix and the silence
    /// inserted by flushes.
    time_offset: f64,
    word_tokens: Vec<u32>,
    word_start: f64,
    unended_word: bool,
    card: u32,
    n_q: usize,
    text_card: u32,
}

impl Recognizer {
    pub fn new(config: &SttConfig) -> Self {
        let stt_config = &config.stt_config;
        Self {
            previous_text_token: None,
            steps: 0,
            time_offset: stt_config.audio_silence_prefix_seconds + stt_config.audio_delay_seconds,
            word_tokens: Vec::new(),
            word_start: 0.0,
            unended_word: false,
            card: config.card as u32,
            n_q: config.n_q,
            text_card: config.text_card as u32,
        }
    }

    /// Language model steps so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// The text token and audio tokens to feed the language model for the frame `codes`.
    pub fn inputs(&self, codes: &[u32]) -> (u32, Vec<u32>) {
        // As in training, the first step sees the initial tokens instead of the audio.
        let audio_tokens = if self.steps == 0 {
            vec![self.card; self.n_q]
        } else {
            codes.to_vec()
        };
        let text_token = self.previous_text_token.unwrap_or(self.text_card);
        (text_token, audio_tokens)
    }

    /// Audio time of the text predicted at step `index`.
    fn text_time(&self, index: usize) -> f64 {
        let seconds = (index as f64 / FRAME_RATE - self.time_offset).max(0.0);
        (seconds * 1000.0).round() / 1000.0
    }

    /// Takes the prediction of the step whose inputs came from [`Recognizer::inputs`].
    pub fn observe(
        &mut self,
        prediction: Prediction,
        tokenizer: &Tokenizer,
        events: &mut Vec<SttEvent>,
    ) {
        let index = self.steps;
        self.previous_text_token = Some(prediction.text_token);
        self.steps += 1;
        if !prediction.extra_head_probabilities.is_empty() {
            events.push(SttEvent::VoiceActivity {
                time: self.text_time(index),
                pause_probabilities: prediction.extra_head_probabilities,
            });
        }

        // Words are separated by end-of-padding tokens and followed by padding.
        let token = prediction.text_token;
        if token == END_OF_PADDING || token == PADDING {
            if !self.word_tokens.is_empty() {
                self.emit_words(tokenizer, events);
            }
        } else if token > PADDING {
            self.word_tokens.push(token);
        }
        if token == END_OF_PADDING {
            if self.unended_word {
                self.unended_word = false;
                events.push(SttEvent::WordEnd {
                    end: self.text_time(index),
                });
            }
            self.word_start = self.text_time(index + 1);
        }
    }

    /// After the silence of a flush (`padding` seconds) went through the model: emits the
    /// pending words, ends the last one at `end`, and shifts the timeline past the silence.
    pub fn flush(
        &mut self,
        tokenizer: &Tokenizer,
        end: f64,
        padding: f64,
        events: &mut Vec<SttEvent>,
    ) {
        if !self.word_tokens.is_empty() {
            self.emit_words(tokenizer, events);
        }
        if self.unended_word {
            self.unended_word = false;
            events.push(SttEvent::WordEnd {
                end: end.max(self.word_start),
            });
        }
        self.time_offset += padding;
    }

    /// Emits the pending word tokens. Words spoken quickly can share a segment: each then gets
    /// as many frames as it has tokens.
    fn emit_words(&mut self, tokenizer: &Tokenizer, events: &mut Vec<SttEvent>) {
        let text = tokenizer.decode(&std::mem::take(&mut self.word_tokens));
        let mut start = self.word_start;
        for word in text.split_whitespace() {
            events.push(SttEvent::Word {
                text: word.to_string(),
                start,
            });
            let n_tokens = tokenizer.encode(word).map_or(1, |t| t.len());
            start = ((start + n_tokens as f64 / FRAME_RATE) * 1000.0).round() / 1000.0;
        }
        self.unended_word = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn activity(pause: f32) -> SttEvent {
        SttEvent::VoiceActivity {
            time: 0.0,
            pause_probabilities: vec![0.0, 0.0, pause, 0.0],
        }
    }

    fn word() -> SttEvent {
        SttEvent::Word {
            text: "word".into(),
            start: 0.0,
        }
    }

    fn ends(detector: &mut TurnDetector, events: &[SttEvent]) -> Vec<bool> {
        events.iter().map(|e| detector.update(e)).collect()
    }

    #[test]
    fn turns_end_after_words_only() {
        let mut detector = TurnDetector::new();
        // Pauses before any word are not ends of turns.
        assert_eq!(
            ends(&mut detector, &[activity(0.9), activity(0.9)]),
            [false; 2]
        );
        let events = [word(), activity(0.2), activity(0.9), activity(0.9)];
        assert_eq!(ends(&mut detector, &events), [false, false, true, false]);
    }

    #[test]
    fn turns_end_after_consecutive_frames() {
        let mut detector = TurnDetector::new().frames(3).threshold(0.6);
        let events = [
            word(),
            activity(0.7),
            activity(0.7),
            activity(0.5), // A hesitation: starts over.
            activity(0.7),
            activity(0.7),
            activity(0.7),
        ];
        assert_eq!(
            ends(&mut detector, &events),
            [false, false, false, false, false, false, true]
        );
    }
}
