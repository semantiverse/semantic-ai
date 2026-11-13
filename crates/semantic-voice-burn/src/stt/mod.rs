//! Speech-to-text with [Kyutai STT](https://kyutai.org/stt), on burn. The same API as
//! `semantic_voice_local::stt`.
//!
//! The model is streaming: text comes out a fixed delay (0.5 s for the 1B model) after the
//! audio goes in, with word-level timestamps.
//!
//! ```no_run
//! use semantic_voice_local::{Audio, stt::{Stt, SttEvent}};
//!
//! # fn main() -> semantic_voice_local::Result<()> {
//! let stt = Stt::load(Default::default())?;
//!
//! // A whole recording...
//! let transcript = stt.transcribe(&Audio::load("speech.wav")?)?;
//! println!("{}", transcript.text);
//!
//! // ...or a live stream, fed as samples arrive (at `stt.sample_rate()`).
//! let mut stream = stt.stream()?;
//! # let samples: Vec<f32> = vec![];
//! for event in stream.push(&samples)? {
//!     if let SttEvent::Word { text, .. } = event {
//!         print!("{text} ");
//!     }
//! }
//! stream.finish()?;
//! # Ok(())
//! # }
//! ```

mod model;

use std::path::{Path, PathBuf};

use burn::tensor::Device;
use semantic_voice_core::tokenizer::Tokenizer;

use crate::kernels;
use crate::nn::mimi::{MimiEncoder, MimiEncoderState};
use crate::nn::transformer::TransformerState;
use crate::weights::Weights;
use crate::{Audio, Error, Result};

use semantic_voice_core::stt::{FRAME_RATE, mimi_config};
pub use semantic_voice_core::stt::{SttConfig, SttEvent, SttModel, Transcript, TurnDetector, Word};

use model::{LanguageModel, Quantizer};

#[derive(Debug, Clone)]
enum ModelSource {
    Hub(SttModel),
    Directory(PathBuf),
}

/// Configures and loads an [`Stt`].
#[derive(Debug, Clone)]
pub struct SttBuilder {
    source: ModelSource,
    device: Device,
    quantize: bool,
}

impl Default for SttBuilder {
    fn default() -> Self {
        Self {
            source: ModelSource::Hub(SttModel::default()),
            device: crate::default_device(),
            quantize: true,
        }
    }
}

impl SttBuilder {
    pub fn model(mut self, model: SttModel) -> Self {
        self.source = ModelSource::Hub(model);
        self
    }

    /// A local copy of a model repository (`config.json`, `model.safetensors`, Mimi weights
    /// and tokenizer).
    pub fn directory(mut self, path: impl Into<PathBuf>) -> Self {
        self.source = ModelSource::Directory(path.into());
        self
    }

    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Whether to run the language model with 8-bit weights on CPU (the default): without,
    /// the 1B model does not keep up with real time on most CPUs. No effect on GPUs.
    pub fn quantize(mut self, quantize: bool) -> Self {
        self.quantize = quantize;
        self
    }

    pub fn build(self) -> Result<Stt> {
        let fetch = |file: &str| -> Result<PathBuf> {
            match &self.source {
                ModelSource::Hub(model) => Ok(model.hub_file(file).fetch()?),
                ModelSource::Directory(dir) => Ok(dir.join(file)),
            }
        };
        let config: SttConfig = serde_json::from_slice(&std::fs::read(fetch("config.json")?)?)
            .map_err(|e| Error::config(format!("invalid STT config.json: {e}")))?;
        Stt::new(
            config.clone(),
            &fetch("model.safetensors")?,
            &fetch(&config.mimi_name)?,
            &fetch(&config.tokenizer_name)?,
            self.device,
            self.quantize,
        )
    }
}

/// A loaded Kyutai STT model. It is `Send + Sync`: streams can run concurrently.
pub struct Stt {
    encoder: MimiEncoder,
    quantizer: Quantizer,
    lm: LanguageModel,
    tokenizer: Tokenizer,
    config: SttConfig,
    device: Device,
}

impl Stt {
    pub fn builder() -> SttBuilder {
        SttBuilder::default()
    }

    /// Downloads (if needed) and loads a published model on the CPU.
    pub fn load(model: SttModel) -> Result<Self> {
        Self::builder().model(model).build()
    }

    fn new(
        config: SttConfig,
        lm_path: &Path,
        mimi_path: &Path,
        tokenizer_path: &Path,
        device: Device,
        quantize: bool,
    ) -> Result<Self> {
        let mimi_vb = crate::nn::mimi::load_weights(mimi_path, &device)?;
        let encoder = MimiEncoder::new(&mimi_config(), &mimi_vb)?;
        let quantizer = Quantizer::new(config.n_q, config.card, &mimi_vb.pp("quantizer"))?;
        let lm_vb = Weights::open(lm_path, |n| Some(n.to_string()), &device)?;
        let lm = LanguageModel::new(&config, quantize, &lm_vb)?;
        let tokenizer = Tokenizer::load(tokenizer_path)?;
        Ok(Self {
            encoder,
            quantizer,
            lm,
            tokenizer,
            config,
            device,
        })
    }

    /// The sample rate [`SttStream::push`] expects.
    pub fn sample_rate(&self) -> u32 {
        24_000
    }

    pub fn config(&self) -> &SttConfig {
        &self.config
    }

    /// How long after being spoken a word is recognized.
    pub fn delay(&self) -> std::time::Duration {
        std::time::Duration::from_secs_f64(self.config.stt_config.audio_delay_seconds)
    }

    /// Transcribes a whole recording.
    pub fn transcribe(&self, audio: &Audio) -> Result<Transcript> {
        let audio = audio.resampled(self.sample_rate());
        let mut stream = self.stream()?;
        let mut events = stream.push(audio.samples())?;
        events.extend(stream.finish()?);
        Ok(Transcript::from_events(&events))
    }

    /// Starts a streaming transcription.
    pub fn stream(&self) -> Result<SttStream<'_>> {
        let stt_config = &self.config.stt_config;
        let frame_size = self.encoder.frame_size();
        let mut stream = SttStream {
            stt: self,
            encoder_state: self.encoder.init_state(),
            pending: Vec::with_capacity(frame_size),
            inserted: 0,
            recognizer: Recognizer {
                lm_state: self.lm.init_state(),
                text: semantic_voice_core::stt::Recognizer::new(&self.config),
            },
        };
        // Training prefixed the audio with silence; timestamps are shifted back accordingly.
        // Whole frames, as upstream, which still offsets timestamps by the prefix in seconds.
        let prefix_frames = (stt_config.audio_silence_prefix_seconds * FRAME_RATE).ceil() as usize;
        stream.push(&vec![0.0; prefix_frames * frame_size])?;
        stream.inserted = prefix_frames * frame_size;
        Ok(stream)
    }
}

/// Frames encoded at once when more audio than one frame is available: encoding is much
/// cheaper per frame in batches.
const ENCODER_BATCH_FRAMES: usize = 16;

/// A streaming transcription, see [`Stt::stream`].
pub struct SttStream<'a> {
    stt: &'a Stt,
    encoder_state: MimiEncoderState,
    /// Samples not yet making up a whole frame.
    pending: Vec<f32>,
    /// Samples of silence the stream inserted itself: the prefix, and the flushes.
    inserted: usize,
    recognizer: Recognizer,
}

/// The language model side of a stream: audio codes in, words out.
struct Recognizer {
    lm_state: TransformerState,
    text: semantic_voice_core::stt::Recognizer,
}

impl SttStream<'_> {
    /// Feeds samples at [`Stt::sample_rate`]; returns what was recognized meanwhile.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<SttEvent>> {
        let frame_size = self.stt.encoder.frame_size();
        let mut events = Vec::new();
        let mut samples = samples;
        if !self.pending.is_empty() {
            let take = (frame_size - self.pending.len()).min(samples.len());
            self.pending.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.pending.len() == frame_size {
                let frame = std::mem::take(&mut self.pending);
                self.process(&frame, &mut events)?;
                self.pending = frame;
                self.pending.clear();
            }
        }
        let whole = samples.len() / frame_size * frame_size;
        self.process(&samples[..whole], &mut events)?;
        self.pending.extend_from_slice(&samples[whole..]);
        Ok(events)
    }

    /// Brings out the last words without waiting for more audio: feeds the model silence
    /// for its delay, as if the speaker paused, and returns what it recognizes. For the end of
    /// a turn (see [`TurnDetector`]), where the voice activity reacts to the audio while the
    /// text lags behind it: the last words would otherwise come only with the next audio,
    /// or after the delay in real time.
    ///
    /// The stream goes on afterwards. Timestamps leave out the inserted silence, and the
    /// voice activity during it is dropped.
    pub fn flush(&mut self) -> Result<Vec<SttEvent>> {
        let stt = self.stt;
        let frame_size = stt.encoder.frame_size();
        let end = self.audio_time();
        let delay_frames = (stt.config.stt_config.audio_delay_seconds * FRAME_RATE).ceil() as usize;
        let mut padding = delay_frames * frame_size;
        if !self.pending.is_empty() {
            padding += frame_size - self.pending.len();
        }
        let mut events = self.push(&vec![0.0; padding])?;
        events.retain(|event| !matches!(event, SttEvent::VoiceActivity { .. }));
        self.recognizer.text.flush(
            &stt.tokenizer,
            end,
            padding as f64 / stt.sample_rate() as f64,
            &mut events,
        );
        self.inserted += padding;
        Ok(events)
    }

    /// Ends the stream: [flushes](Self::flush) the last words out.
    pub fn finish(mut self) -> Result<Vec<SttEvent>> {
        self.flush()
    }

    /// Seconds of audio pushed so far by the caller.
    fn audio_time(&self) -> f64 {
        let stt = self.stt;
        let samples = self.recognizer.text.steps() * stt.encoder.frame_size() + self.pending.len();
        (samples - self.inserted) as f64 / stt.sample_rate() as f64
    }

    /// Runs whole frames through the model, encoding the next batch of frames while the
    /// language model goes through the current one.
    fn process(&mut self, frames: &[f32], events: &mut Vec<SttEvent>) -> Result<()> {
        let stt = self.stt;
        let (encoder_state, recognizer) = (&mut self.encoder_state, &mut self.recognizer);
        let mut batches = frames.chunks(ENCODER_BATCH_FRAMES * stt.encoder.frame_size());
        let mut codes = batches
            .next()
            .map(|batch| stt.encode_frames(batch, encoder_state))
            .transpose()?;
        while let Some(current) = codes.take() {
            let next = batches.next();
            let (stepped, next_codes) = rayon::join(
                || {
                    current
                        .iter()
                        .try_for_each(|codes| recognizer.step(stt, codes, events))
                },
                || {
                    next.map(|batch| stt.encode_frames(batch, encoder_state))
                        .transpose()
                },
            );
            stepped?;
            codes = next_codes?;
        }
        Ok(())
    }
}

impl Stt {
    /// The audio codes of each frame of `samples`, a whole number of frames.
    fn encode_frames(
        &self,
        samples: &[f32],
        state: &mut MimiEncoderState,
    ) -> Result<Vec<Vec<u32>>> {
        let pcm = kernels::from_vec(samples.to_vec(), [1, 1, samples.len()], &self.device);
        let latents = self.encoder.encode_step(pcm, state)?;
        Ok(self.quantizer.encode(latents))
    }
}

impl Recognizer {
    fn step(&mut self, stt: &Stt, codes: &[u32], events: &mut Vec<SttEvent>) -> Result<()> {
        let (text_token, audio_tokens) = self.text.inputs(codes);
        let prediction = stt.lm.step(text_token, &audio_tokens, &mut self.lm_state);
        self.text.observe(prediction, &stt.tokenizer, events);
        Ok(())
    }
}

impl Stt {
    /// Seconds per frame of the encoder (frame by frame, and in batches of 16), of the
    /// quantizer, and per step of the language model (for the evaluation, not API).
    #[doc(hidden)]
    pub fn profile(&self, frames: usize) -> Result<[f64; 4]> {
        let frame = self.encoder.frame_size();
        let samples: Vec<f32> = (0..frame * (frames + 16))
            .map(|i| (i as f32 * 0.01).sin() * 0.1)
            .collect();
        let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
            let started = std::time::Instant::now();
            f()?;
            Ok(started.elapsed().as_secs_f64())
        };
        let mut state = self.encoder.init_state();
        // Warm-up, then frame by frame.
        self.encode_frames(&samples[..frame], &mut state)?;
        let single = time(&mut || {
            for f in 0..frames {
                let pcm = kernels::from_vec(
                    samples[f * frame..(f + 1) * frame].to_vec(),
                    [1, 1, frame],
                    &self.device,
                );
                let latents = self.encoder.encode_step(pcm, &mut state)?;
                kernels::host(latents);
            }
            Ok(())
        })? / frames as f64;
        let batch = time(&mut || {
            let pcm = kernels::from_vec(
                samples[..16 * frame].to_vec(),
                [1, 1, 16 * frame],
                &self.device,
            );
            kernels::host(self.encoder.encode_step(pcm, &mut state)?);
            Ok(())
        })? / 16.0;
        let pcm = kernels::from_vec(samples[..frame].to_vec(), [1, 1, frame], &self.device);
        let latents = self.encoder.encode_step(pcm, &mut state)?;
        let codes = self.quantizer.encode(latents.clone());
        let quantize = time(&mut || {
            for _ in 0..frames {
                self.quantizer.encode(latents.clone());
            }
            Ok(())
        })? / frames as f64;
        let mut lm_state = self.lm.init_state();
        self.lm.step(0, &codes[0], &mut lm_state);
        let lm = time(&mut || {
            for _ in 0..frames {
                self.lm.step(3, &codes[0], &mut lm_state);
            }
            Ok(())
        })? / frames as f64;
        Ok([single, batch, quantize, lm])
    }
}
