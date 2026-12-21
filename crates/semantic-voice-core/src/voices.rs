//! The predefined voices of the built-in Pocket TTS models, and the preparation of voice
//! prompts.

use std::fmt;

use crate::Audio;

/// Perceived vocal gender of a predefined voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceGender {
    Female,
    Male,
}

impl fmt::Display for VoiceGender {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Female => f.write_str("Female"),
            Self::Male => f.write_str("Male"),
        }
    }
}

/// Metadata for a predefined voice of the built-in Pocket TTS models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredefinedVoice {
    /// Voice identifier accepted by `Tts::voice` and `--voice`.
    pub id: &'static str,
    /// Human-readable display name.
    pub name: &'static str,
    /// ISO 639-1 language code of the reference recording (e.g. `"en"`, `"fr"`).
    pub language: &'static str,
    /// Perceived vocal gender.
    pub gender: VoiceGender,
    /// Accent and vocal qualities (pitch, timbre, pacing, delivery).
    pub style: &'static str,
}

impl PredefinedVoice {
    /// Looks up a predefined voice by [`Self::id`].
    pub fn find(id: &str) -> Option<&'static Self> {
        PREDEFINED_VOICES.iter().find(|v| v.id == id)
    }

    /// Full human-readable description including gender and vocal character.
    pub fn description(&self) -> String {
        format!("{}, {}", self.gender, self.style)
    }
}

/// The voices published by Kyutai, as precomputed states for each built-in model.
pub const PREDEFINED_VOICES: &[PredefinedVoice] = &[
    PredefinedVoice {
        id: "alba",
        name: "Alba",
        language: "en",
        gender: VoiceGender::Male,
        style: "English. Casual, relaxed medium-low voice with expressive pitch range.",
    },
    PredefinedVoice {
        id: "anna",
        name: "Anna",
        language: "en",
        gender: VoiceGender::Female,
        style: "Southern British English. Young, clear conversational voice with natural medium-high pitch.",
    },
    PredefinedVoice {
        id: "azelma",
        name: "Azelma",
        language: "en",
        gender: VoiceGender::Female,
        style: "Canadian English. Bright, higher-pitched voice with an articulate reading delivery.",
    },
    PredefinedVoice {
        id: "bill_boerst",
        name: "Bill Boerst",
        language: "en",
        gender: VoiceGender::Male,
        style: "American English. Warm, steady narrator voice with a measured audiobook cadence.",
    },
    PredefinedVoice {
        id: "caro_davy",
        name: "Caro Davy",
        language: "en",
        gender: VoiceGender::Female,
        style: "British English. Poised, lower-register narrator voice with a calm audiobook delivery.",
    },
    PredefinedVoice {
        id: "charles",
        name: "Charles",
        language: "en",
        gender: VoiceGender::Male,
        style: "Southern British English. Very deep, resonant low-pitched voice with relaxed conversational pacing.",
    },
    PredefinedVoice {
        id: "cosette",
        name: "Cosette",
        language: "en",
        gender: VoiceGender::Female,
        style: "American English. Expressive, medium-high voice with dynamic conversational inflection.",
    },
    PredefinedVoice {
        id: "eponine",
        name: "Eponine",
        language: "en",
        gender: VoiceGender::Female,
        style: "Scottish English. Warm, medium-low voice with a clear, articulate reading style.",
    },
    PredefinedVoice {
        id: "eve",
        name: "Eve",
        language: "en",
        gender: VoiceGender::Female,
        style: "American English. Clear, balanced medium-pitched voice with an easy conversational tone.",
    },
    PredefinedVoice {
        id: "fantine",
        name: "Fantine",
        language: "en",
        gender: VoiceGender::Female,
        style: "Northern British English. Clear, gentle medium-high voice with a smooth reading delivery.",
    },
    PredefinedVoice {
        id: "george",
        name: "George",
        language: "en",
        gender: VoiceGender::Male,
        style: "British English. Steady, warm medium-low voice with even conversational pacing.",
    },
    PredefinedVoice {
        id: "jane",
        name: "Jane",
        language: "en",
        gender: VoiceGender::Female,
        style: "British English. Bright, lively voice with clear articulation and natural conversational flow.",
    },
    PredefinedVoice {
        id: "javert",
        name: "Javert",
        language: "en",
        gender: VoiceGender::Male,
        style: "English. Very deep, low bass-baritone voice with calm, deliberate delivery.",
    },
    PredefinedVoice {
        id: "jean",
        name: "Jean",
        language: "en",
        gender: VoiceGender::Male,
        style: "American English. Deep, steady and understated voice with a calm, even conversational cadence.",
    },
    PredefinedVoice {
        id: "marius",
        name: "Marius",
        language: "en",
        gender: VoiceGender::Male,
        style: "English. Youthful, medium-high voice with energetic, expressive pitch variation.",
    },
    PredefinedVoice {
        id: "mary",
        name: "Mary",
        language: "en",
        gender: VoiceGender::Female,
        style: "English. Warm, natural conversational voice with expressive inflection.",
    },
    PredefinedVoice {
        id: "michael",
        name: "Michael",
        language: "en",
        gender: VoiceGender::Male,
        style: "American English. Deep, grounded voice with a relaxed conversational tone.",
    },
    PredefinedVoice {
        id: "paul",
        name: "Paul",
        language: "en",
        gender: VoiceGender::Male,
        style: "British English. Smooth, composed medium-low voice with steady conversational pacing.",
    },
    PredefinedVoice {
        id: "peter_yearsley",
        name: "Peter Yearsley",
        language: "en",
        gender: VoiceGender::Male,
        style: "Southern British English. Deep, resonant narrator voice with a classic literary reading style.",
    },
    PredefinedVoice {
        id: "stuart_bell",
        name: "Stuart Bell",
        language: "en",
        gender: VoiceGender::Male,
        style: "Southern British English. Clear, expressive narrator voice with lively storytelling range.",
    },
    PredefinedVoice {
        id: "vera",
        name: "Vera",
        language: "en",
        gender: VoiceGender::Female,
        style: "Southern British English. Smooth, composed voice with a steady conversational cadence.",
    },
    PredefinedVoice {
        id: "giovanni",
        name: "Giovanni",
        language: "it",
        gender: VoiceGender::Male,
        style: "Italian. Clear, natural conversational Italian voice.",
    },
    PredefinedVoice {
        id: "lola",
        name: "Lola",
        language: "es",
        gender: VoiceGender::Female,
        style: "Spanish. Bright, natural conversational Spanish voice.",
    },
    PredefinedVoice {
        id: "juergen",
        name: "Juergen",
        language: "de",
        gender: VoiceGender::Male,
        style: "German. Steady, clear conversational German voice.",
    },
    PredefinedVoice {
        id: "rafael",
        name: "Rafael",
        language: "pt",
        gender: VoiceGender::Male,
        style: "Brazilian Portuguese. Warm, natural conversational Brazilian Portuguese voice.",
    },
    PredefinedVoice {
        id: "daan",
        name: "Daan",
        language: "nl",
        gender: VoiceGender::Male,
        style: "Dutch. Deep, calm Dutch voice with a steady, natural delivery.",
    },
    PredefinedVoice {
        id: "estelle",
        name: "Estelle",
        language: "fr",
        gender: VoiceGender::Female,
        style: "French. Bright, expressive French voice with lively, natural conversational flow.",
    },
];

/// Repository and revision of the precomputed voice states.
pub const VOICES_REPO: &str = "kyutai/pocket-tts-without-voice-cloning";
pub const VOICES_REVISION: &str = "a7056f505a4a8ca72d8b5fb1440071d6f1a35739";

/// The voice used by default for a built-in model.
pub fn default_voice_for(model: &str) -> &'static str {
    [
        ("italian", "giovanni"),
        ("spanish", "lola"),
        ("german", "juergen"),
        ("portuguese", "rafael"),
        ("french", "estelle"),
        ("dutch", "daan"),
    ]
    .into_iter()
    .find(|(language, _)| model.contains(language))
    .map_or("alba", |(_, voice)| voice)
}

/// Ends a voice prompt on exactly `PAUSE` of silence.
///
/// A prompt that stops on speech makes the model continue that utterance, and one that ends
/// on a long silence delays the onset. The trailing silence (20 ms frames 35 dB below the
/// loudest one) is cut, the last 20 ms faded out, and 80 ms of silence appended.
pub fn end_on_pause(audio: &Audio) -> Audio {
    const PAUSE_SECS: f64 = 0.08;
    const FADE_SECS: f64 = 0.02;
    const FLOOR_DB: f32 = 35.0;

    let rate = audio.sample_rate();
    let samples = audio.samples();
    let frame = ((0.02 * rate as f64) as usize).max(1);
    if samples.len() < frame {
        return audio.clone();
    }
    let db: Vec<f32> = samples
        .chunks_exact(frame)
        .map(|f| {
            let rms = (f.iter().map(|x| x * x).sum::<f32>() / frame as f32).sqrt();
            20.0 * (rms + 1e-12).log10()
        })
        .collect();
    let loudest = db.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let last_loud = db
        .iter()
        .rposition(|&d| d > loudest - FLOOR_DB)
        .unwrap_or(0);
    let end = (last_loud + 1) * frame;

    let mut out = samples[..end].to_vec();
    let fade = ((FADE_SECS * rate as f64) as usize).min(end);
    for (i, sample) in out[end - fade..].iter_mut().enumerate() {
        *sample *= 1.0 - i as f32 / (fade.max(2) - 1) as f32;
    }
    out.resize(end + (PAUSE_SECS * rate as f64) as usize, 0.0);
    Audio::new(out, rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_on_pause_trims_trailing_silence() {
        let rate = 1000;
        let mut samples = vec![0.5f32; 100];
        samples.extend(vec![0.0; 500]);
        let out = end_on_pause(&Audio::new(samples, rate));
        assert_eq!(out.len(), 100 + 80);
        assert_eq!(out.samples()[0], 0.5);
        assert_eq!(out.samples()[99], 0.0);
        assert!(out.samples()[100..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn predefined_voices_are_unique_complete_and_cover_defaults() {
        let mut seen = std::collections::HashSet::new();
        for voice in PREDEFINED_VOICES {
            assert!(seen.insert(voice.id), "duplicate voice id: {}", voice.id);
            assert!(!voice.name.is_empty());
            assert!(!voice.language.is_empty());
            assert!(!voice.style.is_empty());
            assert!(!voice.description().is_empty());
            assert_eq!(PredefinedVoice::find(voice.id), Some(voice));
        }
        assert_eq!(PredefinedVoice::find("unknown_voice"), None);

        for model in crate::tts_config::builtin_models() {
            let default = default_voice_for(model);
            assert!(
                PredefinedVoice::find(default).is_some(),
                "default voice {default:?} for model {model:?} is not predefined"
            );
        }
    }
}
