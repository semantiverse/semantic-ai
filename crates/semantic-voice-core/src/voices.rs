//! The predefined voices of the built-in Pocket TTS models, and the preparation of voice
//! prompts.

use crate::Audio;

/// The voices published by Kyutai, as precomputed states for each built-in model.
pub const PREDEFINED_VOICES: &[&str] = &[
    "alba",
    "anna",
    "azelma",
    "bill_boerst",
    "caro_davy",
    "charles",
    "cosette",
    "eponine",
    "eve",
    "fantine",
    "george",
    "jane",
    "javert",
    "jean",
    "marius",
    "mary",
    "michael",
    "paul",
    "peter_yearsley",
    "stuart_bell",
    "vera",
    "giovanni",
    "lola",
    "juergen",
    "rafael",
    "daan",
    "estelle",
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
}
