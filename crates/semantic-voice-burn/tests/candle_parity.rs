//! The burn implementation against the candle one, on real models (downloaded on first run):
//! `cargo test --release -p semantic-voice-burn --test candle_parity -- --ignored`.

use semantic_voice_burn as burn_impl;
use semantic_voice_local as candle_impl;

/// The burn device: `BURN_DEVICE=vulkan` (with the `vulkan` feature) for the integrated GPU.
fn burn_device() -> burn_impl::Device {
    #[cfg(feature = "vulkan")]
    if std::env::var("BURN_DEVICE").as_deref() == Ok("vulkan") {
        let (device, info) = burn_impl::gpu::vulkan_integrated().unwrap();
        println!("burn on {info:?}");
        return device;
    }
    burn_impl::default_device()
}

const TEXT: &str = "The quick brown fox jumps over the lazy dog. It was not amused.";

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn tts_pair(model: &str, quantize: bool, temperature: f32, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let candle = candle_impl::tts::Tts::builder()
        .model(model)
        .quantize(quantize)
        .build()
        .unwrap();
    let voice = candle.voice("alba").unwrap();
    let mut options = candle.default_options();
    options.temperature = temperature;
    options.seed = Some(seed);
    let a = candle.synthesize_with(TEXT, &voice, &options).unwrap();

    let burn = burn_impl::tts::Tts::builder()
        .model(model)
        .quantize(quantize)
        .device(burn_device())
        .build()
        .unwrap();
    let voice = burn.voice("alba").unwrap();
    let mut options = burn.default_options();
    options.temperature = temperature;
    options.seed = Some(seed);
    let b = burn.synthesize_with(TEXT, &voice, &options).unwrap();
    (a.into_samples(), b.into_samples())
}

fn check_tts(model: &str, quantize: bool, temperature: f32, tolerance: f32) {
    let (a, b) = tts_pair(model, quantize, temperature, 42);
    let diff = max_diff(&a, &b);
    println!(
        "{model} q={quantize} T={temperature}: {} vs {} samples, max diff {diff}",
        a.len(),
        b.len()
    );
    assert_eq!(a.len(), b.len(), "lengths differ");
    assert!(diff < tolerance, "max diff {diff}");
}

#[test]
#[ignore = "downloads models"]
fn tts_english_greedy() {
    check_tts("english", false, 0.0, 1e-2);
}

/// Same seed, same noise: the sampled latents follow the same trajectory. On a GPU the
/// matmul kernels (chosen by autotune) round differently, which sampling amplifies: same
/// length, looser bound.
#[test]
#[ignore = "downloads models"]
fn tts_english_seeded() {
    let gpu = std::env::var("BURN_DEVICE").is_ok_and(|d| d == "vulkan");
    check_tts("english", false, 0.3, if gpu { 3e-2 } else { 1e-2 });
}

#[test]
#[ignore = "downloads models"]
fn tts_english_2m_seeded() {
    check_tts("english_2m_2026-10", false, 0.3, 1e-2);
}

/// 8-bit weights: burn's per-block Q8S and candle's Q8_0 round the same way, up to the scales'
/// f16 rounding; trajectories stay close but are not bit-equal.
#[test]
#[ignore = "downloads models"]
fn tts_english_quantized_greedy() {
    let (a, b) = tts_pair("english", true, 0.0, 42);
    let diff = max_diff(&a, &b);
    println!(
        "english q8 greedy: {} vs {} samples, max diff {diff}",
        a.len(),
        b.len()
    );
    assert!(
        (a.len() as i64 - b.len() as i64).abs() <= 3 * 1920,
        "lengths differ a lot"
    );
    // Both say the text.
    let stt = candle_impl::stt::Stt::load(candle_impl::stt::SttModel::EnFr1b).unwrap();
    let normalize = |s: &str| {
        s.to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric() || c.is_whitespace())
            .collect::<String>()
    };
    for (name, samples) in [("candle", a), ("burn", b)] {
        let text = stt
            .transcribe(&candle_impl::Audio::new(samples, 24_000))
            .unwrap()
            .text;
        println!("{name} q8 says: {text}");
        assert_eq!(normalize(&text), normalize(TEXT), "{name}");
    }
}

fn stt_pair(model: candle_impl::stt::SttModel, quantize: bool) {
    let tts = candle_impl::tts::Tts::load("english").unwrap();
    let voice = tts.default_voice().unwrap();
    let mut options = tts.default_options();
    options.temperature = 0.0;
    let speech = tts.synthesize_with(TEXT, &voice, &options).unwrap();

    let candle = candle_impl::stt::Stt::builder()
        .model(model)
        .quantize(quantize)
        .build()
        .unwrap();
    let mut s = candle.stream().unwrap();
    let mut a = s.push(speech.samples()).unwrap();
    a.extend(s.finish().unwrap());

    let model = match model {
        candle_impl::stt::SttModel::EnFr1b => burn_impl::stt::SttModel::EnFr1b,
        candle_impl::stt::SttModel::En2b6 => burn_impl::stt::SttModel::En2b6,
    };
    let burn = burn_impl::stt::Stt::builder()
        .model(model)
        .quantize(quantize)
        .device(burn_device())
        .build()
        .unwrap();
    let mut s = burn.stream().unwrap();
    let mut b = s.push(speech.samples()).unwrap();
    b.extend(s.finish().unwrap());

    let ta = candle_impl::stt::Transcript::from_events(&a);
    let tb = burn_impl::stt::Transcript::from_events(&b);
    println!("candle: {}\nburn:   {}", ta.text, tb.text);
    assert_eq!(ta, tb);
    // Voice activity within float tolerance.
    use semantic_voice_core::stt::SttEvent;
    let vad = |e: &[SttEvent]| -> Vec<f32> {
        e.iter()
            .filter_map(|e| match e {
                SttEvent::VoiceActivity {
                    pause_probabilities,
                    ..
                } => Some(pause_probabilities.clone()),
                _ => None,
            })
            .flatten()
            .collect()
    };
    let (va, vb) = (vad(&a), vad(&b));
    assert_eq!(va.len(), vb.len());
    let diff = max_diff(&va, &vb);
    println!("voice activity max diff {diff}");
    assert!(diff < if quantize { 0.05 } else { 1e-3 });
}

#[test]
#[ignore = "downloads models"]
fn stt_1b_f32() {
    stt_pair(candle_impl::stt::SttModel::EnFr1b, false);
}

#[test]
#[ignore = "downloads models"]
fn stt_1b_q8() {
    stt_pair(candle_impl::stt::SttModel::EnFr1b, true);
}

#[test]
#[ignore = "downloads models"]
fn stt_2b6_q8() {
    stt_pair(candle_impl::stt::SttModel::En2b6, true);
}
