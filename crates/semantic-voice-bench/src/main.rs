//! Benchmarks candle (`semantic-voice-local`) against burn (`semantic-voice-burn`) on the same
//! inputs. Each configuration runs in a child process with `RAYON_NUM_THREADS` set, so that
//! CPU time and peak RSS are its own. Reports medians over the repeats, after a warm-up:
//!
//! - load: wall and CPU seconds to load the model;
//! - CPU-s per audio-s in steady state (user + sys over all threads), the efficiency metric;
//! - RTF: wall seconds per audio second (lower is faster);
//! - peak RSS of the process.
//!
//! ```sh
//! cargo run --release -p semantic-voice-bench -- --tasks tts,tts-q8,stt-1b --threads 1,2,4
//! ```
//!
//! The machine should be idle: the harness refuses to start when the 1-minute load average is
//! above `--max-load` (pass `--max-load 1000` to override).

use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;

#[derive(Parser, Debug, Clone)]
struct Args {
    /// Comma-separated tasks: tts, tts-q8, stt-1b, stt-1b-f32, stt-2.6b; the STT ones with
    /// `-stream` push the audio frame by frame (80 ms) instead of all at once.
    #[arg(long, default_value = "tts,tts-q8,stt-1b")]
    tasks: String,
    /// Comma-separated implementations: candle, burn (flex CPU), burn-gpu (Vulkan, with the
    /// `vulkan` feature).
    #[arg(long, default_value = "candle,burn")]
    impls: String,
    /// Comma-separated thread counts.
    #[arg(long, default_value = "1,2,4")]
    threads: String,
    /// Measured runs per configuration, after one warm-up run.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// TTS model.
    #[arg(long, default_value = "english")]
    tts_model: String,
    /// Speech to transcribe; synthesized with candle TTS (temperature 0) when omitted.
    #[arg(long)]
    audio: Option<PathBuf>,
    /// Refuse to run when the 1-minute load average exceeds this.
    #[arg(long, default_value_t = 1.5)]
    max_load: f64,
    /// Internal: run one configuration and print its measurements as JSON.
    #[arg(long, hide = true)]
    child: Option<String>,
    #[arg(long, hide = true)]
    child_impl: Option<String>,
}

const TEXT: &str = "The quick brown fox jumps over the lazy dog. It was not amused, and it said \
    so loudly, twice, before running off into the woods. Nobody knows where it went, but the \
    dog is still lying there, as lazy as ever.";

fn cpu_seconds() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `u` is a valid out pointer.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
    t(u.ru_utime) + t(u.ru_stime)
}

fn peak_rss_mb() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `u` is a valid out pointer.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    // Kilobytes on Linux and Android.
    u.ru_maxrss as f64 / 1024.0
}

fn load_average() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
        .unwrap_or(0.0)
}

/// Wall and CPU seconds of `f`.
fn measure<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, f64, f64)> {
    let (w, c) = (Instant::now(), cpu_seconds());
    let out = f()?;
    Ok((out, w.elapsed().as_secs_f64(), cpu_seconds() - c))
}

/// One configuration: a loader returning a runner, which returns seconds of audio per run.
type Runner = Box<dyn FnMut() -> Result<f64>>;

/// The burn device of an implementation name: `burn` (flex CPU) or `burn-gpu` (Vulkan).
fn burn_device(imp: &str) -> Result<semantic_voice_burn::Device> {
    match imp {
        "burn" => Ok(semantic_voice_burn::default_device()),
        #[cfg(feature = "vulkan")]
        "burn-gpu" => {
            let (device, info) = semantic_voice_burn::gpu::vulkan_integrated()?;
            eprintln!("GPU: {} ({} {})", info.name, info.driver, info.driver_info);
            Ok(device)
        }
        _ => bail!("unknown implementation {imp} (burn-gpu needs the vulkan feature)"),
    }
}

/// Samples of audio pushed at once in the streaming STT tasks: one 80 ms frame.
const STREAM_CHUNK: usize = 1920;

fn runner(task: &str, imp: &str, args: &Args) -> Result<Runner> {
    let model = args.tts_model.clone();
    if task == "tts" || task == "tts-q8" {
        let quantize = task == "tts-q8";
        return Ok(if imp == "candle" {
            let tts = semantic_voice_local::tts::Tts::builder()
                .model(model)
                .quantize(quantize)
                .build()?;
            let voice = tts.default_voice()?;
            let mut options = tts.default_options();
            options.seed = Some(42);
            Box::new(move || {
                Ok(tts
                    .synthesize_with(TEXT, &voice, &options)?
                    .duration()
                    .as_secs_f64())
            })
        } else {
            let tts = semantic_voice_burn::tts::Tts::builder()
                .model(model)
                .quantize(quantize)
                .device(burn_device(imp)?)
                .build()?;
            let voice = tts.default_voice()?;
            let mut options = tts.default_options();
            options.seed = Some(42);
            Box::new(move || {
                Ok(tts
                    .synthesize_with(TEXT, &voice, &options)?
                    .duration()
                    .as_secs_f64())
            })
        });
    }
    let Some(stt) = task.strip_prefix("stt-") else {
        bail!("unknown task {task}");
    };
    // `stt-1b`, `stt-1b-f32`, `stt-2.6b`, each optionally `-stream` (pushed frame by frame).
    let (stt, stream) = match stt.strip_suffix("-stream") {
        Some(s) => (s, true),
        None => (stt, false),
    };
    let quantize = !stt.ends_with("-f32");
    let big = stt.starts_with("2.6b");
    let audio = speech(args)?;
    let duration = audio.duration().as_secs_f64();
    macro_rules! stt_runner {
        ($stt:expr) => {{
            let stt = $stt;
            Box::new(move || {
                if stream {
                    let mut s = stt.stream()?;
                    for chunk in audio.samples().chunks(STREAM_CHUNK) {
                        s.push(chunk)?;
                    }
                    s.finish()?;
                } else {
                    stt.transcribe(&audio)?;
                }
                Ok(duration)
            })
        }};
    }
    Ok(if imp == "candle" {
        use semantic_voice_local::stt::{Stt, SttModel};
        let model = if big {
            SttModel::En2b6
        } else {
            SttModel::EnFr1b
        };
        stt_runner!(Stt::builder().model(model).quantize(quantize).build()?)
    } else {
        use semantic_voice_burn::stt::{Stt, SttModel};
        let model = if big {
            SttModel::En2b6
        } else {
            SttModel::EnFr1b
        };
        stt_runner!(
            Stt::builder()
                .model(model)
                .quantize(quantize)
                .device(burn_device(imp)?)
                .build()?
        )
    })
}

/// Average package power (W, the APU's PPT: CPU and GPU) and GPU busy percentage, sampled
/// every 20 ms while `f` runs, from the amdgpu sysfs files (absent elsewhere: NaN).
fn sample_power<T>(f: impl FnOnce() -> T) -> (T, f64, f64) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let dev = "/sys/class/drm/card1/device";
    let hwmon = std::fs::read_dir(format!("{dev}/hwmon"))
        .ok()
        .and_then(|mut d| d.next())
        .and_then(|e| e.ok())
        .map(|e| e.path().join("power1_input"));
    let busy = PathBuf::from(format!("{dev}/gpu_busy_percent"));
    let read = |p: &std::path::Path| -> Option<f64> {
        std::fs::read_to_string(p).ok()?.trim().parse().ok()
    };
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let sampler = scope.spawn(|| {
            let (mut power, mut gpu, mut n) = (0.0, 0.0, 0usize);
            while !stop.load(Ordering::Relaxed) {
                if let (Some(p), Some(g)) = (hwmon.as_deref().and_then(read), read(&busy)) {
                    power += p / 1e6;
                    gpu += g;
                    n += 1;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            if n == 0 {
                (f64::NAN, f64::NAN)
            } else {
                (power / n as f64, gpu / n as f64)
            }
        });
        let out = f();
        stop.store(true, Ordering::Relaxed);
        let (power, gpu) = sampler.join().expect("sampler");
        (out, power, gpu)
    })
}

/// The STT input: `--audio`, or the benchmark text spoken by candle TTS, cached.
fn speech(args: &Args) -> Result<semantic_voice_core::Audio> {
    if let Some(path) = &args.audio {
        return Ok(semantic_voice_core::Audio::load(path)?.resampled(24_000));
    }
    let path = std::env::temp_dir().join("semantic-voice-bench-speech.wav");
    if !path.exists() {
        let tts = semantic_voice_local::tts::Tts::load("english")?;
        let voice = tts.default_voice()?;
        let mut options = tts.default_options();
        options.temperature = 0.0;
        tts.synthesize_with(TEXT, &voice, &options)?
            .write_wav(&path)?;
    }
    Ok(semantic_voice_core::Audio::load(&path)?.resampled(24_000))
}

fn child(task: &str, imp: &str, args: &Args) -> Result<()> {
    // Inputs first, so that their cost is not counted as loading.
    if task.starts_with("stt") {
        speech(args)?;
    }
    let (mut run, load_wall, load_cpu) = measure(|| runner(task, imp, args))?;
    let rss_after_load = peak_rss_mb();
    run()?; // warm-up
    let mut runs = Vec::new();
    for _ in 0..args.repeats {
        let (measured, power, gpu) = sample_power(|| measure(&mut run));
        let (audio, wall, cpu) = measured?;
        runs.push(serde_json::json!({
            "audio": audio, "wall": wall, "cpu": cpu, "power": power, "gpu": gpu,
        }));
    }
    let out = serde_json::json!({
        "load_wall": load_wall,
        "load_cpu": load_cpu,
        "rss_after_load_mb": rss_after_load,
        "peak_rss_mb": peak_rss_mb(),
        "runs": runs,
    });
    println!("{out}");
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.tasks == "micro-gpu" {
        for imp in args.impls.split(',') {
            let device = burn_device(imp)?;
            let (wall, cpu) = semantic_voice_burn::micro::wait_cost(&device);
            println!(
                "| {imp} | waiting for 100 queued 1024² matmuls: {wall:.3} s wall, {cpu:.3} s CPU |"
            );
            let (op, op_cpu, sync) = semantic_voice_burn::micro::op_overhead(&device, 500);
            println!(
                "| {imp} | element-wise op in a chain: {op:.1} µs wall, {op_cpu:.1} µs CPU; op + readback: {sync:.0} µs |"
            );
            for (name, wall, cpu) in
                semantic_voice_burn::micro::one_row_products_on(&device, 8192, 2048, 30)
            {
                println!("| {imp} | {name} | {wall:.0} | {cpu:.0} |");
            }
        }
        return Ok(());
    }
    if args.tasks == "profile" {
        for imp in args.impls.split(',') {
            let device = burn_device(imp)?;
            let tts = semantic_voice_burn::tts::Tts::builder()
                .model(args.tts_model.clone())
                .device(device.clone())
                .build()?;
            let voice = tts.default_voice()?;
            tts.profile(&voice, 30)?; // autotune
            let (lm, dec) = tts.profile(&voice, 30)?;
            println!(
                "{imp}: tts flow LM step {:.2} ms, decoder step {:.2} ms",
                lm * 1e3,
                dec * 1e3
            );
            drop(tts);
            for (name, model) in [("1b", semantic_voice_burn::stt::SttModel::EnFr1b)] {
                let stt = semantic_voice_burn::stt::Stt::builder()
                    .model(model)
                    .device(device.clone())
                    .build()?;
                stt.profile(20)?; // autotune
                let [single, batch, quantize, lm] = stt.profile(20)?;
                println!(
                    "{imp}: stt-{name} encoder {:.2} ms/frame alone, {:.2} ms/frame in 16s, quantizer {:.2} ms, LM step {:.2} ms",
                    single * 1e3,
                    batch * 1e3,
                    quantize * 1e3,
                    lm * 1e3
                );
            }
        }
        return Ok(());
    }
    if args.tasks == "micro" {
        for threads in args.threads.split(',') {
            let pool = rayon_pool(threads.parse()?);
            let rows =
                pool.install(|| semantic_voice_burn::micro::one_row_products(8192, 2048, 50));
            for (name, wall, cpu) in rows {
                println!("| {threads} | {name} | {wall:.0} | {cpu:.0} |");
            }
        }
        return Ok(());
    }
    if let (Some(task), Some(imp)) = (&args.child, &args.child_impl) {
        return child(task, imp, &args);
    }
    let load = load_average();
    if load > args.max_load {
        bail!(
            "load average {load:.1} > {}: the machine is busy, numbers would be noise",
            args.max_load
        );
    }
    let exe = std::env::current_exe()?;
    println!(
        "| task | impl | threads | CPU-s / audio-s | RTF (wall) | load wall s | load CPU s | peak RSS MB | package W | J / audio-s | GPU busy % | audio s |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for task in args.tasks.split(',') {
        for threads in args.threads.split(',') {
            for imp in args.impls.split(',') {
                // Let the load of the previous configuration decay (the 1-minute average lags).
                let waited = Instant::now();
                while load_average() > args.max_load {
                    if waited.elapsed().as_secs() > 600 {
                        bail!(
                            "load average stays at {:.1}: the machine is busy",
                            load_average()
                        );
                    }
                    std::thread::sleep(std::time::Duration::from_secs(5));
                }
                // `SV_LAUNCHER`: a command to run the children under (e.g. another dynamic
                // loader), whitespace-separated.
                let launcher: Vec<String> = std::env::var("SV_LAUNCHER")
                    .map(|l| l.split_whitespace().map(str::to_string).collect())
                    .unwrap_or_default();
                let mut cmd = match launcher.split_first() {
                    Some((first, rest)) => {
                        let mut c = Command::new(first);
                        c.args(rest).arg(&exe);
                        c
                    }
                    None => Command::new(&exe),
                };
                cmd.env("RAYON_NUM_THREADS", threads)
                    .args(["--child", task, "--child-impl", imp])
                    .args(["--repeats", &args.repeats.to_string()])
                    .args(["--tts-model", &args.tts_model]);
                if let Some(audio) = &args.audio {
                    cmd.arg("--audio").arg(audio);
                }
                let out = cmd.output().context("running a configuration")?;
                if !out.status.success() {
                    println!(
                        "| {task} | {imp} | {threads} | failed: {} |",
                        String::from_utf8_lossy(&out.stderr)
                            .lines()
                            .last()
                            .unwrap_or("")
                    );
                    continue;
                }
                let v: serde_json::Value = serde_json::from_slice(
                    out.stdout
                        .split(|&b| b == b'\n')
                        .rfind(|l| !l.is_empty())
                        .unwrap_or(b"{}"),
                )?;
                let runs = v["runs"].as_array().cloned().unwrap_or_default();
                let field = |k: &str| -> Vec<f64> {
                    runs.iter()
                        .map(|r| {
                            r[k].as_f64().unwrap_or(f64::NAN) / r["audio"].as_f64().unwrap_or(1.0)
                        })
                        .collect()
                };
                let audio = median(
                    runs.iter()
                        .map(|r| r["audio"].as_f64().unwrap_or(0.0))
                        .collect(),
                );
                let raw = |k: &str| -> Vec<f64> {
                    runs.iter()
                        .map(|r| r[k].as_f64().unwrap_or(f64::NAN))
                        .collect()
                };
                let power = median(raw("power"));
                let energy = median(
                    runs.iter()
                        .map(|r| {
                            r["power"].as_f64().unwrap_or(f64::NAN)
                                * r["wall"].as_f64().unwrap_or(f64::NAN)
                                / r["audio"].as_f64().unwrap_or(1.0)
                        })
                        .collect(),
                );
                let gpu = median(raw("gpu"));
                println!(
                    "| {task} | {imp} | {threads} | {:.3} | {:.3} | {:.2} | {:.2} | {:.0} | {power:.1} | {energy:.2} | {gpu:.0} | {:.1} |",
                    median(field("cpu")),
                    median(field("wall")),
                    v["load_wall"].as_f64().unwrap_or(f64::NAN),
                    v["load_cpu"].as_f64().unwrap_or(f64::NAN),
                    v["peak_rss_mb"].as_f64().unwrap_or(f64::NAN),
                    audio,
                );
            }
        }
    }
    Ok(())
}

fn rayon_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}
