//! Times MOSS-Image's Qwen3.5 text encoder:
//!
//! ```sh
//! cargo run --release --features metal -p semantic-image-local --example moss_te_bench -- \
//!     TE.(gguf|safetensors) tokenizer.json [PROMPT...]
//! ```
//!
//! A safetensors file is converted first (once, into the conversion cache; the time is
//! printed). Then it loads the encoder, encodes each prompt (a few built-in ones by default)
//! twice, a prompt and its negative as one batch, and prints the load time, the token counts,
//! the encode times (with the part spent in the delta rule on the host, transfers included)
//! and the memory at the end.

use std::time::Instant;

use semantic_image_local::Device;
use semantic_image_local::convert::{ConvertOptions, resolve_text_encoder};
use semantic_image_local::moss::{MossTeOptions, MossTextEncoder};

const PROMPTS: [&str; 3] = [
    "a red fox in deep snow, golden hour",
    "A cinematic photograph of an elderly fisherman mending a net on a wooden pier at dawn. \
     Soft mist over the harbour, small boats with peeling blue paint, gulls on the posts. \
     Shot on 35mm film, shallow depth of field, warm highlights and teal shadows, fine grain. \
     The man wears a knitted cap and a weathered yellow raincoat; his hands are rough and \
     scarred, the rope coiled at his feet. In the background, a lighthouse and low hills.",
    "一张海报：标题为“夏日音乐节”，下方写着日期 2026年7月18日，背景是霓虹灯和人群。",
];
const NEGATIVE: &str = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: moss_te_bench TE.(gguf|safetensors) tokenizer.json [PROMPT...]");
        std::process::exit(2);
    }
    let prompts: Vec<&str> = match args.len() {
        2 => PROMPTS.to_vec(),
        _ => args[2..].iter().map(String::as_str).collect(),
    };
    let device = if cfg!(feature = "metal") {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };

    let t = Instant::now();
    let resolved = resolve_text_encoder(args[0].as_ref(), &ConvertOptions::default())?;
    if resolved.converted {
        println!(
            "converted in {:.2?} to {}",
            t.elapsed(),
            resolved.path().display()
        );
    }
    let opts = MossTeOptions {
        tokenizer: args[1].clone().into(),
        max_prompt_tokens: 4096,
    };
    let t = Instant::now();
    let enc = MossTextEncoder::load(resolved.path(), &opts, &device)?;
    device.synchronize()?;
    println!(
        "loaded in {:.2?} ({} layers)",
        t.elapsed(),
        enc.model().num_layers()
    );

    for prompt in &prompts {
        let tokens = enc.token_ids(prompt).len();
        let mut times = vec![];
        for _ in 0..2 {
            let t = Instant::now();
            let out = enc.encode_many(&[prompt])?;
            device.synchronize()?;
            times.push(t.elapsed().as_secs_f64());
            assert_eq!(out[0].context.dim(1)?, tokens);
        }
        println!(
            "{tokens:5} tokens: {:.3} s, {:.3} s (delta rule {:.3} s)  ({:.40}…)",
            times[0],
            times[1],
            enc.model().delta_rule_seconds(),
            prompt
        );
    }
    let t = Instant::now();
    let out = enc.encode_many(&[prompts[0], NEGATIVE])?;
    device.synchronize()?;
    println!(
        "batch of prompt ({}) + negative ({}): {:.3} s",
        out[0].context.dim(1)?,
        out[1].context.dim(1)?,
        t.elapsed().as_secs_f64()
    );

    let gb = |b: Option<u64>| b.map_or(f64::NAN, |b| b as f64 / 1e9);
    let status = semantic_image_local::memory::MemoryStatus::now(&device);
    println!(
        "footprint {:.2} GB, Metal allocated {:.2} GB",
        gb(status.footprint),
        gb(status.metal_allocated)
    );
    Ok(())
}
