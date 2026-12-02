//! Output files: unique image names and the parameter sidecar.

use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use semantic_image_local::{GenerateRequest, ModelPaths, MultiResMode, TerminalStep};
use serde_json::{Value, json};

/// A new file `<dir>/<UTC yyyymmdd-hhmmss>-<seed>[-k].png`, created empty so concurrent runs
/// never pick the same name.
pub fn unique_path(dir: &Path, seed: u64) -> Result<PathBuf> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let stem = format!("{}-{seed}", timestamp(secs));
    for k in 0.. {
        let name = match k {
            0 => format!("{stem}.png"),
            k => format!("{stem}-{k}.png"),
        };
        let path = dir.join(name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => return Ok(path),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("creating {}", path.display())),
        }
    }
    unreachable!()
}

/// `yyyymmdd-hhmmss` (UTC) of a Unix time.
fn timestamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// What the sidecar records.
pub struct Params<'a> {
    pub req: &'a GenerateRequest,
    pub preset: &'a str,
    pub paths: &'a ModelPaths,
    pub init_image: Option<&'a Path>,
    /// The reference images, in order.
    pub references: &'a [std::path::PathBuf],
    pub seconds: f64,
}

pub fn params_json(p: &Params<'_>) -> Value {
    let req = p.req;
    let file_name = |path: &Path| path.display().to_string();
    json!({
        "prompt": req.prompt,
        "negative_prompt": req.negative,
        "preset": p.preset,
        "width": req.width,
        "height": req.height,
        "steps": req.steps,
        "cfg": req.cfg,
        "seed": req.seed,
        "sampler": req.sampler.name(),
        "scheduler": req.scheduler.name(),
        "shift": req.shift,
        "multires": req.multires.map(|m| json!({
            "width": m.width,
            "height": m.height,
            "steps": m.steps,
            "mode": match m.mode {
                MultiResMode::Renoise => "renoise",
                MultiResMode::Latent => "latent",
            },
        })),
        "last_step": match req.terminal {
            TerminalStep::Evaluate => "evaluate",
            TerminalStep::Skip => "skip",
            TerminalStep::PreviousVelocity => "previous-velocity",
        },
        "cfg_until": req.cfg_until,
        "cache": req.cache.map(|c| json!({
            "threshold": c.threshold,
            "warmup_steps": c.warmup_steps,
            "max_consecutive": c.max_consecutive,
        })),
        "upscale": req.upscale.as_ref().map(|u| json!({
            "factor": u.factor,
            "model": file_name(&u.weights),
            "width": req.width * u.factor,
            "height": req.height * u.factor,
        })),
        "init_image": p.init_image.map(file_name),
        "strength": req.init_image.as_ref().map(|i| i.strength),
        "reference_images": p.references.iter().map(|r| file_name(r)).collect::<Vec<_>>(),
        "models": {
            "diffusion_model": file_name(&p.paths.dit),
            "text_encoder": file_name(&p.paths.text_encoder),
            "vae": file_name(&p.paths.vae),
            "reference_adapter": p.paths.reference.as_ref().map(|r| file_name(&r.adapter)),
            "vision": p.paths.reference.as_ref().map(|r| file_name(&r.vision)),
        },
        "seconds": (p.seconds * 10.0).round() / 10.0,
        "version": env!("CARGO_PKG_VERSION"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps() {
        assert_eq!(timestamp(0), "19700101-000000");
        assert_eq!(timestamp(1_796_036_645), "20261130-110405");
        assert_eq!(timestamp(951_782_400), "20000229-000000");
    }

    #[test]
    fn unique_names() {
        let dir = std::env::temp_dir().join(format!("semantic-image-out-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = unique_path(&dir, 7).unwrap();
        let b = unique_path(&dir, 7).unwrap();
        assert_ne!(a, b);
        assert!(a.to_string_lossy().ends_with("-7.png"));
        std::fs::remove_dir_all(&dir).unwrap();

        let req = GenerateRequest::default();
        let paths = ModelPaths {
            dit: "d.gguf".into(),
            text_encoder: "t.gguf".into(),
            tokenizer: None,
            t5_tokenizer: None,
            loras: Vec::new(),
            vae: "v.safetensors".into(),
            reference: None,
        };
        let v = params_json(&Params {
            req: &req,
            preset: "quality",
            paths: &paths,
            init_image: None,
            references: &[],
            seconds: 1.23,
        });
        assert_eq!(v["sampler"], "er_sde");
        assert_eq!(v["seconds"], 1.2);
        assert_eq!(v["multires"], Value::Null);
    }
}
