//! `EncodeText`: the prompt (grounded on reference views if any) and the negative prompt.

use std::time::Instant;

use crate::model::Cond;
use crate::pipeline::{BoxTextEncoder, PipelineOptions, Progress};
use crate::{Result, VisionFeatures};

/// Encodes the prompt, and the negative prompt if given (in one text encoder load).
pub fn encode(
    te: &mut BoxTextEncoder,
    opts: &PipelineOptions,
    prompt: &str,
    negative: Option<&str>,
    views: &[VisionFeatures],
    progress: &mut dyn FnMut(Progress),
) -> Result<(Cond, Option<Cond>)> {
    progress(Progress::Encoding);
    let t = Instant::now();
    let cond = match views.is_empty() {
        true => te.encode(prompt)?,
        false => {
            let device = opts.text_encoder_device();
            let views = views
                .iter()
                .map(|v| v.to_device(device))
                .collect::<Result<Vec<_>>>()?;
            te.encode_with_references(prompt, &views)?
        }
    };
    let uncond = negative.map(|n| te.encode(n)).transpose()?;
    tracing::info!("prompt encoded in {:.1?}", t.elapsed());
    Ok((cond, uncond))
}

/// The conditionings moved to the main device (after the text encoder's release).
pub fn to_device(
    opts: &PipelineOptions,
    cond: Cond,
    uncond: Option<Cond>,
) -> Result<(Cond, Option<Cond>)> {
    let device = &opts.device;
    let to_device = |c: Cond| -> Result<Cond> {
        Ok(Cond {
            context: c.context.to_device(device)?,
        })
    };
    Ok((to_device(cond)?, uncond.map(to_device).transpose()?))
}
