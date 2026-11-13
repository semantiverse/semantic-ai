//! Voices: the model state after the voice prompt (upstream's `export-voice` format).

use std::path::Path;

use burn::tensor::{Device, Tensor};

pub use semantic_voice_core::voices::PREDEFINED_VOICES;

use crate::nn::transformer::TransformerState;
use crate::weights::Weights;
use crate::{Error, Result};

/// A speaker, as conditioning of the model.
#[derive(Debug, Clone)]
pub struct Voice {
    pub(crate) state: TransformerState,
}

const LAYER_PREFIX: &str = "transformer.layers.";
const CACHE_SUFFIX: &str = ".self_attn/cache";

impl Voice {
    pub(crate) fn new(state: TransformerState) -> Self {
        Self { state }
    }

    pub(crate) fn load(path: &Path, device: &Device) -> Result<Self> {
        let w = Weights::open(path, |n| Some(n.to_string()), device)?;
        let invalid = |msg: String| Error::invalid_input(format!("{}: {msg}", path.display()));
        let mut layers = Vec::new();
        let names: Vec<String> = w.names().map(str::to_string).collect();
        for name in &names {
            let Some(index) = name
                .strip_prefix(LAYER_PREFIX)
                .and_then(|s| s.strip_suffix(CACHE_SUFFIX))
            else {
                continue;
            };
            let index: usize = index
                .parse()
                .map_err(|_| invalid(format!("bad tensor name {name}")))?;
            let module = &name[..name.len() - "/cache".len()];
            let (cache, shape) = w.values(name)?;
            let len = if w.contains(&format!("{module}/offset")) {
                w.values(&format!("{module}/offset"))?.0[0] as usize
            } else if w.contains(&format!("{module}/current_end")) {
                w.shape(&format!("{module}/current_end"))?[0]
            } else {
                shape[2]
            };
            if w.contains(&format!("{module}/pad"))
                && w.values(&format!("{module}/pad"))?
                    .0
                    .iter()
                    .any(|&p| p != 0.0)
            {
                return Err(invalid(
                    "padded (batched) voice states are not supported".into(),
                ));
            }
            // `[2, batch, time, heads, head_dim]`
            let [_, b, t, h, d] = shape[..] else {
                return Err(invalid(format!("bad cache shape {shape:?}")));
            };
            let cache = crate::kernels::from_vec(cache, [2, b, t, h, d], device).narrow(2, 0, len);
            let kv = |i: usize| -> Tensor<4> {
                let x: Tensor<4> = cache.clone().narrow(0, i, 1).reshape([b, len, h, d]);
                // Materialize `[b, h, t, d]` contiguously.
                let x = x.swap_dims(1, 2);
                Tensor::from_data(x.into_data(), device)
            };
            layers.push((index, (kv(0), kv(1))));
        }
        if layers.is_empty() {
            return Err(invalid("not a voice state".into()));
        }
        layers.sort_by_key(|(i, _)| *i);
        Ok(Self::new(TransformerState::from_layer_caches(
            layers.into_iter().map(|(_, kv)| kv).collect(),
            None,
        )))
    }
}
