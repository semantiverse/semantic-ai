//! Voices: the model state after the voice prompt, reusable across generations.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};

use crate::nn::transformer::TransformerState;
use crate::{Error, Result};

pub use semantic_voice_core::voices::{PREDEFINED_VOICES, PredefinedVoice, VoiceGender};
pub(crate) use semantic_voice_core::voices::{
    VOICES_REPO, VOICES_REVISION, default_voice_for, end_on_pause,
};

/// A speaker, as conditioning of the model. Obtain one from [`super::Tts`], then pass it to
/// every generation: it is not modified.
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

    /// Saves the voice in the safetensors format of upstream Pocket TTS (`export-voice`), so
    /// that it loads without encoding the audio again.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut tensors = HashMap::new();
        for (i, cache) in self.state.layer_caches()?.into_iter().enumerate() {
            let Some((k, v)) = cache else { continue };
            // Upstream stores `[2, batch, time, heads, head_dim]`.
            let cache = Tensor::stack(&[k.transpose(1, 2)?, v.transpose(1, 2)?], 0)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            let len = cache.dim(2)? as i64;
            let module = format!("{LAYER_PREFIX}{i}.self_attn");
            tensors.insert(format!("{module}/cache"), cache);
            tensors.insert(
                format!("{module}/offset"),
                Tensor::new(&[len], &Device::Cpu)?,
            );
            tensors.insert(format!("{module}/pad"), Tensor::new(&[0i64], &Device::Cpu)?);
        }
        candle_core::safetensors::save(&tensors, path)?;
        Ok(())
    }

    /// Loads a voice saved by [`Voice::save`] or upstream Pocket TTS.
    pub(crate) fn load(path: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, device)?;
        let invalid = |msg: String| Error::invalid_input(format!("{}: {msg}", path.display()));
        let mut layers = Vec::new();
        for (name, cache) in &tensors {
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
            let len = match tensors.get(&format!("{module}/offset")) {
                Some(offset) => offset.flatten_all()?.to_vec1::<i64>()?[0] as usize,
                // Older exports encoded the length in the shape of `current_end`.
                None => match tensors.get(&format!("{module}/current_end")) {
                    Some(end) => end.dim(0)?,
                    None => cache.dim(2)?,
                },
            };
            if let Some(pad) = tensors.get(&format!("{module}/pad"))
                && pad.flatten_all()?.to_vec1::<i64>()?.iter().any(|&p| p != 0)
            {
                return Err(invalid(
                    "padded (batched) voice states are not supported".into(),
                ));
            }
            let cache = cache.narrow(2, 0, len)?.to_dtype(dtype)?;
            let k = cache.i(0)?.transpose(1, 2)?;
            let v = cache.i(1)?.transpose(1, 2)?;
            layers.push((index, (k, v)));
        }
        if layers.is_empty() {
            return Err(invalid("not a voice state".into()));
        }
        layers.sort_by_key(|(index, _)| *index);
        let layers = layers.into_iter().map(|(_, kv)| kv).collect();
        Ok(Self::new(TransformerState::from_layer_caches(
            layers, None,
        )?))
    }
}
