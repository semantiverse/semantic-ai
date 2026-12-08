use candle_core::{Device, Error, Tensor};
use semantic_embed_core::config::gte::RopeSpec;

pub(super) struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    pub(super) fn new(spec: RopeSpec, max_tokens: usize, device: &Device) -> Result<Self, Error> {
        let frequencies = Tensor::new(spec.inv_freq(), device)?.unsqueeze(0)?;
        let positions = Tensor::arange(0f32, max_tokens as f32, device)?.unsqueeze(1)?;
        let angles = positions.broadcast_mul(&frequencies)?;
        Ok(Self {
            cos: angles.cos()?,
            sin: angles.sin()?,
        })
    }

    pub(super) fn apply(&self, x: &Tensor) -> Result<Tensor, Error> {
        candle_nn::rotary_emb::rope(x, &self.cos, &self.sin)
    }
}
