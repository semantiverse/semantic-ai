use std::path::Path;

use candle_core::{DType, Device, Error, Tensor, safetensors::MmapedSafetensors};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear};
use semantic_embed_core::config::gte::{GteConfig, RopeSpec};

use super::{attention::Attention, rope::Rope};

const WORD_WEIGHTS: &str = "embeddings.word_embeddings.weight";

pub(crate) struct GteEncoder {
    words: Tensor,
    token_type: Tensor,
    embedding_norm: LayerNorm,
    layers: Vec<Layer>,
    rope: Rope,
    classifier: Option<ClassificationHead>,
}

impl GteEncoder {
    pub(crate) fn load(
        config: &GteConfig,
        rope: RopeSpec,
        max_tokens: usize,
        weights: &Path,
        device: &Device,
        classify: bool,
    ) -> Result<Self, Error> {
        // Model files must remain unchanged while their mapped weights are read.
        let weights = unsafe { MmapedSafetensors::new(weights)? };
        let prefix = if weights.get(WORD_WEIGHTS).is_ok() {
            ""
        } else {
            "new."
        };
        let word_dtype = DType::try_from(weights.get(&format!("{prefix}{WORD_WEIGHTS}"))?.dtype())?;
        let root = VarBuilder::from_backend(Box::new(weights), DType::F32, device.clone());
        let encoder = if prefix.is_empty() {
            root.clone()
        } else {
            root.pp("new")
        };

        let hidden = config.hidden_size;
        let embedding = encoder.pp("embeddings");
        let words = embedding.get_with_hints_dtype(
            (config.vocab_size, hidden),
            "word_embeddings.weight",
            Default::default(),
            word_dtype,
        )?;
        let token_type = embedding
            .get(
                (config.type_vocab_size, hidden),
                "token_type_embeddings.weight",
            )?
            .get(0)?;
        let embedding_norm = layer_norm(hidden, config.layer_norm_eps, embedding.pp("LayerNorm"))?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| Layer::load(config, encoder.pp("encoder.layer").pp(i)))
            .collect::<Result<Vec<_>, _>>()?;
        let classifier = classify
            .then(|| ClassificationHead::load(hidden, &encoder, &root))
            .transpose()?;
        Ok(Self {
            words,
            token_type,
            embedding_norm,
            layers,
            rope: Rope::new(rope, max_tokens, device)?,
            classifier,
        })
    }

    fn forward(
        &self,
        ids: &Tensor,
        mask: Option<&Tensor>,
        score_budget: usize,
    ) -> Result<Tensor, Error> {
        let (batch, len) = ids.dims2()?;
        // Gather first so the large vocabulary table stays in its stored dtype.
        let words = self.words.index_select(&ids.flatten_all()?, 0)?;
        let words = words
            .to_dtype(self.token_type.dtype())?
            .reshape((batch, len, ()))?;
        let mut hidden = self
            .embedding_norm
            .forward(&words.broadcast_add(&self.token_type)?)?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, mask, &self.rope, score_budget)?;
        }
        Ok(hidden)
    }

    pub(crate) fn predict(
        &self,
        ids: &Tensor,
        mask: Option<&Tensor>,
        score_budget: usize,
    ) -> Result<Tensor, Error> {
        let cls = self
            .forward(ids, mask, score_budget)?
            .narrow(1, 0, 1)?
            .squeeze(1)?
            .contiguous()?;
        match &self.classifier {
            Some(head) => head.forward(&cls),
            None => Ok(cls),
        }
    }
}

struct Layer {
    attention: Attention,
    attn_norm: LayerNorm,
    up: Linear,
    gate: Linear,
    down: Linear,
    mlp_norm: LayerNorm,
}

impl Layer {
    fn load(config: &GteConfig, vb: VarBuilder<'_>) -> Result<Self, Error> {
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let eps = config.layer_norm_eps;
        let up_gate = vb
            .pp("mlp.up_gate_proj")
            .get((2 * inter, hidden), "weight")?;
        Ok(Self {
            attention: Attention::load(hidden, config.num_attention_heads, vb.pp("attention"))?,
            attn_norm: layer_norm(hidden, eps, vb.pp("attn_ln"))?,
            up: Linear::new(up_gate.narrow(0, 0, inter)?, None),
            gate: Linear::new(up_gate.narrow(0, inter, inter)?, None),
            down: linear(inter, hidden, vb.pp("mlp.down_proj"))?,
            mlp_norm: layer_norm(hidden, eps, vb.pp("mlp_ln"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        rope: &Rope,
        score_budget: usize,
    ) -> Result<Tensor, Error> {
        let attention = self.attention.forward(x, mask, rope, score_budget)?;
        let x = self.attn_norm.forward(&(x + attention)?)?;
        let gated =
            (super::project(&self.up, &x)? * super::project(&self.gate, &x)?.gelu_erf()?)?;
        let mlp = super::project(&self.down, &gated)?;
        self.mlp_norm.forward(&(x + mlp)?)
    }
}

struct ClassificationHead {
    pooler: Linear,
    classifier: Linear,
}

impl ClassificationHead {
    fn load(hidden: usize, encoder: &VarBuilder<'_>, root: &VarBuilder<'_>) -> Result<Self, Error> {
        Ok(Self {
            pooler: linear(hidden, hidden, encoder.pp("pooler.dense"))?,
            classifier: linear(hidden, 1, root.pp("classifier"))?,
        })
    }

    fn forward(&self, cls: &Tensor) -> Result<Tensor, Error> {
        self.classifier.forward(&self.pooler.forward(cls)?.tanh()?)
    }
}
