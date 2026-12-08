use std::path::Path;

use candle_core::{DType, Device, Error, Tensor, safetensors::MmapedSafetensors};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear};
use semantic_embed_core::config::bert::{BertConfig, PositionIds};

use super::{attention::attend, project};

const WORD_WEIGHTS: &str = "embeddings.word_embeddings.weight";

pub(crate) struct BertEncoder {
    words: Tensor,
    positions: Tensor,
    position_ids: Tensor,
    position_padding: Option<u32>,
    token_type: Tensor,
    norm: LayerNorm,
    layers: Vec<Layer>,
    classifier: Option<ClassificationHead>,
}

impl BertEncoder {
    pub(crate) fn load(
        config: &BertConfig,
        max_tokens: usize,
        weights: &Path,
        device: &Device,
        classify: bool,
    ) -> Result<Self, Error> {
        let position_padding = match config.position_ids {
            PositionIds::ZeroBased => None,
            PositionIds::PaddingOffset => Some(config.pad_token_id),
        };
        let offset = position_padding.map_or(0, |pad| pad.saturating_add(1));
        let end = u32::try_from(max_tokens)
            .ok()
            .and_then(|len| len.checked_add(offset))
            .ok_or_else(|| Error::Msg("BERT position table exceeds the index range".into()))?;
        let position_ids = Tensor::arange(offset, end, device)?;

        // Model files must remain unchanged while their mapped weights are read.
        let weights = unsafe { MmapedSafetensors::new(weights)? };
        let (prefix, word_dtype) = if let Ok(words) = weights.get(WORD_WEIGHTS) {
            (None, DType::try_from(words.dtype())?)
        } else {
            let prefix = match config.position_ids {
                PositionIds::ZeroBased => "bert",
                PositionIds::PaddingOffset => "roberta",
            };
            let words = weights.get(&format!("{prefix}.{WORD_WEIGHTS}"))?;
            (Some(prefix), DType::try_from(words.dtype())?)
        };
        let root = VarBuilder::from_backend(Box::new(weights), DType::F32, device.clone());
        let encoder = prefix.map_or_else(|| root.clone(), |prefix| root.pp(prefix));
        let hidden = config.hidden_size;
        let embedding = encoder.pp("embeddings");
        let words = embedding.get_with_hints_dtype(
            (config.vocab_size, hidden),
            "word_embeddings.weight",
            Default::default(),
            word_dtype,
        )?;
        let positions = embedding.get(
            (config.max_position_embeddings, hidden),
            "position_embeddings.weight",
        )?;
        // E5 single texts and the XLM-R pair template both use segment zero.
        let token_type = embedding
            .get(
                (config.type_vocab_size, hidden),
                "token_type_embeddings.weight",
            )?
            .get(0)?;
        let norm = layer_norm(hidden, config.layer_norm_eps, embedding.pp("LayerNorm"))?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| Layer::load(config, encoder.pp("encoder.layer").pp(i)))
            .collect::<Result<Vec<_>, _>>()?;
        let classifier = classify
            .then(|| ClassificationHead::load(hidden, root.pp("classifier")))
            .transpose()?;
        Ok(Self {
            words,
            positions,
            position_ids,
            position_padding,
            token_type,
            norm,
            layers,
            classifier,
        })
    }

    pub(crate) fn predict(
        &self,
        ids: &Tensor,
        mask: Option<&Tensor>,
        score_budget: usize,
    ) -> Result<Tensor, Error> {
        let (batch, len) = ids.dims2()?;
        let keep = mask
            .map(|mask| mask.reshape((batch, len))?.eq(0f32))
            .transpose()?;
        let position_ids = self.position_ids.narrow(0, 0, len)?;
        let positions = if let (Some(pad), Some(keep)) = (self.position_padding, keep.as_ref()) {
            // With right padding, cumsum(keep) at each live token equals its
            // one-based index. Padding positions all use the padding index.
            let live = position_ids.broadcast_as((batch, len))?;
            let padding = Tensor::new(pad, ids.device())?.broadcast_as((batch, len))?;
            let indices = keep.where_cond(&live, &padding)?;
            self.positions
                .index_select(&indices.flatten_all()?, 0)?
                .reshape((batch, len, ()))?
        } else {
            self.positions.index_select(&position_ids, 0)?
        };

        let words = self
            .words
            .index_select(&ids.flatten_all()?, 0)?
            .to_dtype(DType::F32)?
            .reshape((batch, len, ()))?;
        let mut hidden = self.norm.forward(
            &words
                .broadcast_add(&self.token_type)?
                .broadcast_add(&positions)?,
        )?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, mask, score_budget)?;
        }
        if let Some(head) = &self.classifier {
            return head.forward(&hidden.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?);
        }
        match keep {
            Some(keep) => {
                let keep = keep.to_dtype(DType::F32)?.unsqueeze(2)?;
                hidden
                    .broadcast_mul(&keep)?
                    .sum(1)?
                    .broadcast_div(&keep.sum(1)?)
            }
            None => hidden.mean(1),
        }
    }
}

struct Layer {
    qkv: Linear,
    heads: usize,
    head_dim: usize,
    attention_output: Linear,
    attention_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    output_norm: LayerNorm,
}

impl Layer {
    fn load(config: &BertConfig, vb: VarBuilder<'_>) -> Result<Self, Error> {
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let heads = config.num_attention_heads;
        let head_dim = hidden / heads;
        let scale = (head_dim as f64).sqrt().recip();
        let attn = vb.pp("attention.self");
        // Fuse the three projections and scale the query once at load time.
        let pack = |shape: &[usize], name| {
            let query = attn.pp("query").get(shape, name)?.affine(scale, 0.0)?;
            let key = attn.pp("key").get(shape, name)?;
            let value = attn.pp("value").get(shape, name)?;
            Tensor::cat(&[query, key, value], 0)
        };
        let eps = config.layer_norm_eps;
        Ok(Self {
            qkv: Linear::new(
                pack(&[hidden, hidden], "weight")?,
                Some(pack(&[hidden], "bias")?),
            ),
            heads,
            head_dim,
            attention_output: linear(hidden, hidden, vb.pp("attention.output.dense"))?,
            attention_norm: layer_norm(hidden, eps, vb.pp("attention.output.LayerNorm"))?,
            intermediate: linear(hidden, inter, vb.pp("intermediate.dense"))?,
            output: linear(inter, hidden, vb.pp("output.dense"))?,
            output_norm: layer_norm(hidden, eps, vb.pp("output.LayerNorm"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        score_budget: usize,
    ) -> Result<Tensor, Error> {
        let (batch, len, hidden) = x.dims3()?;
        let packed = project(&self.qkv, x)?.reshape((batch, len, 3, self.heads, self.head_dim))?;
        let split = |part| {
            packed
                .narrow(2, part, 1)?
                .squeeze(2)?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = split(0)?;
        let k = split(1)?.transpose(2, 3)?;
        let v = split(2)?;
        drop(packed);
        let context = attend(&q, &k, &v, mask, score_budget)?;
        let context = context.transpose(1, 2)?.reshape((batch, len, hidden))?;
        let x = self
            .attention_norm
            .forward(&(x + project(&self.attention_output, &context)?)?)?;
        let intermediate = project(&self.intermediate, &x)?.gelu_erf()?;
        self.output_norm
            .forward(&(&x + project(&self.output, &intermediate)?)?)
    }
}

struct ClassificationHead {
    dense: Linear,
    out_proj: Linear,
}

impl ClassificationHead {
    fn load(hidden: usize, vb: VarBuilder<'_>) -> Result<Self, Error> {
        Ok(Self {
            dense: linear(hidden, hidden, vb.pp("dense"))?,
            out_proj: linear(hidden, 1, vb.pp("out_proj"))?,
        })
    }

    fn forward(&self, cls: &Tensor) -> Result<Tensor, Error> {
        self.out_proj.forward(&project(&self.dense, cls)?.tanh()?)
    }
}
