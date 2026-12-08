//! Reproducible, small checkpoints for exercising the real loader without network access.

use std::{collections::HashMap, fs, path::Path};

use candle_core::{DType, Device, Tensor, safetensors};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::json;
use tokenizers::{
    Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::WhitespaceSplit,
    processors::template::TemplateProcessing,
};

use crate::{EmbedError, ModelFiles, TextEmbedder, config_error};

#[derive(Clone, Copy, Debug, Default)]
pub enum TinyHead {
    #[default]
    Embed,
    Classify,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum TinyRope {
    #[default]
    Plain,
    Legacy,
    Native,
}

#[derive(Clone, Copy, Debug)]
pub struct TinyGte {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub inter: usize,
    pub vocab: usize,
    pub head: TinyHead,
    pub classifier_bias_offset: f32,
    pub prefix_new: bool,
    pub rope: TinyRope,
}

impl Default for TinyGte {
    fn default() -> Self {
        Self {
            layers: 2,
            hidden: 32,
            heads: 4,
            inter: 64,
            vocab: 300,
            head: TinyHead::Embed,
            classifier_bias_offset: 0.0,
            prefix_new: false,
            rope: TinyRope::Plain,
        }
    }
}

impl TinyGte {
    /// Writes a checkpoint into a new temporary directory. Keep the handle alive while loading.
    pub fn temp_model(self) -> Result<(tempfile::TempDir, ModelFiles), EmbedError> {
        let dir = tempfile::tempdir()?;
        let files = write_tiny_gte(dir.path(), self)?;
        Ok((dir, files))
    }
}

/// Writes config, tokenizer and seeded weights into the given directory.
pub fn write_tiny_gte(dir: &Path, tiny: TinyGte) -> Result<ModelFiles, EmbedError> {
    fs::create_dir_all(dir)?;
    let files = ModelFiles {
        config: dir.join("config.json"),
        tokenizer: dir.join("tokenizer.json"),
        weights: dir.join("model.safetensors"),
    };
    let mut config = json!({
        "hidden_size": tiny.hidden,
        "intermediate_size": tiny.inter,
        "num_attention_heads": tiny.heads,
        "num_hidden_layers": tiny.layers,
        "max_position_embeddings": 64,
        "type_vocab_size": 1,
        "pad_token_id": 1,
        "layer_norm_eps": 1e-12,
        "vocab_size": tiny.vocab,
    });
    match tiny.rope {
        TinyRope::Plain => config["rope_theta"] = json!(160000),
        TinyRope::Legacy => {
            config["rope_theta"] = json!(20000);
            config["rope_scaling"] = json!({"type": "ntk", "factor": 8});
        }
        TinyRope::Native => {
            let factor = 8f64.powf(2.0 * tiny.heads as f64 / tiny.hidden as f64);
            config["rope_parameters"] =
                json!({"rope_type": "linear", "factor": factor, "rope_theta": 160000});
        }
    }
    fs::write(&files.config, config.to_string())?;
    write_tokenizer(&files.tokenizer, tiny.vocab)?;
    let tensors = weights(tiny).map_err(config_error)?;
    safetensors::save(&tensors, &files.weights).map_err(config_error)?;
    Ok(files)
}

fn write_tokenizer(path: &Path, vocab: usize) -> Result<(), EmbedError> {
    let words = [
        "<s>", "<pad>", "</s>", "<unk>", "query:", "a", "b", "c", "d", "e", "f",
    ];
    if vocab < words.len() || u32::try_from(vocab).is_err() {
        return Err(EmbedError::Config(
            "invalid tiny tokenizer vocabulary size".into(),
        ));
    }
    let entries = (0..vocab).map(|id| {
        let token = words
            .get(id)
            .map_or_else(|| format!("token{id}"), |word| (*word).to_owned());
        (token, id as u32)
    });
    let model = WordLevel::builder()
        .vocab(entries.collect())
        .unk_token("<unk>".into())
        .build()
        .map_err(|error| EmbedError::Tokenizer(error.to_string()))?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    let template = TemplateProcessing::builder()
        .try_single("<s> $A </s>")
        .and_then(|builder| builder.try_pair("<s> $A </s> </s> $B </s>"))
        .map_err(EmbedError::Tokenizer)?
        .special_tokens(vec![("<s>", 0), ("</s>", 2)])
        .build()
        .map_err(|error| EmbedError::Tokenizer(error.to_string()))?;
    tokenizer.with_post_processor(Some(template));
    tokenizer
        .save(path, false)
        .map_err(|error| EmbedError::Tokenizer(error.to_string()))
}

fn weights(tiny: TinyGte) -> Result<HashMap<String, Tensor>, candle_core::Error> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut tensors = HashMap::new();
    let prefix = if tiny.prefix_new { "new." } else { "" };
    let hidden = tiny.hidden;
    let inter = tiny.inter;

    let mut add = |name, shape: &[usize], center, dtype| {
        insert_weight(&mut tensors, &mut rng, name, shape, center, dtype)
    };
    let mut encoder =
        |name, shape: &[usize], center, dtype| add(format!("{prefix}{name}"), shape, center, dtype);
    let f32 = DType::F32;
    encoder(
        "embeddings.word_embeddings.weight",
        &[tiny.vocab, hidden],
        0.0,
        DType::F16,
    )?;
    encoder(
        "embeddings.token_type_embeddings.weight",
        &[1, hidden],
        0.0,
        f32,
    )?;
    encoder("embeddings.LayerNorm.weight", &[hidden], 1.0, f32)?;
    encoder("embeddings.LayerNorm.bias", &[hidden], 0.0, f32)?;

    for layer in 0..tiny.layers {
        let path = format!("{prefix}encoder.layer.{layer}");
        for (name, shape, center) in [
            ("attention.qkv_proj.weight", &[3 * hidden, hidden][..], 0.0),
            ("attention.qkv_proj.bias", &[3 * hidden], 0.0),
            ("attention.o_proj.weight", &[hidden, hidden], 0.0),
            ("attention.o_proj.bias", &[hidden], 0.0),
            ("attn_ln.weight", &[hidden], 1.0),
            ("attn_ln.bias", &[hidden], 0.0),
            ("mlp.up_gate_proj.weight", &[2 * inter, hidden], 0.0),
            ("mlp.down_proj.weight", &[hidden, inter], 0.0),
            ("mlp.down_proj.bias", &[hidden], 0.0),
            ("mlp_ln.weight", &[hidden], 1.0),
            ("mlp_ln.bias", &[hidden], 0.0),
        ] {
            add(format!("{path}.{name}"), shape, center, f32)?;
        }
    }
    if matches!(tiny.head, TinyHead::Classify) {
        add(
            format!("{prefix}pooler.dense.weight"),
            &[hidden, hidden],
            0.0,
            f32,
        )?;
        add(format!("{prefix}pooler.dense.bias"), &[hidden], 0.0, f32)?;
        add("classifier.weight".into(), &[1, hidden], 0.0, f32)?;
        add(
            "classifier.bias".into(),
            &[1],
            tiny.classifier_bias_offset,
            f32,
        )?;
    }
    Ok(tensors)
}

fn insert_weight(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    name: String,
    shape: &[usize],
    center: f32,
    dtype: DType,
) -> Result<(), candle_core::Error> {
    let values = (0..shape.iter().product())
        .map(|_| center + rng.random_range(-0.15f32..0.15))
        .collect::<Vec<_>>();
    let tensor = Tensor::from_vec(values, shape, &Device::Cpu)?.to_dtype(dtype)?;
    tensors.insert(name, tensor);
    Ok(())
}

/// Writes a small E5-style BERT encoder or XLM-R classifier into a temp directory.
pub fn tiny_bert_model(classify: bool) -> Result<(tempfile::TempDir, ModelFiles), EmbedError> {
    let dir = tempfile::tempdir()?;
    let files = ModelFiles {
        config: dir.path().join("config.json"),
        tokenizer: dir.path().join("tokenizer.json"),
        weights: dir.path().join("model.safetensors"),
    };
    let (hidden, inter, vocab, layers) = (32, 64, 300, 2);
    let (model, prefix, types, pad, positions) = if classify {
        ("xlm-roberta", "roberta.", 1, 1, 14)
    } else {
        ("bert", "", 2, 0, 12)
    };
    let config = json!({
        "model_type": model,
        "hidden_act": "gelu",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": 4,
        "num_hidden_layers": layers,
        "max_position_embeddings": positions,
        "type_vocab_size": types,
        "pad_token_id": pad,
        "layer_norm_eps": 1e-5,
        "vocab_size": vocab,
    });
    fs::write(&files.config, config.to_string())?;
    write_tokenizer(&files.tokenizer, vocab)?;

    let mut tensors = HashMap::new();
    let mut rng = StdRng::seed_from_u64(42);
    let mut write_weights = || -> Result<(), candle_core::Error> {
        let mut add = |name, shape: &[usize], center, dtype| {
            insert_weight(&mut tensors, &mut rng, name, shape, center, dtype)
        };
        let mut encoder = |name: &str, shape: &[usize], center| {
            add(format!("{prefix}{name}"), shape, center, DType::F32)
        };
        for (name, shape, center) in [
            (
                "embeddings.word_embeddings.weight",
                &[vocab, hidden][..],
                0.0,
            ),
            (
                "embeddings.position_embeddings.weight",
                &[positions, hidden],
                0.0,
            ),
            (
                "embeddings.token_type_embeddings.weight",
                &[types, hidden],
                0.0,
            ),
            ("embeddings.LayerNorm.weight", &[hidden], 1.0),
            ("embeddings.LayerNorm.bias", &[hidden], 0.0),
        ] {
            encoder(name, shape, center)?;
        }
        for layer in 0..layers {
            for (name, inputs, outputs) in [
                ("attention.self.query", hidden, hidden),
                ("attention.self.key", hidden, hidden),
                ("attention.self.value", hidden, hidden),
                ("attention.output.dense", hidden, hidden),
                ("intermediate.dense", hidden, inter),
                ("output.dense", inter, hidden),
            ] {
                encoder(
                    &format!("encoder.layer.{layer}.{name}.weight"),
                    &[outputs, inputs],
                    0.0,
                )?;
                encoder(
                    &format!("encoder.layer.{layer}.{name}.bias"),
                    &[outputs],
                    0.0,
                )?;
            }
            for name in ["attention.output.LayerNorm", "output.LayerNorm"] {
                encoder(
                    &format!("encoder.layer.{layer}.{name}.weight"),
                    &[hidden],
                    1.0,
                )?;
                encoder(
                    &format!("encoder.layer.{layer}.{name}.bias"),
                    &[hidden],
                    0.0,
                )?;
            }
        }
        if classify {
            for (name, outputs) in [("dense", hidden), ("out_proj", 1)] {
                add(
                    format!("classifier.{name}.weight"),
                    &[outputs, hidden],
                    0.0,
                    DType::F32,
                )?;
                add(
                    format!("classifier.{name}.bias"),
                    &[outputs],
                    0.0,
                    DType::F32,
                )?;
            }
        }
        Ok(())
    };
    write_weights().map_err(config_error)?;
    safetensors::save(&tensors, &files.weights).map_err(config_error)?;
    Ok((dir, files))
}

/// Overrides the attention score budget to exercise query blocking with small inputs.
pub fn set_attention_score_budget(embedder: &mut TextEmbedder, scores: usize) {
    embedder.runtime.attention_score_budget = scores;
}
