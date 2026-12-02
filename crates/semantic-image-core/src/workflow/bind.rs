//! API/UI parameters → slots of a user workflow (WORKFLOW_GRAPH_PLAN.md §9 "Binding").
//!
//! No template language: the slots are inferred from the graph's structure (the samplers,
//! their prompt encoders, the latent source, the outputs) and set on the ComfyUI graph before
//! it is compiled. A sidecar's `[bind]` table can name a slot explicitly (`prompt = "6.text"`).

use std::collections::BTreeMap;

use serde_json::Value as Json;

use super::diag::{Code, Diag, Diagnostics};
use super::graph::{Graph, Input, Node, NodeId};
use crate::schedule::StepCache;

/// The parameters a request may set on a workflow.
#[derive(Debug, Clone, Default)]
pub struct BindParams {
    pub prompt: Option<String>,
    pub negative_prompt: Option<String>,
    /// The final size.
    pub size: Option<(u32, u32)>,
    pub seed: Option<u64>,
    pub steps: Option<u32>,
    pub cfg: Option<f32>,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub n: Option<u32>,
    /// img2img strength (`denoise`).
    pub strength: Option<f32>,
    /// LoRAs appended to the chain: `(file name, strength)`.
    pub loras: Vec<(String, f32)>,
    /// Adds or replaces the upscale tail: `(model file name, factor)`.
    pub upscale: Option<(String, u32)>,
    pub cache: Option<f32>,
    pub eval_last_step: Option<bool>,
    pub cfg_until: Option<f32>,
    pub preview: Option<bool>,
}

fn link_of(n: &Node, input: &str) -> Option<NodeId> {
    match n.inputs.get(input) {
        Some(Input::Link { node, .. }) => Some(node.clone()),
        _ => None,
    }
}

fn set(g: &mut Graph, id: &NodeId, input: &str, v: Json) {
    if let Some(n) = g.nodes.get_mut(id) {
        n.inputs.insert(input.to_string(), Input::Literal(v));
    }
}

fn lit_i64(n: &Node, input: &str) -> Option<i64> {
    match n.inputs.get(input) {
        Some(Input::Literal(v)) => v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)),
        _ => None,
    }
}

fn is_sampler(n: &Node) -> bool {
    matches!(n.class.as_str(), "KSampler" | "KSamplerAdvanced")
}

/// The slots of a workflow.
#[derive(Debug, Default)]
pub struct Slots {
    pub samplers: Vec<NodeId>,
    /// The positive encoder and its text input.
    pub prompt: Option<(NodeId, &'static str)>,
    pub negative: Option<NodeId>,
    pub zero_negative: bool,
    /// The empty latent, or the VAEEncode of img2img.
    pub latent: Option<NodeId>,
    pub repeat: Option<NodeId>,
    pub latent_upscale: Option<NodeId>,
    pub fit: Option<NodeId>,
    pub decode: Option<NodeId>,
    pub load_images: Vec<NodeId>,
}

/// Finds the slots (the last sampler is the one feeding the decoder).
pub fn slots(g: &Graph) -> Slots {
    let mut s = Slots {
        samplers: g
            .nodes
            .values()
            .filter(|n| is_sampler(n))
            .map(|n| n.id.clone())
            .collect(),
        load_images: g
            .nodes
            .values()
            .filter(|n| n.class == "LoadImage")
            .map(|n| n.id.clone())
            .collect(),
        decode: g
            .nodes
            .values()
            .find(|n| matches!(n.class.as_str(), "VAEDecode" | "VAEDecodeTiled"))
            .map(|n| n.id.clone()),
        ..Default::default()
    };
    let Some(first) = s.samplers.first().and_then(|id| g.nodes.get(id)) else {
        return s;
    };
    // The positive encoder, through reference wrappers.
    let mut cur = link_of(first, "positive");
    while let Some(id) = cur.clone() {
        let Some(n) = g.nodes.get(&id) else { break };
        match n.class.as_str() {
            "CLIPTextEncode" | "SIReferenceEncode" => {
                s.prompt = Some((id, "text"));
                break;
            }
            "TextEncodeKrea2OstrisEdit" => {
                s.prompt = Some((id, "prompt"));
                break;
            }
            _ => cur = link_of(n, "conditioning"),
        }
    }
    if let Some(id) = link_of(first, "negative")
        && let Some(n) = g.nodes.get(&id)
    {
        match n.class.as_str() {
            "CLIPTextEncode" => s.negative = Some(id),
            "ConditioningZeroOut" => s.zero_negative = true,
            _ => {}
        }
    }
    // The latent source of the first sampler.
    if let Some(id) = link_of(first, "latent_image")
        && let Some(n) = g.nodes.get(&id)
    {
        match n.class.as_str() {
            "RepeatLatentBatch" => {
                s.repeat = Some(id);
                s.latent = link_of(n, "samples");
            }
            _ => s.latent = Some(id),
        }
    }
    if let Some(l) = s.latent.as_ref().and_then(|id| g.nodes.get(id))
        && l.class == "VAEEncode"
        && let Some(px) = link_of(l, "pixels")
        && g.nodes
            .get(&px)
            .is_some_and(|n| matches!(n.class.as_str(), "SIFitCover" | "ImageScale"))
    {
        s.fit = Some(px);
    }
    for id in &s.samplers {
        if let Some(n) = g.nodes.get(id)
            && let Some(l) = link_of(n, "latent_image")
            && g.nodes
                .get(&l)
                .is_some_and(|n| n.class.starts_with("LatentUpscale"))
        {
            s.latent_upscale = Some(l);
        }
    }
    s
}

fn round16(v: f64) -> u32 {
    ((v / 16.0).round() as u32).max(1) * 16
}

/// Sets `params` on `graph`. `overrides` maps a parameter to `"node.input"` (sidecar
/// `[bind]`). Errors name what the workflow lacks.
pub fn bind(
    graph: &mut Graph,
    p: &BindParams,
    overrides: &BTreeMap<String, String>,
) -> Result<(), Diagnostics> {
    let mut diags = Diagnostics::new();
    let s = slots(graph);
    let err = |m: String| Diag::new(Code::UnsupportedValue, m);
    let target = |param: &str| -> Option<(NodeId, String)> {
        overrides.get(param).and_then(|t| {
            t.split_once('.')
                .map(|(n, i)| (NodeId::new(n), i.to_string()))
        })
    };

    if let Some(text) = &p.prompt {
        match target("prompt").or_else(|| s.prompt.clone().map(|(n, i)| (n, i.to_string()))) {
            Some((id, input)) => set(graph, &id, &input, Json::String(text.clone())),
            None => diags.push(err("prompt: the workflow has no prompt encoder".into())),
        }
    }
    if let Some(text) = &p.negative_prompt {
        let cfg_one = s
            .samplers
            .first()
            .and_then(|id| graph.nodes.get(id))
            .and_then(|n| match n.inputs.get("cfg") {
                Some(Input::Literal(v)) => v.as_f64(),
                _ => None,
            })
            .map(|c| {
                (c - 1.0).abs() <= 1e-9 && p.cfg.is_none_or(|c| (c as f64 - 1.0).abs() <= 1e-9)
            });
        match target("negative_prompt").or_else(|| s.negative.clone().map(|n| (n, "text".into()))) {
            Some((id, input)) => set(graph, &id, &input, Json::String(text.clone())),
            None if s.zero_negative && cfg_one == Some(true) => {}
            None => diags.push(err(
                "negative_prompt: the workflow's negative is zeroed (ConditioningZeroOut); it \
                 has no negative prompt"
                    .into(),
            )),
        }
    }
    if let Some((w, h)) = p.size {
        if w % 16 != 0 || h % 16 != 0 || w == 0 || h == 0 {
            diags.push(err(format!("size: {w}x{h} is not a multiple of 16")));
        }
        match (&s.latent_upscale, &s.latent) {
            (Some(up), Some(low)) => {
                // Keep the low/full ratio of the multi-resolution pair.
                let (fw, fh) = graph
                    .nodes
                    .get(up)
                    .map(|n| {
                        (
                            lit_i64(n, "width").unwrap_or(1024),
                            lit_i64(n, "height").unwrap_or(1024),
                        )
                    })
                    .unwrap_or((1024, 1024));
                let low_node = graph.nodes.get(low).cloned();
                let (lw, lh) = match &low_node {
                    Some(n) if n.class.starts_with("Empty") => (
                        lit_i64(n, "width").unwrap_or(fw),
                        lit_i64(n, "height").unwrap_or(fh),
                    ),
                    _ => s
                        .fit
                        .as_ref()
                        .and_then(|f| graph.nodes.get(f))
                        .map(|n| {
                            (
                                lit_i64(n, "width").unwrap_or(fw),
                                lit_i64(n, "height").unwrap_or(fh),
                            )
                        })
                        .unwrap_or((fw, fh)),
                };
                let ratio = lw.max(lh) as f64 / fw.max(fh) as f64;
                let (nw, nh) = (round16(w as f64 * ratio), round16(h as f64 * ratio));
                set(graph, up, "width", w.into());
                set(graph, up, "height", h.into());
                if graph
                    .nodes
                    .get(up)
                    .is_some_and(|n| n.class == "LatentUpscaleBy")
                {
                    diags.push(err(
                        "size: LatentUpscaleBy workflows keep their own size".into()
                    ));
                }
                match low_node {
                    Some(n) if n.class.starts_with("Empty") => {
                        set(graph, low, "width", nw.into());
                        set(graph, low, "height", nh.into());
                    }
                    _ => {
                        if let Some(f) = &s.fit {
                            set(graph, f, "width", nw.into());
                            set(graph, f, "height", nh.into());
                        }
                    }
                }
            }
            (None, Some(l)) => {
                let is_empty = graph
                    .nodes
                    .get(l)
                    .is_some_and(|n| n.class.starts_with("Empty"));
                let target = if is_empty {
                    Some(l.clone())
                } else {
                    s.fit.clone()
                };
                match target {
                    Some(t) => {
                        set(graph, &t, "width", w.into());
                        set(graph, &t, "height", h.into());
                    }
                    None => diags.push(err(
                        "size: the workflow's size comes from its input image".into()
                    )),
                }
            }
            _ => diags.push(err("size: the workflow has no latent size".into())),
        }
        // A ModelSamplingFlux sized for the image follows it.
        let ids: Vec<NodeId> = graph
            .nodes
            .values()
            .filter(|n| n.class == "ModelSamplingFlux")
            .map(|n| n.id.clone())
            .collect();
        for id in ids {
            set(graph, &id, "width", w.into());
            set(graph, &id, "height", h.into());
        }
    }
    if let Some(seed) = p.seed {
        let first_seed = s
            .samplers
            .first()
            .and_then(|id| graph.nodes.get(id))
            .and_then(|n| {
                n.inputs
                    .get("seed")
                    .or_else(|| n.inputs.get("noise_seed"))
                    .cloned()
            });
        for id in &s.samplers {
            let input = match graph.nodes.get(id).map(|n| n.class.as_str()) {
                Some("KSampler") => "seed",
                _ => "noise_seed",
            };
            let same = graph
                .nodes
                .get(id)
                .and_then(|n| n.inputs.get(input).cloned())
                == first_seed;
            if same {
                set(graph, id, input, seed.into());
            }
        }
    }
    if let Some(steps) = p.steps {
        if !(1..=150).contains(&steps) {
            diags.push(err("steps must be in 1..=150".into()));
        }
        match s.samplers.len() {
            1 => {
                let id = &s.samplers[0];
                let class = graph.nodes.get(id).map(|n| n.class.clone());
                set(graph, id, "steps", steps.into());
                if class.as_deref() == Some("KSamplerAdvanced") {
                    set(graph, id, "end_at_step", 10000.into());
                }
            }
            2 => {
                // The multi-resolution pair: k clamped as for presets.
                let (a, b) = (&s.samplers[0], &s.samplers[1]);
                let (a, b) = match graph.nodes.get(a).and_then(|n| link_of(n, "latent_image"))
                    == s.latent_upscale
                {
                    true => (b.clone(), a.clone()),
                    false => (a.clone(), b.clone()),
                };
                let na = graph.nodes.get(&a).cloned();
                let start = na
                    .as_ref()
                    .and_then(|n| lit_i64(n, "start_at_step"))
                    .unwrap_or(0);
                let end = na
                    .as_ref()
                    .and_then(|n| lit_i64(n, "end_at_step"))
                    .unwrap_or(0);
                if start != 0 {
                    diags.push(err(
                        "steps: this multi-resolution img2img workflow starts inside the \
                         schedule; its steps cannot be changed"
                            .into(),
                    ));
                } else {
                    let k = (end as u32).min(steps.saturating_sub(1)).max(1);
                    set(graph, &a, "steps", steps.into());
                    set(graph, &a, "end_at_step", k.into());
                    set(graph, &b, "steps", steps.into());
                    set(graph, &b, "start_at_step", k.into());
                }
            }
            _ => diags.push(err("steps: the workflow has no sampler".into())),
        }
    }
    for id in &s.samplers {
        if let Some(cfg) = p.cfg {
            set(graph, id, "cfg", (cfg as f64).into());
        }
        if let Some(v) = &p.sampler {
            set(graph, id, "sampler_name", v.clone().into());
        }
        if let Some(v) = &p.scheduler {
            set(graph, id, "scheduler", v.clone().into());
        }
    }
    if let Some(n) = p.n {
        match (&s.latent, &s.repeat) {
            (_, Some(r)) => set(graph, r, "amount", n.into()),
            (Some(l), None)
                if graph
                    .nodes
                    .get(l)
                    .is_some_and(|x| x.class.starts_with("Empty")) =>
            {
                set(graph, l, "batch_size", n.into())
            }
            (Some(l), None) if n > 1 => {
                // img2img: repeat the init latent.
                let id = fresh_id(graph);
                let first = s.samplers[0].clone();
                graph.add(
                    Node::new(id.0.clone(), "RepeatLatentBatch")
                        .with(
                            "samples",
                            Input::Link {
                                node: l.clone(),
                                slot: 0,
                            },
                        )
                        .with("amount", Input::lit(n)),
                );
                if let Some(f) = graph.nodes.get_mut(&first) {
                    f.inputs
                        .insert("latent_image".into(), Input::Link { node: id, slot: 0 });
                }
            }
            (Some(_), None) => {}
            (None, _) => diags.push(err("n: the workflow has no latent".into())),
        }
    }
    if let Some(strength) = p.strength {
        let img2img = s
            .latent
            .as_ref()
            .and_then(|l| graph.nodes.get(l))
            .is_some_and(|n| n.class == "VAEEncode");
        match (img2img, s.samplers.first()) {
            (true, Some(id)) if graph.nodes.get(id).is_some_and(|n| n.class == "KSampler") => {
                set(graph, id, "denoise", (strength as f64).into())
            }
            _ => diags.push(err(
                "strength: the workflow has no img2img input (VAEEncode into KSampler)".into(),
            )),
        }
    }
    for (name, strength) in &p.loras {
        // Appended last in the chain: right before the samplers' model input.
        let Some(model) = s
            .samplers
            .first()
            .and_then(|id| graph.nodes.get(id))
            .and_then(|n| link_of(n, "model"))
        else {
            diags.push(err("lora: the workflow has no sampler".into()));
            break;
        };
        let id = fresh_id(graph);
        graph.add(
            Node::new(id.0.clone(), "LoraLoaderModelOnly")
                .with(
                    "model",
                    Input::Link {
                        node: model.clone(),
                        slot: 0,
                    },
                )
                .with("lora_name", Input::lit(name.clone()))
                .with("strength_model", Input::lit(*strength as f64)),
        );
        for sid in &s.samplers {
            if let Some(n) = graph.nodes.get_mut(sid)
                && link_of(n, "model").as_ref() == Some(&model)
            {
                n.inputs.insert(
                    "model".into(),
                    Input::Link {
                        node: id.clone(),
                        slot: 0,
                    },
                );
            }
        }
    }
    if let Some((model, factor)) = &p.upscale {
        bind_upscale(graph, &s, model, *factor, &mut diags);
    }
    if let Some(c) = p.cache {
        graph.extra.step_cache = Some(StepCache::with_threshold(c));
    }
    if let Some(e) = p.eval_last_step {
        graph.extra.terminal = match e {
            true => crate::schedule::TerminalStep::Evaluate,
            false => crate::schedule::TerminalStep::Skip,
        };
    }
    if let Some(f) = p.cfg_until {
        graph.extra.cfg_until = Some(f);
    }
    if let Some(v) = p.preview {
        graph.extra.preview = v;
    }
    match diags.has_errors() {
        true => Err(diags),
        false => Ok(()),
    }
}

fn fresh_id(g: &Graph) -> NodeId {
    let max = g
        .nodes
        .keys()
        .filter_map(|k| k.0.parse::<u64>().ok())
        .max()
        .unwrap_or(0);
    NodeId((max + 1).to_string())
}

/// Adds the upscale tail after the decoder, or replaces the existing one's model and factor.
fn bind_upscale(g: &mut Graph, s: &Slots, model: &str, factor: u32, diags: &mut Diagnostics) {
    let Some(decode) = s.decode.clone() else {
        diags.push(Diag::new(
            Code::UnsupportedValue,
            "upscale: the workflow has no VAEDecode",
        ));
        return;
    };
    // The generated size (for the factor as an exact resize).
    let size = s
        .latent_upscale
        .as_ref()
        .or(s.fit.as_ref())
        .or(s.latent.as_ref())
        .and_then(|id| g.nodes.get(id))
        .and_then(|n| Some((lit_i64(n, "width")?, lit_i64(n, "height")?)));
    let Some((w, h)) = size else {
        diags.push(Diag::new(
            Code::UnsupportedValue,
            "upscale: the workflow's size is unknown",
        ));
        return;
    };
    let existing = g
        .nodes
        .values()
        .find(|n| n.class == "ImageUpscaleWithModel")
        .map(|n| n.id.clone());
    let up = match existing {
        Some(up) => {
            if let Some(loader) = g.nodes.get(&up).and_then(|n| link_of(n, "upscale_model")) {
                set(g, &loader, "model_name", model.into());
            }
            // Drop a folded resize right after it; outputs then read the upscale directly.
            let fold: Vec<NodeId> = g
                .nodes
                .values()
                .filter(|n| {
                    matches!(n.class.as_str(), "ImageScale" | "ImageScaleBy")
                        && link_of(n, "image").as_ref() == Some(&up)
                })
                .map(|n| n.id.clone())
                .collect();
            for f in fold {
                for n in g.nodes.values_mut() {
                    for v in n.inputs.values_mut() {
                        if let Input::Link { node, .. } = v
                            && *node == f
                        {
                            *node = up.clone();
                        }
                    }
                }
                g.nodes.remove(&f);
            }
            up
        }
        None => {
            let loader = fresh_id(g);
            g.add(
                Node::new(loader.0.clone(), "UpscaleModelLoader")
                    .with("model_name", Input::lit(model)),
            );
            let up = fresh_id(g);
            g.add(
                Node::new(up.0.clone(), "ImageUpscaleWithModel")
                    .with(
                        "upscale_model",
                        Input::Link {
                            node: loader,
                            slot: 0,
                        },
                    )
                    .with(
                        "image",
                        Input::Link {
                            node: decode.clone(),
                            slot: 0,
                        },
                    ),
            );
            for n in g.nodes.values_mut() {
                if n.id == up {
                    continue;
                }
                for v in n.inputs.values_mut() {
                    if let Input::Link { node, .. } = v
                        && *node == decode
                        && n.class != "ImageUpscaleWithModel"
                    {
                        *node = up.clone();
                    }
                }
            }
            up
        }
    };
    // The exact factor as a resize folded into the upscale.
    let scale = fresh_id(g);
    g.add(
        Node::new(scale.0.clone(), "ImageScale")
            .with(
                "image",
                Input::Link {
                    node: up.clone(),
                    slot: 0,
                },
            )
            .with("upscale_method", Input::lit("area"))
            .with("width", Input::lit(w as u64 * factor as u64))
            .with("height", Input::lit(h as u64 * factor as u64))
            .with("crop", Input::lit("disabled")),
    );
    for n in g.nodes.values_mut() {
        if n.id == scale {
            continue;
        }
        if matches!(
            n.class.as_str(),
            "SaveImage" | "PreviewImage" | "RepeatImageBatch"
        ) && link_of(n, "images")
            .or_else(|| link_of(n, "image"))
            .as_ref()
            == Some(&up)
        {
            for key in ["images", "image"] {
                if let Some(Input::Link { node, .. }) = n.inputs.get_mut(key)
                    && *node == up
                {
                    *node = scale.clone();
                }
            }
        }
    }
}

/// The names under which a request's images (`image[]`, in order) are attached: the
/// `LoadImage.image` values, in node-id order. A workflow without enough `LoadImage` nodes
/// is an error.
pub fn image_names(g: &Graph, count: usize) -> Result<Vec<String>, Diagnostics> {
    let s = slots(g);
    if count > s.load_images.len() {
        return Err(Diagnostics::one(Diag::new(
            Code::MissingImage,
            format!(
                "{count} images given, but the workflow has {} LoadImage node(s)",
                s.load_images.len()
            ),
        )));
    }
    Ok(s.load_images
        .iter()
        .take(count)
        .filter_map(|id| match g.nodes.get(id)?.inputs.get("image") {
            Some(Input::Literal(Json::String(s))) => Some(s.clone()),
            _ => None,
        })
        .collect())
}
