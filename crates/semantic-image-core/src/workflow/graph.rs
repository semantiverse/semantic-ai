//! ComfyUI API-format workflows ⇄ [`Graph`] (WORKFLOW_GRAPH_PLAN.md §4.1, §4.3).
//!
//! The API format is a map `id -> {"class_type", "inputs", "_meta": {"title"}}`; an input
//! value that is a two-element array `[node_id, output_index]` is a link, anything else a
//! literal. ComfyUI's `/prompt` wrapper `{"prompt": …, "extra_data": …}` is accepted too, and
//! its `extra_data.semantic_image` carries the [`JobOptions`] (Comfy ignores it).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use super::diag::{Code, Diag, Diagnostics};
use crate::schedule::{StepCache, TerminalStep};

/// The most nodes a workflow may have.
pub const MAX_NODES: usize = 256;

/// A node id. Numeric ids order by value, before other ids, which order lexically.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NodeId(pub String);

impl NodeId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl Ord for NodeId {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.0.parse::<u64>(), other.0.parse::<u64>()) {
            (Ok(a), Ok(b)) => a.cmp(&b).then_with(|| self.0.cmp(&other.0)),
            (Ok(_), Err(_)) => Ordering::Less,
            (Err(_), Ok(_)) => Ordering::Greater,
            (Err(_), Err(_)) => self.0.cmp(&other.0),
        }
    }
}

impl PartialOrd for NodeId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl std::fmt::Display for NodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A node input: a link to another node's output, or a literal (widget) value.
#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    Link { node: NodeId, slot: u32 },
    Literal(Value),
}

impl Input {
    pub fn link(node: impl Into<String>, slot: u32) -> Self {
        Self::Link {
            node: NodeId::new(node),
            slot,
        }
    }

    pub fn lit(v: impl Into<Value>) -> Self {
        Self::Literal(v.into())
    }

    fn from_json(v: &Value) -> Self {
        if let Value::Array(a) = v
            && a.len() == 2
            && let Some(slot) = a[1].as_u64()
        {
            let node = match &a[0] {
                Value::String(s) => Some(s.clone()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            };
            if let Some(node) = node {
                return Self::Link {
                    node: NodeId(node),
                    slot: slot as u32,
                };
            }
        }
        Self::Literal(v.clone())
    }

    fn to_json(&self) -> Value {
        match self {
            Self::Link { node, slot } => json!([node.0, slot]),
            Self::Literal(v) => v.clone(),
        }
    }
}

/// A node of the graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub class: String,
    pub title: Option<String>,
    pub inputs: BTreeMap<String, Input>,
}

impl Node {
    pub fn new(id: impl Into<String>, class: &str) -> Self {
        Self {
            id: NodeId::new(id),
            class: class.to_string(),
            title: None,
            inputs: BTreeMap::new(),
        }
    }

    /// Sets an input (builder style).
    pub fn with(mut self, name: &str, input: Input) -> Self {
        self.inputs.insert(name.to_string(), input);
        self
    }

    pub fn title(mut self, title: &str) -> Self {
        self.title = Some(title.to_string());
        self
    }

    /// A diagnostic located at this node.
    pub fn diag(&self, code: Code, message: impl Into<String>) -> Diag {
        Diag::new(code, message).at(&self.id, &self.class, self.title.as_deref())
    }
}

/// What a job sets that is not a ComfyUI concept (`extra_data.semantic_image`, §4.3).
#[derive(Debug, Clone, PartialEq)]
pub struct JobOptions {
    /// The last sampling step ([`TerminalStep::Skip`] by default, like the engine; `Evaluate`
    /// matches ComfyUI exactly).
    pub terminal: TerminalStep,
    pub capture_terminal: bool,
    pub step_cache: Option<StepCache>,
    /// Guidance truncation for every sampler of the job.
    pub cfg_until: Option<f32>,
    /// Send step previews (streaming runs).
    pub preview: bool,
    pub max_prompt_tokens: Option<usize>,
    /// Allow `ReferenceLatent` (joint reference latents without the vision path).
    pub experimental_ref_latents: bool,
}

impl Default for JobOptions {
    fn default() -> Self {
        Self {
            terminal: TerminalStep::Skip,
            capture_terminal: false,
            step_cache: None,
            cfg_until: None,
            preview: false,
            max_prompt_tokens: None,
            experimental_ref_latents: false,
        }
    }
}

fn terminal_name(t: TerminalStep) -> &'static str {
    match t {
        TerminalStep::Evaluate => "evaluate",
        TerminalStep::Skip => "skip",
        TerminalStep::PreviousVelocity => "previous-velocity",
    }
}

impl JobOptions {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The JSON object (only non-default fields).
    pub fn to_json(&self) -> Value {
        let d = Self::default();
        let mut m = Map::new();
        if self.terminal != d.terminal {
            m.insert("terminal".into(), json!(terminal_name(self.terminal)));
        }
        if self.capture_terminal {
            m.insert("capture_terminal".into(), json!(true));
        }
        if let Some(c) = &self.step_cache {
            m.insert(
                "step_cache".into(),
                json!({"threshold": c.threshold, "warmup_steps": c.warmup_steps,
                       "max_consecutive": c.max_consecutive}),
            );
        }
        if let Some(f) = self.cfg_until {
            m.insert("cfg_until".into(), json!(f));
        }
        if self.preview {
            m.insert("preview".into(), json!(true));
        }
        if let Some(t) = self.max_prompt_tokens {
            m.insert("max_prompt_tokens".into(), json!(t));
        }
        if self.experimental_ref_latents {
            m.insert("experimental_ref_latents".into(), json!(true));
        }
        Value::Object(m)
    }

    pub fn from_json(v: &Value) -> Result<Self, Diagnostics> {
        let err = |m: String| Diagnostics::one(Diag::new(Code::Parse, m));
        let Value::Object(m) = v else {
            return Err(err("extra_data.semantic_image must be an object".into()));
        };
        let mut o = Self::default();
        for (k, v) in m {
            let bad = || {
                err(format!(
                    "extra_data.semantic_image.{k}: unexpected value {v}"
                ))
            };
            match k.as_str() {
                "terminal" => {
                    o.terminal = v.as_str().and_then(|s| s.parse().ok()).ok_or_else(bad)?
                }
                "eval_last_step" => {
                    if v.as_bool().ok_or_else(bad)? {
                        o.terminal = TerminalStep::Evaluate;
                    }
                }
                "capture_terminal" => o.capture_terminal = v.as_bool().ok_or_else(bad)?,
                "step_cache" | "cache" => {
                    o.step_cache = match v {
                        Value::Null => None,
                        Value::Number(n) => {
                            Some(StepCache::with_threshold(n.as_f64().ok_or_else(bad)? as f32))
                        }
                        Value::Object(c) => {
                            let threshold =
                                c.get("threshold").and_then(Value::as_f64).ok_or_else(bad)? as f32;
                            let mut s = StepCache::with_threshold(threshold);
                            if let Some(w) = c.get("warmup_steps").and_then(Value::as_u64) {
                                s.warmup_steps = w as usize;
                            }
                            if let Some(w) = c.get("max_consecutive").and_then(Value::as_u64) {
                                s.max_consecutive = w as usize;
                            }
                            Some(s)
                        }
                        _ => return Err(bad()),
                    }
                }
                "cfg_until" => {
                    o.cfg_until = match v {
                        Value::Null => None,
                        v => {
                            let f = v.as_f64().ok_or_else(bad)? as f32;
                            if !(0.0..=1.0).contains(&f) {
                                return Err(err(
                                    "extra_data.semantic_image.cfg_until must be in 0..=1".into(),
                                ));
                            }
                            Some(f)
                        }
                    }
                }
                "preview" => o.preview = v.as_bool().ok_or_else(bad)?,
                "max_prompt_tokens" => {
                    o.max_prompt_tokens = Some(v.as_u64().ok_or_else(bad)? as usize)
                }
                "experimental_ref_latents" => {
                    o.experimental_ref_latents = v.as_bool().ok_or_else(bad)?
                }
                _ => {
                    return Err(err(format!(
                        "extra_data.semantic_image.{k}: unknown option (known: terminal, \
                         eval_last_step, capture_terminal, step_cache, cfg_until, preview, \
                         max_prompt_tokens, experimental_ref_latents)"
                    )));
                }
            }
        }
        Ok(o)
    }
}

/// A workflow graph (ComfyUI API format) with its job options.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Graph {
    pub nodes: BTreeMap<NodeId, Node>,
    pub extra: JobOptions,
}

fn ui_format() -> Diagnostics {
    Diagnostics::one(
        Diag::new(
            Code::UiFormat,
            "this is a ComfyUI UI-format workflow (nodes + links), not the API format",
        )
        .hint("in ComfyUI, export with Workflow → Export (API)"),
    )
}

impl Graph {
    pub fn add(&mut self, node: Node) {
        self.nodes.insert(node.id.clone(), node);
    }

    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.get(&NodeId::new(id))
    }

    pub fn node_mut(&mut self, id: &str) -> Option<&mut Node> {
        self.nodes.get_mut(&NodeId::new(id))
    }

    /// Parses an API-format graph, bare or in a `{"prompt", "extra_data"}` wrapper, and checks
    /// its structure (links, cycles, size). All problems are reported, not just the first.
    pub fn from_json(bytes: &[u8]) -> Result<Graph, Diagnostics> {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| {
            Diagnostics::one(Diag::new(Code::Parse, format!("not valid JSON: {e}")))
        })?;
        Self::from_value(&v)
    }

    pub fn from_value(v: &Value) -> Result<Graph, Diagnostics> {
        let Value::Object(top) = v else {
            return Err(Diagnostics::one(Diag::new(
                Code::Parse,
                "a workflow must be a JSON object",
            )));
        };
        if top.get("nodes").is_some_and(Value::is_array) || top.contains_key("links") {
            return Err(ui_format());
        }
        let (prompt, extra) = match top.get("prompt") {
            Some(Value::Object(p)) => (p, top.get("extra_data")),
            _ => (top, None),
        };
        let mut graph = Graph::default();
        let mut diags = Diagnostics::new();
        if let Some(opts) = extra.and_then(|e| e.get("semantic_image")) {
            match JobOptions::from_json(opts) {
                Ok(o) => graph.extra = o,
                Err(d) => diags.extend(d),
            }
        }
        if prompt.len() > MAX_NODES {
            diags.push(Diag::new(
                Code::TooLarge,
                format!(
                    "the workflow has {} nodes; at most {MAX_NODES} are accepted",
                    prompt.len()
                ),
            ));
            return Err(diags);
        }
        for (id, node) in prompt {
            let Value::Object(n) = node else {
                diags.push(Diag::new(
                    Code::Parse,
                    format!("node {id:?} is not an object"),
                ));
                continue;
            };
            let Some(class) = n.get("class_type").and_then(Value::as_str) else {
                diags.push(Diag::new(
                    Code::Parse,
                    format!("node {id:?} has no class_type"),
                ));
                continue;
            };
            let title = n
                .get("_meta")
                .and_then(|m| m.get("title"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let mut inputs = BTreeMap::new();
            match n.get("inputs") {
                None | Some(Value::Null) => {}
                Some(Value::Object(i)) => {
                    for (k, v) in i {
                        inputs.insert(k.clone(), Input::from_json(v));
                    }
                }
                Some(_) => diags.push(Diag::new(
                    Code::Parse,
                    format!("node {id:?}: inputs must be an object"),
                )),
            }
            graph.add(Node {
                id: NodeId(id.clone()),
                class: class.to_string(),
                title,
                inputs,
            });
        }
        if graph.nodes.is_empty() && diags.is_empty() {
            diags.push(Diag::new(Code::Parse, "the workflow has no nodes"));
        }
        diags.extend(graph.check_structure());
        match diags.has_errors() {
            true => Err(diags),
            false => Ok(graph),
        }
    }

    /// Reads the `prompt` text chunk (tEXt/zTXt/iTXt) of a PNG written by ComfyUI.
    pub fn from_png(bytes: &[u8]) -> Result<Graph, Diagnostics> {
        let parse = |m: String| Diagnostics::one(Diag::new(Code::Parse, m));
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder
            .read_info()
            .map_err(|e| parse(format!("not a PNG: {e}")))?;
        // Text chunks may follow the image data: read it to reach them.
        let mut buf = vec![0; reader.output_buffer_size().unwrap_or(0)];
        let _ = reader.next_frame(&mut buf);
        let _ = reader.finish();
        let info = reader.info();
        let mut texts: Vec<(String, String)> = Vec::new();
        for t in &info.uncompressed_latin1_text {
            texts.push((t.keyword.clone(), t.text.clone()));
        }
        for t in &info.compressed_latin1_text {
            let mut t = t.clone();
            if t.decompress_text().is_ok()
                && let Ok(s) = t.get_text()
            {
                texts.push((t.keyword.clone(), s));
            }
        }
        for t in &info.utf8_text {
            let mut t = t.clone();
            if t.decompress_text().is_ok()
                && let Ok(s) = t.get_text()
            {
                texts.push((t.keyword.clone(), s));
            }
        }
        match texts.iter().find(|(k, _)| k == "prompt") {
            Some((_, text)) => Self::from_json(text.as_bytes()),
            None if texts.iter().any(|(k, _)| k == "workflow") => Err(ui_format()),
            None => Err(parse(
                "the PNG has no ComfyUI workflow (no \"prompt\" text chunk)".into(),
            )),
        }
    }

    /// A PNG or JSON workflow, by content.
    pub fn from_bytes(bytes: &[u8]) -> Result<Graph, Diagnostics> {
        match bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            true => Self::from_png(bytes),
            false => Self::from_json(bytes),
        }
    }

    /// The API-format JSON with stable key order: the bare graph, or the `/prompt` wrapper if
    /// any [`JobOptions`] differ from the defaults.
    pub fn to_json(&self) -> Value {
        let mut prompt = Map::new();
        for node in self.nodes.values() {
            let mut inputs = Map::new();
            for (k, v) in &node.inputs {
                inputs.insert(k.clone(), v.to_json());
            }
            let mut n = Map::new();
            n.insert("class_type".into(), json!(node.class));
            n.insert("inputs".into(), Value::Object(inputs));
            if let Some(t) = &node.title {
                n.insert("_meta".into(), json!({ "title": t }));
            }
            prompt.insert(node.id.0.clone(), Value::Object(n));
        }
        match self.extra.is_default() {
            true => Value::Object(prompt),
            false => json!({
                "prompt": prompt,
                "extra_data": { "semantic_image": self.extra.to_json() },
            }),
        }
    }

    /// Dangling links and cycles (slot ranges are checked against the registry when typing).
    pub fn check_structure(&self) -> Diagnostics {
        let mut diags = Diagnostics::new();
        for node in self.nodes.values() {
            for (name, input) in &node.inputs {
                if let Input::Link { node: from, .. } = input
                    && !self.nodes.contains_key(from)
                {
                    diags.push(
                        node.diag(
                            Code::DanglingLink,
                            format!("links to node #{from}, which does not exist"),
                        )
                        .input(name),
                    );
                }
            }
        }
        // Kahn: what remains has a cycle.
        let mut indegree: BTreeMap<&NodeId, usize> = self.nodes.keys().map(|k| (k, 0)).collect();
        let mut users: BTreeMap<&NodeId, Vec<&NodeId>> = BTreeMap::new();
        for node in self.nodes.values() {
            let sources: BTreeSet<&NodeId> = node
                .inputs
                .values()
                .filter_map(|i| match i {
                    Input::Link { node: from, .. } if self.nodes.contains_key(from) => Some(from),
                    _ => None,
                })
                .collect();
            for from in sources {
                *indegree.get_mut(&node.id).expect("all nodes") += 1;
                users.entry(from).or_default().push(&node.id);
            }
        }
        let mut ready: Vec<&NodeId> = indegree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(k, _)| *k)
            .collect();
        while let Some(n) = ready.pop() {
            for u in users.get(n).into_iter().flatten() {
                let d = indegree.get_mut(u).expect("all nodes");
                *d -= 1;
                if *d == 0 {
                    ready.push(u);
                }
            }
            indegree.remove(n);
        }
        if !indegree.is_empty() {
            let ids: Vec<String> = indegree.keys().map(|k| format!("#{k}")).collect();
            diags.push(Diag::new(
                Code::Cycle,
                format!("the workflow has a cycle through {}", ids.join(", ")),
            ));
        }
        diags
    }
}
