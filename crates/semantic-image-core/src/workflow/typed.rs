//! Type checking and pruning (WORKFLOW_GRAPH_PLAN.md §4.4): a [`Graph`] → [`TypedGraph`].

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value as Json;

use super::diag::{Code, Diag, Diagnostics};
use super::graph::{Graph, Input, Node, NodeId};
use super::registry::{self, NodeSpec, Ty};

/// A literal input value, converted to its input's type.
#[derive(Debug, Clone, PartialEq)]
pub enum Lit {
    Int(i64),
    /// Also `u64` seeds above `i64::MAX`.
    UInt(u64),
    Float(f64),
    Str(String),
    Bool(bool),
}

impl Lit {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::UInt(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::UInt(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(v) => u64::try_from(*v).ok(),
            Self::UInt(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

/// A resolved input.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Link { node: NodeId, slot: u32, ty: Ty },
    Lit(Lit),
}

/// A typed node.
#[derive(Debug, Clone)]
pub struct TypedNode {
    pub id: NodeId,
    pub class: String,
    pub title: Option<String>,
    pub spec: &'static NodeSpec,
    pub inputs: BTreeMap<&'static str, Value>,
}

impl TypedNode {
    pub fn diag(&self, code: Code, message: impl Into<String>) -> Diag {
        Diag::new(code, message).at(&self.id, &self.class, self.title.as_deref())
    }

    pub fn link(&self, name: &str) -> Option<(&NodeId, u32)> {
        match self.inputs.get(name) {
            Some(Value::Link { node, slot, .. }) => Some((node, *slot)),
            _ => None,
        }
    }

    pub fn lit(&self, name: &str) -> Option<&Lit> {
        match self.inputs.get(name) {
            Some(Value::Lit(l)) => Some(l),
            _ => None,
        }
    }

    pub fn f64(&self, name: &str) -> f64 {
        self.lit(name).and_then(Lit::as_f64).unwrap_or(0.0)
    }

    pub fn i64(&self, name: &str) -> i64 {
        self.lit(name).and_then(Lit::as_i64).unwrap_or(0)
    }

    pub fn u64(&self, name: &str) -> u64 {
        self.lit(name).and_then(Lit::as_u64).unwrap_or(0)
    }

    pub fn str(&self, name: &str) -> &str {
        self.lit(name).and_then(Lit::as_str).unwrap_or("")
    }

    pub fn bool(&self, name: &str) -> bool {
        self.lit(name).and_then(Lit::as_bool).unwrap_or(false)
    }
}

/// The reachable part of a graph, typed, in topological order.
#[derive(Debug, Clone, Default)]
pub struct TypedGraph {
    pub order: Vec<NodeId>,
    pub nodes: BTreeMap<NodeId, TypedNode>,
    /// The output nodes (`SaveImage`, `PreviewImage`).
    pub outputs: Vec<NodeId>,
}

impl TypedGraph {
    pub fn get(&self, id: &NodeId) -> &TypedNode {
        &self.nodes[id]
    }

    /// The node feeding input `name` of `node`.
    pub fn source(&self, node: &TypedNode, name: &str) -> Option<(&TypedNode, u32)> {
        node.link(name)
            .and_then(|(id, slot)| self.nodes.get(id).map(|n| (n, slot)))
    }

    /// The nodes that read an output of `id`, with the input names.
    pub fn users(&self, id: &NodeId) -> Vec<(&TypedNode, &'static str)> {
        let mut out = vec![];
        for n in self.nodes.values() {
            for (name, v) in &n.inputs {
                if let Value::Link { node, .. } = v
                    && node == id
                {
                    out.push((n, *name));
                }
            }
        }
        out
    }
}

fn convert(node: &Node, name: &str, ty: Ty, v: &Json) -> Result<Lit, Box<Diag>> {
    let bad = |what: &str| {
        Box::new(
            node.diag(Code::TypeMismatch, format!("expected {what}, got {v}"))
                .input(name),
        )
    };
    match ty {
        Ty::Int => match v {
            Json::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Ok(Lit::Int(i))
                } else if let Some(u) = n.as_u64() {
                    Ok(Lit::UInt(u))
                } else {
                    let f = n.as_f64().unwrap_or(f64::NAN);
                    // Comfy converts with int(): accept integral floats.
                    match f.fract() == 0.0 && f.is_finite() {
                        true => Ok(Lit::Int(f as i64)),
                        false => Err(bad("an integer")),
                    }
                }
            }
            Json::String(s) => s
                .trim()
                .parse()
                .map(Lit::Int)
                .map_err(|_| bad("an integer")),
            Json::Bool(b) => Ok(Lit::Int(*b as i64)),
            _ => Err(bad("an integer")),
        },
        Ty::Float => match v {
            Json::Number(n) => Ok(Lit::Float(n.as_f64().unwrap_or(f64::NAN))),
            Json::String(s) => s
                .trim()
                .parse()
                .map(Lit::Float)
                .map_err(|_| bad("a number")),
            _ => Err(bad("a number")),
        },
        Ty::Bool => match v {
            Json::Bool(b) => Ok(Lit::Bool(*b)),
            _ => Err(bad("true or false")),
        },
        Ty::Str => match v {
            Json::String(s) => Ok(Lit::Str(s.clone())),
            Json::Number(n) => Ok(Lit::Str(n.to_string())),
            _ => Err(bad("a string")),
        },
        Ty::Enum(values) => match v {
            Json::String(s) if values.contains(&s.as_str()) => Ok(Lit::Str(s.clone())),
            Json::String(s) => Err(Box::new(
                node.diag(
                    Code::UnsupportedValue,
                    format!("{s:?} is not supported; supported: {}", values.join(", ")),
                )
                .input(name),
            )),
            _ => Err(bad("a string")),
        },
        _ => Err(Box::new(
            node.diag(
                Code::TypeMismatch,
                format!(
                    "expects a link to a {} output, got the literal {v}",
                    ty.name()
                ),
            )
            .input(name),
        )),
    }
}

/// Type-checks the ancestors of the output nodes; other nodes get an `Unused` warning and are
/// not checked.
pub fn type_check(graph: &Graph) -> Result<(TypedGraph, Diagnostics), Diagnostics> {
    let mut diags = Diagnostics::new();
    // Output nodes: known output classes.
    let outputs: Vec<NodeId> = graph
        .nodes
        .values()
        .filter(|n| registry::lookup(&n.class).is_some_and(|s| s.output_node))
        .map(|n| n.id.clone())
        .collect();
    if outputs.is_empty() {
        diags.push(
            Diag::new(Code::NoOutput, "the workflow has no output node")
                .hint("add a SaveImage (or PreviewImage) node"),
        );
        return Err(diags);
    }
    // Reachable: ancestors of outputs.
    let mut reachable = BTreeSet::new();
    let mut stack = outputs.clone();
    while let Some(id) = stack.pop() {
        if !reachable.insert(id.clone()) {
            continue;
        }
        if let Some(n) = graph.nodes.get(&id) {
            for input in n.inputs.values() {
                if let Input::Link { node, .. } = input
                    && graph.nodes.contains_key(node)
                {
                    stack.push(node.clone());
                }
            }
        }
    }
    for n in graph.nodes.values() {
        if !reachable.contains(&n.id) {
            diags.push(n.diag(
                Code::Unused,
                "no output depends on this node; it is ignored",
            ));
        }
    }
    // Specs.
    let mut specs = BTreeMap::new();
    for id in &reachable {
        let n = &graph.nodes[id];
        match registry::lookup(&n.class) {
            Some(s) => {
                specs.insert(id.clone(), s);
            }
            None => {
                let mut d = n.diag(
                    Code::UnknownNode,
                    format!("{} is not a supported node type", n.class),
                );
                if let Some(h) = registry::unsupported_hint(&n.class) {
                    d = d.hint(h);
                } else {
                    d = d.hint("GET /v1/workflows/nodes (or `semantic-image workflow nodes`) lists the supported nodes");
                }
                diags.push(d);
            }
        }
    }
    if diags.has_errors() {
        return Err(diags);
    }
    let mut typed = TypedGraph::default();
    for id in &reachable {
        let n = &graph.nodes[id];
        let spec = specs[id];
        let mut inputs = BTreeMap::new();
        for (name, input) in &n.inputs {
            let Some(is) = spec.input(name) else {
                diags.push(
                    n.diag(
                        Code::Ignored,
                        format!("unknown input of {}; ignored", n.class),
                    )
                    .input(name),
                );
                continue;
            };
            match input {
                Input::Link { node, slot } => {
                    let src = &graph.nodes[node];
                    let Some(src_spec) = specs.get(node) else {
                        continue;
                    };
                    let Some(&ty) = src_spec.outputs.get(*slot as usize) else {
                        diags.push(
                            n.diag(
                                Code::BadSlot,
                                format!(
                                    "links to output {slot} of #{} ({}), which has {} output(s)",
                                    src.id,
                                    src.class,
                                    src_spec.outputs.len()
                                ),
                            )
                            .input(name.as_str()),
                        );
                        continue;
                    };
                    if !is.ty.accepts(ty) {
                        diags.push(
                            n.diag(
                                Code::TypeMismatch,
                                format!(
                                    "expects {}, but #{} ({}) output {slot} is {}",
                                    is.ty.name(),
                                    src.id,
                                    src.class,
                                    ty.name()
                                ),
                            )
                            .input(name.as_str()),
                        );
                        continue;
                    }
                    inputs.insert(
                        is.name,
                        Value::Link {
                            node: node.clone(),
                            slot: *slot,
                            ty,
                        },
                    );
                }
                Input::Literal(v) => match convert(n, name, is.ty, v) {
                    Ok(l) => {
                        inputs.insert(is.name, Value::Lit(l));
                    }
                    Err(d) => diags.push(*d),
                },
            }
        }
        for is in spec.inputs {
            if inputs.contains_key(is.name) || n.inputs.contains_key(is.name) {
                continue;
            }
            match (is.default, is.required) {
                (Some(d), _) => {
                    let l = match d {
                        registry::Def::Int(v) => Lit::Int(v),
                        registry::Def::Float(v) => Lit::Float(v),
                        registry::Def::Str(v) => Lit::Str(v.to_string()),
                        registry::Def::Bool(v) => Lit::Bool(v),
                    };
                    inputs.insert(is.name, Value::Lit(l));
                }
                (None, true) => diags.push(
                    n.diag(
                        Code::MissingInput,
                        format!("the required input is missing ({})", is.ty.name()),
                    )
                    .input(is.name),
                ),
                (None, false) => {}
            }
        }
        typed.nodes.insert(
            id.clone(),
            TypedNode {
                id: id.clone(),
                class: n.class.clone(),
                title: n.title.clone(),
                spec,
                inputs,
            },
        );
    }
    if diags.has_errors() {
        return Err(diags);
    }
    // Topological order, ties by id.
    let mut done = BTreeSet::new();
    while done.len() < typed.nodes.len() {
        let next = typed
            .nodes
            .values()
            .find(|n| {
                !done.contains(&n.id)
                    && n.inputs.values().all(|v| match v {
                        Value::Link { node, .. } => done.contains(node),
                        Value::Lit(_) => true,
                    })
            })
            .map(|n| n.id.clone())
            .expect("acyclic (checked when parsing)");
        typed.order.push(next.clone());
        done.insert(next);
    }
    typed.outputs = outputs
        .into_iter()
        .filter(|o| typed.nodes.contains_key(o))
        .collect();
    Ok((typed, diags))
}
