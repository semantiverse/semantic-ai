//! Workflow diagnostics (WORKFLOW_GRAPH_PLAN.md §9 "Diagnostics").
//!
//! Every message names the node as `#12 "Upscale Latent" (LatentUpscale).upscale_method`,
//! states what is supported and, where one helps, gives a hint.

use std::fmt;

use super::graph::NodeId;

/// The kind of a diagnostic (stable names, part of the HTTP API).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Code {
    Parse,
    UiFormat,
    TooLarge,
    DanglingLink,
    BadSlot,
    Cycle,
    NoOutput,
    UnknownNode,
    TypeMismatch,
    MissingInput,
    UnsupportedValue,
    UnsupportedTopology,
    FamilyMismatch,
    MissingFile,
    MissingImage,
    /// Warning: a node no output depends on (not checked).
    Unused,
    /// Warning: an input or node that is accepted but has no effect.
    Ignored,
}

impl Code {
    pub fn name(self) -> &'static str {
        match self {
            Self::Parse => "Parse",
            Self::UiFormat => "UiFormat",
            Self::TooLarge => "TooLarge",
            Self::DanglingLink => "DanglingLink",
            Self::BadSlot => "BadSlot",
            Self::Cycle => "Cycle",
            Self::NoOutput => "NoOutput",
            Self::UnknownNode => "UnknownNode",
            Self::TypeMismatch => "TypeMismatch",
            Self::MissingInput => "MissingInput",
            Self::UnsupportedValue => "UnsupportedValue",
            Self::UnsupportedTopology => "UnsupportedTopology",
            Self::FamilyMismatch => "FamilyMismatch",
            Self::MissingFile => "MissingFile",
            Self::MissingImage => "MissingImage",
            Self::Unused => "Unused",
            Self::Ignored => "Ignored",
        }
    }

    /// Whether diagnostics of this code are warnings (the workflow still runs).
    pub fn is_warning(self) -> bool {
        matches!(self, Self::Unused | Self::Ignored)
    }
}

/// One diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct Diag {
    pub code: Code,
    /// The node it is about, with its class and title.
    pub node: Option<NodeId>,
    pub class: Option<String>,
    pub title: Option<String>,
    /// The input it is about.
    pub input: Option<String>,
    pub message: String,
    pub hint: Option<String>,
}

impl Diag {
    pub fn new(code: Code, message: impl Into<String>) -> Self {
        Self {
            code,
            node: None,
            class: None,
            title: None,
            input: None,
            message: message.into(),
            hint: None,
        }
    }

    pub fn at(mut self, node: &NodeId, class: &str, title: Option<&str>) -> Self {
        self.node = Some(node.clone());
        self.class = Some(class.to_string());
        self.title = title.map(str::to_string);
        self
    }

    pub fn input(mut self, input: impl Into<String>) -> Self {
        self.input = Some(input.into());
        self
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn is_warning(&self) -> bool {
        self.code.is_warning()
    }

    /// `#12 "Title" (Class).input`, or what of it is known.
    pub fn location(&self) -> String {
        let mut s = String::new();
        if let Some(node) = &self.node {
            s.push_str(&format!("#{}", node.0));
            if let Some(title) = &self.title {
                s.push_str(&format!(" {title:?}"));
            }
            if let Some(class) = &self.class {
                s.push_str(&format!(" ({class})"));
            }
        }
        if let Some(input) = &self.input {
            s.push('.');
            s.push_str(input);
        }
        s
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "code": self.code.name(),
            "severity": if self.is_warning() { "warning" } else { "error" },
            "node": self.node.as_ref().map(|n| n.0.clone()),
            "class": self.class,
            "title": self.title,
            "input": self.input,
            "message": self.message,
            "hint": self.hint,
            "text": self.to_string(),
        })
    }
}

impl fmt::Display for Diag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let location = self.location();
        if !location.is_empty() {
            write!(f, "{location}: ")?;
        }
        f.write_str(&self.message)?;
        if let Some(hint) = &self.hint {
            write!(f, " (hint: {hint})")?;
        }
        Ok(())
    }
}

/// The diagnostics of a workflow: errors and warnings, in the order found.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Diagnostics(pub Vec<Diag>);

impl Diagnostics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn one(d: Diag) -> Self {
        Self(vec![d])
    }

    pub fn push(&mut self, d: Diag) {
        self.0.push(d);
    }

    pub fn extend(&mut self, other: Diagnostics) {
        self.0.extend(other.0);
    }

    pub fn has_errors(&self) -> bool {
        self.0.iter().any(|d| !d.is_warning())
    }

    pub fn errors(&self) -> impl Iterator<Item = &Diag> {
        self.0.iter().filter(|d| !d.is_warning())
    }

    pub fn warnings(&self) -> impl Iterator<Item = &Diag> {
        self.0.iter().filter(|d| d.is_warning())
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether any diagnostic has `code`.
    pub fn has(&self, code: Code) -> bool {
        self.0.iter().any(|d| d.code == code)
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::Value::Array(self.0.iter().map(Diag::to_json).collect())
    }
}

impl fmt::Display for Diagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            let kind = if d.is_warning() { "warning" } else { "error" };
            write!(f, "{kind}[{}]: {d}", d.code.name())?;
        }
        Ok(())
    }
}

impl std::error::Error for Diagnostics {}
