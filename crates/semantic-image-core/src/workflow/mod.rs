//! Workflow graphs (WORKFLOW_GRAPH_PLAN.md): every generation runs as a graph in ComfyUI API
//! format, through
//!
//! 1. [`graph`]: parsing (JSON, the PNG `prompt` chunk) and structural checks;
//! 2. [`typed`]: type checking against the [`registry`] and pruning to the outputs;
//! 3. [`fuse`]: rewrite rules from node patterns to fused ops ([`ops::OpGraph`]);
//!
//! then, in the engine (`semantic-image-local::exec`), a memory-aware plan and its
//! interpreter. [`build`] makes the graph of a request or preset (the only producer of graphs
//! from presets, the API and the CLI), and [`bind`] sets API parameters on a user workflow.
//!
//! This layer is tensor-free.

pub mod bind;
pub mod build;
pub mod diag;
pub mod fuse;
pub mod graph;
pub mod ops;
pub mod registry;
pub mod typed;

#[cfg(test)]
mod tests;

use std::path::PathBuf;

pub use diag::{Code, Diag, Diagnostics};
pub use graph::{Graph, Input, JobOptions, Node, NodeId};
pub use ops::{FileKind, FileRef, ModelRole, ModelSetRef, Op, OpGraph, OpNode, SlotId};

use crate::gguf_meta::ModelFamily;

/// Resolves model file names of a workflow and answers what fusion needs to know about the
/// files without loading them.
pub trait Resolver {
    /// The file of a name (ComfyUI-style: a file name in the folders of `kind`), or a message
    /// naming the places searched.
    fn resolve(&self, kind: FileKind, name: &str) -> Result<PathBuf, String>;

    /// The family of a diffusion model, if known (from the file header).
    fn family(&self, dit: &str) -> Option<ModelFamily> {
        let _ = dit;
        None
    }

    /// Whether a LoRA is a reference recipe's adapter (it then becomes the unmerged adapter
    /// instead of a merged LoRA).
    fn is_reference_adapter(&self, lora: &str) -> bool {
        let _ = lora;
        false
    }

    /// The scale of an upscaler (from its tensors).
    fn upscaler_scale(&self, model: &str) -> Option<u32> {
        let _ = model;
        None
    }

    /// The vision tower to use with a reference adapter when the workflow does not name one.
    fn vision_for(&self, set: &ModelSetRef) -> Option<FileRef> {
        let _ = set;
        None
    }
}

/// Takes names as paths: absolute or relative to the working directory (for graphs the
/// engine builds from requests; never for user workflows).
pub struct PathResolver;

impl Resolver for PathResolver {
    fn resolve(&self, _: FileKind, name: &str) -> Result<PathBuf, String> {
        Ok(PathBuf::from(name))
    }

    fn vision_for(&self, set: &ModelSetRef) -> Option<FileRef> {
        set.reference.as_ref().and_then(|r| r.vision.clone())
    }
}

/// Parses, type-checks and fuses a graph. Warnings come with the result.
pub fn compile(
    graph: &Graph,
    resolver: &dyn Resolver,
) -> Result<(OpGraph, Diagnostics), Diagnostics> {
    let structure = graph.check_structure();
    if structure.has_errors() {
        return Err(structure);
    }
    let (typed, mut diags) = typed::type_check(graph)?;
    match fuse::fuse(&typed, &graph.extra, resolver) {
        Ok((ops, d)) => {
            diags.extend(d);
            Ok((ops, diags))
        }
        Err(d) => {
            diags.extend(d);
            Err(diags)
        }
    }
}

/// Resolves every file of the op graph's model set to a path (`MissingFile` errors name what
/// is missing and where it was searched).
pub fn resolve_files(ops: &mut OpGraph, resolver: &dyn Resolver) -> Diagnostics {
    let mut diags = Diagnostics::new();
    if let Some(r) = &ops.set.reference
        && r.vision.is_none()
    {
        let vision = resolver.vision_for(&ops.set);
        if let Some(r) = ops.set.reference.as_mut() {
            r.vision = vision;
        }
        if ops
            .set
            .reference
            .as_ref()
            .is_some_and(|r| r.vision.is_none())
        {
            diags.push(Diag::new(
                Code::MissingFile,
                "the reference adapter needs a vision tower (the Qwen3-VL projector), none found",
            ));
        }
    }
    let mut resolve = |kind: FileKind, f: &mut FileRef| {
        if let FileRef::Name(name) = f {
            if name.is_empty() {
                diags.push(Diag::new(
                    Code::MissingFile,
                    format!("the workflow names no {}", kind.label()),
                ));
                return;
            }
            match resolver.resolve(kind, name) {
                Ok(p) => *f = FileRef::Path(p),
                Err(m) => diags.push(Diag::new(
                    Code::MissingFile,
                    format!("{} {name:?} not found: {m}", kind.label()),
                )),
            }
        }
    };
    let set = &mut ops.set;
    resolve(FileKind::DiffusionModel, &mut set.dit);
    resolve(FileKind::TextEncoder, &mut set.te);
    resolve(FileKind::Vae, &mut set.vae);
    for (f, _) in &mut set.loras {
        resolve(FileKind::Lora, f);
    }
    if let Some(r) = &mut set.reference {
        resolve(FileKind::Lora, &mut r.adapter);
        if let Some(v) = &mut r.vision {
            resolve(FileKind::Vision, v);
        }
    }
    if let Some(u) = &mut set.upscaler {
        resolve(FileKind::Upscaler, u);
    }
    diags
}
