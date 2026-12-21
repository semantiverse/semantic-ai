//! Workflows on the command line and in the server (WORKFLOW_GRAPH_PLAN.md §9): the file
//! resolver (models directory and Hugging Face cache, by file name only, never downloading),
//! workflow presets (`<models>/Workflows/*.json|*.png` + an optional `<stem>.toml` sidecar),
//! preset exports, and the `workflow` subcommand.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use semantic_image_core::gguf_meta::ModelFamily;
use semantic_image_core::workflow::{
    self, Diagnostics, FileKind, FileRef, Graph, ModelSetRef, OpGraph, Resolver, build,
    ops::RefAdapterRef,
};
use semantic_image_local::{GenerateRequest, ModelPaths};

use crate::presets::{self, Kind};

fn kind(k: FileKind) -> Kind {
    match k {
        FileKind::DiffusionModel => Kind::Dit,
        FileKind::TextEncoder => Kind::TextEncoder,
        FileKind::Vae => Kind::Vae,
        FileKind::Lora => Kind::Lora,
        FileKind::Vision => Kind::Vision,
        FileKind::Upscaler => Kind::Upscaler,
    }
}

/// A file name of a workflow: a plain name (ComfyUI subfolders like `flux/x.gguf` are
/// reduced to their file name); `..` and absolute paths are rejected.
pub fn safe_name(name: &str) -> Result<&str, String> {
    let p = Path::new(name);
    if p.is_absolute() || name.starts_with('/') || name.starts_with('\\') {
        return Err("absolute paths are not accepted; use the file name".into());
    }
    if p.components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
        || name.contains("..")
    {
        return Err("`..` is not accepted in file names".into());
    }
    p.file_name()
        .and_then(|f| f.to_str())
        .ok_or_else(|| "an empty file name".into())
}

/// Resolves workflow file names in the models directory (our layout and ComfyUI's folder
/// names) and the download cache. Never downloads.
pub struct ModelsResolver<'a> {
    pub models_dir: Option<&'a Path>,
}

impl ModelsResolver<'_> {
    fn find(&self, k: Kind, name: &str) -> Option<PathBuf> {
        if let Some(p) = presets::in_models_dir(self.models_dir, k, name) {
            return Some(p);
        }
        // Catalog files with this name in the download cache.
        let catalog = presets::all_presets()
            .flat_map(|p| {
                let mut v = vec![p.dit];
                v.extend(p.loras.iter().map(|(f, _)| *f));
                if let Some(r) = p.reference {
                    v.extend([r.adapter, r.vision]);
                }
                v
            })
            .chain([
                presets::vae(),
                presets::vae_for(ModelFamily::Moss),
                presets::anima_te(),
                presets::moss_te(),
                presets::moss_tokenizer(),
                presets::tokenizer(),
                presets::t5_tokenizer(),
                presets::vision_projector(),
                presets::reid_adapter(),
            ])
            .chain([presets::TeQuant::Q8.file(), presets::TeQuant::Q4km.file()])
            .chain(presets::upscalers().iter().map(|u| u.file));
        for f in catalog {
            if f.local_names.contains(&name)
                && let presets::Status::Local(p) | presets::Status::Cached(p) =
                    f.status(self.models_dir)
            {
                return Some(p);
            }
        }
        None
    }
}

impl Resolver for ModelsResolver<'_> {
    fn resolve(&self, k: FileKind, name: &str) -> Result<PathBuf, String> {
        let name = safe_name(name)?;
        let kinds: &[Kind] = match k {
            FileKind::Lora => &[Kind::Lora, Kind::Adapter],
            _ => &[kind(k)],
        };
        for &kk in kinds {
            if let Some(p) = self.find(kk, name) {
                return Ok(p);
            }
        }
        Err(match self.models_dir {
            Some(d) => format!(
                "searched {} ({}) and the download cache; workflows never download",
                d.display(),
                k.comfy_folders().join(", ")
            ),
            None => "no models directory; workflows never download".into(),
        })
    }

    fn family(&self, dit: &str) -> Option<ModelFamily> {
        let p = self.resolve(FileKind::DiffusionModel, dit).ok()?;
        semantic_image_local::detect_family(&p).ok()
    }

    fn is_reference_adapter(&self, lora: &str) -> bool {
        safe_name(lora).is_ok_and(|n| presets::reid_adapter().local_names.contains(&n))
    }

    fn upscaler_scale(&self, model: &str) -> Option<u32> {
        let p = self.resolve(FileKind::Upscaler, model).ok()?;
        semantic_image_local::upscale::detect(&p)
            .ok()
            .map(|a| a.scale() as u32)
    }

    fn vision_for(&self, set: &ModelSetRef) -> Option<FileRef> {
        if let Some(v) = set.reference.as_ref().and_then(|r| r.vision.clone()) {
            return Some(v);
        }
        for name in presets::vision_projector().local_names {
            if self.find(Kind::Vision, name).is_some() {
                return Some(FileRef::Name(name.to_string()));
            }
        }
        // The text encoder file, if it carries the vision tower (ComfyUI's Qwen3-VL files).
        let te = self
            .resolve(FileKind::TextEncoder, &set.te.as_input())
            .ok()?;
        let src = semantic_image_local::weights::open(&te).ok()?;
        src.list()
            .iter()
            .any(|m| m.name.contains("visual."))
            .then(|| set.te.clone())
    }
}

/// The model files of a resolved op graph (see [`workflow::resolve_files`]).
pub fn model_paths(ops: &OpGraph, models_dir: Option<&Path>, offline: bool) -> Result<ModelPaths> {
    let path = |f: &FileRef| -> Result<PathBuf> {
        f.path()
            .map(Path::to_path_buf)
            .with_context(|| format!("{f} is not resolved"))
    };
    let set = &ops.set;
    let dit = path(&set.dit)?;
    let te = path(&set.te)?;
    let family = semantic_image_local::detect_family(&dit)?;
    let tokenizer = match (family, te.extension().is_some_and(|e| e == "gguf")) {
        (ModelFamily::Moss, _) | (_, false) => Some(crate::find_tokenizer_for(
            family, &te, models_dir, !offline,
        )?),
        (_, true) => None,
    };
    let t5_tokenizer = match family {
        ModelFamily::Anima => Some(presets::t5_tokenizer().obtain(models_dir, !offline)?),
        ModelFamily::Krea2 | ModelFamily::Moss => None,
    };
    Ok(ModelPaths {
        dit,
        text_encoder: te,
        tokenizer,
        t5_tokenizer,
        loras: set
            .loras
            .iter()
            .map(|(f, s)| Ok(semantic_image_local::LoraSpec::new(path(f)?, *s)))
            .collect::<Result<_>>()?,
        vae: path(&set.vae)?,
        reference: match &set.reference {
            Some(r) => Some(semantic_image_local::pipeline::ReferencePaths {
                adapter: path(&r.adapter)?,
                adapter_strength: r.strength,
                vision: path(r.vision.as_ref().context("no vision tower")?)?,
                // The recipe the workflow's reference set names (ReID without one).
                recipe: match ops.ops.iter().find_map(|o| match &o.op {
                    semantic_image_core::workflow::Op::PrepareReferences { recipe, .. } => {
                        Some(recipe.as_str())
                    }
                    _ => None,
                }) {
                    Some(name) => semantic_image_local::reference::recipe_by_name(name)
                        .with_context(|| format!("unknown reference recipe {name:?}"))?,
                    None => semantic_image_local::reference::REID,
                },
            }),
            None => None,
        },
    })
}

/// Reads a workflow file (API JSON, or a PNG with a `prompt` chunk).
pub fn read(path: &Path) -> Result<Graph> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Graph::from_bytes(&bytes).map_err(|d| anyhow::anyhow!("{}:\n{d}", path.display()))
}

/// Compiles a workflow and resolves its files; the error lists every diagnostic.
pub fn compile_resolved(
    graph: &Graph,
    models_dir: Option<&Path>,
) -> Result<(OpGraph, Diagnostics), Diagnostics> {
    let resolver = ModelsResolver { models_dir };
    let (mut ops, mut warnings) = workflow::compile(graph, &resolver)?;
    let missing = workflow::resolve_files(&mut ops, &resolver);
    if missing.has_errors() {
        warnings.extend(missing);
        return Err(Diagnostics(
            warnings.0.into_iter().filter(|d| !d.is_warning()).collect(),
        ));
    }
    Ok((ops, warnings))
}

// ---- workflow presets ------------------------------------------------------------------

/// A workflow file of the models directory, served as preset `wf-<slug>`.
#[derive(Debug, Clone)]
pub struct WorkflowPreset {
    pub id: String,
    pub name: String,
    pub description: String,
    pub example_prompt: Option<String>,
    pub graph: Graph,
    /// Sidecar `[bind]`: parameter → `"node.input"`.
    pub bind: BTreeMap<String, String>,
    pub path: PathBuf,
}

#[derive(serde::Deserialize, Default)]
struct Sidecar {
    name: Option<String>,
    description: Option<String>,
    example_prompt: Option<String>,
    #[serde(default)]
    bind: BTreeMap<String, String>,
}

/// The workflow presets in `<models_dir>/Workflows/` (unreadable ones are skipped with a
/// warning).
pub fn discover(models_dir: Option<&Path>) -> Vec<WorkflowPreset> {
    let Some(dir) = models_dir.map(|d| d.join("Workflows")) else {
        return vec![];
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return vec![];
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json" || e == "png"))
        .collect();
    files.sort();
    let mut out: Vec<WorkflowPreset> = vec![];
    for path in files {
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let graph = match read(&path) {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!("skipping workflow {}: {e:#}", path.display());
                continue;
            }
        };
        let sidecar_path = path.with_extension("toml");
        let sidecar: Sidecar = match std::fs::read_to_string(&sidecar_path) {
            Ok(s) => match toml::from_str(&s) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("ignoring {}: {e}", sidecar_path.display());
                    Sidecar::default()
                }
            },
            Err(_) => Sidecar::default(),
        };
        let id = format!("wf-{}", presets::slug(&stem));
        if out.iter().any(|w| w.id == id) {
            continue;
        }
        out.push(WorkflowPreset {
            id,
            name: sidecar.name.unwrap_or_else(|| stem.clone()),
            description: sidecar
                .description
                .unwrap_or_else(|| format!("Workflow {}", path.display())),
            example_prompt: sidecar.example_prompt,
            graph,
            bind: sidecar.bind,
            path,
        });
    }
    out
}

// ---- preset exports --------------------------------------------------------------------

/// The request of a preset with its defaults and example prompt (what `workflow export`
/// and `GET /v1/presets/{id}/workflow` serialise).
pub fn preset_request(preset: &presets::Preset) -> GenerateRequest {
    GenerateRequest {
        prompt: preset.prompt(preset.example_prompt.unwrap_or("")),
        negative: preset.negative.map(str::to_string),
        width: preset.width,
        height: preset.height,
        steps: preset.steps,
        cfg: preset.cfg,
        cfg_until: preset.cfg_until,
        uncond_skip: preset.uncond_skip.map(presets::UncondSkipCap::spec),
        sampler: preset.sampler,
        scheduler: preset.scheduler,
        shift: preset.shift,
        multires: preset.multires.and_then(|(low, steps)| {
            let ratio = low as f64 / preset.width.max(preset.height) as f64;
            let r16 = |v: f64| ((v / 16.0).round() as u32).max(1) * 16;
            let (lw, lh) = (
                r16(preset.width as f64 * ratio),
                r16(preset.height as f64 * ratio),
            );
            (lw < preset.width && lh < preset.height).then_some(semantic_image_local::MultiRes {
                width: lw,
                height: lh,
                steps,
                mode: semantic_image_local::MultiResMode::Renoise,
                upscale: semantic_image_local::LatentUpscale::Bicubic,
            })
        }),
        ..Default::default()
    }
}

/// A preset's model set by catalog file names (portable; nothing is resolved).
pub fn preset_set(preset: &presets::Preset, te: presets::ModelFile) -> ModelSetRef {
    let name = |f: &presets::ModelFile| FileRef::Name(f.local_names[0].to_string());
    ModelSetRef {
        dit: name(&preset.dit),
        te: name(&te),
        vae: name(&presets::vae_for(preset.family)),
        loras: preset.loras.iter().map(|(f, s)| (name(f), *s)).collect(),
        reference: preset.reference.map(|r| RefAdapterRef {
            adapter: name(&r.adapter),
            strength: r.adapter_strength,
            vision: Some(name(&r.vision)),
        }),
        upscaler: None,
    }
}

/// The default text encoder file of a family.
pub fn default_te(family: ModelFamily) -> presets::ModelFile {
    match family {
        ModelFamily::Krea2 => presets::TeQuant::Q8.file(),
        ModelFamily::Anima => presets::anima_te(),
        ModelFamily::Moss => presets::moss_te(),
    }
}

fn inpaint_recipe(name: &str) -> bool {
    semantic_image_local::reference::recipe_by_name(name).is_some_and(|r| r.inpaint)
}

/// The ComfyUI workflow of a preset (reference modes get one `ref_1` view; inpainting modes
/// an `init` image and a `mask`).
pub fn preset_graph(preset: &presets::Preset) -> Graph {
    let mut req = preset_request(preset);
    let recipe = preset.reference.as_ref().map_or("reid-r32", |r| r.recipe);
    let (mut job, _) = req.clone().as_description(1, recipe);
    if let Some(r) = preset
        .reference
        .as_ref()
        .filter(|_| !inpaint_recipe(recipe))
    {
        job.references = Some(build::RefDesc {
            recipe: r.recipe.to_string(),
            inputs: vec![build::ref_input(0)],
            crops: vec![None],
        });
    }
    if inpaint_recipe(recipe) {
        job.init = Some(build::InitDesc {
            input: build::INIT_INPUT.into(),
            strength: 1.0,
            mask: Some(build::MaskDesc {
                input: build::MASK_INPUT.into(),
                blur: semantic_image_local::DEFAULT_MASK_BLUR,
                edit: Some(recipe.to_string()),
            }),
        });
    }
    req.seed = 0;
    let set = preset_set(preset, default_te(preset.family));
    build::portable(&build::request_graph(&job, &set, Some(preset.family)))
}

/// The static plan outline of a preset request (for ETAs before the job reaches the worker).
pub fn request_outline(
    req: &GenerateRequest,
    n: u32,
    preset: &presets::Preset,
) -> Option<semantic_image_local::exec::PlanOutline> {
    let recipe = preset.reference.as_ref().map_or("reid-r32", |r| r.recipe);
    let (mut job, _) = req.as_description(n, recipe);
    if let (Some(r), Some(refs)) = (&preset.reference, job.references.as_mut()) {
        refs.recipe = r.recipe.to_string();
    }
    let mut set = preset_set(preset, default_te(preset.family));
    set.upscaler = req
        .upscale
        .as_ref()
        .map(|u| FileRef::Path(u.weights.clone()));
    let graph = build::request_graph(&job, &set, Some(preset.family));
    let (ops, _) = workflow::compile(&graph, &workflow::PathResolver).ok()?;
    Some(semantic_image_local::exec::plan::static_outline(&ops))
}

// ---- the `workflow` subcommand -----------------------------------------------------------

/// `workflow check FILE [--plan]`.
pub fn check(path: &Path, plan: bool, models_dir: Option<&Path>) -> Result<()> {
    let graph = read(path)?;
    let (ops, warnings) = match compile_resolved(&graph, models_dir) {
        Ok(r) => r,
        Err(d) => bail!("{}:\n{d}", path.display()),
    };
    for w in warnings.warnings() {
        eprintln!("warning[{}]: {w}", w.code.name());
    }
    println!("{}", ops.summary());
    if plan {
        println!("\nops:\n{ops}");
        // The plan against nothing resident (a fresh process), without loading anything.
        let paths = model_paths(&ops, models_dir, true)?;
        let mut opts =
            semantic_image_local::PipelineOptions::new(semantic_image_local::Device::Cpu);
        opts.memory_headroom = None;
        let pipeline = semantic_image_local::Txt2Img::new(paths, opts)?;
        let inputs = placeholder_inputs(&ops);
        match pipeline.plan_ops(&ops, &inputs) {
            Ok(p) => println!("plan:\n{p}"),
            Err(e) => println!("plan: {e}"),
        }
    }
    Ok(())
}

/// 1×1 stand-ins for the inputs (plans that only need names and shapes).
fn placeholder_inputs(ops: &OpGraph) -> semantic_image_local::exec::Inputs {
    ops.input_names()
        .into_iter()
        .map(|n| {
            let img = semantic_image_local::RgbImage::new(256, 256, vec![128; 256 * 256 * 3])
                .expect("valid");
            (
                n.to_string(),
                semantic_image_local::exec::InputImage::Rgb(img),
            )
        })
        .collect()
}

/// `workflow export PRESET`.
pub fn export(preset: &str, out: Option<&Path>) -> Result<()> {
    let preset = presets::preset(preset)?;
    let text = serde_json::to_string_pretty(&preset_graph(preset).to_json())? + "\n";
    match out {
        Some(p) => std::fs::write(p, text).with_context(|| format!("writing {}", p.display()))?,
        None => print!("{text}"),
    }
    Ok(())
}

/// `workflow nodes`.
pub fn nodes() -> Result<()> {
    for n in semantic_image_core::workflow::registry::NODES {
        let inputs: Vec<String> = n
            .inputs
            .iter()
            .map(|i| match i.required {
                true => i.name.to_string(),
                false => format!("[{}]", i.name),
            })
            .collect();
        let outputs: Vec<&str> = n.outputs.iter().map(|t| t.name()).collect();
        println!(
            "{}{} ({}) -> {}\n    {}",
            n.class,
            if n.native { " [native]" } else { "" },
            inputs.join(", "),
            if outputs.is_empty() {
                "output".to_string()
            } else {
                outputs.join(", ")
            },
            n.doc
        );
    }
    Ok(())
}

/// The images of a workflow from `--input-dir`, by `LoadImage` name (file names only).
pub fn input_images(
    ops: &OpGraph,
    dir: Option<&Path>,
) -> Result<semantic_image_local::exec::Inputs> {
    let mut inputs = semantic_image_local::exec::Inputs::new();
    for name in ops.input_names() {
        let file = safe_name(name).map_err(|e| anyhow::anyhow!("LoadImage {name:?}: {e}"))?;
        let Some(dir) = dir else {
            bail!("the workflow loads the image {name:?}: pass --input-dir");
        };
        let path = dir.join(file);
        let bytes =
            std::fs::read(&path).with_context(|| format!("MissingImage: {}", path.display()))?;
        let source = semantic_image_core::reference::SourceImage::decode(
            &bytes,
            &Default::default(),
            semantic_image_core::reference::AlphaMode::Drop,
        )
        .with_context(|| format!("decoding {}", path.display()))?;
        inputs.insert(
            name.to_string(),
            semantic_image_local::exec::InputImage::Source(source),
        );
    }
    Ok(inputs)
}
