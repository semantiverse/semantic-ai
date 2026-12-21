//! The model catalog: models, modes, example prompts, shared components, upscalers and their
//! download sources, read from YAML (format: `catalog/README.md`).
//!
//! Built in are `catalog/public.yaml` and, when it exists at build time, the git-ignored
//! `catalog/private.yaml` merged on top of it. `--catalog FILE` (or [`CATALOG_ENV`]) loads one
//! file instead of both.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow, bail};
use indexmap::IndexMap;
use semantic_image_core::gguf_meta::ModelFamily;
use semantic_image_core::hub::ModelRef;
use semantic_image_local::{SamplerKind, Scheduler};
use serde::{Deserialize, Deserializer, de::Error as _};

use crate::presets::{Kind, Mode, ModelEntry, ModelFile, ReferenceCap, UpscalerEntry, slug};

/// The public catalog.
pub const PUBLIC: &str = include_str!("../catalog/public.yaml");

include!(concat!(env!("OUT_DIR"), "/private_catalog.rs"));

/// The environment variable naming a catalog file to use instead of the built-in one.
pub const CATALOG_ENV: &str = "SEMANTIC_IMAGE_CATALOG";

/// File ids the code looks up (`files:`); every catalog must define them.
pub const COMPONENTS: &[&str] = &[
    "vae",
    "te-q8",
    "te-q4km",
    "anima-te",
    "tokenizer",
    "t5-tokenizer",
    "vision-projector",
    "reid-adapter",
    "moss-te",
    "moss-vae",
    "moss-tokenizer",
];

// ---- The file format -------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogDef {
    default_preset: Option<String>,
    #[serde(default)]
    aliases: IndexMap<String, String>,
    #[serde(default)]
    files: IndexMap<String, FileDef>,
    #[serde(default)]
    references: IndexMap<String, ReferenceDef>,
    #[serde(default)]
    prompts: IndexMap<String, String>,
    #[serde(default)]
    negatives: IndexMap<String, String>,
    #[serde(default)]
    modes: IndexMap<String, ModeDef>,
    #[serde(default)]
    families: IndexMap<FamilyDef, FamilyEntryDef>,
    #[serde(default)]
    models: Vec<ModelDef>,
    #[serde(default)]
    upscalers: Vec<UpscalerDef>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileDef {
    kind: Kind,
    hf: Option<HfDef>,
    civitai: Option<CivitaiDef>,
    /// Defaults to the file name of the source.
    #[serde(default)]
    local_names: Vec<String>,
    size_gb: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfDef {
    repo: String,
    path: String,
    revision: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct CivitaiDef {
    /// The Civitai model id (informational; downloads go by version and file).
    #[allow(dead_code)]
    model: Option<u64>,
    version: u64,
    file: Option<u64>,
    name: Option<String>,
    sha256: Option<String>,
    host: Option<String>,
}

/// A file id of `files:`, or a file defined in place.
#[derive(Debug, Clone)]
enum FileRef {
    Id(String),
    Inline(Box<FileDef>),
}

impl<'de> Deserialize<'de> for FileRef {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match serde_yaml_ng::Value::deserialize(d)? {
            serde_yaml_ng::Value::String(id) => Ok(Self::Id(id)),
            v => from_value(v)
                .map(|f| Self::Inline(Box::new(f)))
                .map_err(D::Error::custom),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceDef {
    recipe: String,
    adapter: FileRef,
    adapter_strength: f32,
    vision: FileRef,
    max_images: usize,
    validated_images: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SamplerDef {
    ErSde,
    Euler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SchedulerDef {
    Normal,
    Simple,
    Beta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FamilyDef {
    Krea2,
    Anima,
    Moss,
}

impl FamilyDef {
    fn family(self) -> ModelFamily {
        match self {
            Self::Krea2 => ModelFamily::Krea2,
            Self::Anima => ModelFamily::Anima,
            Self::Moss => ModelFamily::Moss,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct MultiresDef {
    size: u32,
    steps: u32,
}

/// Skip-layer guidance on the negative branch (`SkipLayerGuidanceDiTSimple`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct UncondSkipDef {
    layers: Vec<usize>,
    #[serde(default)]
    start: f64,
    #[serde(default = "one")]
    end: f64,
}

fn one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LoraDef {
    file: FileRef,
    strength: f32,
}

/// A mode; every field may come from `base` (a mode of `modes:`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModeDef {
    base: Option<String>,
    name: Option<String>,
    description: Option<String>,
    steps: Option<u32>,
    cfg: Option<f32>,
    sampler: Option<SamplerDef>,
    scheduler: Option<SchedulerDef>,
    shift: Option<f64>,
    size: Option<[u32; 2]>,
    multires: Option<MultiresDef>,
    loras: Option<Vec<LoraDef>>,
    /// An id of `negatives:`.
    negative: Option<String>,
    cfg_until: Option<f32>,
    uncond_skip: Option<UncondSkipDef>,
    prompt_prefix: Option<String>,
    /// An id of `prompts:`.
    prompt: Option<String>,
    dit: Option<FileRef>,
    /// An id of `references:`.
    reference: Option<String>,
}

/// A mode of `modes:` by id, or a mode defined in place.
#[derive(Debug, Clone)]
enum ModeRef {
    Id(String),
    Inline(Box<ModeDef>),
}

impl<'de> Deserialize<'de> for ModeRef {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match serde_yaml_ng::Value::deserialize(d)? {
            serde_yaml_ng::Value::String(id) => Ok(Self::Id(id)),
            v => from_value(v)
                .map(|m| Self::Inline(Box::new(m)))
                .map_err(D::Error::custom),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct FamilyEntryDef {
    modes: Vec<String>,
    prompt: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelDef {
    id: String,
    /// Insert after this model instead of at the end (when merging a second file).
    after: Option<String>,
    name: Option<String>,
    description: Option<String>,
    family: Option<FamilyDef>,
    dit: Option<FileRef>,
    modes: Option<Vec<ModeRef>>,
    /// An id of `prompts:`.
    prompt: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct UpscalerDef {
    id: String,
    name: String,
    description: String,
    scale: u32,
    file: FileRef,
}

// ---- Parsing and merging -----------------------------------------------------------------

/// Marks the path inside a value deserialized in place (a [`FileRef`] or [`ModeRef`]) in an
/// error message, for [`parse`].
const MARK: char = '\u{1}';

/// Deserializes a part of the file held as a value, with the path inside it in the error.
fn from_value<T: serde::de::DeserializeOwned>(v: serde_yaml_ng::Value) -> Result<T, String> {
    serde_path_to_error::deserialize(v).map_err(|e| {
        let path = e.path().to_string();
        let inner = e.into_inner().to_string();
        match path.as_str() {
            "." | "" => format!("{MARK}{MARK}{inner}"),
            _ => format!("{MARK}.{path}{MARK}{inner}"),
        }
    })
}

/// Parses one catalog file; errors name the file, the YAML path and the line.
fn parse(source: &str, text: &str) -> Result<CatalogDef> {
    let de = serde_yaml_ng::Deserializer::from_str(text);
    serde_path_to_error::deserialize(de).map_err(|e| {
        let mut path = e.path().to_string();
        let inner = e.into_inner();
        let line = inner
            .location()
            .map(|l| format!(" (line {}, column {})", l.line(), l.column()))
            .unwrap_or_default();
        let shown = inner.to_string();
        // serde_yaml_ng's message may start with its own (coarser) path and end with the
        // location; keep the message proper.
        let mut msg = match shown.split_once(MARK) {
            Some((_, rest)) => {
                let (inner_path, msg) = rest.split_once(MARK).unwrap_or(("", rest));
                path.push_str(inner_path);
                msg.to_string()
            }
            None => shown.clone(),
        };
        if let Some(l) = inner.location() {
            let suffix = format!(" at line {} column {}", l.line(), l.column());
            if let Some(m) = msg.strip_suffix(&suffix) {
                msg = m.to_string();
            }
        }
        if !shown.contains(MARK)
            && let Some((prefix, rest)) = msg.split_once(": ")
            && !prefix.contains(' ')
            && path.starts_with(prefix.split('[').next().unwrap_or(prefix))
        {
            msg = rest.to_string();
        }
        let line = match msg.contains(" at line ") {
            true => String::new(),
            false => line,
        };
        // A syntax error has no meaningful path.
        if path.contains('?') {
            path.clear();
        }
        match path.as_str() {
            "." | "" => anyhow!("{source}: {msg}{line}"),
            _ => anyhow!("{source}: {path}: {msg}{line}"),
        }
    })
}

/// Merges `over` into `base`: keyed entries by id (`over` wins), models by id (fields of
/// `over` win, modes are appended; new models go after `after` or at the end), upscalers by id.
fn merge(base: &mut CatalogDef, over: CatalogDef) -> Result<()> {
    if over.default_preset.is_some() {
        base.default_preset = over.default_preset;
    }
    base.aliases.extend(over.aliases);
    base.files.extend(over.files);
    base.references.extend(over.references);
    base.prompts.extend(over.prompts);
    base.negatives.extend(over.negatives);
    base.modes.extend(over.modes);
    base.families.extend(over.families);
    for m in over.models {
        match base.models.iter_mut().find(|b| b.id == m.id) {
            Some(b) => {
                b.name = m.name.or(b.name.take());
                b.description = m.description.or(b.description.take());
                b.family = m.family.or(b.family);
                b.dit = m.dit.or(b.dit.take());
                b.prompt = m.prompt.or(b.prompt.take());
                if let Some(modes) = m.modes {
                    b.modes.get_or_insert_with(Vec::new).extend(modes);
                }
            }
            None => match &m.after {
                Some(after) => {
                    let i = base
                        .models
                        .iter()
                        .position(|b| &b.id == after)
                        .with_context(|| {
                            format!("models ({}): `after: {after}` names no model", m.id)
                        })?;
                    base.models.insert(i + 1, m);
                }
                None => base.models.push(m),
            },
        }
    }
    for u in over.upscalers {
        match base.upscalers.iter_mut().find(|b| b.id == u.id) {
            Some(b) => *b = u,
            None => base.upscalers.push(u),
        }
    }
    Ok(())
}

// ---- The resolved catalog ----------------------------------------------------------------

/// A resolved catalog: everything checked, strings `'static`.
#[derive(Debug)]
pub struct Catalog {
    /// Where it came from (file names), for messages.
    pub source: String,
    pub default_preset: &'static str,
    pub aliases: &'static [(&'static str, &'static str)],
    pub models: &'static [ModelEntry],
    pub upscalers: &'static [UpscalerEntry],
    families: Vec<(ModelFamily, &'static [Mode], &'static str)>,
    files: IndexMap<String, ModelFile>,
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

/// `%`-encodes everything but unreserved characters (for a `civitai://` name).
fn percent_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

struct Resolver<'a> {
    def: &'a CatalogDef,
    files: IndexMap<String, ModelFile>,
}

impl Resolver<'_> {
    fn file_def(&self, at: &str, f: &FileDef) -> Result<ModelFile> {
        let (reference, default_name) = match (&f.hf, &f.civitai) {
            (Some(_), Some(_)) => bail!("{at}: give either `hf` or `civitai`, not both"),
            (Some(hf), None) => {
                let mut r = format!("hf://{}/{}", hf.repo, hf.path);
                if let Some(rev) = &hf.revision {
                    r = format!("{r}@{rev}");
                }
                let name = hf.path.rsplit('/').next().map(String::from);
                (r, name)
            }
            (None, Some(c)) => {
                let mut query = vec![];
                if let Some(file) = c.file {
                    query.push(format!("fileId={file}"));
                }
                if let Some(name) = &c.name {
                    query.push(format!("name={}", percent_encode(name)));
                }
                if let Some(sha) = &c.sha256 {
                    query.push(format!("sha256={sha}"));
                }
                if let Some(host) = &c.host {
                    query.push(format!("host={host}"));
                }
                let mut r = format!("civitai://{}", c.version);
                if !query.is_empty() {
                    r = format!("{r}?{}", query.join("&"));
                }
                (r, c.name.clone())
            }
            (None, None) => (String::new(), None),
        };
        if !reference.is_empty() {
            ModelRef::parse(&reference).with_context(|| format!("{at}: invalid source"))?;
        }
        let names = match (f.local_names.is_empty(), default_name) {
            (false, _) => f.local_names.clone(),
            (true, Some(n)) => vec![n],
            (true, None) => bail!("{at}: `local_names` is needed without a download source"),
        };
        if let Some(bad) = names
            .iter()
            .find(|n| n.is_empty() || n.contains(['/', '\\']))
        {
            bail!("{at}: invalid local name {bad:?}");
        }
        Ok(ModelFile {
            kind: f.kind,
            reference: leak(reference),
            local_names: leak_slice(names.into_iter().map(leak).collect()),
            size_gb: f.size_gb,
        })
    }

    fn file(&self, at: &str, r: &FileRef) -> Result<ModelFile> {
        match r {
            FileRef::Id(id) => self
                .files
                .get(id)
                .copied()
                .with_context(|| format!("{at}: unknown file {id:?} (not in `files`)")),
            FileRef::Inline(f) => self.file_def(at, f),
        }
    }

    fn text(
        &self,
        at: &str,
        table: &'static str,
        map: &IndexMap<String, String>,
        id: &str,
    ) -> Result<&'static str> {
        map.get(id)
            .map(|s| leak(s.clone()))
            .with_context(|| format!("{at}: unknown {table} id {id:?} (not in `{table}`)"))
    }

    /// A mode with its `base` chain applied.
    fn flatten_mode(&self, at: &str, m: &ModeDef, depth: usize) -> Result<ModeDef> {
        let Some(base) = &m.base else {
            return Ok(m.clone());
        };
        if depth > 16 {
            bail!("{at}: `base` chain too deep (a cycle?)");
        }
        let b = self
            .def
            .modes
            .get(base)
            .with_context(|| format!("{at}.base: unknown mode {base:?} (not in `modes`)"))?;
        let b = self.flatten_mode(&format!("modes.{base}"), b, depth + 1)?;
        Ok(ModeDef {
            base: None,
            name: m.name.clone().or(b.name),
            description: m.description.clone().or(b.description),
            steps: m.steps.or(b.steps),
            cfg: m.cfg.or(b.cfg),
            sampler: m.sampler.or(b.sampler),
            scheduler: m.scheduler.or(b.scheduler),
            shift: m.shift.or(b.shift),
            size: m.size.or(b.size),
            multires: m.multires.or(b.multires),
            loras: m.loras.clone().or(b.loras),
            negative: m.negative.clone().or(b.negative),
            cfg_until: m.cfg_until.or(b.cfg_until),
            uncond_skip: m.uncond_skip.clone().or(b.uncond_skip),
            prompt_prefix: m.prompt_prefix.clone().or(b.prompt_prefix),
            prompt: m.prompt.clone().or(b.prompt),
            dit: m.dit.clone().or(b.dit),
            reference: m.reference.clone().or(b.reference),
        })
    }

    fn mode(&self, at: &str, r: &ModeRef) -> Result<Mode> {
        let (at, m) = match r {
            ModeRef::Id(id) => {
                let m = self
                    .def
                    .modes
                    .get(id)
                    .with_context(|| format!("{at}: unknown mode {id:?} (not in `modes`)"))?;
                (format!("modes.{id}"), m.clone())
            }
            ModeRef::Inline(m) => (at.to_string(), (**m).clone()),
        };
        let at = at.as_str();
        let m = self.flatten_mode(at, &m, 0)?;
        let need = |what: &str| anyhow!("{at}: missing `{what}`");
        let name = m.name.ok_or_else(|| need("name"))?;
        if slug(&name) != name {
            bail!("{at}.name: {name:?} is not lower case, digits and `-`");
        }
        let (width, height) = m.size.map_or((1024, 1024), |[w, h]| (w, h));
        let loras = m
            .loras
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map(|(i, l)| {
                Ok((
                    self.file(&format!("{at}.loras[{i}].file"), &l.file)?,
                    l.strength,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let reference = match &m.reference {
            Some(id) => Some(self.reference(&format!("{at}.reference"), id)?),
            None => None,
        };
        Ok(Mode {
            name: leak(name),
            description: leak(m.description.ok_or_else(|| need("description"))?),
            steps: m.steps.ok_or_else(|| need("steps"))?,
            cfg: m.cfg.ok_or_else(|| need("cfg"))?,
            sampler: match m.sampler.ok_or_else(|| need("sampler"))? {
                SamplerDef::ErSde => SamplerKind::ErSde,
                SamplerDef::Euler => SamplerKind::Euler,
            },
            scheduler: match m.scheduler.ok_or_else(|| need("scheduler"))? {
                SchedulerDef::Normal => Scheduler::Normal,
                SchedulerDef::Simple => Scheduler::Simple,
                SchedulerDef::Beta => Scheduler::Beta,
            },
            shift: m.shift,
            width,
            height,
            multires: m.multires.map(|r| (r.size, r.steps)),
            loras: leak_slice(loras),
            negative: match &m.negative {
                Some(id) => Some(self.text(
                    &format!("{at}.negative"),
                    "negatives",
                    &self.def.negatives,
                    id,
                )?),
                None => None,
            },
            cfg_until: m.cfg_until,
            uncond_skip: match &m.uncond_skip {
                Some(u) => {
                    let ok = (0.0..=1.0).contains(&u.start)
                        && (0.0..=1.0).contains(&u.end)
                        && u.start <= u.end;
                    if u.layers.is_empty() || !ok {
                        bail!("{at}.uncond_skip: needs layers and 0 <= start <= end <= 1");
                    }
                    Some(crate::presets::UncondSkipCap {
                        layers: leak_slice(u.layers.clone()),
                        start: u.start,
                        end: u.end,
                    })
                }
                None => None,
            },
            prompt_prefix: m.prompt_prefix.map(leak),
            prompt: match &m.prompt {
                Some(id) => {
                    Some(self.text(&format!("{at}.prompt"), "prompts", &self.def.prompts, id)?)
                }
                None => None,
            },
            dit: match &m.dit {
                Some(f) => Some(self.file(&format!("{at}.dit"), f)?),
                None => None,
            },
            reference,
        })
    }

    fn reference(&self, at: &str, id: &str) -> Result<ReferenceCap> {
        let r = self
            .def
            .references
            .get(id)
            .with_context(|| format!("{at}: unknown reference {id:?} (not in `references`)"))?;
        let at = format!("references.{id}");
        if semantic_image_local::reference::recipe_by_name(&r.recipe).is_none() {
            let known: Vec<_> = semantic_image_local::reference::RECIPES
                .iter()
                .map(|r| r.name)
                .collect();
            bail!(
                "{at}.recipe: unknown recipe {:?} (known: {known:?})",
                r.recipe
            );
        }
        Ok(ReferenceCap {
            recipe: leak(r.recipe.clone()),
            adapter: self.file(&format!("{at}.adapter"), &r.adapter)?,
            adapter_strength: r.adapter_strength,
            vision: self.file(&format!("{at}.vision"), &r.vision)?,
            max_images: r.max_images,
            validated_images: r.validated_images,
        })
    }
}

impl Catalog {
    /// Parses and merges catalog files, in order (later ones on top).
    pub fn from_sources(sources: &[(&str, &str)]) -> Result<Self> {
        let mut def = CatalogDef::default();
        for (name, text) in sources {
            let d = parse(name, text)?;
            merge(&mut def, d).with_context(|| name.to_string())?;
        }
        let source = sources
            .iter()
            .map(|(n, _)| *n)
            .collect::<Vec<_>>()
            .join(" + ");
        Self::resolve(&def)
            .with_context(|| format!("invalid catalog {source}"))
            .map(|mut c| {
                c.source = source;
                c
            })
    }

    /// The built-in catalog: the public file and the private one, if it was there at build time.
    pub fn embedded() -> Result<Self> {
        let mut sources = vec![("catalog/public.yaml", PUBLIC)];
        if let Some(private) = PRIVATE {
            sources.push(("catalog/private.yaml", private));
        }
        Self::from_sources(&sources)
    }

    /// A catalog file used instead of the built-in one.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading the catalog {}", path.display()))?;
        Self::from_sources(&[(&path.display().to_string(), &text)])
    }

    fn resolve(def: &CatalogDef) -> Result<Self> {
        let mut r = Resolver {
            def,
            files: IndexMap::new(),
        };
        for (id, f) in &def.files {
            let file = r.file_def(&format!("files.{id}"), f)?;
            r.files.insert(id.clone(), file);
        }
        for c in COMPONENTS {
            if !r.files.contains_key(*c) {
                bail!(
                    "files: missing the component {c:?} (needed: {})",
                    COMPONENTS.join(", ")
                );
            }
        }
        let mut models = vec![];
        for (i, m) in def.models.iter().enumerate() {
            let at = format!("models[{i}] ({})", m.id);
            if slug(&m.id) != m.id || m.id.is_empty() {
                bail!("{at}.id: {:?} is not lower case, digits and `-`", m.id);
            }
            if models.iter().any(|e: &ModelEntry| e.id == m.id) {
                bail!("{at}.id: duplicate model id");
            }
            let need = |what: &str| anyhow!("{at}: missing `{what}`");
            let modes = m.modes.as_ref().ok_or_else(|| need("modes"))?;
            if modes.is_empty() {
                bail!("{at}.modes: a model needs at least one mode");
            }
            let modes = modes
                .iter()
                .enumerate()
                .map(|(k, mode)| r.mode(&format!("{at}.modes[{k}]"), mode))
                .collect::<Result<Vec<_>>>()?;
            for (k, mode) in modes.iter().enumerate() {
                if modes[..k].iter().any(|o| o.name == mode.name) {
                    bail!("{at}.modes[{k}]: duplicate mode name {:?}", mode.name);
                }
            }
            let dit = m.dit.as_ref().ok_or_else(|| need("dit"))?;
            let dit = r.file(&format!("{at}.dit"), dit)?;
            if dit.kind != Kind::Dit {
                bail!("{at}.dit: the file is not of kind `dit`");
            }
            models.push(ModelEntry {
                id: leak(m.id.clone()),
                name: leak(m.name.clone().ok_or_else(|| need("name"))?),
                description: leak(m.description.clone().ok_or_else(|| need("description"))?),
                family: m.family.ok_or_else(|| need("family"))?.family(),
                dit,
                modes: leak_slice(modes),
                prompt: match &m.prompt {
                    Some(id) => {
                        Some(r.text(&format!("{at}.prompt"), "prompts", &def.prompts, id)?)
                    }
                    None => None,
                },
            });
        }

        let mut families = vec![];
        for f in [FamilyDef::Krea2, FamilyDef::Anima, FamilyDef::Moss] {
            let key = format!("{f:?}").to_ascii_lowercase();
            let e = def
                .families
                .get(&f)
                .with_context(|| format!("families: missing {key}"))?;
            let at = format!("families.{key}");
            let modes = e
                .modes
                .iter()
                .enumerate()
                .map(|(k, id)| r.mode(&format!("{at}.modes[{k}]"), &ModeRef::Id(id.clone())))
                .collect::<Result<Vec<_>>>()?;
            if modes.is_empty() {
                bail!("{at}.modes: a family needs at least one mode");
            }
            let prompt = r.text(&format!("{at}.prompt"), "prompts", &def.prompts, &e.prompt)?;
            families.push((f.family(), leak_slice(modes), prompt));
        }

        let mut upscalers = vec![];
        for (i, u) in def.upscalers.iter().enumerate() {
            let at = format!("upscalers[{i}] ({})", u.id);
            if upscalers.iter().any(|e: &UpscalerEntry| e.id == u.id) {
                bail!("{at}.id: duplicate upscaler id");
            }
            if u.scale == 0 {
                bail!("{at}.scale: must be at least 1");
            }
            upscalers.push(UpscalerEntry {
                id: leak(u.id.clone()),
                name: leak(u.name.clone()),
                description: leak(u.description.clone()),
                scale: u.scale,
                file: r.file(&format!("{at}.file"), &u.file)?,
            });
        }

        // Preset ids are unique, and aliases and the default name presets.
        let mut names = std::collections::HashSet::new();
        for e in &models {
            for m in e.modes {
                let name = format!("{}-{}", e.id, m.name);
                if !names.insert(name.clone()) {
                    bail!("models ({}): preset id {name:?} is not unique", e.id);
                }
            }
        }
        let known = |name: &str| names.contains(name) || models.iter().any(|e| e.id == name);
        let mut aliases = vec![];
        for (alias, target) in &def.aliases {
            if !known(target) {
                bail!("aliases.{alias}: {target:?} names no preset");
            }
            aliases.push((leak(alias.clone()), leak(target.clone())));
        }
        let default_preset = def
            .default_preset
            .clone()
            .context("missing `default_preset`")?;
        if !known(&default_preset) {
            bail!("default_preset: {default_preset:?} names no preset");
        }

        Ok(Self {
            source: String::new(),
            default_preset: leak(default_preset),
            aliases: leak_slice(aliases),
            models: leak_slice(models),
            upscalers: leak_slice(upscalers),
            families,
            files: r.files,
        })
    }

    /// A file of `files:` by id; the [`COMPONENTS`] always exist.
    pub fn file(&self, id: &str) -> ModelFile {
        match self.files.get(id) {
            Some(f) => *f,
            None => panic!("the catalog has no file {id:?}"),
        }
    }

    /// The modes and example prompt of a checkpoint found in the models directory.
    pub fn family(&self, family: ModelFamily) -> (&'static [Mode], &'static str) {
        let (_, modes, prompt) = self
            .families
            .iter()
            .find(|(f, _, _)| *f == family)
            .expect("every family is checked at load");
        (modes, prompt)
    }
}

static CATALOG: OnceLock<Catalog> = OnceLock::new();

/// Loads the catalog: the file if given, else the built-in one. Call before anything uses the
/// catalog (otherwise the built-in one is already in use).
pub fn load(file: Option<&Path>) -> Result<&'static Catalog> {
    let loaded = match file {
        Some(path) => Catalog::from_file(path)?,
        None => return Ok(catalog()),
    };
    let source = loaded.source.clone();
    CATALOG
        .set(loaded)
        .map_err(|_| anyhow!("the catalog was in use before {source} could be loaded"))?;
    Ok(catalog())
}

/// The catalog in use (the built-in one unless [`load`] gave another).
pub fn catalog() -> &'static Catalog {
    CATALOG.get_or_init(|| match Catalog::embedded() {
        Ok(c) => c,
        Err(e) => panic!("the built-in catalog is invalid: {e:#}"),
    })
}

#[cfg(test)]
mod tests;
