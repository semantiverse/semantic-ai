//! The memory-aware planner (WORKFLOW_GRAPH_PLAN.md §7): op graph → [`ExecPlan`].
//!
//! 1. The CPU-only ops (inputs, their pixel ops, reference preparation) run at plan time and
//!    give the views' cache keys; the reference cache is probed and hits are pinned into plan
//!    slots (a later eviction cannot invalidate the plan); ops nothing reads are pruned.
//! 2. List scheduling: among ready ops the lowest rank (today's stage order), then an op whose
//!    model is resident, then the lowest origin node id.
//! 3. Model lifetimes: `Load` before a model's first use (evicting by Belady when a kept model
//!    leaves too little memory), `Release` + `Trim` after its last use unless the keep policy
//!    keeps it; every slot is freed after its last reader; `JobEnd` last.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use semantic_image_core::workflow::graph::NodeId;
use semantic_image_core::workflow::ops::{Op, OpGraph};

use super::ops::{pixel, reference};
use super::{InputImage, Inputs, ModelRole, SlotId, Value};
use crate::pipeline::KeepLoaded;
use crate::reference::{ModelIds, ReferenceRecipe};
use crate::{Error, RefCache, Result};

/// Which device a trim is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSel {
    Main,
    TextEncoder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Load(ModelRole),
    Release(ModelRole),
    Trim(DeviceSel),
    /// Runs op `i` of the op graph.
    Run(usize),
    FreeSlot(SlotId),
    JobEnd,
}

/// Which models stay loaded after their last use in a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeepPolicy(pub KeepLoaded);

impl KeepPolicy {
    pub fn keeps(self, role: ModelRole) -> bool {
        match role {
            ModelRole::TextEncoder => self.0.text_encoder(),
            // The vision tower is loaded only for cache misses and never kept.
            ModelRole::VisionEncoder => false,
            ModelRole::ImageEncoder
            | ModelRole::Denoiser
            | ModelRole::Decoder
            | ModelRole::Upscaler => self.0.models(),
        }
    }
}

/// Memory figures for planning: free bytes now, the headroom, and per role what a load needs
/// and what a resident model holds. Without `available` or `headroom` nothing is evicted.
#[derive(Debug, Clone, Default)]
pub struct MemoryView {
    pub available: Option<u64>,
    pub headroom: Option<u64>,
    pub need: HashMap<ModelRole, u64>,
    pub bytes: HashMap<ModelRole, u64>,
}

/// A phase of the outline (for ETAs and `workflow check --plan`).
#[derive(Debug, Clone, PartialEq)]
pub enum PlannedPhase {
    Load(ModelRole),
    Encode,
    EncodeImages {
        images: usize,
    },
    EncodeReferences {
        images: usize,
    },
    RefPrefill {
        images: usize,
    },
    Prepare,
    /// One sampling step at a size, with `evals` model evaluations.
    Step {
        width: u32,
        height: u32,
        evals: u32,
    },
    Finishing {
        width: u32,
        height: u32,
    },
    Decode {
        width: u32,
        height: u32,
    },
    Upscale {
        width: u32,
        height: u32,
        factor: Option<u32>,
    },
    Output {
        images: u32,
    },
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanOutline {
    pub phases: Vec<PlannedPhase>,
}

/// The plan of a job.
#[derive(Debug, Clone)]
pub struct ExecPlan {
    pub steps: Vec<Step>,
    /// Values computed or pinned at plan time.
    pub pinned: Vec<(SlotId, Value)>,
    pub outline: PlanOutline,
    /// Op labels, for display.
    labels: Vec<String>,
}

impl fmt::Display for ExecPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.pinned.is_empty() {
            let p: Vec<String> = self
                .pinned
                .iter()
                .map(|(s, v)| format!("{s}={}", v.kind()))
                .collect();
            writeln!(f, "pinned: {}", p.join(", "))?;
        }
        for s in &self.steps {
            match s {
                Step::Load(r) => writeln!(f, "load    {}", r.name())?,
                Step::Release(r) => writeln!(f, "release {}", r.name())?,
                Step::Trim(d) => writeln!(f, "trim    {d:?}")?,
                Step::Run(i) => writeln!(f, "run     {}", self.labels[*i])?,
                Step::FreeSlot(s) => writeln!(f, "free    {s}")?,
                Step::JobEnd => writeln!(f, "job end")?,
            }
        }
        Ok(())
    }
}

impl ExecPlan {
    /// The models the plan loads, in order.
    pub fn loads(&self) -> Vec<ModelRole> {
        self.steps
            .iter()
            .filter_map(|s| match s {
                Step::Load(r) => Some(*r),
                _ => None,
            })
            .collect()
    }
}

/// What the planner needs.
pub struct PlanInputs<'a> {
    pub graph: &'a OpGraph,
    pub inputs: &'a Inputs,
    /// The roles resident now.
    pub residents: Vec<ModelRole>,
    pub memory: MemoryView,
    pub keep: KeepPolicy,
    pub cache: &'a RefCache,
    pub ids: ModelIds,
    pub recipe: Option<ReferenceRecipe>,
    /// The latent format's size multiple (reference sizing).
    pub multiple: usize,
}

fn label(op: &Op) -> String {
    let reads: Vec<String> = op.reads().iter().map(|s| s.to_string()).collect();
    let writes: Vec<String> = op.writes().iter().map(|s| s.to_string()).collect();
    format!(
        "{:<17} {} -> {}",
        op.name(),
        reads.join(","),
        writes.join(",")
    )
}

/// Runs a CPU op at plan time.
fn pre_run(
    op: &Op,
    slots: &BTreeMap<SlotId, Value>,
    p: &PlanInputs<'_>,
) -> Result<Option<(SlotId, Value)>> {
    Ok(match op {
        Op::LoadInput { name, out } => {
            let image = p.inputs.get(name).ok_or_else(|| {
                Error::invalid_input(format!("MissingImage: the job has no image named {name:?}"))
            })?;
            Some((*out, Value::Input(image.clone())))
        }
        Op::Pixel { input, op, out } => {
            let Some(v) = slots.get(input) else {
                return Ok(None);
            };
            let rgb = match v {
                Value::Input(i) => i.rgb().cloned(),
                Value::Image(i) => Some(i.clone()),
                _ => None,
            }
            .ok_or_else(|| {
                Error::invalid_input(format!("{op:?} needs an RGB image, got {}", v.kind()))
            })?;
            let value = match pixel::apply(op, &rgb, p.multiple)? {
                pixel::PixelOut::Rgb(i) => Value::Image(i),
                pixel::PixelOut::Pixels(t) => Value::Pixels(t),
            };
            Some((*out, value))
        }
        Op::Mask { input, fit, out } => {
            let Some(v) = slots.get(input) else {
                return Ok(None);
            };
            let rgb = match v {
                Value::Input(i) => i.rgb().cloned(),
                Value::Image(i) => Some(i.clone()),
                _ => None,
            }
            .ok_or_else(|| {
                Error::invalid_input(format!("a mask needs an RGB image, got {}", v.kind()))
            })?;
            Some((*out, Value::Mask(pixel::fit_mask(&rgb, fit)?)))
        }
        Op::FillMask { image, mask, out } => {
            let (Some(image), Some(Value::Mask(mask))) = (slots.get(image), slots.get(mask)) else {
                return Ok(None);
            };
            let px = super::interp::pixels_of(image)?;
            Some((*out, Value::Image(pixel::fill_mask(&px, mask)?)))
        }
        Op::PrepareReferences {
            recipe,
            inputs,
            crops,
            out,
        } => {
            let Some(r) = &p.recipe else {
                return Err(Error::unsupported(
                    "this model does not take reference images (choose a reference mode)",
                ));
            };
            if r.name != recipe {
                return Err(Error::unsupported(format!(
                    "the model set's reference recipe is {}, the workflow asks for {recipe}",
                    r.name
                )));
            }
            let values: Vec<&Value> = match inputs.iter().map(|s| slots.get(s)).collect() {
                Some(v) => v,
                None => return Ok(None),
            };
            let views = reference::prepare(&values, crops, r, &p.ids)?;
            Some((*out, Value::Views(Box::new(views))))
        }
        _ => None,
    })
}

/// Plans a job.
pub fn plan(p: PlanInputs<'_>) -> Result<ExecPlan> {
    let g = p.graph;
    let n = g.ops.len();
    let mut removed = vec![false; n];
    let mut pinned: BTreeMap<SlotId, Value> = BTreeMap::new();

    // 1. CPU ops at plan time (in op order: producers come first).
    for (i, o) in g.ops.iter().enumerate() {
        if matches!(
            o.op,
            Op::LoadInput { .. }
                | Op::Pixel { .. }
                | Op::Mask { .. }
                | Op::FillMask { .. }
                | Op::PrepareReferences { .. }
        ) && let Some((slot, value)) = pre_run(&o.op, &pinned, &p)?
        {
            pinned.insert(slot, value);
            removed[i] = true;
        }
    }
    // 2. The reference cache probe.
    for o in &g.ops {
        let Op::PrepareReferences { out, .. } = o.op else {
            continue;
        };
        let Some(Value::Views(views)) = pinned.get_mut(&out) else {
            continue;
        };
        let kv = reference::probe(views, p.cache);
        let views = (**views).clone();
        for (j, other) in g.ops.iter().enumerate() {
            match &other.op {
                Op::ReferenceLatents { views: v, out } if *v == out_of(&o.op) => {
                    if let Some(kv) = &kv {
                        pinned.insert(*out, Value::Kv(kv.clone()));
                        removed[j] = true;
                    } else if views.latents.iter().all(Option::is_some) {
                        let all = views
                            .latents
                            .iter()
                            .map(|t| t.clone().expect("hit"))
                            .collect();
                        pinned.insert(*out, Value::RefLatents(all));
                        removed[j] = true;
                    }
                }
                Op::VisionEncode { views: v, out }
                    if *v == out_of(&o.op) && views.vision.iter().all(Option::is_some) =>
                {
                    let all = views
                        .vision
                        .iter()
                        .map(|f| f.clone().expect("hit"))
                        .collect();
                    pinned.insert(*out, Value::Vision(all));
                    removed[j] = true;
                }
                _ => {}
            }
        }
        tracing::info!(
            "references: {} views, K/V {}, {} vision misses",
            views.views.len(),
            if kv.is_some() { "cached" } else { "to prefill" },
            views.vision.iter().filter(|f| f.is_none()).count()
        );
    }
    // 3. Prune ops nothing reads (repeat until stable).
    loop {
        let mut read: BTreeSet<SlotId> = BTreeSet::new();
        for (i, o) in g.ops.iter().enumerate() {
            if !removed[i] {
                read.extend(o.op.reads());
            }
        }
        let mut changed = false;
        for (i, o) in g.ops.iter().enumerate() {
            if removed[i] || matches!(o.op, Op::Emit { .. }) {
                continue;
            }
            if o.op.writes().iter().all(|w| !read.contains(w)) {
                removed[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Ranks: model-less ops take their first consumer's.
    let mut rank: Vec<u8> = g.ops.iter().map(|o| o.rank).collect();
    for _ in 0..n {
        for i in 0..n {
            if rank[i] != u8::MAX && g.ops[i].model.is_some() {
                continue;
            }
            let writes = g.ops[i].op.writes();
            let consumer = (0..n)
                .filter(|&j| !removed[j] && g.ops[j].op.reads().iter().any(|r| writes.contains(r)))
                .map(|j| rank[j])
                .min();
            if let Some(r) = consumer
                && r < rank[i]
            {
                rank[i] = r;
            }
        }
    }
    let first_origin = |i: usize| -> NodeId {
        g.ops[i]
            .origin
            .first()
            .cloned()
            .unwrap_or_else(|| NodeId::new(""))
    };

    // 4. List scheduling.
    let mut available: BTreeSet<SlotId> = pinned.keys().copied().collect();
    let mut resident: BTreeSet<ModelRole> = p.residents.iter().copied().collect();
    let mut order = vec![];
    let mut done = removed.clone();
    while order.len() < removed.iter().filter(|r| !**r).count() {
        let ready = (0..n)
            .filter(|&i| !done[i] && g.ops[i].op.reads().iter().all(|r| available.contains(r)));
        let next = ready.min_by(|&a, &b| {
            let res = |i: usize| !g.ops[i].model.is_some_and(|m| resident.contains(&m));
            (rank[a], res(a), first_origin(a), a).cmp(&(rank[b], res(b), first_origin(b), b))
        });
        let Some(i) = next else {
            return Err(Error::invalid_input(
                "the workflow plan is stuck: an op reads a value no op produces",
            ));
        };
        done[i] = true;
        order.push(i);
        available.extend(g.ops[i].op.writes());
        if let Some(m) = g.ops[i].model {
            resident.insert(m);
        }
    }

    // 5. Model and value lifetimes.
    let uses = |role: ModelRole, from: usize| -> Option<usize> {
        order[from..]
            .iter()
            .position(|&i| g.ops[i].model == Some(role))
            .map(|k| k + from)
    };
    let mut steps = vec![];
    let mut resident: BTreeSet<ModelRole> = p.residents.iter().copied().collect();
    let need = |r: ModelRole| p.memory.need.get(&r).copied().unwrap_or(0);
    let bytes = |r: ModelRole| p.memory.bytes.get(&r).copied().unwrap_or_else(|| need(r));
    // Projected free memory: now, plus what releases free, minus what loads take.
    let mut projected = p.memory.available.map(|a| a as i128);
    let device = |r: ModelRole| match r {
        ModelRole::TextEncoder => DeviceSel::TextEncoder,
        _ => DeviceSel::Main,
    };
    let last_reader: BTreeMap<SlotId, usize> = {
        let mut m = BTreeMap::new();
        for (k, &i) in order.iter().enumerate() {
            for r in g.ops[i].op.reads() {
                m.insert(r, k);
            }
        }
        m
    };
    for (k, &i) in order.iter().enumerate() {
        let o = &g.ops[i];
        if let Some(m) = o.model
            && !resident.contains(&m)
        {
            if let (Some(free), Some(headroom)) = (projected.as_mut(), p.memory.headroom) {
                while (need(m) + headroom) as i128 > *free && !resident.is_empty() {
                    // Belady: a model with no later use, else the one used furthest ahead.
                    let victim = *resident
                        .iter()
                        .max_by_key(|&&r| (uses(r, k).unwrap_or(usize::MAX), r))
                        .expect("not empty");
                    resident.remove(&victim);
                    steps.push(Step::Release(victim));
                    steps.push(Step::Trim(device(victim)));
                    *free += bytes(victim) as i128;
                }
            }
            steps.push(Step::Load(m));
            resident.insert(m);
            if let Some(free) = projected.as_mut() {
                *free -= need(m) as i128;
            }
        }
        steps.push(Step::Run(i));
        if let Some(m) = o.model
            && uses(m, k + 1).is_none()
            && !p.keep.keeps(m)
        {
            resident.remove(&m);
            steps.push(Step::Release(m));
            steps.push(Step::Trim(device(m)));
            if let Some(free) = projected.as_mut() {
                *free += bytes(m) as i128;
            }
        }
        let mut freed: Vec<SlotId> =
            o.op.reads()
                .into_iter()
                .filter(|r| last_reader.get(r) == Some(&k))
                .collect();
        freed.extend(
            o.op.writes()
                .into_iter()
                .filter(|w| !last_reader.contains_key(w)),
        );
        freed.sort();
        freed.dedup();
        steps.extend(freed.into_iter().map(Step::FreeSlot));
    }
    steps.push(Step::JobEnd);

    let outline = outline(g, &order, &steps, &pinned);
    Ok(ExecPlan {
        steps,
        pinned: pinned.into_iter().collect(),
        outline,
        labels: g.ops.iter().map(|o| label(&o.op)).collect(),
    })
}

fn out_of(op: &Op) -> SlotId {
    match op {
        Op::PrepareReferences { out, .. } => *out,
        _ => SlotId(u32::MAX),
    }
}

/// What the outline knows of a reference set: views, latent and vision misses, and whether
/// the K/V must be prefilled.
#[derive(Debug, Clone, Copy)]
struct RefInfo {
    views: usize,
    latent_misses: usize,
    vision_misses: usize,
    prefill: bool,
}

/// The images a job decodes and their size.
fn decode_shape(g: &OpGraph) -> (u32, (u32, u32)) {
    let count = g
        .ops
        .iter()
        .find_map(|o| match &o.op {
            Op::Sample { count, .. } => Some(*count),
            _ => None,
        })
        .unwrap_or(1);
    let size = g
        .sample_spec()
        .map(|s| (s.width, s.height))
        .unwrap_or_else(|| {
            g.ops
                .iter()
                .find_map(|o| match &o.op {
                    Op::Pixel {
                        op: semantic_image_core::workflow::ops::PixelOp::FitCover { width, height },
                        ..
                    } => Some((*width, *height)),
                    _ => None,
                })
                .unwrap_or((0, 0))
        });
    (count, size)
}

/// The phases of running one op.
fn op_phases(
    op: &Op,
    count: u32,
    size: (u32, u32),
    refs: Option<RefInfo>,
    phases: &mut Vec<PlannedPhase>,
) {
    match op {
        Op::EncodeText { .. } => phases.push(PlannedPhase::Encode),
        Op::EncodeImages { inputs, .. } => phases.push(PlannedPhase::EncodeImages {
            images: inputs.len(),
        }),
        Op::ReferenceLatents { .. } => phases.push(PlannedPhase::EncodeImages {
            images: refs.map_or(0, |r| r.latent_misses),
        }),
        Op::VisionEncode { .. } => phases.push(PlannedPhase::EncodeReferences {
            images: refs.map_or(0, |r| r.vision_misses),
        }),
        Op::Sample {
            spec,
            references,
            count,
            ..
        } => {
            if references.is_some()
                && let Some(r) = refs.filter(|r| r.prefill)
            {
                phases.push(PlannedPhase::RefPrefill { images: r.views });
            }
            phases.push(PlannedPhase::Prepare);
            let guided = match spec.cfg_until {
                _ if spec.unguided() => 0,
                None => usize::MAX,
                Some(f) => (f.clamp(0.0, 1.0) as f64 * spec.steps as f64).ceil() as usize,
            };
            for _ in 0..*count {
                for k in 0..spec.steps as usize {
                    let (width, height) = match spec.multires {
                        Some(m) if k < m.steps as usize => (m.width, m.height),
                        _ => (spec.width, spec.height),
                    };
                    let evals = if k < guided { 2 } else { 1 };
                    phases.push(PlannedPhase::Step {
                        width,
                        height,
                        evals,
                    });
                }
                phases.push(PlannedPhase::Finishing {
                    width: spec.width,
                    height: spec.height,
                });
            }
        }
        Op::Decode { .. } => {
            for _ in 0..count {
                phases.push(PlannedPhase::Decode {
                    width: size.0,
                    height: size.1,
                });
            }
        }
        Op::Upscale { factor, .. } => {
            for _ in 0..count {
                phases.push(PlannedPhase::Upscale {
                    width: size.0,
                    height: size.1,
                    factor: *factor,
                });
            }
        }
        Op::Emit {
            outputs, repeat, ..
        } => phases.push(PlannedPhase::Output {
            images: count * repeat * outputs.len() as u32,
        }),
        _ => {}
    }
}

/// The phases of a plan.
fn outline(
    g: &OpGraph,
    order: &[usize],
    steps: &[Step],
    pinned: &BTreeMap<SlotId, Value>,
) -> PlanOutline {
    let _ = order;
    let mut phases = vec![];
    let (count, size) = decode_shape(g);
    let refs = g.ops.iter().find_map(|o| match &o.op {
        Op::Sample {
            references: Some(r),
            ..
        } => {
            let Some(Value::Views(v)) = pinned.get(&r.views) else {
                return None;
            };
            Some(RefInfo {
                views: v.views.len(),
                latent_misses: v.latents.iter().filter(|t| t.is_none()).count(),
                vision_misses: v.vision.iter().filter(|t| t.is_none()).count(),
                prefill: !matches!(pinned.get(&r.latents), Some(Value::Kv(_))),
            })
        }
        _ => None,
    });
    for s in steps {
        match s {
            Step::Load(r) => phases.push(PlannedPhase::Load(*r)),
            Step::Run(i) => op_phases(&g.ops[*i].op, count, size, refs, &mut phases),
            _ => {}
        }
    }
    PlanOutline { phases }
}

/// The outline of an op graph without a pipeline: nothing resident, every model loaded at its
/// first use, reference work planned as cache misses (for ETAs before a job reaches the
/// worker; loads and cached work that do not happen drop out as the job runs).
pub fn static_outline(g: &OpGraph) -> PlanOutline {
    let (count, size) = decode_shape(g);
    let views = g.ops.iter().find_map(|o| match &o.op {
        Op::PrepareReferences { inputs, .. } => Some(inputs.len()),
        _ => None,
    });
    let refs = views.map(|v| RefInfo {
        views: v,
        latent_misses: v,
        vision_misses: v,
        prefill: true,
    });
    let mut order: Vec<usize> = (0..g.ops.len()).collect();
    order.sort_by_key(|&i| (g.ops[i].rank, i));
    let mut loaded = BTreeSet::new();
    let mut phases = vec![];
    for i in order {
        let o = &g.ops[i];
        if let Some(m) = o.model
            && loaded.insert(m)
        {
            phases.push(PlannedPhase::Load(m));
        }
        op_phases(&o.op, count, size, refs, &mut phases);
    }
    PlanOutline { phases }
}

/// Inputs as given to [`plan`], for callers that have only RGB images.
pub fn rgb_inputs(
    images: impl IntoIterator<Item = (String, semantic_image_core::image_io::RgbImage)>,
) -> Inputs {
    images
        .into_iter()
        .map(|(k, v)| (k, InputImage::Rgb(v)))
        .collect()
}
