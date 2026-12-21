//! Unit tests of the workflow layer (WORKFLOW_GRAPH_PLAN.md §10), without weights.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::json;

use super::build::{self, JobDescription};
use super::fuse::{denoise_for, denoise_total, flux_mu};
use super::ops::*;
use super::*;
use crate::schedule::{LatentUpscale, MultiResMode, RefMethod, SamplerKind, Scheduler};

struct TestResolver;

impl Resolver for TestResolver {
    fn resolve(&self, _: FileKind, name: &str) -> Result<PathBuf, String> {
        match name.contains("missing") {
            true => Err("searched models/".into()),
            false => Ok(PathBuf::from("/models").join(name)),
        }
    }
    fn family(&self, dit: &str) -> Option<ModelFamily> {
        let dit = dit.to_lowercase();
        Some(if dit.contains("anima") {
            ModelFamily::Anima
        } else if dit.contains("moss") {
            ModelFamily::Moss
        } else {
            ModelFamily::Krea2
        })
    }
    fn is_reference_adapter(&self, lora: &str) -> bool {
        lora.contains("reid")
    }
    fn upscaler_scale(&self, model: &str) -> Option<u32> {
        match model {
            m if m.contains("x4") => Some(4),
            m if m.contains("x2") => Some(2),
            _ => None,
        }
    }
    fn vision_for(&self, _: &ModelSetRef) -> Option<FileRef> {
        Some(FileRef::Name("mmproj-Qwen3-VL-4B-Instruct-F16.gguf".into()))
    }
}

fn fixture(name: &str) -> Graph {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/workflows")
        .join(name);
    Graph::from_bytes(&std::fs::read(&path).unwrap()).unwrap()
}

fn compile_ok(g: &Graph) -> (OpGraph, Diagnostics) {
    match compile(g, &TestResolver) {
        Ok(r) => r,
        Err(d) => panic!("{d}"),
    }
}

fn compile_err(g: &Graph) -> Diagnostics {
    match compile(g, &TestResolver) {
        Ok((ops, _)) => panic!("expected an error, got\n{ops}"),
        Err(d) => d,
    }
}

fn spec(ops: &OpGraph) -> SampleSpec {
    ops.sample_spec().cloned().expect("a Sample op")
}

/// The ops without their origins and output names (node ids and prefixes differ by shape).
fn ops_without_origins(ops: &OpGraph) -> Vec<Op> {
    ops.ops
        .iter()
        .map(|o| match &o.op {
            Op::Emit {
                images,
                outputs,
                repeat,
            } => Op::Emit {
                images: *images,
                repeat: *repeat,
                outputs: outputs
                    .iter()
                    .map(|out| OutputSpec {
                        node: NodeId::new(""),
                        prefix: None,
                        ..out.clone()
                    })
                    .collect(),
            },
            op => op.clone(),
        })
        .collect()
}

// ---- parser ------------------------------------------------------------------------------

#[test]
fn links_literals_and_the_prompt_wrapper() {
    let v = json!({
        "prompt": {
            "1": {"class_type": "A", "inputs": {"x": ["2", 0], "y": [1, 2, 3], "z": [3, 1], "w": "s"}},
            "2": {"class_type": "B", "inputs": {}},
            "3": {"class_type": "C"}
        },
        "extra_data": {"semantic_image": {"eval_last_step": true, "cfg_until": 0.5}}
    });
    let g = Graph::from_value(&v).unwrap();
    let n = g.node("1").unwrap();
    assert_eq!(n.inputs["x"], Input::link("2", 0));
    assert_eq!(n.inputs["y"], Input::lit(json!([1, 2, 3])));
    // Numeric ids in links are accepted.
    assert_eq!(n.inputs["z"], Input::link("3", 1));
    assert_eq!(g.extra.terminal, crate::schedule::TerminalStep::Evaluate);
    assert_eq!(g.extra.cfg_until, Some(0.5));
    // Round trip through JSON.
    assert_eq!(Graph::from_value(&g.to_json()).unwrap(), g);
    // Unknown options are errors.
    let bad = json!({"prompt": {"1": {"class_type": "A"}}, "extra_data": {"semantic_image": {"nope": 1}}});
    assert!(Graph::from_value(&bad).unwrap_err().has(Code::Parse));
}

#[test]
fn node_ids_order_numerically_first() {
    let mut ids = vec![
        NodeId::new("10"),
        NodeId::new("b"),
        NodeId::new("9"),
        NodeId::new("a"),
    ];
    ids.sort();
    assert_eq!(ids, ["9", "10", "a", "b"].map(NodeId::new));
}

#[test]
fn ui_format_and_structure_errors() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/workflows/neg_ui_format.json");
    let d = Graph::from_bytes(&std::fs::read(path).unwrap()).unwrap_err();
    assert!(d.has(Code::UiFormat), "{d}");
    assert!(d.to_string().contains("Export (API)"));

    let dangling = json!({"1": {"class_type": "SaveImage", "inputs": {"images": ["7", 0]}}});
    assert!(
        Graph::from_value(&dangling)
            .unwrap_err()
            .has(Code::DanglingLink)
    );

    let cycle = json!({
        "1": {"class_type": "A", "inputs": {"x": ["2", 0]}},
        "2": {"class_type": "B", "inputs": {"x": ["1", 0]}},
        "3": {"class_type": "C", "inputs": {}}
    });
    let d = Graph::from_value(&cycle).unwrap_err();
    assert!(d.has(Code::Cycle));
    assert!(
        d.to_string().contains("#1") && !d.to_string().contains("#3"),
        "{d}"
    );

    let mut big = serde_json::Map::new();
    for i in 0..300 {
        big.insert(i.to_string(), json!({"class_type": "A"}));
    }
    assert!(
        Graph::from_value(&serde_json::Value::Object(big))
            .unwrap_err()
            .has(Code::TooLarge)
    );

    // Bad slots are found when typing.
    let mut g = fixture("krea2_quality.json");
    g.node_mut("8")
        .unwrap()
        .inputs
        .insert("samples".into(), Input::link("3x", 3));
    assert!(compile_err(&g).has(Code::BadSlot));
}

#[test]
fn png_prompt_chunk() {
    let g = fixture("krea2_quality.json");
    let text = g.to_json().to_string();
    let mut png = vec![];
    {
        let mut enc = png::Encoder::new(&mut png, 1, 1);
        enc.set_color(png::ColorType::Rgb);
        enc.add_text_chunk("prompt".into(), text).unwrap();
        enc.add_text_chunk("workflow".into(), "{}".into()).unwrap();
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[1, 2, 3]).unwrap();
    }
    assert_eq!(Graph::from_bytes(&png).unwrap(), g);
    // Only a UI workflow: export the API format.
    let mut ui = vec![];
    {
        let mut enc = png::Encoder::new(&mut ui, 1, 1);
        enc.set_color(png::ColorType::Rgb);
        enc.add_text_chunk("workflow".into(), "{}".into()).unwrap();
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[1, 2, 3]).unwrap();
    }
    assert!(Graph::from_bytes(&ui).unwrap_err().has(Code::UiFormat));
}

#[test]
fn pruning_ignores_unsupported_nodes_off_the_output_path() {
    let mut g = fixture("krea2_quality.json");
    g.add(Node::new("99", "SomeCustomNode").with("x", Input::link("1", 0)));
    let (_, warnings) = compile_ok(&g);
    assert!(warnings.has(Code::Unused));
    // On the path it is an error with a hint.
    let mut g = fixture("krea2_quality.json");
    g.add(Node::new("99", "CheckpointLoaderSimple").with("ckpt_name", Input::lit("x")));
    g.node_mut("3x")
        .unwrap()
        .inputs
        .insert("model".into(), Input::link("99", 0));
    let d = compile_err(&g);
    assert!(d.has(Code::UnknownNode));
    assert!(d.to_string().contains("separate loaders"), "{d}");
    // No output at all.
    let mut g = fixture("krea2_quality.json");
    g.nodes.remove(&NodeId::new("9"));
    assert!(compile_err(&g).has(Code::NoOutput));
}

// ---- registry and typing -------------------------------------------------------------------

#[test]
fn registry_is_sorted_with_unique_inputs() {
    for w in registry::NODES.windows(2) {
        assert!(
            w[0].class < w[1].class,
            "{} before {}",
            w[0].class,
            w[1].class
        );
    }
    for n in registry::NODES {
        let mut names: Vec<_> = n.inputs.iter().map(|i| i.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n.inputs.len(), "{}", n.class);
        assert_eq!(registry::lookup(n.class).unwrap().class, n.class);
    }
    assert!(registry::lookup("Nope").is_none());
}

#[test]
fn nodes_json_snapshot() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/workflows/nodes.snapshot.json");
    let got = serde_json::to_string_pretty(&registry::nodes_json()).unwrap() + "\n";
    if std::env::var_os("UPDATE_GOLDEN").is_some() {
        std::fs::write(&path, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path).expect("snapshot (UPDATE_GOLDEN=1)");
    assert_eq!(got, want);
}

#[test]
fn typing_mismatches_coercion_and_unknown_inputs() {
    let mut g = fixture("krea2_quality.json");
    // A float with an integral value for an INT; a string number for a FLOAT.
    let k = g.node_mut("3x").unwrap();
    k.inputs.insert("steps".into(), Input::lit(10.0));
    k.inputs.insert("cfg".into(), Input::lit("1.0"));
    k.inputs.insert("new_widget".into(), Input::lit(1));
    let (ops, w) = compile_ok(&g);
    assert_eq!(spec(&ops).steps, 10);
    assert!(w.has(Code::Ignored));
    // A fractional INT, a link of the wrong type, an unsupported sampler.
    let mut g = fixture("krea2_quality.json");
    g.node_mut("3x")
        .unwrap()
        .inputs
        .insert("steps".into(), Input::lit(2.5));
    assert!(compile_err(&g).has(Code::TypeMismatch));
    let mut g = fixture("krea2_quality.json");
    g.node_mut("3x")
        .unwrap()
        .inputs
        .insert("positive".into(), Input::link("2", 0));
    assert!(compile_err(&g).has(Code::TypeMismatch));
    let mut g = fixture("krea2_quality.json");
    g.node_mut("3x")
        .unwrap()
        .inputs
        .insert("sampler_name".into(), Input::lit("dpmpp_2m"));
    let d = compile_err(&g);
    assert!(d.has(Code::UnsupportedValue));
    assert!(d.to_string().contains("er_sde, euler"), "{d}");
    // A missing required input.
    let mut g = fixture("krea2_quality.json");
    g.node_mut("3x").unwrap().inputs.remove("positive");
    assert!(compile_err(&g).has(Code::MissingInput));
}

// ---- fusion -------------------------------------------------------------------------------

#[test]
fn krea2_quality_fuses_to_one_pass() {
    let (ops, _) = compile_ok(&fixture("krea2_quality.json"));
    let s = spec(&ops);
    assert_eq!(
        (s.width, s.height, s.steps, s.seed),
        (1024, 1024, 10, 17072027)
    );
    assert_eq!(
        (s.sampler, s.scheduler, s.shift),
        (SamplerKind::ErSde, Scheduler::Normal, None)
    );
    assert_eq!(
        ops.set.dit,
        FileRef::Name("krea2_raw_bf16-Q4_0.gguf".into())
    );
    let names: Vec<_> = ops.ops.iter().map(|o| o.op.name()).collect();
    assert_eq!(names, ["EncodeText", "Sample", "Decode", "Emit"]);
    match &ops.ops[0].op {
        Op::EncodeText { negative, .. } => assert_eq!(*negative, None),
        _ => unreachable!(),
    }
    assert!(matches!(ops.ops[2].op, Op::Decode { stream: true, .. }));
}

#[test]
fn model_sampling_flux_mu_and_family_checks() {
    // Comfy: m = (1.15 - 0.5) / 3840, b = 0.5 - 256 m; mu at 1024² = 4096 m + b = 1.15.
    assert!((flux_mu(1.15, 0.5, 1024.0, 1024.0) - 1.15).abs() < 1e-12);
    let m = (1.15 - 0.5) / 3840.0;
    let want = (1024.0 * 768.0 / 256.0) * m + (0.5 - 256.0 * m);
    assert_eq!(flux_mu(1.15, 0.5, 1024.0, 768.0), want);
    // max = base: exactly the shift.
    assert_eq!(flux_mu(3.0, 3.0, 640.0, 480.0), 3.0);
    let (ops, _) = compile_ok(&fixture("krea2_turbo.json"));
    assert_eq!(spec(&ops).shift, Some(flux_mu(1.15, 0.5, 1024.0, 1024.0)));
    assert_eq!(ops.image_count(), 2);
    // A guided-off negative CLIPTextEncode at cfg 1 is consumed but not encoded.
    assert!(matches!(
        &ops.ops[0].op,
        Op::EncodeText { negative: None, .. }
    ));
    // ModelSamplingAuraFlow on Krea 2: family mismatch.
    let mut g = fixture("krea2_turbo.json");
    g.add(
        Node::new("4", "ModelSamplingAuraFlow")
            .with("model", Input::link("1", 0))
            .with("shift", Input::lit(3.0)),
    );
    assert!(compile_err(&g).has(Code::FamilyMismatch));
}

#[test]
fn anima_with_guidance_and_a_lora_stack() {
    let (ops, _) = compile_ok(&fixture("anima_official.json"));
    let s = spec(&ops);
    assert_eq!((s.cfg, s.shift), (4.0, Some(3.0)));
    assert!(
        matches!(&ops.ops[0].op, Op::EncodeText { negative: Some(n), .. } if n == "worst quality, low quality")
    );
    let (ops, _) = compile_ok(&fixture("anima_turbo_lora.json"));
    // Chain order, strength 0 dropped.
    assert_eq!(
        ops.set.loras,
        vec![
            (FileRef::Name("anima_turbo.safetensors".into()), 1.0),
            (FileRef::Name("style.safetensors".into()), 0.6)
        ]
    );
    // A zeroed negative with guidance is an error.
    let mut g = fixture("anima_turbo_lora.json");
    g.node_mut("10")
        .unwrap()
        .inputs
        .insert("cfg".into(), Input::lit(3.0));
    let d = compile_err(&g);
    assert!(d.to_string().contains("only supported at cfg 1"), "{d}");
}

fn multires(mode: MultiResMode) -> Graph {
    let mut g = fixture("krea2_turbo_multires.json");
    if mode == MultiResMode::Latent {
        g.node_mut("10")
            .unwrap()
            .inputs
            .insert("return_with_leftover_noise".into(), Input::lit("enable"));
        g.node_mut("12")
            .unwrap()
            .inputs
            .insert("add_noise".into(), Input::lit("disable"));
        g.node_mut("12")
            .unwrap()
            .inputs
            .insert("noise_seed".into(), Input::lit(999));
    }
    g
}

#[test]
fn the_multires_pair_in_both_modes() {
    for mode in [MultiResMode::Renoise, MultiResMode::Latent] {
        let (ops, _) = compile_ok(&multires(mode));
        let s = spec(&ops);
        assert_eq!((s.width, s.steps, s.seed), (1024, 8, 42));
        assert_eq!(
            s.multires,
            Some(MultiResSpec {
                width: 640,
                height: 640,
                steps: 7,
                mode,
                upscale: LatentUpscale::Bicubic
            })
        );
    }
    // Different seeds with renoise; different steps; a split that does not meet.
    let mut g = multires(MultiResMode::Renoise);
    g.node_mut("12")
        .unwrap()
        .inputs
        .insert("noise_seed".into(), Input::lit(43));
    assert!(
        compile_err(&g)
            .to_string()
            .contains("different seeds per pass")
    );
    let mut g = multires(MultiResMode::Renoise);
    g.node_mut("12")
        .unwrap()
        .inputs
        .insert("steps".into(), Input::lit(9));
    assert!(compile_err(&g).to_string().contains("differ in steps"));
    let mut g = multires(MultiResMode::Renoise);
    g.node_mut("12")
        .unwrap()
        .inputs
        .insert("start_at_step".into(), Input::lit(6));
    assert!(compile_err(&g).to_string().contains("split the schedule"));
    // A mixed mode.
    let mut g = multires(MultiResMode::Renoise);
    g.node_mut("12")
        .unwrap()
        .inputs
        .insert("add_noise".into(), Input::lit("disable"));
    assert!(compile_err(&g).has(Code::UnsupportedTopology));
}

#[test]
fn refiner_pixel_hires_fix_and_controlnet_are_rejected() {
    let d = compile_err(&fixture("neg_refiner.json"));
    assert!(d.to_string().contains("refiner"), "{d}");
    let d = compile_err(&fixture("neg_pixel_hires.json"));
    assert!(d.to_string().contains("pixel hires-fix"), "{d}");
    let d = compile_err(&fixture("neg_controlnet.json"));
    assert!(d.has(Code::UnknownNode), "{d}");
    assert!(d.to_string().contains("ControlNet"), "{d}");
    // A KSampler with denoise after LatentUpscale.
    let mut g = multires(MultiResMode::Renoise);
    let mut k = Node::new("12", "KSampler");
    for (key, v) in [
        ("model", Input::link("1", 0)),
        ("seed", Input::lit(1)),
        ("steps", Input::lit(8)),
        ("cfg", Input::lit(1)),
        ("sampler_name", Input::lit("euler")),
        ("scheduler", Input::lit("simple")),
        ("positive", Input::link("6", 0)),
        ("negative", Input::link("7", 0)),
        ("latent_image", Input::link("11", 0)),
        ("denoise", Input::lit(0.5)),
    ] {
        k = k.with(key, v);
    }
    g.add(k);
    assert!(compile_err(&g).to_string().contains("hires-fix"));
}

#[test]
fn two_output_chains_are_rejected_and_intermediate_previews_dropped() {
    let (ops, w) = compile_ok(&fixture("upscale_tail.json"));
    assert!(w.has(Code::Ignored));
    let up = ops.ops.iter().find_map(|o| match o.op {
        Op::Upscale { factor, stream, .. } => Some((factor, stream)),
        _ => None,
    });
    // 4x model, ImageScaleBy 0.5 folded: 2x.
    assert_eq!(up, Some((Some(2), true)));
    assert_eq!(
        ops.set.upscaler,
        Some(FileRef::Name("RealESRGAN_x4plus.safetensors".into()))
    );
    assert!(matches!(
        ops.ops.iter().find(|o| o.op.name() == "Decode").unwrap().op,
        Op::Decode { stream: false, .. }
    ));

    // A second SaveImage on another image.
    let mut g = fixture("upscale_tail.json");
    g.add(Node::new("25", "SaveImage").with("images", Input::link("11", 0)));
    assert!(
        compile_err(&g)
            .to_string()
            .contains("one generation per workflow")
    );
    // An ImageScaleBy that is not a divisor of the model scale.
    let mut g = fixture("upscale_tail.json");
    g.node_mut("22")
        .unwrap()
        .inputs
        .insert("scale_by".into(), Input::lit(0.3));
    assert!(compile_err(&g).has(Code::UnsupportedValue));
    // Without the scale: the model's.
    let mut g = fixture("upscale_tail.json");
    g.nodes.remove(&NodeId::new("22"));
    g.node_mut("23")
        .unwrap()
        .inputs
        .insert("images".into(), Input::link("21", 0));
    let (ops, _) = compile_ok(&g);
    assert!(ops.ops.iter().any(|o| matches!(
        o.op,
        Op::Upscale {
            factor: Some(4),
            ..
        }
    )));
}

#[test]
fn img2img_replaces_a_user_resize_by_fit_cover() {
    let (ops, w) = compile_ok(&fixture("img2img.json"));
    let s = spec(&ops);
    assert_eq!((s.width, s.height, s.denoise), (1024, 768, Some(0.6)));
    assert!(w.0.iter().any(|d| d.message.contains("SIFitCover")));
    assert!(ops.ops.iter().any(|o| matches!(
        o.op,
        Op::Pixel {
            op: PixelOp::FitCover {
                width: 1024,
                height: 768
            },
            ..
        }
    )));
    assert_eq!(ops.input_names(), ["photo.png"]);
    // denoise 0 is not a KSampler.
    let mut g = fixture("img2img.json");
    g.node_mut("10")
        .unwrap()
        .inputs
        .insert("denoise".into(), Input::lit(0.0));
    assert!(compile_err(&g).to_string().contains("round trip"));
}

#[test]
fn reid_native_and_oracle_shapes_fuse_alike() {
    let (oracle, w) = compile_ok(&fixture("reid_oracle.json"));
    assert!(w.0.iter().any(|d| d.message.contains("tap convention")));
    // The adapter left the LoRA stack.
    assert!(oracle.set.loras.is_empty());
    let r = oracle.set.reference.clone().unwrap();
    assert_eq!(
        r.adapter,
        FileRef::Name("krea2_reid_rank32.safetensors".into())
    );
    assert_eq!(r.vision, None);

    let job = JobDescription {
        prompt: "the same woman hiking in the alps".into(),
        negative: None,
        width: 1024,
        height: 1024,
        steps: 8,
        cfg: 1.0,
        seed: 17072027,
        sampler: SamplerKind::Euler,
        scheduler: Scheduler::Simple,
        shift: None,
        multires: None,
        init: None,
        references: Some(build::RefDesc {
            recipe: "reid-r32".into(),
            inputs: vec!["face.png".into()],
            crops: vec![None],
        }),
        joint_refs: None,
        upscale: None,
        uncond_skip: None,
        count: 1,
        options: JobOptions::default(),
    };
    let set = ModelSetRef {
        dit: FileRef::Name("krea2_turbo_bf16-Q4_0.gguf".into()),
        te: FileRef::Name("qwen3vl_4b_fp8_scaled.safetensors".into()),
        vae: FileRef::Name("qwen_image_vae.safetensors".into()),
        loras: vec![],
        reference: Some(RefAdapterRef {
            adapter: FileRef::Name("krea2_reid_rank32.safetensors".into()),
            strength: 1.0,
            vision: Some(FileRef::Name("mmproj.gguf".into())),
        }),
        upscaler: None,
    };
    let (native, _) = compile_ok(&build::request_graph(&job, &set, Some(ModelFamily::Krea2)));
    assert_eq!(ops_without_origins(&native), ops_without_origins(&oracle));
    // Reference constraints.
    let mut g = fixture("reid_oracle.json");
    g.node_mut("13")
        .unwrap()
        .inputs
        .insert("cfg".into(), Input::lit(2.0));
    g.node_mut("11")
        .unwrap()
        .inputs
        .insert("conditioning".into(), Input::link("9", 0));
    assert!(compile_err(&g).has(Code::UnsupportedTopology));
    // Without the adapter.
    let mut g = fixture("reid_oracle.json");
    g.node_mut("3")
        .unwrap()
        .inputs
        .insert("model".into(), Input::link("1", 0));
    let d = compile_err(&g);
    assert!(d.to_string().contains("adapter"), "{d}");
    // The vision tower is resolved afterwards.
    let (mut ops, _) = compile_ok(&fixture("reid_oracle.json"));
    assert!(resolve_files(&mut ops, &TestResolver).is_empty());
    assert!(ops.set.reference.unwrap().vision.unwrap().path().is_some());
}

#[test]
fn reference_latents_need_the_experimental_flag() {
    let job = |flag: bool| JobDescription {
        joint_refs: Some(build::JointRefDesc {
            inputs: vec!["a".into(), "b".into()],
            max_pixels: 1 << 20,
            method: RefMethod::Index,
        }),
        options: JobOptions {
            experimental_ref_latents: flag,
            ..Default::default()
        },
        ..base_job()
    };
    let d = compile_err(&build::request_graph(&job(false), &base_set(), None));
    assert!(d.to_string().contains("experimental"), "{d}");
    let (ops, _) = compile_ok(&build::request_graph(&job(true), &base_set(), None));
    let s = spec(&ops);
    assert_eq!(s.ref_method, RefMethod::Index);
    match ops
        .ops
        .iter()
        .find(|o| o.op.name() == "Sample")
        .unwrap()
        .op
        .clone()
    {
        Op::Sample {
            joint_refs, init, ..
        } => {
            assert_eq!(joint_refs.len(), 2);
            assert_eq!(init, None);
        }
        _ => unreachable!(),
    }
}

// ---- builder ------------------------------------------------------------------------------

fn base_job() -> JobDescription {
    JobDescription {
        prompt: "a red fox".into(),
        negative: Some("blurry".into()),
        width: 1024,
        height: 768,
        steps: 10,
        cfg: 1.0,
        seed: 7,
        sampler: SamplerKind::ErSde,
        scheduler: Scheduler::Normal,
        shift: None,
        multires: None,
        init: None,
        references: None,
        joint_refs: None,
        upscale: None,
        uncond_skip: None,
        count: 1,
        options: JobOptions::default(),
    }
}

fn base_set() -> ModelSetRef {
    ModelSetRef {
        dit: FileRef::Name("/m/krea2.gguf".into()),
        te: FileRef::Name("/m/te.gguf".into()),
        vae: FileRef::Name("/m/vae.safetensors".into()),
        loras: vec![],
        reference: None,
        upscaler: Some(FileRef::Name("/m/RealESRGAN_x4plus.safetensors".into())),
    }
}

fn ref_set() -> ModelSetRef {
    ModelSetRef {
        reference: Some(RefAdapterRef {
            adapter: FileRef::Name("/m/krea2_inpaint_edit.safetensors".into()),
            strength: 1.0,
            vision: Some(FileRef::Name("/m/mmproj.gguf".into())),
        }),
        ..base_set()
    }
}

fn scenarios() -> Vec<(&'static str, JobDescription)> {
    let mr = |mode| build::MultiResDesc {
        width: 640,
        height: 480,
        steps: 6,
        mode,
        upscale: LatentUpscale::Bilinear,
    };
    let init = |s| build::InitDesc {
        input: "init".into(),
        strength: s,
        mask: None,
    };
    let inpaint = |s| build::InitDesc {
        mask: Some(build::MaskDesc {
            input: "mask".into(),
            blur: 8,
            edit: None,
        }),
        ..init(s)
    };
    vec![
        ("txt2img", base_job()),
        (
            "guided shift n=3",
            JobDescription {
                cfg: 3.5,
                shift: Some(2.0),
                count: 3,
                options: JobOptions {
                    cfg_until: Some(0.5),
                    terminal: crate::schedule::TerminalStep::Evaluate,
                    ..Default::default()
                },
                ..base_job()
            },
        ),
        (
            "multires renoise",
            JobDescription {
                multires: Some(mr(MultiResMode::Renoise)),
                ..base_job()
            },
        ),
        (
            "multires latent",
            JobDescription {
                multires: Some(mr(MultiResMode::Latent)),
                ..base_job()
            },
        ),
        (
            "img2img",
            JobDescription {
                init: Some(init(0.45)),
                count: 2,
                ..base_job()
            },
        ),
        (
            "img2img multires",
            JobDescription {
                init: Some(init(0.6)),
                multires: Some(mr(MultiResMode::Renoise)),
                ..base_job()
            },
        ),
        (
            "round trip",
            JobDescription {
                init: Some(init(0.0)),
                count: 2,
                ..base_job()
            },
        ),
        (
            "upscale",
            JobDescription {
                upscale: Some(build::UpscaleDesc { factor: 2 }),
                ..base_job()
            },
        ),
        (
            "inpaint n=2 upscale",
            JobDescription {
                init: Some(inpaint(0.8)),
                count: 2,
                upscale: Some(build::UpscaleDesc { factor: 2 }),
                ..base_job()
            },
        ),
        (
            "inpaint strength 1",
            JobDescription {
                init: Some(inpaint(1.0)),
                ..base_job()
            },
        ),
    ]
}

#[test]
fn builder_snapshots_round_trips_and_fusion() {
    let mut snapshot = String::new();
    for (name, job) in scenarios() {
        let g = build::request_graph(&job, &base_set(), Some(ModelFamily::Krea2));
        snapshot.push_str(&format!(
            "## {name}\n{}\n",
            serde_json::to_string(&g.to_json()).unwrap()
        ));
        // parse(to_json(build(j))) == build(j)
        assert_eq!(Graph::from_value(&g.to_json()).unwrap(), g, "{name}");
        let (ops, _) = compile_ok(&g);
        if job.init.as_ref().map(|i| i.strength) == Some(0.0) {
            assert!(ops.sample_spec().is_none());
            assert_eq!(ops.image_count(), 2);
            continue;
        }
        let s = spec(&ops);
        assert_eq!(
            (s.width, s.height, s.steps, s.seed),
            (job.width, job.height, job.steps, job.seed),
            "{name}"
        );
        assert_eq!(
            (s.cfg, s.sampler, s.scheduler, s.shift),
            (job.cfg, job.sampler, job.scheduler, job.shift),
            "{name}"
        );
        assert_eq!(s.cfg_until, job.options.cfg_until);
        assert_eq!(s.terminal, job.options.terminal);
        assert_eq!(ops.image_count(), job.count, "{name}");
        assert_eq!(
            s.multires
                .map(|m| (m.width, m.height, m.steps, m.mode, m.upscale)),
            job.multires
                .as_ref()
                .map(|m| (m.width, m.height, m.steps, m.mode, m.upscale)),
            "{name}"
        );
        match (&job.init, job.multires.is_some()) {
            // A KSamplerAdvanced pair starts inside the schedule: the same schedule length.
            (Some(i), true) => assert_eq!(
                denoise_total(job.steps, s.denoise.unwrap()),
                denoise_total(job.steps, i.strength)
            ),
            (i, _) => assert_eq!(
                s.denoise,
                i.as_ref()
                    .map(|i| i.strength)
                    .filter(|&d| d as f64 <= 0.9999),
                "{name}"
            ),
        }
        let negative = ops.ops.iter().find_map(|o| match &o.op {
            Op::EncodeText { negative, .. } => Some(negative.clone()),
            _ => None,
        });
        assert_eq!(
            negative,
            Some((!job.unguided()).then(|| "blurry".to_string()))
        );
        let inpaint = job.init.as_ref().is_some_and(|i| i.mask.is_some());
        let sample_mask = ops.ops.iter().find_map(|o| match &o.op {
            Op::Sample { init, mask, .. } => Some((init.is_some(), mask.is_some())),
            _ => None,
        });
        assert_eq!(
            sample_mask,
            Some((job.init.is_some(), inpaint)),
            "{name}: the init latent and the mask"
        );
        assert_eq!(
            ops.ops.iter().any(|o| matches!(o.op, Op::Composite { .. })),
            inpaint,
            "{name}"
        );
        if let Some(u) = &job.upscale {
            assert!(
                ops.ops
                    .iter()
                    .any(|o| matches!(o.op, Op::Upscale { factor: Some(f), .. } if f == u.factor))
            );
        }
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/workflows/builder.snapshot.txt");
    if std::env::var_os("UPDATE_GOLDEN").is_some() {
        std::fs::write(&path, &snapshot).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path).expect("snapshot (UPDATE_GOLDEN=1)");
    assert_eq!(snapshot, want);
}

#[test]
fn denoise_tails_invert() {
    for steps in [1u32, 4, 8, 10, 30] {
        for d in [0.05f32, 0.3, 0.45, 0.6, 0.77, 0.9, 0.9999] {
            let total = denoise_total(steps, d);
            if total == steps as u64 {
                continue;
            }
            let back = denoise_for(steps, total).unwrap();
            assert_eq!(denoise_total(steps, back), total, "{steps} {d}");
        }
    }
}

#[test]
fn portable_exports_use_file_names() {
    let g = build::request_graph(&base_job(), &base_set(), None);
    let p = build::portable(&g);
    assert_eq!(
        p.node(build::ids::UNET).unwrap().inputs["unet_name"],
        Input::lit("krea2.gguf")
    );
    let text = build::export_json(&g);
    assert!(!text.contains("/m/"));
}

// ---- binding ------------------------------------------------------------------------------

#[test]
fn binding_parameters() {
    let mut g = fixture("krea2_turbo_multires.json");
    let p = bind::BindParams {
        prompt: Some("a cat".into()),
        size: Some((1280, 768)),
        seed: Some(5),
        steps: Some(6),
        cfg: Some(1.0),
        n: Some(2),
        loras: vec![("x.safetensors".into(), 0.5)],
        upscale: Some(("RealESRGAN_x2plus.safetensors".into(), 2)),
        cache: Some(0.1),
        eval_last_step: Some(true),
        ..Default::default()
    };
    bind::bind(&mut g, &p, &BTreeMap::new()).unwrap();
    let (ops, _) = compile_ok(&g);
    let s = spec(&ops);
    assert_eq!((s.width, s.height, s.steps, s.seed), (1280, 768, 6, 5));
    // The low size keeps the 640/1024 ratio; k clamped to steps - 1.
    let m = s.multires.unwrap();
    assert_eq!((m.width, m.height, m.steps), (800, 480, 5));
    assert_eq!(ops.image_count(), 2);
    assert_eq!(
        ops.set.loras,
        vec![(FileRef::Name("x.safetensors".into()), 0.5)]
    );
    assert!(ops.ops.iter().any(|o| matches!(
        o.op,
        Op::Upscale {
            factor: Some(2),
            ..
        }
    )));
    assert!(s.cache.is_some());
    assert_eq!(s.terminal, crate::schedule::TerminalStep::Evaluate);
    match &ops.ops[0].op {
        Op::EncodeText { prompt, .. } => assert_eq!(prompt, "a cat"),
        _ => unreachable!(),
    }
    // Errors: a strength without an init image; a negative on a zeroed negative.
    let mut g = fixture("krea2_quality.json");
    let p = bind::BindParams {
        strength: Some(0.5),
        ..Default::default()
    };
    assert!(bind::bind(&mut g, &p, &BTreeMap::new()).is_err());
    let p = bind::BindParams {
        negative_prompt: Some("x".into()),
        cfg: Some(3.0),
        ..Default::default()
    };
    assert!(bind::bind(&mut g, &p, &BTreeMap::new()).is_err());
    // img2img: strength, n, an explicit override.
    let mut g = fixture("img2img.json");
    let p = bind::BindParams {
        strength: Some(0.3),
        n: Some(3),
        prompt: Some("override".into()),
        ..Default::default()
    };
    let o = BTreeMap::from([("prompt".to_string(), "6.text".to_string())]);
    bind::bind(&mut g, &p, &o).unwrap();
    let (ops, _) = compile_ok(&g);
    assert_eq!(spec(&ops).denoise, Some(0.3));
    assert_eq!(ops.image_count(), 3);
    // Images by node order; too many images.
    assert_eq!(bind::image_names(&g, 1).unwrap(), ["photo.png"]);
    assert!(
        bind::image_names(&g, 2)
            .unwrap_err()
            .has(Code::MissingImage)
    );
    // Steps on a multires img2img pair cannot be rebound.
    let job = JobDescription {
        init: Some(build::InitDesc {
            input: "init".into(),
            strength: 0.5,
            mask: None,
        }),
        multires: Some(build::MultiResDesc {
            width: 640,
            height: 480,
            steps: 6,
            mode: MultiResMode::Renoise,
            upscale: LatentUpscale::Bicubic,
        }),
        ..base_job()
    };
    let mut g = build::request_graph(&job, &base_set(), None);
    let p = bind::BindParams {
        steps: Some(4),
        ..Default::default()
    };
    assert!(bind::bind(&mut g, &p, &BTreeMap::new()).is_err());
}

/// The real workflow of the Mac's ComfyUI (`user/default/workflows/txt2img1.json`, UI format,
/// converted to the API format as ComfyUI's "Export (API)" does; `CLIPLoader.type` is
/// `lumina2` there, and it is not interpreted).
#[test]
fn a_real_comfy_export() {
    let d = compile_err(&fixture("mac_comfy_anima_txt2img.json"));
    assert!(d.has(Code::UnsupportedValue));
    assert!(d.to_string().contains("res_multistep"), "{d}");
    let mut g = fixture("mac_comfy_anima_txt2img.json");
    g.node_mut("70")
        .unwrap()
        .inputs
        .insert("sampler_name".into(), Input::lit("er_sde"));
    let (ops, _) = compile_ok(&g);
    let s = spec(&ops);
    assert_eq!((s.steps, s.seed, s.shift), (8, 42, Some(3.0)));
    assert_eq!(ops.set.te, FileRef::Name("qwen_3_4b.safetensors".into()));
}

#[test]
fn missing_files_are_reported() {
    let mut g = fixture("krea2_quality.json");
    g.node_mut("1")
        .unwrap()
        .inputs
        .insert("unet_name".into(), Input::lit("missing.gguf"));
    let (mut ops, _) = compile_ok(&g);
    let d = resolve_files(&mut ops, &TestResolver);
    assert!(d.has(Code::MissingFile));
    assert!(d.to_string().contains("searched models/"), "{d}");
}

/// MOSS-Image: the built graph carries the uncond skip-layer guidance as
/// `SkipLayerGuidanceDiTSimple`, the FLUX.2 empty latent and CLIP type `moss_image`, and
/// fusing it gives the request back; skip-layer guidance on Krea 2 is refused.
#[test]
fn moss_uncond_skip_round_trip() {
    let skip = crate::schedule::UncondSkip {
        layers: vec![22],
        start: 0.0,
        end: 0.5,
    };
    let job = JobDescription {
        cfg: 2.5,
        steps: 25,
        shift: Some(5.0),
        uncond_skip: Some(skip.clone()),
        ..base_job()
    };
    let set = ModelSetRef {
        dit: FileRef::Name("/m/moss_image_sft_int8_convrot.safetensors".into()),
        te: FileRef::Name("/m/qwen3.5_9b_int8_convrot.safetensors".into()),
        vae: FileRef::Name("/m/flux2-vae_small.safetensors".into()),
        ..base_set()
    };
    let g = build::request_graph(&job, &set, Some(ModelFamily::Moss));
    let class = |id: &str| g.node(id).map(|n| n.class.clone());
    assert_eq!(
        class(build::ids::LATENT).as_deref(),
        Some("EmptyFlux2LatentImage")
    );
    assert_eq!(
        class(build::ids::SKIP_LAYER_GUIDANCE).as_deref(),
        Some("SkipLayerGuidanceDiTSimple")
    );
    assert_eq!(
        g.node(build::ids::CLIP).unwrap().inputs.get("type"),
        Some(&graph::Input::lit("moss_image"))
    );
    let (ops, _) = compile_ok(&g);
    let s = spec(&ops);
    assert_eq!(s.uncond_skip, Some(skip.clone()));
    assert_eq!((s.cfg, s.shift), (2.5, Some(5.0)));

    // Unguided: no skip-layer node (it would not do anything).
    let g = build::request_graph(
        &JobDescription {
            cfg: 1.0,
            ..job.clone()
        },
        &set,
        Some(ModelFamily::Moss),
    );
    assert!(g.node(build::ids::SKIP_LAYER_GUIDANCE).is_none());
    assert_eq!(spec(&compile_ok(&g).0).uncond_skip, None);

    // Not for Krea 2.
    let g = build::request_graph(&job, &base_set(), Some(ModelFamily::Krea2));
    assert!(compile_err(&g).has(Code::FamilyMismatch));
}

#[test]
fn inpainting_fuses_mask_sample_and_composite() {
    let job = JobDescription {
        init: Some(build::InitDesc {
            input: "init".into(),
            strength: 0.7,
            mask: Some(build::MaskDesc {
                input: "mask".into(),
                blur: 6,
                edit: None,
            }),
        }),
        ..base_job()
    };
    let g = build::request_graph(&job, &base_set(), Some(ModelFamily::Krea2));
    let (ops, _) = compile_ok(&g);
    assert!(
        ops.summary().starts_with("inpainting (denoise 0.7)"),
        "{}",
        ops.summary()
    );
    let mut names = ops.input_names();
    names.sort();
    assert_eq!(names, ["init", "mask"]);
    let find = |f: &dyn Fn(&Op) -> bool| ops.ops.iter().position(|o| f(&o.op)).unwrap();
    let mask_op = find(&|o| matches!(o, Op::Mask { .. }));
    let Op::Mask { fit, out: mask, .. } = &ops.ops[mask_op].op else {
        unreachable!()
    };
    assert_eq!(
        *fit,
        MaskFit {
            channel: 0,
            width: job.width,
            height: job.height,
            blur: 6
        }
    );
    let Op::EncodeImages { inputs, .. } =
        &ops.ops[find(&|o| matches!(o, Op::EncodeImages { .. }))].op
    else {
        unreachable!()
    };
    let fit_image = inputs[0];
    let Op::Sample { init, mask: m, .. } = &ops.ops[find(&|o| matches!(o, Op::Sample { .. }))].op
    else {
        unreachable!()
    };
    assert!(init.is_some());
    assert_eq!(*m, Some(*mask));
    let decode = find(&|o| matches!(o, Op::Decode { .. }));
    assert!(matches!(
        ops.ops[decode].op,
        Op::Decode { stream: false, .. }
    ));
    let composite = find(&|o| matches!(o, Op::Composite { .. }));
    assert!(composite > decode);
    let Op::Composite {
        destination,
        mask: cm,
        ..
    } = &ops.ops[composite].op
    else {
        unreachable!()
    };
    // The composite pastes into the same fit pixels the encoder took, with the same mask.
    assert_eq!((*destination, *cm), (fit_image, *mask));
}

#[test]
fn edit_inpainting_fills_the_reference_and_composites() {
    let job = JobDescription {
        init: Some(build::InitDesc {
            input: "init".into(),
            strength: 0.5,
            mask: Some(build::MaskDesc {
                input: "mask".into(),
                blur: 8,
                edit: Some("inpaint-edit".into()),
            }),
        }),
        ..base_job()
    };
    let g = build::request_graph(&job, &ref_set(), Some(ModelFamily::Krea2));
    // Sampled from noise at full strength, with the masked-out init image as reference.
    assert!(g.node(build::ids::NOISE_MASK).is_none());
    assert!(g.node(build::ids::INIT_ENCODE).is_none());
    assert_eq!(
        g.node(build::ids::SAMPLER).unwrap().inputs["denoise"],
        Input::lit(1.0)
    );
    let (ops, _) = compile_ok(&g);
    let find = |f: &dyn Fn(&Op) -> bool| ops.ops.iter().position(|o| f(&o.op)).unwrap();
    let Op::FillMask {
        image: filled_from,
        mask: sharp,
        out: filled,
    } = ops.ops[find(&|o| matches!(o, Op::FillMask { .. }))].op
    else {
        unreachable!()
    };
    let Op::PrepareReferences { recipe, inputs, .. } =
        &ops.ops[find(&|o| matches!(o, Op::PrepareReferences { .. }))].op
    else {
        unreachable!()
    };
    assert_eq!(
        (recipe.as_str(), inputs.as_slice()),
        ("inpaint-edit", &[filled][..])
    );
    let Op::Sample { init, mask, .. } = &ops.ops[find(&|o| matches!(o, Op::Sample { .. }))].op
    else {
        unreachable!()
    };
    assert_eq!((*init, *mask), (None, None));
    let Op::Composite {
        destination,
        mask: soft,
        ..
    } = ops.ops[find(&|o| matches!(o, Op::Composite { .. }))].op
    else {
        unreachable!()
    };
    assert_eq!(destination, filled_from);
    assert_ne!(soft, sharp);
    let blur = |slot| {
        ops.ops.iter().find_map(|o| match &o.op {
            Op::Mask { fit, out, .. } if *out == slot => Some(fit.blur),
            _ => None,
        })
    };
    assert_eq!((blur(sharp), blur(soft)), (Some(0), Some(8)));
}

#[test]
fn inpainting_errors() {
    let job = JobDescription {
        init: Some(build::InitDesc {
            input: "init".into(),
            strength: 0.7,
            mask: Some(build::MaskDesc {
                input: "mask".into(),
                blur: 0,
                edit: None,
            }),
        }),
        ..base_job()
    };
    let set = base_set();
    // Alpha masks are refused with a hint.
    let mut g = build::request_graph(&job, &set, Some(ModelFamily::Krea2));
    g.node_mut(build::ids::MASK_LOAD)
        .unwrap()
        .inputs
        .insert("channel".into(), Input::lit("alpha"));
    let d = compile_err(&g);
    assert!(d.to_string().contains("alpha masks"), "{d}");
    // A mask of another size.
    let mut g = build::request_graph(&job, &set, Some(ModelFamily::Krea2));
    g.node_mut(build::ids::MASK_FIT)
        .unwrap()
        .inputs
        .insert("width".into(), Input::lit(512));
    let d = compile_err(&g);
    assert!(d.to_string().contains("mask must be fit"), "{d}");
    // Multi-resolution inpainting.
    let mut mr = job.clone();
    mr.multires = Some(build::MultiResDesc {
        width: 640,
        height: 480,
        steps: 6,
        mode: MultiResMode::Renoise,
        upscale: LatentUpscale::Bicubic,
    });
    let g = build::request_graph(&mr, &set, Some(ModelFamily::Krea2));
    let d = compile_err(&g);
    assert!(d.to_string().contains("multi-resolution"), "{d}");
    // A noise mask on an empty latent.
    let mut g = build::request_graph(&job, &set, Some(ModelFamily::Krea2));
    g.add(
        Node::new(build::ids::LATENT, "EmptySD3LatentImage")
            .with("width", Input::lit(job.width))
            .with("height", Input::lit(job.height))
            .with("batch_size", Input::lit(1)),
    );
    g.node_mut(build::ids::NOISE_MASK)
        .unwrap()
        .inputs
        .insert("samples".into(), Input::link(build::ids::LATENT, 0));
    let d = compile_err(&g);
    assert!(d.to_string().contains("needs an init image"), "{d}");
}
