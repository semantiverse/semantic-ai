use std::fmt::Write as _;

use super::*;
use crate::presets::{UPSCALE_FACTORS, flatten};

/// Every resolved value of a catalog, as text: the presets, upscalers, shared files, family
/// modes, aliases and the default preset.
fn dump(c: &Catalog) -> String {
    let mut s = String::new();
    for p in flatten(c.models, false) {
        writeln!(s, "{p:#?}").unwrap();
    }
    for u in c.upscalers {
        writeln!(s, "{u:#?}").unwrap();
    }
    for id in [
        "vae",
        "anima-te",
        "tokenizer",
        "t5-tokenizer",
        "vision-projector",
        "reid-adapter",
        "te-q8",
        "te-q4km",
        "moss-te",
        "moss-vae",
        "moss-tokenizer",
    ] {
        writeln!(s, "{:#?}", c.file(id)).unwrap();
    }
    for family in [ModelFamily::Krea2, ModelFamily::Anima, ModelFamily::Moss] {
        let (modes, prompt) = c.family(family);
        writeln!(s, "{modes:#?}\n{prompt:?}").unwrap();
    }
    writeln!(
        s,
        "{:?}\n{}\n{:?}",
        c.aliases, c.default_preset, UPSCALE_FACTORS
    )
    .unwrap();
    s
}

/// Pins the full resolved public catalog (`catalog/public.snapshot.txt`, taken from the
/// hard-coded catalog this file replaced). After a deliberate change, regenerate it with
/// `UPDATE_CATALOG_SNAPSHOT=1 cargo test -p semantic-image-cli public_catalog_snapshot`.
#[test]
fn public_catalog_snapshot() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("catalog/public.snapshot.txt");
    let c = Catalog::from_sources(&[("public.yaml", PUBLIC)]).unwrap();
    let got = dump(&c);
    if std::env::var_os("UPDATE_CATALOG_SNAPSHOT").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    if got != want {
        let line = got
            .lines()
            .zip(want.lines())
            .position(|(a, b)| a != b)
            .unwrap_or(got.lines().count().min(want.lines().count()));
        panic!(
            "the public catalog differs from {} from line {}: got {:?}, want {:?}",
            path.display(),
            line + 1,
            got.lines().nth(line),
            want.lines().nth(line)
        );
    }
}

/// The built-in catalog is the public one plus, when present, the private additions: every
/// public model keeps its place and settings.
#[test]
fn embedded_catalog_extends_the_public_one() {
    let public = Catalog::from_sources(&[("public.yaml", PUBLIC)]).unwrap();
    let embedded = Catalog::embedded().unwrap();
    let ids: Vec<_> = embedded.models.iter().map(|m| m.id).collect();
    let mut last = 0;
    for m in public.models {
        let i = ids.iter().position(|id| *id == m.id).unwrap();
        assert!(i >= last, "{} moved", m.id);
        last = i;
        let e = &embedded.models[i];
        let modes = |e: &ModelEntry| e.modes.iter().map(|m| format!("{m:?}")).collect::<Vec<_>>();
        assert!(modes(e).starts_with(&modes(m)), "{}", m.id);
    }
    assert_eq!(embedded.default_preset, public.default_preset);
    if PRIVATE.is_none() {
        assert_eq!(dump(&embedded), dump(&public));
    }
}

/// A complete catalog with neutral names: every shared file, both families, one model.
const CUSTOM: &str = r#"
default_preset: demo-quality
aliases: { demo-old: demo-fast }
files:
  vae: { kind: vae, local_names: [demo_vae.safetensors], size_gb: 0.25 }
  te-q8: { kind: text_encoder, hf: { repo: example/te, path: te-q8.gguf }, size_gb: 4 }
  te-q4km: { kind: text_encoder, hf: { repo: example/te, path: te-q4.gguf }, size_gb: 2 }
  anima-te: { kind: text_encoder, local_names: [anima_te.safetensors], size_gb: 1 }
  tokenizer: { kind: tokenizer, local_names: [tokenizer.json], size_gb: 0.01 }
  t5-tokenizer: { kind: tokenizer, local_names: [t5.json], size_gb: 0.01 }
  vision-projector: { kind: vision, local_names: [mmproj.gguf], size_gb: 1 }
  reid-adapter: { kind: adapter, local_names: [adapter.safetensors], size_gb: 0.2 }
  moss-te: { kind: text_encoder, local_names: [moss_te.safetensors], size_gb: 9 }
  moss-vae: { kind: vae, local_names: [flux2_vae.safetensors], size_gb: 0.25 }
  moss-tokenizer: { kind: tokenizer, local_names: [qwen35.json], size_gb: 0.02 }
  demo-lora: { kind: lora, local_names: [demo_lora.safetensors], size_gb: 0.1 }
prompts: { demo: A lighthouse on a cliff at dusk. }
negatives: { demo: blurry }
modes:
  base-fast:
    name: fast
    description: Four steps.
    steps: 4
    cfg: 1.0
    sampler: euler
    scheduler: simple
families:
  krea2: { modes: [base-fast], prompt: demo }
  anima: { modes: [base-fast], prompt: demo }
  moss: { modes: [base-fast], prompt: demo }
models:
  - id: demo
    name: Demo Model
    description: A demo checkpoint.
    family: krea2
    dit:
      kind: dit
      civitai: { model: 1, version: 22, file: 333, name: Demo Model v1.safetensors, sha256: ABCD }
      size_gb: 8
    modes:
      - name: quality
        description: Twenty steps.
        steps: 20
        cfg: 3.5
        sampler: er_sde
        scheduler: beta
        size: [832, 1216]
        multires: { size: 640, steps: 15 }
        negative: demo
        prompt_prefix: "photo, "
        loras: [{ file: demo-lora, strength: 0.5 }]
      - base-fast
    prompt: demo
upscalers:
  - id: demo-x2
    name: Demo x2
    description: A 2x upscaler.
    scale: 2
    file: { kind: upscaler, hf: { repo: example/up, path: x2.safetensors, revision: abc }, size_gb: 0.1 }
"#;

#[test]
fn custom_catalog_file() {
    let dir = semantic_image_local::test_util::tempdir().unwrap();
    let path = dir.path().join("my-catalog.yaml");
    std::fs::write(&path, CUSTOM).unwrap();
    let c = Catalog::from_file(&path).unwrap();
    assert_eq!(c.default_preset, "demo-quality");
    assert_eq!(c.aliases, [("demo-old", "demo-fast")]);
    let presets = flatten(c.models, false);
    let names: Vec<_> = presets.iter().map(|p| p.name).collect();
    assert_eq!(names, ["demo-quality", "demo-fast"]);
    let q = &presets[0];
    assert_eq!(
        q.dit.reference,
        "civitai://22?fileId=333&name=Demo%20Model%20v1.safetensors&sha256=ABCD"
    );
    assert_eq!(q.dit.local_names, ["Demo Model v1.safetensors"]);
    assert_eq!(
        (q.steps, q.cfg, q.sampler, q.scheduler),
        (20, 3.5, SamplerKind::ErSde, Scheduler::Beta)
    );
    assert_eq!(
        (q.width, q.height, q.multires),
        (832, 1216, Some((640, 15)))
    );
    assert_eq!(q.negative, Some("blurry"));
    assert_eq!(q.prompt("a cat"), "photo, a cat");
    assert_eq!(q.example_prompt, Some("A lighthouse on a cliff at dusk."));
    assert_eq!(q.loras[0].0.local_names, ["demo_lora.safetensors"]);
    assert_eq!(q.loras[0].1, 0.5);
    assert_eq!((presets[1].width, presets[1].steps), (1024, 4));
    assert_eq!(c.file("te-q8").reference, "hf://example/te/te-q8.gguf");
    assert!(!c.file("vae").downloadable());
    assert_eq!(
        c.upscalers[0].file.reference,
        "hf://example/up/x2.safetensors@abc"
    );
    assert_eq!(
        c.family(ModelFamily::Anima).1,
        "A lighthouse on a cliff at dusk."
    );
}

/// The `--catalog` flag (and its environment variable) parse as a global option.
#[test]
fn catalog_flag() {
    use clap::Parser;
    let cli = crate::Cli::try_parse_from(["semantic-image", "models", "--catalog", "c.yaml"]);
    assert_eq!(cli.unwrap().catalog.as_deref(), Some(Path::new("c.yaml")));
}

#[test]
fn errors_name_the_file_and_path() {
    let err = |text: &str| {
        let e = Catalog::from_sources(&[("my.yaml", text)]).unwrap_err();
        format!("{e:#}")
    };
    // Bad input: the YAML path.
    let e = err(&CUSTOM.replace("steps: 20", "steps: many"));
    assert!(
        e.starts_with("my.yaml: models[0].modes[0].steps: invalid type"),
        "{e}"
    );
    assert!(e.contains("line 41"), "{e}");
    let e = err(&CUSTOM.replace("sampler: er_sde", "sampler: dpm"));
    assert!(
        e.contains("my.yaml: models[0].modes[0]") && e.contains("dpm"),
        "{e}"
    );
    let e = err(&CUSTOM.replace("default_preset:", "default_preste:"));
    assert!(
        e.starts_with("my.yaml: ") && e.contains("default_preste"),
        "{e}"
    );
    let e = err("models: [ {id: x");
    assert!(e.starts_with("my.yaml: did not find expected"), "{e}");
    // Dangling ids and missing pieces: the place in the catalog.
    let e = err(&CUSTOM.replace("file: demo-lora", "file: nope-lora"));
    assert!(
        e.contains("my.yaml")
            && e.contains("models[0] (demo).modes[0].loras[0].file")
            && e.contains("nope-lora"),
        "{e}"
    );
    let e = err(&CUSTOM.replace("      - base-fast\n", "      - base-slow\n"));
    assert!(
        e.contains("models[0] (demo).modes[1]") && e.contains("base-slow"),
        "{e}"
    );
    let e = err(&CUSTOM.replace("demo-old: demo-fast", "demo-old: demo-turbo"));
    assert!(e.contains("aliases.demo-old"), "{e}");
    let e = err(&CUSTOM.replace("  vae: {", "  vae2: {"));
    assert!(e.contains("missing the component \"vae\""), "{e}");
    let e = err(&CUSTOM.replace("    prompt: demo\nupscalers", "    prompt: dem\nupscalers"));
    assert!(
        e.contains("models[0] (demo).prompt") && e.contains("dem"),
        "{e}"
    );
    let e = err(&CUSTOM.replace(
        "sha256: ABCD }",
        "sha256: ABCD }\n      hf: { repo: a/b, path: c }",
    ));
    assert!(
        e.contains("models[0] (demo).dit") && e.contains("not both"),
        "{e}"
    );
    // A missing file names the path.
    let e = format!(
        "{:#}",
        Catalog::from_file(Path::new("/nonexistent/c.yaml")).unwrap_err()
    );
    assert!(e.contains("/nonexistent/c.yaml"), "{e}");
}

/// A second file adds models (after a given one), modes of an existing model, files and
/// prompts, and replaces keyed entries.
#[test]
fn merging_adds_models_and_modes() {
    let extra = r#"
prompts: { other: A quiet harbour. }
negatives: { demo: grainy }
models:
  - id: demo
    modes:
      - { base: base-fast, name: faster, steps: 2 }
  - id: second
    after: demo
    name: Second
    description: Another checkpoint.
    family: anima
    dit: { kind: dit, local_names: [second.safetensors], size_gb: 4 }
    modes: [base-fast]
    prompt: other
  - id: third
    name: Third
    description: Appended.
    family: krea2
    dit: { kind: dit, local_names: [third.safetensors], size_gb: 4 }
    modes: [base-fast]
"#;
    let c = Catalog::from_sources(&[("a.yaml", CUSTOM), ("b.yaml", extra)]).unwrap();
    let names: Vec<_> = flatten(c.models, false).iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "demo-quality",
            "demo-fast",
            "demo-faster",
            "second-fast",
            "third-fast"
        ]
    );
    let demo = &c.models[0];
    assert_eq!(demo.name, "Demo Model");
    assert_eq!(demo.modes[2].steps, 2);
    assert_eq!(demo.modes[0].negative, Some("grainy"));
    assert_eq!(c.models[1].prompt, Some("A quiet harbour."));
    assert_eq!(c.models[2].prompt, None);
    let e = Catalog::from_sources(&[
        ("a.yaml", CUSTOM),
        ("b.yaml", "models: [{id: x, after: nope}]"),
    ])
    .unwrap_err();
    assert!(format!("{e:#}").contains("b.yaml") && format!("{e:#}").contains("nope"));
}
