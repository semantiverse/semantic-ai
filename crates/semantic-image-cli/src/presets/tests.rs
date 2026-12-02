use super::*;

use SamplerKind::Euler;

const ANIMA_NEGATIVE: &str = "worst quality, low quality, score_1, score_2, score_3, \
                              artist name, blurry, jpeg artifacts, chromatic aberration";

#[test]
fn catalog_ids_modes_and_aliases() {
    for e in catalog().models {
        assert_eq!(slug(e.id), e.id, "ids are slugs");
        assert!(!e.modes.is_empty(), "{}", e.id);
    }
    // Every preset is `<model>-<mode>` and has an example prompt; a plain model id is its
    // default mode.
    for p in all_presets() {
        assert_eq!(p.name, format!("{}-{}", p.model, p.mode));
        assert!(
            p.example_prompt.is_some_and(|e| !e.is_empty()),
            "{}",
            p.name
        );
    }
    // Anima Base has only its quality mode; Anima Turbo v1.2 is a model of its own.
    assert_eq!(preset("anima").unwrap().name, "anima-quality");
    assert_eq!(
        all_presets().filter(|p| p.model == "anima").count(),
        1,
        "anima has one mode"
    );
    let turbo = preset("anima-turbo").unwrap();
    assert_eq!(turbo.name, "anima-turbo-turbo");
    assert_eq!(turbo.dit.local_names, ["anima-turbo-v1.2.safetensors"]);
    assert!(turbo.loras.is_empty());
    for old in ["animaturbo", "animaturbo-turbo"] {
        assert_eq!(preset(old).unwrap().name, "anima-turbo-turbo");
    }
    // The finetunes keep their Turbo-LoRA modes.
    for p in ["illustrij-a1-turbo", "illustrij-tinker-turbo"] {
        assert_eq!(preset(p).unwrap().loras.len(), 1, "{p}");
    }
    assert_eq!(preset("stableyogi").unwrap().name, "stableyogi-quality");
    assert_eq!(
        preset("stableyogi").unwrap().dit.local_names,
        [STABLE_YOGI_NAME]
    );
    assert_eq!(preset("illustrij-a1").unwrap().name, "illustrij-a1-quality");
    let turbo = preset("illustrij-a1-turbo").unwrap();
    assert_eq!((turbo.steps, turbo.cfg, turbo.loras.len()), (8, 1.0, 1));
    assert_eq!((turbo.width, turbo.height), (720, 1280));
    // Old ids are aliases.
    for (old, new) in [
        ("quality", "stableyogi-quality"),
        ("fast", "krea2turbo-fast"),
        ("turbo", "krea2turbo-turbo"),
        ("raw", "krea2raw-quality"),
    ] {
        assert_eq!(preset(old).unwrap().name, new);
    }
    let anima = preset("anima-quality").unwrap();
    assert_eq!(
        anima.prompt("1girl"),
        "masterpiece, best quality, score_7, 1girl"
    );
    assert_eq!(
        anima.prompt("masterpiece, best quality, score_7, 1girl"),
        "masterpiece, best quality, score_7, 1girl"
    );
    assert_eq!(preset("animaturbo").unwrap().prompt("1girl"), "1girl");
    assert!(preset("nope-quality").is_err());
    assert_eq!(
        slug("Ultra Realistic v1.5 (Q4_0)"),
        "ultra-realistic-v1-5-q4-0"
    );
}

#[test]
fn discovers_local_checkpoints() {
    use semantic_image_local::test_util::{SafetensorsWriter, randn, tempdir};
    let dir = tempdir().unwrap();
    let sub = dir.path().join("DiffusionModels");
    std::fs::create_dir_all(&sub).unwrap();
    let mut w = SafetensorsWriter::new();
    for name in [
        "txtfusion.projector.weight",
        "first.weight",
        "blocks.0.attn.wq.weight",
        "tproj.1.weight",
    ] {
        w.tensor(name, randn(&[2, 2], 0));
    }
    w.write(sub.join("My Krea Merge v2.safetensors")).unwrap();
    // A catalog file and a non-model are not discovered.
    w.write(sub.join(STABLE_YOGI_NAME.replace(".gguf", ".safetensors")))
        .unwrap();
    std::fs::write(sub.join("notes.safetensors"), b"junk").unwrap();
    let found = discover(dir.path());
    let ids: Vec<_> = found.iter().map(|e| e.id).collect();
    assert!(ids.contains(&"my-krea-merge-v2"), "{ids:?}");
    assert!(!ids.contains(&"notes"));
    let e = found.iter().find(|e| e.id == "my-krea-merge-v2").unwrap();
    assert_eq!(e.family, ModelFamily::Krea2);
    assert!(!e.dit.downloadable());
    let presets = flatten(&found, true);
    let names: Vec<_> = presets.iter().map(|p| p.name).collect();
    assert!(
        names.contains(&"my-krea-merge-v2-quality") && names.contains(&"my-krea-merge-v2-fast")
    );
    assert!(presets.iter().all(|p| p.discovered));
    assert_eq!(
        presets[0].example_prompt,
        Some(family_prompt(ModelFamily::Krea2))
    );
}

#[test]
fn presets_parse() {
    for p in all_presets().filter(|p| p.dit.downloadable()) {
        ModelRef::parse(p.dit.reference).unwrap();
        for (l, _) in p.loras {
            ModelRef::parse(l.reference).unwrap();
        }
    }
    ModelRef::parse(anima_te().reference).unwrap();
    ModelRef::parse(t5_tokenizer().reference).unwrap();
    let names: Vec<_> = all_presets().map(|p| p.name).collect();
    let unique: std::collections::HashSet<_> = names.iter().collect();
    assert_eq!(unique.len(), names.len());
    let tinker = preset("illustrij-tinker").unwrap();
    assert_eq!((tinker.width, tinker.height, tinker.cfg), (720, 1280, 5.0));
    assert_eq!(tinker.negative, Some(ANIMA_NEGATIVE));
    match ModelRef::parse(tinker.dit.reference).unwrap() {
        ModelRef::Civitai(f) => assert_eq!(f.hosts(), ["civitai.red"]),
        other => panic!("{other:?}"),
    }
    assert!(preset("anima-turbo").unwrap().negative.is_none());
    for q in [TeQuant::Q8, TeQuant::Q4km] {
        ModelRef::parse(q.file().reference).unwrap();
    }
    ModelRef::parse(vae().reference).unwrap();
    ModelRef::parse(tokenizer().reference).unwrap();
    let p = preset(default_preset()).unwrap();
    assert_eq!((p.steps, p.cfg, p.width), (10, 1.0, 1024));
    match ModelRef::parse(p.dit.reference).unwrap() {
        ModelRef::Civitai(f) => {
            assert_eq!(f.name.as_deref(), Some(STABLE_YOGI_NAME));
            assert!(f.sha256.unwrap().starts_with("11cfa990"));
        }
        other => panic!("{other:?}"),
    }
    assert!(preset("nope").is_err());
    let reference = preset("krea2turbo-reference").unwrap();
    assert_eq!(
        (reference.steps, reference.sampler, reference.shift),
        (8, Euler, Some(1.15))
    );
    assert_eq!(reference.reference.unwrap().recipe, "reid-r32");
}

#[test]
fn models_dir_lookup() {
    let dir = std::env::temp_dir().join(format!("semantic-image-cli-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("DiffusionModels")).unwrap();
    std::fs::create_dir_all(dir.join("vae")).unwrap();
    std::fs::write(dir.join("DiffusionModels").join(STABLE_YOGI_NAME), b"x").unwrap();
    std::fs::write(dir.join("vae/qwen_image_vae.safetensors"), b"x").unwrap();
    let p = preset(default_preset()).unwrap();
    assert_eq!(
        p.dit.status(Some(&dir)),
        Status::Local(dir.join("DiffusionModels").join(STABLE_YOGI_NAME))
    );
    assert!(matches!(vae().status(Some(&dir)), Status::Local(_)));
    assert_eq!(
        user_file("qwen_image_vae.safetensors", Kind::Vae, Some(&dir)).unwrap(),
        dir.join("vae/qwen_image_vae.safetensors")
    );
    assert!(user_file("missing.gguf", Kind::Dit, Some(&dir)).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
