//! Krea 2 detection and configuration from the headers of the real weight files.
//!
//! `tests/data/krea2/*` are the published files truncated after their header (no tensor
//! data): the Civitai Stable Yogi V1.5 Q4_0 GGUF (`general.architecture = qwen_image`), molbal's
//! raw Q4_0 GGUF, the vantage raw "Q4_0" GGUF (Q5_K and Q4_0 mixed, with extra `last.up`/`last.down`
//! tensors), and Comfy's bf16 and fp8_scaled safetensors (the latter with its
//! `_quantization_metadata` removed to keep it small).

use semantic_image_core::config::krea2::Krea2DitConfig;
use semantic_image_core::gguf_meta::ModelFamily;
use semantic_image_local::Device;
use semantic_image_local::dit::detect;
use semantic_image_local::weights::open;

fn data(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/krea2")
        .join(name)
}

#[test]
fn detects_all_krea2_variants() {
    let files = [
        ("civitai_stableyogi_q4_0.gguf", "Q4_0", "F32"),
        ("molbal_raw_q4_0.gguf", "Q4_0", "Q4_0"),
        ("vantage_raw_q4_0.gguf", "Q5K", "F16"), // candle's name for Q5_K
        ("krea2_raw_bf16.safetensors", "BF16", "F32"),
        ("krea2_raw_fp8_scaled.safetensors", "F8_E4M3", "BF16"),
    ];
    for (file, block_dtype, first_dtype) in files {
        let src = open(data(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let det = detect(src.as_ref()).unwrap_or_else(|| panic!("{file}: not detected"));
        assert_eq!(det.family, ModelFamily::Krea2, "{file}");
        assert_eq!(det.prefix, "", "{file}");
        let cfg = Krea2DitConfig::from_tensors(&src.list()).unwrap();
        assert_eq!(cfg, Krea2DitConfig::default(), "{file}");

        let wq = src.meta("blocks.0.attn.wq.weight").unwrap();
        assert_eq!(wq.shape, [6144, 6144], "{file}");
        assert_eq!(wq.dtype, block_dtype, "{file}");
        let first = src.meta("first.weight").unwrap();
        assert_eq!(first.shape, [6144, 64], "{file}");
        assert_eq!(first.dtype, first_dtype, "{file}");
        assert_eq!(
            src.meta("txtfusion.projector.weight").unwrap().shape,
            [1, 12]
        );
        assert_eq!(src.meta("last.modulation.lin").unwrap().shape, [2, 6144]);
        // Header only: no tensor data.
        assert!(
            src.tensor("blocks.27.mlp.down.weight", &Device::Cpu)
                .is_err()
        );
    }
}

#[test]
fn other_models_are_not_krea2() {
    // The test files of the other packages, if present, must not be taken for Krea 2.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path
            .extension()
            .is_some_and(|e| e == "safetensors" || e == "gguf")
            && let Ok(src) = open(&path)
        {
            let family = detect(src.as_ref()).map(|d| d.family);
            assert_ne!(family, Some(ModelFamily::Krea2), "{}", path.display());
        }
    }
}
