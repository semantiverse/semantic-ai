//! Text encoder and tokenizer parity with ComfyUI fixtures (`scripts/reference/image`).
//!
//! ```text
//! PARITY_FIXTURES=~/semantic-ref/fixtures QWEN_TOKENIZER_JSON=.../tokenizer.json \
//! KREA2_TE=.../qwen3vl_4b_fp8_scaled.safetensors PARITY_DEVICE=metal \
//!   cargo test -p semantic-image-local --release --features metal --test parity_te -- --ignored --nocapture
//! ```
//!
//! - `PARITY_FIXTURES`: the directory with `tokens.json` and `te.safetensors`.
//! - `QWEN_TOKENIZER_JSON`: `tokenizer.json` of Qwen/Qwen3-VL-4B-Instruct (not needed if
//!   `KREA2_TE` is a GGUF).
//! - `KREA2_TE`: the text encoder weights (fp8_scaled / bf16 safetensors or Qwen3-VL GGUF).
//! - `PARITY_DEVICE`: `cpu` (default) or `metal`.
//! - `TE_DENSE_LAYERS`: layers for the dense-f32 check (default 2).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use semantic_image_core::prompt::{KREA2_TEMPLATE_PREFIX_TOKENS, krea2_prompt};
use semantic_image_core::tokenizer::Qwen2Tokenizer;
use semantic_image_local::DeviceKind;
use semantic_image_local::te::{
    DenseWeights, Krea2TeOptions, Krea2TextEncoder, Qwen3LoadOptions, Qwen3Model,
};
use semantic_image_local::weights::{SafetensorsWeights, WeightSource};

fn fixtures() -> PathBuf {
    PathBuf::from(std::env::var("PARITY_FIXTURES").expect("PARITY_FIXTURES"))
}

fn device() -> Device {
    let kind: DeviceKind = std::env::var("PARITY_DEVICE")
        .unwrap_or_else(|_| "cpu".into())
        .parse()
        .unwrap();
    kind.device().unwrap()
}

fn tokenizer() -> Qwen2Tokenizer {
    Qwen2Tokenizer::from_tokenizer_json(
        std::env::var("QWEN_TOKENIZER_JSON").expect("QWEN_TOKENIZER_JSON"),
    )
    .unwrap()
}

fn te_path() -> PathBuf {
    PathBuf::from(std::env::var("KREA2_TE").expect("KREA2_TE"))
}

fn rel_l2(a: &Tensor, b: &Tensor) -> f64 {
    let f = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap()
            .flatten_all()
            .unwrap()
    };
    let (a, b) = (f(a), f(b));
    let d = (&a - &b)
        .unwrap()
        .sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f64>()
        .unwrap();
    let n = b
        .sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f64>()
        .unwrap();
    (d / n).sqrt()
}

fn ids_of(fx: &SafetensorsWeights, name: &str) -> Vec<u32> {
    fx.tensor(name, &Device::Cpu)
        .unwrap()
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1()
        .unwrap()
}

#[test]
#[ignore = "needs PARITY_FIXTURES and QWEN_TOKENIZER_JSON"]
fn tokens_match_comfy() {
    let tok = tokenizer();
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("tokens.json")).unwrap()).unwrap();
    let entries = json["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 8);
    for e in entries {
        let prompt = e["prompt"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(e["ids"].clone()).unwrap();
        let raw: Vec<u32> = serde_json::from_value(e["raw_prompt_ids"].clone()).unwrap();
        let ours = tok.encode(&krea2_prompt(prompt));
        assert_eq!(ours, ids, "templated {prompt:?}");
        assert_eq!(tok.encode(prompt), raw, "raw {prompt:?}");
        assert_eq!(
            semantic_image_core::prompt::krea2_template_end(&ours),
            e["template_end"].as_u64().unwrap() as usize
        );
    }
    // A prompt that starts with `<|im_start|>` skips the template (Comfy
    // `Qwen3VLTokenizer.tokenize_with_weights`).
    let raw = "<|im_start|>user\na cat<|im_end|>";
    assert_eq!(tok.encode(&krea2_prompt(raw)), tok.encode(raw));
    println!("tokens: 8/8 prompts match ComfyUI");
}

/// The default path: fp8 → Q8_0 (or GGUF as stored), all 12 taps, against Comfy's f32 CPU run.
///
/// Measured on the M2 Pro with the fp8_scaled file: Metal load 2.5 s (4.9 s cold page cache),
/// first encode 7.8 s once per machine (Metal shader compilation), then 0.15 s for 55 tokens;
/// peak footprint 4.9 GB. On the CPU the footprint is 10 GB: candle's aarch64 kernels keep a
/// repacked copy of every Q8_0 weight.
#[test]
#[ignore = "needs PARITY_FIXTURES, KREA2_TE and a tokenizer"]
fn te_quantized_matches_comfy() {
    let dev = device();
    let fx = SafetensorsWeights::open(fixtures().join("te.safetensors")).unwrap();
    let path = te_path();
    let opts = Krea2TeOptions {
        tokenizer: std::env::var("QWEN_TOKENIZER_JSON").ok().map(PathBuf::from),
        ..Default::default()
    };
    let t = Instant::now();
    let te = Krea2TextEncoder::load(&path, &opts, &dev).unwrap();
    dev.synchronize().unwrap();
    println!(
        "load {:?} on {dev:?}: {:.2} s",
        path.file_name().unwrap(),
        t.elapsed().as_secs_f64()
    );

    for p in ["p0", "p1"] {
        let ids = ids_of(&fx, &format!("{p}.ids"));
        let t = Instant::now();
        let cond = te.encode_ids(&ids).unwrap();
        dev.synchronize().unwrap();
        let secs = t.elapsed().as_secs_f64();
        let expected = fx.tensor(&format!("{p}.cond"), &Device::Cpu).unwrap();
        assert_eq!(cond.dims(), expected.dims());
        let err = rel_l2(&cond, &expected);
        // Per-tap errors.
        let taps: Vec<String> = (0..12)
            .map(|j| {
                let e = rel_l2(
                    &cond.narrow(2, j, 1).unwrap(),
                    &expected.narrow(2, j, 1).unwrap(),
                );
                format!("{e:.1e}")
            })
            .collect();
        println!(
            "{p}: {} tokens, encode {secs:.3} s, cond rel L2 {err:.2e}; taps {taps:?}",
            ids.len()
        );
        // Second run: warm timing.
        let t = Instant::now();
        te.encode_ids(&ids).unwrap();
        dev.synchronize().unwrap();
        println!("{p}: warm encode {:.3} s", t.elapsed().as_secs_f64());
        // Q8_0 weights (requantized from fp8, or the GGUF's): measured 1.1e-2 / 1.5e-2 on Metal.
        // The CPU kernels also quantize the activations to Q8_0: 1.7e-2 / 2.3e-2.
        let tol = if dev.is_cpu() { 3e-2 } else { 2e-2 };
        assert!(err < tol, "{p} cond rel L2 {err}");
        // Also against the tokenizer: the fixture's ids are what we tokenize.
        assert_eq!(
            &ids[..KREA2_TEMPLATE_PREFIX_TOKENS],
            &te.tokenize("x")[..KREA2_TEMPLATE_PREFIX_TOKENS]
        );
    }
}

/// fp8 × scale in f32, dense, first layers only (a full dense f32 model would be 16 GB):
/// should match Comfy's f32 computation to ~1e-5.
#[test]
#[ignore = "needs PARITY_FIXTURES and KREA2_TE"]
fn te_dense_first_layers_match_comfy() {
    let dev = device();
    let fx = SafetensorsWeights::open(fixtures().join("te.safetensors")).unwrap();
    let layers: usize = std::env::var("TE_DENSE_LAYERS")
        .map(|v| v.parse().unwrap())
        .unwrap_or(2);
    let src: Arc<dyn WeightSource> =
        Arc::from(semantic_image_local::weights::open(te_path()).unwrap());
    let opts = Qwen3LoadOptions {
        dense_weights: DenseWeights::Keep(DType::F32),
        max_layers: Some(layers),
        ..Default::default()
    };
    let model = Qwen3Model::load(src, &opts, &dev).unwrap();
    for p in ["p0", "p1"] {
        let ids = ids_of(&fx, &format!("{p}.ids"));
        let out = model.forward_taps(&ids, &[0, 1, 2.min(layers)]).unwrap();
        let names = ["embed", "layer0_out", "layer1_out"];
        for (t, name) in out.iter().zip(names) {
            let expected = fx.tensor(&format!("{p}.{name}"), &Device::Cpu).unwrap();
            let err = rel_l2(t, &expected);
            println!("{p}.{name}: dense f32 rel L2 {err:.2e}");
            assert!(err < 1e-4, "{p}.{name}: {err}");
        }
    }
}

// --------------------------------------------------------------------------------------------
// Reference images (ReID): `scripts/reference/image/reid_te_ref.py` → `reid_te.safetensors`.

const REID_PROMPT: &str =
    "a polished portrait of the same person, wearing a red suit, standing in a glass gallery";
const REID_CASES: [&[usize]; 2] = [&[0], &[0, 1]];

fn reid_fixture() -> SafetensorsWeights {
    SafetensorsWeights::open(fixtures().join("reid_te.safetensors")).unwrap()
}

/// `img{i}.rgb` as the tower's prepared view (sides are multiples of 32, so ComfyUI's resize is
/// the identity): `(v / 255 - 0.5) / 0.5`.
fn reid_view(fx: &SafetensorsWeights, i: usize) -> semantic_image_local::reference::VisionPixels {
    use semantic_image_core::reference::PlanarImage;
    let rgb = fx.tensor(&format!("img{i}.rgb"), &Device::Cpu).unwrap();
    let (h, w, _) = rgb.dims3().unwrap();
    let hwc: Vec<u8> = rgb.flatten_all().unwrap().to_vec1().unwrap();
    let mut data = vec![0f32; 3 * h * w];
    for (p, px) in hwc.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            data[c * h * w + p] = (px[c] as f32 / 255.0 - 0.5) / 0.5;
        }
    }
    semantic_image_local::reference::VisionPixels {
        pixels: PlanarImage {
            width: w as u32,
            height: h as u32,
            data,
        },
        grid_h: (h / 16) as u32,
        grid_w: (w / 16) as u32,
    }
}

fn reid_features(dev: &Device) -> Vec<semantic_image_local::VisionFeatures> {
    use semantic_image_local::VisionEncoder;
    use semantic_image_local::te::{Qwen3VisionTower, VisionLoadOptions};
    let fx = reid_fixture();
    let t = Instant::now();
    let opts = match std::env::var("VISION_DTYPE").as_deref() {
        Ok("f16") => VisionLoadOptions {
            dtype: DType::F16,
            ..Default::default()
        },
        Ok("f32") => VisionLoadOptions::default(),
        _ => VisionLoadOptions::for_device(dev),
    };
    println!("vision weights {:?}", opts.dtype);
    let tower = Qwen3VisionTower::load(te_path(), &opts, dev).unwrap();
    dev.synchronize().unwrap();
    println!(
        "vision tower load on {dev:?}: {:.2} s",
        t.elapsed().as_secs_f64()
    );
    let mut out = Vec::new();
    for i in 0..2 {
        let view = reid_view(&fx, i);
        for pass in ["cold", "warm"] {
            let t = Instant::now();
            let f = VisionEncoder::encode(&tower, &view).unwrap();
            dev.synchronize().unwrap();
            println!(
                "img{i} {}x{} ({pass}): vision encode {:.3} s, {} tokens",
                view.pixels.height,
                view.pixels.width,
                t.elapsed().as_secs_f64(),
                f.grid.0 * f.grid.1
            );
            if pass == "warm" {
                let e = rel_l2(
                    &f.embeds,
                    &fx.tensor(&format!("img{i}.embeds"), &Device::Cpu).unwrap(),
                );
                let ds: Vec<String> = (0..3)
                    .map(|j| {
                        let r = fx
                            .tensor(&format!("img{i}.deepstack{j}"), &Device::Cpu)
                            .unwrap();
                        format!("{:.1e}", rel_l2(&f.deepstack[j], &r))
                    })
                    .collect();
                println!("img{i}: embeds rel L2 {e:.2e}, deepstack {ds:?}");
                // Compared with ComfyUI, whose interpolated positions are rounded to BF16.
                assert!(e < 3e-2, "img{i} embeds {e}");
                out.push(f);
            }
        }
    }
    out
}

fn comfy_features(
    fx: &SafetensorsWeights,
    i: usize,
    grid: (usize, usize),
) -> semantic_image_local::VisionFeatures {
    semantic_image_local::VisionFeatures {
        embeds: fx.tensor(&format!("img{i}.embeds"), &Device::Cpu).unwrap(),
        deepstack: (0..3)
            .map(|j| {
                fx.tensor(&format!("img{i}.deepstack{j}"), &Device::Cpu)
                    .unwrap()
            })
            .collect(),
        grid,
    }
}

/// The ReID token ids against ComfyUI's (`-1` where Comfy inserts the image embeddings).
fn reid_check_ids(
    te: &Krea2TextEncoder,
    fx: &SafetensorsWeights,
    k: usize,
    grids: &[(usize, usize)],
) -> Vec<u32> {
    use semantic_image_core::prompt::{IMAGE_PAD, reid_prompt};
    let comfy: Vec<i64> = fx
        .tensor(&format!("c{k}.ids"), &Device::Cpu)
        .unwrap()
        .to_vec1()
        .unwrap();
    let ours = te
        .tokenizer()
        .encode(&reid_prompt(REID_PROMPT, grids.len()));
    let ours_i: Vec<i64> = ours
        .iter()
        .map(|&t| if t == IMAGE_PAD { -1 } else { t as i64 })
        .collect();
    assert_eq!(ours_i, comfy, "case {k} ids");
    te.tokenize_with_images(REID_PROMPT, grids).unwrap().ids
}

/// Vision features, ids, and the first two text layers in dense f32 (exact: decides the
/// DeepStack tap convention), all against ComfyUI. Needs `KREA2_TE` = the safetensors with
/// `model.visual.*` (qwen3vl_4b_fp8_scaled.safetensors).
#[test]
#[ignore = "needs PARITY_FIXTURES (reid_te.safetensors), KREA2_TE, QWEN_TOKENIZER_JSON"]
fn reid_vision_and_dense_taps_match_comfy() {
    use semantic_image_local::te::MultimodalInput;
    let dev = device();
    let fx = reid_fixture();
    let feats = reid_features(&dev);
    let src: Arc<dyn WeightSource> =
        Arc::from(semantic_image_local::weights::open(te_path()).unwrap());
    let opts = Qwen3LoadOptions {
        dense_weights: DenseWeights::Keep(DType::F32),
        max_layers: Some(2),
        ..Default::default()
    };
    let model = Qwen3Model::load(src, &opts, &dev).unwrap();
    let te = Krea2TextEncoder::new(tokenizer(), model, vec![2]).unwrap();
    for (k, case) in REID_CASES.iter().enumerate() {
        // ComfyUI's own vision features, to compare the text side exactly.
        let views: Vec<_> = case
            .iter()
            .map(|&i| comfy_features(&fx, i, feats[i].grid))
            .collect();
        let grids: Vec<_> = views.iter().map(|f| f.grid).collect();
        let ids = reid_check_ids(&te, &fx, k, &grids);
        let tokens = te.tokenize_with_images(REID_PROMPT, &grids).unwrap();
        let embeds = Tensor::cat(&views.iter().map(|f| &f.embeds).collect::<Vec<_>>(), 0).unwrap();
        let ds: Vec<Tensor> = (0..3)
            .map(|j| {
                Tensor::cat(
                    &views.iter().map(|f| &f.deepstack[j]).collect::<Vec<_>>(),
                    0,
                )
                .unwrap()
            })
            .collect();
        let spans: Vec<(usize, usize)> = tokens.spans.iter().map(|s| (s.start, s.len())).collect();
        let mm = MultimodalInput {
            positions: &tokens.positions,
            spans: &spans,
            embeds: &embeds,
            deepstack: &ds,
        };
        // Layer inputs 0 and 1 (Comfy hooks).
        let taps = te
            .model()
            .forward_taps_multimodal(&ids, &mm, &[0, 1], true)
            .unwrap();
        for (l, tap) in taps.iter().enumerate() {
            let r = fx
                .tensor(&format!("c{k}.layer{l}_in"), &Device::Cpu)
                .unwrap();
            let e = rel_l2(tap, &r);
            println!("c{k} layer{l}_in: rel L2 {e:.2e}");
            assert!(e < 1e-4, "c{k} layer{l}_in {e}");
        }
        // Tap 2 = the first conditioning tap, under both conventions (Comfy includes DeepStack).
        let comfy = fx.tensor(&format!("c{k}.cond"), &Device::Cpu).unwrap();
        let comfy0 = comfy.narrow(2, 0, 1).unwrap().squeeze(2).unwrap();
        let len = ids.len() - KREA2_TEMPLATE_PREFIX_TOKENS;
        for with in [true, false] {
            let t = te
                .model()
                .forward_taps_multimodal(&ids, &mm, &[2], with)
                .unwrap();
            let t = t[0].narrow(1, KREA2_TEMPLATE_PREFIX_TOKENS, len).unwrap();
            let e = rel_l2(&t, &comfy0);
            println!("c{k} tap 2 (deepstack_in_taps = {with}): rel L2 vs Comfy {e:.2e}");
            if with {
                assert!(e < 1e-4, "c{k} tap 2 {e}");
            }
        }
    }
}

/// The default text encoder (fp8 → Q8_0) with reference images, all 12 taps, plus timing.
#[test]
#[ignore = "needs PARITY_FIXTURES (reid_te.safetensors), KREA2_TE, QWEN_TOKENIZER_JSON"]
fn reid_conditioning_matches_comfy() {
    let dev = device();
    let fx = reid_fixture();
    let feats = reid_features(&dev);
    let opts = Krea2TeOptions {
        tokenizer: Some(PathBuf::from(std::env::var("QWEN_TOKENIZER_JSON").unwrap())),
        ..Default::default()
    };
    let t = Instant::now();
    let te = Krea2TextEncoder::load(te_path(), &opts, &dev).unwrap();
    dev.synchronize().unwrap();
    println!("text encoder load: {:.2} s", t.elapsed().as_secs_f64());
    let mut te = te;
    // ComfyUI's own vision features and tap convention: isolates the text tower (Q8_0).
    te.set_deepstack_in_taps(true);
    for (k, case) in REID_CASES.iter().enumerate() {
        let views: Vec<_> = case
            .iter()
            .map(|&i| comfy_features(&fx, i, feats[i].grid))
            .collect();
        let cond = te.encode_with_images(REID_PROMPT, &views).unwrap().context;
        let comfy = fx.tensor(&format!("c{k}.cond"), &Device::Cpu).unwrap();
        let err = rel_l2(&cond, &comfy);
        let taps: Vec<String> = (0..12)
            .map(|j| {
                let e = rel_l2(
                    &cond.narrow(2, j, 1).unwrap(),
                    &comfy.narrow(2, j, 1).unwrap(),
                );
                format!("{e:.1e}")
            })
            .collect();
        println!(
            "c{k} with Comfy's vision features, Comfy convention: cond rel L2 {err:.2e}; taps {taps:?}"
        );
        let tol = if dev.is_cpu() { 3e-2 } else { 2e-2 };
        assert!(err < tol, "c{k} cond rel L2 {err}");
    }
    te.set_deepstack_in_taps(false);
    for (k, case) in REID_CASES.iter().enumerate() {
        let views: Vec<_> = case.iter().map(|&i| feats[i].clone()).collect();
        let grids: Vec<_> = views.iter().map(|f| f.grid).collect();
        reid_check_ids(&te, &fx, k, &grids);
        for pass in ["cold", "warm"] {
            let t = Instant::now();
            let cond = te.encode_with_images(REID_PROMPT, &views).unwrap().context;
            dev.synchronize().unwrap();
            let secs = t.elapsed().as_secs_f64();
            if pass == "cold" {
                println!("c{k} ({} images): encode {secs:.3} s (cold)", case.len());
                continue;
            }
            let comfy = fx.tensor(&format!("c{k}.cond"), &Device::Cpu).unwrap();
            assert_eq!(cond.dims(), comfy.dims());
            let err = rel_l2(&cond, &comfy);
            let taps: Vec<String> = (0..12)
                .map(|j| {
                    let e = rel_l2(
                        &cond.narrow(2, j, 1).unwrap(),
                        &comfy.narrow(2, j, 1).unwrap(),
                    );
                    format!("{e:.1e}")
                })
                .collect();
            println!(
                "c{k}: {} tokens kept, encode {secs:.3} s (warm), cond rel L2 {err:.2e}; taps {taps:?}",
                cond.dim(1).unwrap()
            );
            // Against ComfyUI, with our (transformers-exact) vision features and the ReID tap
            // convention: informational only (Comfy's vision features differ by ~1.5e-2 and
            // its taps include DeepStack).
            let _ = err;
        }
    }
}

/// Against transformers 5.5.3 (`reid_hf_ref.py` → `reid_hf.safetensors`: the ReID training
/// stack): vision features, positions, and the first text layers in dense f32, under both
/// DeepStack tap conventions.
#[test]
#[ignore = "needs PARITY_FIXTURES (reid_te/reid_hf.safetensors), KREA2_TE, QWEN_TOKENIZER_JSON"]
fn reid_matches_transformers() {
    use semantic_image_local::te::MultimodalInput;
    let dev = device();
    let hf = SafetensorsWeights::open(fixtures().join("reid_hf.safetensors")).unwrap();
    let feats = reid_features(&dev);
    for (i, f) in feats.iter().enumerate() {
        let e = rel_l2(
            &f.embeds,
            &hf.tensor(&format!("img{i}.embeds"), &Device::Cpu).unwrap(),
        );
        let ds: Vec<String> = (0..3)
            .map(|j| {
                let r = hf
                    .tensor(&format!("img{i}.deepstack{j}"), &Device::Cpu)
                    .unwrap();
                format!("{:.1e}", rel_l2(&f.deepstack[j], &r))
            })
            .collect();
        println!("img{i} vs transformers: embeds rel L2 {e:.2e}, deepstack {ds:?}");
    }
    let src: Arc<dyn WeightSource> =
        Arc::from(semantic_image_local::weights::open(te_path()).unwrap());
    let opts = Qwen3LoadOptions {
        dense_weights: DenseWeights::Keep(DType::F32),
        max_layers: Some(3),
        ..Default::default()
    };
    let model = Qwen3Model::load(src, &opts, &dev).unwrap();
    let te = Krea2TextEncoder::new(tokenizer(), model, vec![3]).unwrap();
    let grids: Vec<_> = feats.iter().map(|f| f.grid).collect();
    let tokens = te.tokenize_with_images(REID_PROMPT, &grids).unwrap();
    let hf_ids: Vec<u32> = hf
        .tensor("ids", &Device::Cpu)
        .unwrap()
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(tokens.ids, hf_ids);
    let hf_pos: Vec<Vec<u32>> = hf
        .tensor("positions", &Device::Cpu)
        .unwrap()
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec2()
        .unwrap();
    for (i, p) in tokens.positions.iter().enumerate() {
        assert_eq!(
            *p,
            [hf_pos[0][i], hf_pos[1][i], hf_pos[2][i]],
            "position {i}"
        );
    }
    println!(
        "ids and mRoPE positions equal transformers ({} tokens)",
        hf_ids.len()
    );
    let embeds = Tensor::cat(&[&feats[0].embeds, &feats[1].embeds], 0).unwrap();
    let ds: Vec<Tensor> = (0..3)
        .map(|j| Tensor::cat(&[&feats[0].deepstack[j], &feats[1].deepstack[j]], 0).unwrap())
        .collect();
    let spans: Vec<(usize, usize)> = tokens.spans.iter().map(|s| (s.start, s.len())).collect();
    let mm = MultimodalInput {
        positions: &tokens.positions,
        spans: &spans,
        embeds: &embeds,
        deepstack: &ds,
    };
    let rows: Vec<u32> = tokens
        .spans
        .iter()
        .flat_map(|s| (s.start..s.end()).map(|r| r as u32))
        .collect();
    let rows = Tensor::new(rows, &Device::Cpu).unwrap();
    for with in [false, true] {
        let taps = te
            .model()
            .forward_taps_multimodal(&tokens.ids, &mm, &[0, 1, 2, 3], with)
            .unwrap();
        for (k, t) in taps.iter().enumerate() {
            let t = t.squeeze(0).unwrap().to_device(&Device::Cpu).unwrap();
            for (name, r) in [("hs", format!("hs.{k}")), ("in", format!("in.{k}"))] {
                let Ok(r) = hf.tensor(&r, &Device::Cpu) else {
                    continue;
                };
                let img = rel_l2(
                    &t.index_select(&rows, 0).unwrap(),
                    &r.index_select(&rows, 0).unwrap(),
                );
                println!(
                    "deepstack_in_taps={with} tap {k} vs transformers {name}.{k}: rel L2 {:.2e} (image rows {img:.2e})",
                    rel_l2(&t, &r)
                );
            }
        }
    }
}
