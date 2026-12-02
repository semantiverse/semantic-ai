//! The Qwen3-VL vision tower and the multimodal text pass against `transformers`
//! (`data/qwen3vl_tiny_ref.py`: a tiny random Qwen3-VL, two images of different aspect ratio
//! in one prompt), plus name/config detection on the real files' headers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use semantic_image_core::prompt::{ImageSpan, mrope_positions};
use semantic_image_local::te::{
    DenseWeights, MultimodalInput, Qwen3LoadOptions, Qwen3Model, Qwen3VisionTower, VisionInput,
    VisionLoadOptions, VisionNaming,
};
use semantic_image_local::test_util::rel_l2;
use semantic_image_local::weights::{GgufWeights, SafetensorsWeights, WeightSource};

const PAD: u32 = 250;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn fixture() -> SafetensorsWeights {
    SafetensorsWeights::open(data("qwen3vl_tiny_ref.safetensors")).unwrap()
}

fn t(src: &SafetensorsWeights, name: &str) -> Tensor {
    src.tensor_as(name, DType::F32, &Device::Cpu).unwrap()
}

fn vision() -> Qwen3VisionTower {
    let opts = VisionLoadOptions {
        heads: 2,
        deepstack: Some(vec![0, 1, 2]),
        ..Default::default()
    };
    Qwen3VisionTower::from_source(&fixture(), &opts, &Device::Cpu).unwrap()
}

fn input(src: &SafetensorsWeights, i: usize) -> VisionInput {
    let px = t(src, &format!("img{i}.pixels"));
    let (_, h, w) = px.dims3().unwrap();
    let v: Vec<f32> = px.flatten_all().unwrap().to_vec1().unwrap();
    VisionInput::from_pixels(&v, h, w, 4, 2).unwrap()
}

#[test]
fn vision_tower_matches_transformers() {
    let src = fixture();
    let tower = vision();
    let cfg = tower.config();
    assert_eq!(
        (cfg.hidden, cfg.layers, cfg.patch, cfg.merge, cfg.pos_side),
        (32, 3, 4, 2, 8)
    );
    for i in 0..2 {
        let f = tower.encode(&input(&src, i)).unwrap();
        assert_eq!(f.grid.0 * f.grid.1, 6);
        assert_eq!(f.bytes(), 4 * 6 * 64 * 4);
        let e = rel_l2(&f.embeds, &t(&src, &format!("img{i}.embeds")));
        assert!(e < 1e-5, "img{i} embeds: {e}");
        assert_eq!(f.deepstack.len(), 3);
        for (j, d) in f.deepstack.iter().enumerate() {
            let e = rel_l2(d, &t(&src, &format!("img{i}.deepstack{j}")));
            assert!(e < 1e-5, "img{i} deepstack {j}: {e}");
        }
    }
    // Merged grids follow the aspect ratio: 16x24 px → 2x3 cells, 24x16 → 3x2.
    let a = tower.encode(&input(&src, 0)).unwrap();
    let b = tower.encode(&input(&src, 1)).unwrap();
    assert_eq!((a.grid, b.grid), ((2, 3), (3, 2)));
}

fn text_model() -> Qwen3Model {
    let src: Arc<dyn WeightSource> = Arc::new(fixture());
    let opts = Qwen3LoadOptions {
        dense_weights: DenseWeights::Keep(DType::F32),
        mrope_section: Some([6, 5, 5]),
        ..Default::default()
    };
    Qwen3Model::load(src, &opts, &Device::Cpu).unwrap()
}

/// The fixture's ids, image spans and positions (checked against transformers'
/// `get_rope_index`).
fn sequence(src: &SafetensorsWeights) -> (Vec<u32>, Vec<ImageSpan>, Vec<[u32; 3]>) {
    let ids: Vec<u32> = src
        .tensor("input_ids", &Device::Cpu)
        .unwrap()
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1()
        .unwrap();
    let first = ids.iter().position(|&x| x == PAD).unwrap();
    let second = ids[first + 6..].iter().position(|&x| x == PAD).unwrap() + first + 6;
    let spans = vec![
        ImageSpan {
            start: first,
            grid_h: 2,
            grid_w: 3,
        },
        ImageSpan {
            start: second,
            grid_h: 3,
            grid_w: 2,
        },
    ];
    let positions = mrope_positions(ids.len(), &spans).unwrap();
    let expected: Vec<Vec<u32>> = src
        .tensor("positions", &Device::Cpu)
        .unwrap()
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec2()
        .unwrap();
    for (i, p) in positions.iter().enumerate() {
        assert_eq!(
            *p,
            [expected[0][i], expected[1][i], expected[2][i]],
            "position {i}"
        );
    }
    (ids, spans, positions)
}

#[test]
fn multimodal_text_pass_matches_transformers() {
    let src = fixture();
    let model = text_model();
    let (ids, spans, positions) = sequence(&src);
    let spans: Vec<(usize, usize)> = spans.iter().map(|s| (s.start, s.len())).collect();
    let cat = |name: &str| {
        Tensor::cat(
            &[
                t(&src, &format!("img0.{name}")),
                t(&src, &format!("img1.{name}")),
            ],
            0,
        )
        .unwrap()
    };
    let embeds = cat("embeds");
    let deepstack: Vec<Tensor> = (0..3).map(|j| cat(&format!("deepstack{j}"))).collect();
    let mm = MultimodalInput {
        positions: &positions,
        spans: &spans,
        embeds: &embeds,
        deepstack: &deepstack,
    };
    // Comfy convention: tap k is the input of layer k (DeepStack included).
    let taps = model
        .forward_taps_multimodal(&ids, &mm, &[0, 1, 2], true)
        .unwrap();
    for (k, tap) in taps.iter().enumerate() {
        let e = rel_l2(&tap.squeeze(0).unwrap(), &t(&src, &format!("in.{k}")));
        assert!(e < 1e-5, "in.{k}: {e}");
    }
    // transformers 5 convention: layer outputs before the DeepStack addition.
    let taps = model
        .forward_taps_multimodal(&ids, &mm, &[1, 2, 3], false)
        .unwrap();
    for (tap, name) in taps.iter().zip(["hs.1", "hs.2", "in.3.pre_ds"]) {
        let e = rel_l2(&tap.squeeze(0).unwrap(), &t(&src, name));
        assert!(e < 1e-5, "{name}: {e}");
    }

    // End to end with our own vision features.
    let tower = vision();
    let f: Vec<_> = (0..2)
        .map(|i| tower.encode(&input(&src, i)).unwrap())
        .collect();
    let embeds = Tensor::cat(&[&f[0].embeds, &f[1].embeds], 0).unwrap();
    let deepstack: Vec<Tensor> = (0..3)
        .map(|j| Tensor::cat(&[&f[0].deepstack[j], &f[1].deepstack[j]], 0).unwrap())
        .collect();
    let mm = MultimodalInput {
        embeds: &embeds,
        deepstack: &deepstack,
        ..mm
    };
    let taps = model
        .forward_taps_multimodal(&ids, &mm, &[2], true)
        .unwrap();
    let e = rel_l2(&taps[0].squeeze(0).unwrap(), &t(&src, "in.2"));
    assert!(e < 1e-5, "end to end: {e}");

    // Text-only fast path unchanged: same ids without images equal the plain pass when every
    // position axis is equal (no spans).
    let plain_ids: Vec<u32> = ids.iter().map(|&x| if x == PAD { 5 } else { x }).collect();
    let plain = model.forward_taps(&plain_ids, &[2]).unwrap();
    let pos: Vec<[u32; 3]> = (0..ids.len() as u32).map(|p| [p; 3]).collect();
    let empty = Tensor::zeros((0, 64), DType::F32, &Device::Cpu).unwrap();
    let mm = MultimodalInput {
        positions: &pos,
        spans: &[],
        embeds: &empty,
        deepstack: &[],
    };
    let same = model
        .forward_taps_multimodal(&plain_ids, &mm, &[2], true)
        .unwrap();
    assert!(rel_l2(&same[0], &plain[0]) < 1e-6);
}

#[test]
fn real_projector_gguf_header() {
    let src = GgufWeights::open(data("mmproj_qwen3vl_4b_f16.header.gguf")).unwrap();
    let naming = VisionNaming::detect(&src).unwrap();
    assert_eq!(naming, VisionNaming::Gguf);
    let cfg = naming.config(&src, 16, None).unwrap();
    assert_eq!(
        (
            cfg.hidden,
            cfg.heads,
            cfg.layers,
            cfg.intermediate,
            cfg.patch,
            cfg.merge,
            cfg.pos_side,
            cfg.out_hidden
        ),
        (1024, 16, 24, 4096, 16, 2, 48, 2560)
    );
    assert_eq!(cfg.deepstack, [5, 11, 17]);
    // The temporal halves of the patch embedding, one bias.
    assert_eq!(
        src.meta("v.patch_embd.weight.1").unwrap().shape,
        [1024, 3, 16, 16]
    );
    assert_eq!(
        src.meta("v.position_embd.weight").unwrap().shape,
        [2304, 1024]
    );
}

#[test]
fn real_safetensors_visual_header() {
    // The `model.visual.*` entries of ComfyUI's qwen3vl_4b_fp8_scaled.safetensors (BF16).
    let src = SafetensorsWeights::open(data("qwen3vl_4b_visual.header.safetensors")).unwrap();
    let naming = VisionNaming::detect(&src).unwrap();
    assert_eq!(
        naming,
        VisionNaming::Hf {
            prefix: "model.visual.".into()
        }
    );
    let cfg = naming.config(&src, 16, None).unwrap();
    assert_eq!(
        (
            cfg.hidden,
            cfg.layers,
            cfg.intermediate,
            cfg.patch,
            cfg.merge,
            cfg.pos_side,
            cfg.out_hidden
        ),
        (1024, 24, 4096, 16, 2, 48, 2560)
    );
    assert_eq!(cfg.deepstack, [5, 11, 17]);
}

/// The pipeline's entry: `VisionEncoder::encode` on C's prepared `VisionPixels`.
#[test]
fn vision_encoder_trait_on_prepared_pixels() {
    use semantic_image_core::reference::PlanarImage;
    use semantic_image_local::{VisionEncoder, reference::VisionPixels};
    let src = fixture();
    let tower = vision();
    let px = t(&src, "img1.pixels");
    let (_, h, w) = px.dims3().unwrap();
    let view = VisionPixels {
        pixels: PlanarImage {
            width: w as u32,
            height: h as u32,
            data: px.flatten_all().unwrap().to_vec1().unwrap(),
        },
        grid_h: (h / 4) as u32,
        grid_w: (w / 4) as u32,
    };
    let f = VisionEncoder::encode(&tower, &view).unwrap();
    assert!(rel_l2(&f.embeds, &t(&src, "img1.embeds")) < 1e-5);
    let bad = VisionPixels { grid_h: 2, ..view };
    assert!(VisionEncoder::encode(&tower, &bad).is_err());
}
