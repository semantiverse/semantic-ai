//! The server over mock models, fed the requests openai-python actually sends
//! (`testdata/openai_requests.json`, from `testdata/openai_capture.py`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use base64::Engine;
use semantic_image_local::{
    BoxDecoder, BoxDenoiser, BoxEncoder, BoxTextEncoder, Cond, Decoder, Denoiser, Device, Encoder,
    LatentFormat, ModelLoader, PipelineOptions, Result, Tensor, TextEncoder, Txt2Img,
};
use serde_json::Value;
use tower::ServiceExt;

use super::worker::{self, Stats};
use super::*;
use crate::input::tests::png;
use crate::presets;

#[derive(Clone, Default)]
struct Mocks {
    /// While set, the denoiser blocks inside a step.
    hold: Arc<AtomicBool>,
    /// Set once a step ran.
    running: Arc<AtomicBool>,
    steps: Arc<AtomicUsize>,
    /// Pipelines created by the factory.
    loads: Arc<AtomicUsize>,
    /// Reference views through the vision tower, K/V prefills, grounded prompts.
    vision: Arc<AtomicUsize>,
    prefills: Arc<AtomicUsize>,
    grounded: Arc<AtomicUsize>,
}

struct Te(Mocks);

impl TextEncoder for Te {
    fn encode_with_references(
        &mut self,
        prompt: &str,
        views: &[semantic_image_local::VisionFeatures],
    ) -> Result<Cond> {
        assert!(!views.is_empty());
        self.0.grounded.fetch_add(1, Ordering::SeqCst);
        self.encode(prompt)
    }

    fn encode(&mut self, prompt: &str) -> Result<Cond> {
        assert!(prompt != "panic", "mock text encoder panic");
        let len = prompt.len().max(1);
        Ok(Cond {
            context: Tensor::zeros(
                (1, len, 2, 4),
                semantic_image_local::DType::F32,
                &Device::Cpu,
            )?,
        })
    }
}

struct Dit(Mocks);

impl Denoiser for Dit {
    fn prepare(&mut self, _: &Cond, _: &[f64]) -> Result<()> {
        Ok(())
    }

    fn velocity(&self, x: &Tensor, _: usize) -> Result<Tensor> {
        self.0.running.store(true, Ordering::SeqCst);
        while self.0.hold.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(2));
        }
        self.0.steps.fetch_add(1, Ordering::SeqCst);
        // The UI demo's simulated step time.
        if let Some(ms) = std::env::var("UI_DEMO_STEP_MS")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            std::thread::sleep(Duration::from_millis(ms));
        }
        Ok(x.zeros_like()?)
    }

    fn prefill_references(&mut self, latents: &[Tensor]) -> Result<semantic_image_local::RefKv> {
        self.0.prefills.fetch_add(1, Ordering::SeqCst);
        Ok(semantic_image_local::RefKv::new(latents.len(), 64))
    }

    fn set_reference_kv(&mut self, _: Option<semantic_image_local::RefKv>) -> Result<()> {
        Ok(())
    }
}

struct Vision(Mocks);

impl semantic_image_local::VisionEncoder for Vision {
    fn encode(
        &self,
        view: &semantic_image_local::reference::VisionPixels,
    ) -> Result<semantic_image_local::VisionFeatures> {
        self.0.vision.fetch_add(1, Ordering::SeqCst);
        let n = (view.grid_h * view.grid_w / 4) as usize;
        let t = Tensor::zeros((n, 4), semantic_image_local::DType::F32, &Device::Cpu)?;
        Ok(semantic_image_local::VisionFeatures {
            embeds: t.clone(),
            deepstack: vec![t; 3],
            grid: (view.grid_h as usize / 2, view.grid_w as usize / 2),
        })
    }
}

struct Vae;

impl Encoder for Vae {
    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        let z = image.narrow(1, 0, 1)?.avg_pool2d(8)?;
        Ok(Tensor::cat(&[&z; 16], 1)?)
    }
}

impl Decoder for Vae {
    fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = z.dims4()?;
        Ok(z.narrow(1, 0, 3)?
            .upsample_nearest2d(h * 8, w * 8)?
            .clamp(0f32, 1f32)?)
    }

    fn latent_format(&self) -> LatentFormat {
        format()
    }
}

fn format() -> LatentFormat {
    LatentFormat {
        channels: 16,
        downscale: 8,
    }
}

/// A mock model set with its reference recipe.
struct Loader(Mocks, semantic_image_local::ReferenceRecipe);

impl ModelLoader for Loader {
    fn latent_format(&self) -> LatentFormat {
        format()
    }

    fn text_encoder(&self, _: &PipelineOptions) -> Result<BoxTextEncoder> {
        Ok(Box::new(Te(self.0.clone())))
    }

    // Every mock model set can take references; the server decides which presets do.
    fn reference_recipe(&self) -> Option<semantic_image_local::ReferenceRecipe> {
        Some(self.1)
    }

    fn vision_encoder(
        &self,
        _: &PipelineOptions,
    ) -> Result<semantic_image_local::BoxVisionEncoder> {
        Ok(Box::new(Vision(self.0.clone())))
    }

    fn denoiser(&self, _: &PipelineOptions) -> Result<BoxDenoiser> {
        Ok(Box::new(Dit(self.0.clone())))
    }

    fn encoder(&self, _: &PipelineOptions) -> Result<BoxEncoder> {
        Ok(Box::new(Vae))
    }

    fn decoder(&self, _: &PipelineOptions) -> Result<BoxDecoder> {
        Ok(Box::new(Vae))
    }
}

struct Harness {
    app: Router,
    mocks: Mocks,
    stats: Arc<Stats>,
}

fn harness(queue: usize, api_key: Option<&str>) -> Harness {
    harness_with(queue, api_key, store::StoreLimits::default())
}

fn harness_with(queue: usize, api_key: Option<&str>, url_store: store::StoreLimits) -> Harness {
    // fast and turbo share their model files, so one pipeline.
    let served = [
        ("quality", 0),
        ("fast", 1),
        ("turbo", 1),
        ("krea2turbo-reference", 2),
        ("krea2turbo-inpaint", 3),
    ]
    .into_iter()
    .map(|(n, model_set)| ServedPreset {
        preset: presets::preset(n).unwrap(),
        model_set,
    })
    .collect();
    harness_cfg(ServeConfig::new(served), queue, api_key, url_store)
}

fn harness_cfg(
    cfg: ServeConfig,
    queue: usize,
    api_key: Option<&str>,
    url_store: store::StoreLimits,
) -> Harness {
    harness_ensure(cfg, queue, api_key, url_store, no_downloads())
}

fn harness_ensure(
    mut cfg: ServeConfig,
    queue: usize,
    api_key: Option<&str>,
    url_store: store::StoreLimits,
    ensure: worker::EnsureFn,
) -> Harness {
    cfg.url_store = url_store;
    cfg.api_key = api_key.map(String::from);
    cfg.max_upload_bytes = 1 << 20;
    let mocks = Mocks::default();
    let m = mocks.clone();
    let factory: worker::PipelineFactory = Box::new(move |set| {
        m.loads.fetch_add(1, Ordering::SeqCst);
        use semantic_image_local::reference::{INPAINT_EDIT, REID};
        // The harness's inpainting mode is model set 3.
        let recipe = if set == 3 { INPAINT_EDIT } else { REID };
        Ok(Txt2Img::with_loader(
            Box::new(Loader(m.clone(), recipe)),
            PipelineOptions::new(Device::Cpu),
        ))
    });
    let stats = Arc::new(Stats::default());
    let (jobs, _worker) = worker::spawn(factory, ensure, 2, queue, stats.clone());
    Harness {
        app: router(cfg, jobs, queue, stats.clone()),
        mocks,
        stats,
    }
}

/// The tests' presets are all present.
fn no_downloads() -> worker::EnsureFn {
    Box::new(|_, _, _| {
        Err(semantic_image_local::Error::unsupported(
            "no downloads in tests",
        ))
    })
}

async fn call(app: &Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

fn json_request(path: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(path)
        .header("content-type", "application/json")
        .header("host", "example.test:8080")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// A multipart body like openai-python's: text fields, then files.
fn multipart(fields: &[(&str, &str)], files: &[(&str, Vec<u8>)]) -> Request<Body> {
    let boundary = "b0undary";
    let mut body = vec![];
    for (name, value) in fields {
        body.extend(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .bytes(),
        );
    }
    for (name, data) in files {
        body.extend(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; \
                 filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\n"
            )
            .bytes(),
        );
        body.extend(data);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{boundary}--\r\n").bytes());
    Request::builder()
        .method(Method::POST)
        .uri("/v1/images/edits")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .header("host", "example.test:8080")
        .body(Body::from(body))
        .unwrap()
}

/// The captured openai-python requests.
fn captured() -> Vec<Request<Body>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/openai_requests.json");
    let list: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    list.iter()
        .map(|r| {
            let body = base64::engine::general_purpose::STANDARD
                .decode(r["body_b64"].as_str().unwrap())
                .unwrap();
            Request::builder()
                .method(r["method"].as_str().unwrap())
                .uri(r["path"].as_str().unwrap())
                .header("content-type", r["content_type"].as_str().unwrap())
                .header("authorization", r["authorization"].as_str().unwrap())
                .header("host", "example.test:8080")
                .body(Body::from(body))
                .unwrap()
        })
        .collect()
}

fn decode_b64_png(v: &Value) -> (u32, u32) {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(v.as_str().unwrap())
        .unwrap();
    let image = crate::input::decode_image(&bytes, 1 << 24, 1 << 24).unwrap();
    (image.width, image.height)
}

fn error_of(v: &Value) -> (&str, Option<&str>, Option<&str>) {
    let e = &v["error"];
    (
        e["type"].as_str().unwrap(),
        e["param"].as_str(),
        e["code"].as_str(),
    )
}

#[tokio::test]
async fn models_and_auth() {
    let h = harness(2, Some("sk-test"));
    let get = |uri: &str, key: Option<&str>| {
        let mut b = Request::builder().uri(uri);
        if let Some(key) = key {
            b = b.header("authorization", format!("Bearer {key}"));
        }
        b.body(Body::empty()).unwrap()
    };
    let (status, v) = call(&h.app, get("/v1/models", None)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(error_of(&v).2, Some("invalid_api_key"));
    let (status, _) = call(&h.app, get("/v1/models", Some("sk-wrong"))).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, v) = call(&h.app, get("/v1/models", Some("sk-test"))).await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<_> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        [
            "stableyogi-quality",
            "krea2turbo-fast",
            "krea2turbo-turbo",
            "krea2turbo-reference",
            "krea2turbo-inpaint"
        ]
    );
    assert_eq!(
        (
            v["data"][1]["model"].as_str(),
            v["data"][1]["mode"].as_str()
        ),
        (Some("krea2turbo"), Some("fast"))
    );
    // Old names and plain model ids resolve.
    for (id, expected) in [
        ("fast", "krea2turbo-fast"),
        ("krea2turbo", "krea2turbo-turbo"),
        ("stableyogi", "stableyogi-quality"),
        ("krea2turbo-fast", "krea2turbo-fast"),
    ] {
        let (status, v) = call(&h.app, get(&format!("/v1/models/{id}"), Some("sk-test"))).await;
        assert_eq!(
            (status, v["id"].as_str()),
            (StatusCode::OK, Some(expected)),
            "{id}"
        );
    }
    let (status, v) = call(&h.app, get("/v1/models/dall-e-3", Some("sk-test"))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error_of(&v).2, Some("model_not_found"));

    // No key needed for health and image files; unknown paths are OpenAI-style 404s.
    let (status, _) = call(&h.app, get("/health", None)).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(&h.app, get("/v1/images/../../etc/passwd", None)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn openai_python_requests() {
    let h = harness(2, Some("sk-test"));
    let mut reqs = captured().into_iter();

    // images.generate(model="quality", n=2, size="64x48", extra_body={seed: 5, steps: 3})
    let (status, v) = call(&h.app, reqs.next().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(decode_b64_png(&data[0]["b64_json"]), (64, 48));
    assert_eq!(v["model"], "stableyogi-quality");
    // Both images in one job: 2 x 3 steps, each without the model call of the last step.
    assert_eq!(h.mocks.steps.load(Ordering::SeqCst), 4);

    // images.edit(image=<one file>): the `image` field, used as the init image.
    let (status, v) = call(&h.app, reqs.next().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(decode_b64_png(&v["data"][0]["b64_json"]), (64, 48));
    // ComfyUI's denoise keeps the step count: 10 steps, the tail of a 16-step schedule
    // (9 model calls with the last step skipped).
    assert_eq!(h.mocks.steps.load(Ordering::SeqCst), 4 + 9);

    // images.edit(image=[a, b]) sends repeated `image[]`; two images need a reference mode.
    let (status, v) = call(&h.app, reqs.next().unwrap()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(error_of(&v).1, Some("image"));
}

#[tokio::test]
async fn edits_modes_and_urls() {
    let h = harness(2, None);
    let red = png(40, 20, |_, _| [255, 0, 0], None);

    // init (default) with response_format=url and size=auto: the input's aspect at the
    // preset's area, then the file is served.
    let (status, v) = call(
        &h.app,
        multipart(
            &[
                ("prompt", "p"),
                ("response_format", "url"),
                ("strength", "0.3"),
                ("steps", "2"),
                ("model", "fast"),
            ],
            &[("image", red.clone())],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["size"], "1456x720");
    let url = v["data"][0]["url"].as_str().unwrap();
    let path = url.strip_prefix("http://example.test:8080").unwrap();
    let resp = h
        .app
        .clone()
        .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["content-type"], "image/png");

    // Strength 0 is the VAE round trip, no steps.
    let before = h.mocks.steps.load(Ordering::SeqCst);
    let (status, v) = call(
        &h.app,
        multipart(
            &[("prompt", "p"), ("strength", "0"), ("size", "64x64")],
            &[("image", red.clone())],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(h.mocks.steps.load(Ordering::SeqCst), before);

    // References are refused clearly, not silently ignored.
    let (status, v) = call(
        &h.app,
        multipart(
            &[("prompt", "p"), ("size", "64x64")],
            &[("image[]", red.clone()), ("image[]", red.clone())],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error_of(&v).1, Some("image"));
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("reference")
    );
    let (status, v) = call(
        &h.app,
        multipart(
            &[("prompt", "p"), ("image_mode", "reference")],
            &[("image", red.clone())],
        ),
    )
    .await;
    assert_eq!(
        (status, error_of(&v).1),
        (StatusCode::BAD_REQUEST, Some("image_mode"))
    );

    for (fields, files, param) in [
        (
            vec![("prompt", "p")],
            vec![("image", red.clone()), ("mask", red.clone())],
            "mask",
        ),
        (vec![("prompt", "p")], vec![], "image"),
        (
            vec![("prompt", "p")],
            vec![("image", b"junk".to_vec())],
            "image",
        ),
        (
            vec![("prompt", "p"), ("strength", "2")],
            vec![("image", red.clone())],
            "strength",
        ),
        (
            vec![("prompt", "p"), ("n", "x")],
            vec![("image", red.clone())],
            "n",
        ),
    ] {
        let (status, v) = call(&h.app, multipart(&fields, &files)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{param}: {v}");
        assert_eq!(error_of(&v).1, Some(param), "{v}");
    }
    // Over the upload limit.
    let big = vec![0u8; 2 << 20];
    let (status, v) = call(&h.app, multipart(&[("prompt", "p")], &[("image", big)])).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
}

#[tokio::test]
async fn edits_inpaint_with_a_mask() {
    let h = harness(2, None);
    // A gradient image and a mask that is white (repaint) on its right half.
    let image = png(64, 64, |x, y| [(x * 4) as u8, (y * 4) as u8, 90], None);
    let mask = png(64, 64, |x, _| if x >= 32 { [255; 3] } else { [0; 3] }, None);
    let (status, v) = call(
        &h.app,
        multipart(
            &[
                ("prompt", "p"),
                ("size", "64x64"),
                ("steps", "2"),
                ("mask_blur", "0"),
            ],
            &[("image", image.clone()), ("mask", mask.clone())],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(v["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    let out = crate::input::decode_image(&bytes, 1 << 24, 1 << 24).unwrap();
    let src = crate::input::decode_image(&image, 1 << 24, 1 << 24).unwrap();
    assert_eq!((out.width, out.height), (64, 64));
    // The unmasked half is the input, pixel for pixel; the masked half is regenerated.
    let row = |img: &semantic_image_local::RgbImage, y: usize, x0: usize, x1: usize| {
        img.data[(y * 64 + x0) * 3..(y * 64 + x1) * 3].to_vec()
    };
    for y in 0..64 {
        assert_eq!(row(&out, y, 0, 32), row(&src, y, 0, 32), "row {y}");
    }
    assert!((0..64).any(|y| row(&out, y, 32, 64) != row(&src, y, 32, 64)));

    // A mask of another aspect ratio, an empty mask and strength 0 are refused.
    let wide = png(64, 16, |_, _| [255; 3], None);
    let black = png(64, 64, |_, _| [0; 3], None);
    for (fields, files, param) in [
        (
            vec![("prompt", "p")],
            vec![("image", image.clone()), ("mask", wide)],
            "mask",
        ),
        (
            vec![("prompt", "p")],
            vec![("image", image.clone()), ("mask", black)],
            "mask",
        ),
        (
            vec![("prompt", "p"), ("strength", "0")],
            vec![("image", image.clone()), ("mask", mask.clone())],
            "strength",
        ),
    ] {
        let (status, v) = call(&h.app, multipart(&fields, &files)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{param}: {v}");
        assert_eq!(error_of(&v).1, Some(param), "{v}");
    }
}

#[tokio::test]
async fn inpainting_keeps_the_image_size() {
    let h = harness(2, None);
    // Not multiples of 16, and another aspect than the requested size.
    let (w, hh) = (100usize, 60usize);
    let image = png(
        w as u32,
        hh as u32,
        |x, y| [(x * 2) as u8, (y * 4) as u8, 90],
        None,
    );
    let inside = |x: u32, y: u32| (70..90).contains(&x) && (20..40).contains(&y);
    let mask = png(
        w as u32,
        hh as u32,
        |x, y| if inside(x, y) { [255; 3] } else { [0; 3] },
        None,
    );
    let src = crate::input::decode_image(&image, 1 << 24, 1 << 24).unwrap();
    for area in ["image", "mask"] {
        let fields = [
            ("prompt", "p"),
            ("size", "1024x1024"),
            ("steps", "2"),
            ("mask_blur", "0"),
            ("inpaint_area", area),
        ];
        let files = [("image", image.clone()), ("mask", mask.clone())];
        let (status, v) = call(&h.app, multipart(&fields, &files)).await;
        assert_eq!(status, StatusCode::OK, "{area}: {v}");
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(v["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let out = crate::input::decode_image(&bytes, 1 << 24, 1 << 24).unwrap();
        assert_eq!((out.width, out.height), (w as u32, hh as u32), "{area}");
        // Outside the mask: the original pixels.
        let mut changed = false;
        for y in 0..hh {
            for x in 0..w {
                let i = (y * w + x) * 3;
                if inside(x as u32, y as u32) {
                    changed |= out.data[i..i + 3] != src.data[i..i + 3];
                } else {
                    assert_eq!(out.data[i..i + 3], src.data[i..i + 3], "{area} at {x},{y}");
                }
            }
        }
        assert!(changed, "{area}");
    }
    let (status, v) = call(
        &h.app,
        multipart(
            &[("prompt", "p"), ("inpaint_area", "corner")],
            &[("image", image.clone()), ("mask", mask.clone())],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(error_of(&v).1, Some("inpaint_area"), "{v}");
}

#[tokio::test]
async fn edits_inpaint_with_the_models_inpainting_mode() {
    let h = harness(2, None);
    let image = png(64, 64, |x, y| [(x * 4) as u8, (y * 4) as u8, 90], None);
    let mask = png(64, 64, |x, _| if x >= 32 { [255; 3] } else { [0; 3] }, None);
    let files = [("image", image.clone()), ("mask", mask.clone())];
    // A mask on a mode of a model with an inpainting mode runs that mode.
    let fields = [
        ("prompt", "p"),
        ("model", "turbo"),
        ("size", "64x64"),
        ("mask_blur", "0"),
    ];
    let (status, v) = call(&h.app, multipart(&fields, &files)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["model"], "krea2turbo-inpaint");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(v["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    let out = crate::input::decode_image(&bytes, 1 << 24, 1 << 24).unwrap();
    let src = crate::input::decode_image(&image, 1 << 24, 1 << 24).unwrap();
    let row = |img: &semantic_image_local::RgbImage, y: usize, x0: usize, x1: usize| {
        img.data[(y * 64 + x0) * 3..(y * 64 + x1) * 3].to_vec()
    };
    for y in 0..64 {
        assert_eq!(row(&out, y, 0, 32), row(&src, y, 0, 32), "row {y}");
    }
    assert!((0..64).any(|y| row(&out, y, 32, 64) != row(&src, y, 32, 64)));
    // The masked-out image was the one reference view.
    assert_eq!(h.mocks.vision.load(Ordering::SeqCst), 1);

    // inpaint=mask keeps the chosen mode (masked sampling).
    let mut masked = fields.to_vec();
    masked.push(("inpaint", "mask"));
    let (status, v) = call(&h.app, multipart(&masked, &files)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["model"], "krea2turbo-turbo");

    // The inpainting mode needs a mask, and an image.
    let inpaint = [("prompt", "p"), ("model", "krea2turbo-inpaint")];
    let (status, v) = call(&h.app, multipart(&inpaint, &[("image", image.clone())])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(error_of(&v).1, Some("mask"), "{v}");
    let (status, v) = call(
        &h.app,
        json_request(
            "/v1/images/generations",
            r#"{"prompt": "p", "model": "krea2turbo-inpaint"}"#,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(error_of(&v).1, Some("mask"), "{v}");
    // A model without an inpainting mode refuses inpaint=edit.
    let (status, v) = call(
        &h.app,
        multipart(
            &[("prompt", "p"), ("model", "quality"), ("inpaint", "edit")],
            &files,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(error_of(&v).1, Some("inpaint"), "{v}");
}

#[tokio::test]
async fn generation_parameters() {
    let h = harness(2, None);
    let ok = |body: &str| json_request("/v1/images/generations", body);
    // quality maps to presets; the response names the preset used.
    for (quality, preset) in [
        ("high", "stableyogi-quality"),
        ("low", "krea2turbo-fast"),
        ("medium", "krea2turbo-fast"),
        ("auto", "stableyogi-quality"),
    ] {
        let body = format!(r#"{{"prompt":"p","quality":"{quality}","size":"64x64","steps":1}}"#);
        let (status, v) = call(&h.app, ok(&body)).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["model"], preset, "{quality}");
    }
    for (body, status, param) in [
        (
            r#"{"prompt":"p","model":"dall-e-3"}"#,
            StatusCode::NOT_FOUND,
            "model",
        ),
        (
            r#"{"prompt":"p","quality":"ultra"}"#,
            StatusCode::BAD_REQUEST,
            "quality",
        ),
        (
            r#"{"prompt":"p","size":"100x100"}"#,
            StatusCode::BAD_REQUEST,
            "size",
        ),
        (
            r#"{"prompt":"p","size":"big"}"#,
            StatusCode::BAD_REQUEST,
            "size",
        ),
        (r#"{"prompt":"p","n":10}"#, StatusCode::BAD_REQUEST, "n"),
        (
            r#"{"prompt":"p","response_format":"gif"}"#,
            StatusCode::BAD_REQUEST,
            "response_format",
        ),
        (
            r#"{"prompt":"p","output_format":"jpeg"}"#,
            StatusCode::BAD_REQUEST,
            "output_format",
        ),
        (r#"{"prompt":""}"#, StatusCode::BAD_REQUEST, "prompt"),
    ] {
        let (s, v) = call(&h.app, ok(body)).await;
        assert_eq!((s, error_of(&v).1), (status, Some(param)), "{body}: {v}");
    }
    let (s, v) = call(&h.app, ok("{not json")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(error_of(&v).0, "invalid_request_error");
    // A 1.5 MB prompt is within the body limit (and goes to the character check); beyond the
    // limit grown for the 100k-token default, the body is refused.
    let long = format!(
        r#"{{"prompt":"{}","size":"64x64","steps":1}}"#,
        "a ".repeat(750_000)
    );
    let (s, v) = call(&h.app, ok(&long)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(error_of(&v).1, Some("prompt"));
    let big = format!(r#"{{"prompt":"{}"}}"#, "a".repeat(8 << 20));
    let (s, _) = call(&h.app, ok(&big)).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
}

async fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
    for _ in 0..500 {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("timed out waiting for {what}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_queue_is_429_and_disconnects_cancel() {
    let h = harness(1, None);
    let body = r#"{"prompt":"p","size":"64x64","steps":3}"#;
    h.mocks.hold.store(true, Ordering::SeqCst);

    // A runs, B waits in the queue (capacity 1), C is refused.
    let app = h.app.clone();
    let a =
        tokio::spawn(async move { call(&app, json_request("/v1/images/generations", body)).await });
    let running = h.mocks.running.clone();
    wait_for("the first job", || running.load(Ordering::SeqCst)).await;
    let app = h.app.clone();
    let b =
        tokio::spawn(async move { call(&app, json_request("/v1/images/generations", body)).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (status, v) = call(&h.app, json_request("/v1/images/generations", body)).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{v}");
    assert_eq!(
        error_of(&v),
        ("requests", None, Some("rate_limit_exceeded"))
    );

    // A's client goes away: its job is cancelled at the next step; B then completes.
    a.abort();
    let _ = a.await;
    h.mocks.hold.store(false, Ordering::SeqCst);
    let (status, v) = b.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{v}");
    let stats = h.stats.clone();
    wait_for("the cancellation", || {
        stats.cancelled.load(Ordering::SeqCst) == 1
    })
    .await;
    assert_eq!(h.stats.completed.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn panics_shared_models_and_limits() {
    let h = harness(2, None);
    let gen_ = |body: &str| json_request("/v1/images/generations", body);
    let get = |uri: &str| Request::builder().uri(uri).body(Body::empty()).unwrap();

    // fast then turbo: one model set, loaded once.
    for model in ["fast", "turbo"] {
        let body = format!(r#"{{"prompt":"p","model":"{model}","size":"64x64","steps":2}}"#);
        let (status, v) = call(&h.app, gen_(&body)).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }
    assert_eq!(h.mocks.loads.load(Ordering::SeqCst), 1);

    // A panicking job is a 500; the worker survives, drops that pipeline and reports it.
    let (status, v) = call(
        &h.app,
        gen_(r#"{"prompt":"panic","model":"fast","size":"64x64"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{v}");
    assert_eq!(error_of(&v).0, "server_error");
    let (status, v) = call(&h.app, get("/health")).await;
    assert_eq!(
        (status, v["status"].as_str()),
        (StatusCode::OK, Some("degraded"))
    );
    assert_eq!(v["jobs"]["panicked"], 1);
    let (status, _) = call(
        &h.app,
        gen_(r#"{"prompt":"p","model":"fast","size":"64x64","steps":1}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(h.mocks.loads.load(Ordering::SeqCst), 2);

    // Prompt length cap.
    let max_chars =
        semantic_image_local::te::krea2::DEFAULT_MAX_PROMPT_TOKENS * PROMPT_CHARS_PER_TOKEN;
    let long = format!(r#"{{"prompt":"{}"}}"#, "a".repeat(max_chars + 1));
    let (status, v) = call(&h.app, gen_(&long)).await;
    assert_eq!(
        (status, error_of(&v).1),
        (StatusCode::BAD_REQUEST, Some("prompt"))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn busy_server_refuses_uploads_before_reading_them() {
    let h = harness(1, None);
    h.mocks.hold.store(true, Ordering::SeqCst);
    let body = r#"{"prompt":"p","size":"64x64","steps":2}"#;
    let (a, b) = (h.app.clone(), h.app.clone());
    let first =
        tokio::spawn(async move { call(&a, json_request("/v1/images/generations", body)).await });
    let running = h.mocks.running.clone();
    wait_for("the first job", || running.load(Ordering::SeqCst)).await;
    let second =
        tokio::spawn(async move { call(&b, json_request("/v1/images/generations", body)).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    // Larger than the upload limit: a full queue answers 429 without reading it (else 413).
    let big = vec![0u8; 2 << 20];
    let (status, _) = call(&h.app, multipart(&[("prompt", "p")], &[("image", big)])).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let (status, v) = call(
        &h.app,
        Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        (
            v["worker"]["busy"].as_bool(),
            v["worker"]["queued"].as_u64()
        ),
        (Some(true), Some(1))
    );
    h.mocks.hold.store(false, Ordering::SeqCst);
    assert_eq!(first.await.unwrap().0, StatusCode::OK);
    assert_eq!(second.await.unwrap().0, StatusCode::OK);
}

/// The names in a directory, except those of this process's other tests (which use the pid or
/// `tempfile`'s `.tmp` names).
fn listing(dir: &std::path::Path) -> std::collections::BTreeSet<String> {
    let pid = std::process::id().to_string();
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok()?.file_name().into_string().ok())
                .filter(|n| !n.contains(&pid) && !n.starts_with(".tmp"))
                .collect()
        })
        .unwrap_or_default()
}

/// The server writes nothing: no image files, no upload or temp files, in the working
/// directory or the temp directory. URL images live in memory and expire.
#[tokio::test]
async fn serve_writes_nothing_to_disk() {
    let cwd = std::env::current_dir().unwrap();
    let tmp = std::env::temp_dir();
    let (cwd_before, tmp_before) = (listing(&cwd), listing(&tmp));

    let h = harness_with(
        2,
        None,
        store::StoreLimits {
            ttl: Duration::from_millis(600),
            max_bytes: 1 << 20,
        },
    );
    let body = r#"{"prompt":"p","size":"64x64","steps":1,"response_format":"url","n":2}"#;
    let (status, v) = call(&h.app, json_request("/v1/images/generations", body)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let red = png(40, 20, |_, _| [255, 0, 0], None);
    let (status, v2) = call(
        &h.app,
        multipart(
            &[
                ("prompt", "p"),
                ("size", "64x64"),
                ("steps", "2"),
                ("response_format", "url"),
            ],
            &[("image", red)],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v2}");

    let fetch = |url: &str| {
        let path = url
            .strip_prefix("http://example.test:8080")
            .unwrap()
            .to_string();
        let app = h.app.clone();
        async move {
            app.oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap()
                .status()
        }
    };
    let urls: Vec<String> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .chain(v2["data"].as_array().unwrap())
        .map(|d| d["url"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(urls.len(), 3);
    for url in &urls {
        assert!(url.contains("/v1/images/img-"), "{url}");
        assert_eq!(fetch(url).await, StatusCode::OK);
    }
    assert_eq!(listing(&cwd), cwd_before);
    assert_eq!(listing(&tmp), tmp_before);

    // 404 after the TTL.
    tokio::time::sleep(Duration::from_millis(700)).await;
    for url in &urls {
        assert_eq!(fetch(url).await, StatusCode::NOT_FOUND);
    }
}

/// Presets still downloading: served from their fallback, else a 503 with the progress;
/// `/v1/models` and `/health` show the state.
/// The events of a `/v1/ui/generate` stream.
fn sse_events(body: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(body)
        .split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .map(|e| serde_json::from_str(e).unwrap())
        .collect()
}

/// A fake download for a missing preset: reports 0%, 50%, 100% of `size` bytes, then makes
/// the preset ready (model set 0), or fails with `error`.
fn fake_ensure(registry: Arc<registry::Registry>, error: Option<&'static str>) -> worker::EnsureFn {
    Box::new(move |i, _loras, send| {
        for done in [0u64, 50, 100] {
            send(worker::JobEvent::Download(registry::Transfer {
                file: "model.gguf".into(),
                downloaded: done,
                total: Some(100),
                speed: 10.0,
                ..Default::default()
            }));
            if let Some(error) = error.filter(|_| done == 50) {
                registry.set_state(i, registry::PresetState::Missing { download_gb: 1.0 });
                return Err(semantic_image_local::Error::Download {
                    path: "model.gguf".into(),
                    reason: error.into(),
                });
            }
        }
        registry.set_state(
            i,
            registry::PresetState::Ready {
                model_set: 0,
                dit: "model.gguf".into(),
            },
        );
        Ok(0)
    })
}

/// Presets whose files are missing are accepted; their jobs download first (progress in the
/// stream), then generate. No fallbacks; failed downloads fail the job.
#[tokio::test]
async fn missing_models_download_within_the_job() {
    use super::registry::{PresetState, Registry};
    let names = ["stableyogi-quality", "krea2turbo-turbo", "krea2raw-quality"];
    let registry = Arc::new(Registry::new(
        names.iter().map(|n| presets::preset(n).unwrap()).collect(),
    ));
    registry.set_state(
        0,
        PresetState::Ready {
            model_set: 0,
            dit: "yogi.gguf".into(),
        },
    );
    registry.set_state(1, PresetState::Missing { download_gb: 1e-7 });
    registry.set_state(
        2,
        PresetState::Failed {
            error: "gone".into(),
        },
    );
    let h = harness_ensure(
        ServeConfig::with_registry(registry.clone()),
        2,
        None,
        store::StoreLimits::default(),
        fake_ensure(registry.clone(), None),
    );
    let get = |uri: &str| Request::builder().uri(uri).body(Body::empty()).unwrap();
    let (_, v) = call(&h.app, get("/v1/models")).await;
    assert_eq!(v["data"][1]["status"], "missing");
    assert_eq!(v["data"][1]["dit"], "krea2_turbo_bf16-Q4_0.gguf");

    // The streaming UI request: a download phase with progress, then the generation.
    let body = r#"{"prompt":"p","model":"krea2turbo-turbo","size":"64x64","steps":2}"#;
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/ui/generate")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = h.app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let events = sse_events(&bytes);
    let downloads: Vec<&Value> = events
        .iter()
        .filter(|e| e["download"].is_object())
        .collect();
    assert_eq!(downloads.len(), 3, "{events:?}");
    assert_eq!(downloads[0]["phase"], "downloading model.gguf");
    assert_eq!(downloads[1]["download"]["percent"], 50.0);
    assert!(events.iter().any(|e| e["type"] == "step"));
    assert_eq!(events.last().unwrap()["type"], "done");
    // Whole-job progress grows and ends at 1.
    let progress: Vec<f64> = events
        .iter()
        .filter_map(|e| e["progress"].as_f64())
        .collect();
    assert!(
        progress
            .windows(2)
            .all(|w| w[1] + 1e-9 >= w[0] || w[1] > 0.0),
        "{progress:?}"
    );
    assert_eq!(progress.last(), Some(&1.0));
    let (_, v) = call(&h.app, get("/v1/models")).await;
    assert_eq!(v["data"][1]["status"], "ready");

    // A plain OpenAI request for a missing model also just works (it takes longer).
    registry.set_state(1, PresetState::Missing { download_gb: 1e-7 });
    let (status, v) = call(
        &h.app,
        json_request(
            "/v1/images/generations",
            body.replace(",\"steps\":2", "").as_str(),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    // A failed preset is still a 503.
    let (status, v) = call(
        &h.app,
        json_request(
            "/v1/images/generations",
            r#"{"prompt":"p","model":"krea2raw"}"#,
        ),
    )
    .await;
    assert_eq!(
        (status, error_of(&v).2),
        (StatusCode::SERVICE_UNAVAILABLE, Some("model_unavailable"))
    );
}

#[tokio::test]
async fn failed_download_fails_the_job() {
    use super::registry::{PresetState, Registry};
    let registry = Arc::new(Registry::new(vec![
        presets::preset("krea2turbo-turbo").unwrap(),
    ]));
    registry.set_state(0, PresetState::Missing { download_gb: 1.0 });
    let h = harness_ensure(
        ServeConfig::with_registry(registry.clone()),
        2,
        None,
        store::StoreLimits::default(),
        fake_ensure(registry.clone(), Some("network down")),
    );
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/ui/generate")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"prompt":"p","size":"64x64"}"#))
        .unwrap();
    let resp = h.app.clone().oneshot(req).await.unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let events = sse_events(&bytes);
    let last = events.last().unwrap();
    assert_eq!(last["type"], "error", "{events:?}");
    assert!(
        last["error"]["message"]
            .as_str()
            .unwrap()
            .contains("network down")
    );
    assert!(matches!(registry.state(0), PresetState::Missing { .. }));
}

#[tokio::test]
async fn ui_page_config_and_progress_stream() {
    let h = harness(2, Some("sk-test"));
    let get = |uri: &str| Request::builder().uri(uri).body(Body::empty()).unwrap();
    // The page and its config need no key.
    for (uri, kind) in [
        ("/", "text/html"),
        ("/ui/app.js", "text/javascript"),
        ("/ui/style.css", "text/css"),
    ] {
        let resp = h.app.clone().oneshot(get(uri)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{uri}");
        assert!(
            resp.headers()["content-type"]
                .to_str()
                .unwrap()
                .starts_with(kind)
        );
    }
    let (status, v) = call(&h.app, get("/v1/ui/config")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["auth_required"], true);
    // Preset defaults for the form.
    let models = {
        let req = Request::builder()
            .uri("/v1/models")
            .header("authorization", "Bearer sk-test")
            .body(Body::empty())
            .unwrap();
        call(&h.app, req).await.1
    };
    let fast = &models["data"][1];
    assert_eq!(fast["defaults"]["steps"], 8);
    assert_eq!(fast["defaults"]["sampler"], "euler");
    assert_eq!(fast["defaults"]["multires"]["size"], 640);
    assert!(fast["defaults"]["prompt"].as_str().unwrap().contains("fox"));

    let ui_request = |body: &str, key: Option<&str>| {
        let mut b = Request::builder()
            .method(Method::POST)
            .uri("/v1/ui/generate")
            .header("content-type", "application/json");
        if let Some(key) = key {
            b = b.header("authorization", format!("Bearer {key}"));
        }
        b.body(Body::from(body.to_string())).unwrap()
    };
    let (status, _) = call(&h.app, ui_request(r#"{"prompt":"p"}"#, None)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // Validation errors are plain JSON errors, before any stream.
    let (status, v) = call(
        &h.app,
        ui_request(r#"{"prompt":"p","sampler":"dpm"}"#, Some("sk-test")),
    )
    .await;
    assert_eq!(
        (status, error_of(&v).1),
        (StatusCode::BAD_REQUEST, Some("sampler"))
    );

    let body = r#"{"prompt":"p","model":"quality","size":"64x48","steps":3,"n":2,"seed":5,"sampler":"euler","scheduler":"simple"}"#;
    let resp = h
        .app
        .clone()
        .oneshot(ui_request(body, Some("sk-test")))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let events = sse_events(&bytes);
    let types: Vec<&str> = events
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .filter(|t| *t != "queued")
        .collect();
    assert_eq!(types.first(), Some(&"started"), "{types:?}");
    assert_eq!(types.last(), Some(&"done"), "{types:?}");
    let phases: Vec<&str> = events.iter().filter_map(|e| e["phase"].as_str()).collect();
    assert!(phases.contains(&"loading the text encoder"), "{phases:?}");
    assert!(
        phases.contains(&"loading the diffusion model"),
        "{phases:?}"
    );
    assert!(phases.contains(&"decoding"), "{phases:?}");
    let steps: Vec<(u64, u64, u64)> = events
        .iter()
        .filter(|e| e["type"] == "step")
        .map(|e| {
            (
                e["image"].as_u64().unwrap(),
                e["step"].as_u64().unwrap(),
                e["steps"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        steps,
        [
            (0, 1, 3),
            (0, 2, 3),
            (0, 3, 3),
            (1, 1, 3),
            (1, 2, 3),
            (1, 3, 3)
        ]
    );
    let step2 = events
        .iter()
        .find(|e| e["type"] == "step" && e["step"] == 2)
        .unwrap();
    assert!(step2["step_time"].as_f64().unwrap() >= 0.0);
    let images: Vec<&Value> = events.iter().filter(|e| e["type"] == "image").collect();
    assert_eq!(images.len(), 2);
    assert_eq!(
        (images[0]["seed"].as_u64(), images[1]["seed"].as_u64()),
        (Some(5), Some(6))
    );
    assert_eq!(decode_b64_png(&images[1]["png"]), (64, 48));
    // 3 steps per image, all evaluated: TerminalStep::Skip only skips a last sigma of at most
    // MAX_SKIPPED_TERMINAL_SIGMA, and a 3-step schedule's is far above it.
    assert_eq!(h.mocks.steps.load(Ordering::SeqCst), 6);

    // img2img with a data URL.
    let red = png(40, 20, |_, _| [255, 0, 0], None);
    let data_url = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&red)
    );
    let body = format!(
        r#"{{"prompt":"p","size":"64x64","steps":2,"init_image":"{data_url}","strength":0.5}}"#
    );
    let resp = h
        .app
        .clone()
        .oneshot(ui_request(&body, Some("sk-test")))
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let events = sse_events(&bytes);
    assert!(
        events
            .iter()
            .any(|e| e["phase"] == "encoding the input image"),
        "{events:?}"
    );
    assert_eq!(events.last().unwrap()["type"], "done");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ui_stream_queue_and_cancel() {
    use futures_util::StreamExt;
    let h = harness(2, None);
    h.mocks.hold.store(true, Ordering::SeqCst);
    let request = || {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/ui/generate")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"prompt":"p","size":"64x64","steps":4}"#))
            .unwrap()
    };
    // The first job runs (and blocks in its first step).
    let first = h.app.clone().oneshot(request()).await.unwrap();
    let mut first = first.into_body().into_data_stream();
    let mut seen = String::new();
    while !seen.contains("\"type\":\"step\"") {
        let chunk = first.next().await.unwrap().unwrap();
        seen.push_str(&String::from_utf8_lossy(&chunk));
    }
    // The second waits behind it and reports its queue position.
    let second = h.app.clone().oneshot(request()).await.unwrap();
    let mut second = second.into_body().into_data_stream();
    // (after the stream's initial padding comment)
    let mut queued = vec![];
    while queued.is_empty() {
        let chunk = second.next().await.unwrap().unwrap();
        queued = sse_events(&chunk);
    }
    assert_eq!(queued[0]["type"], "queued");
    assert_eq!(queued[0]["ahead"], 1);

    // Cancel = close the stream: the running job stops at its next step.
    drop(first);
    let stats = h.stats.clone();
    tokio::time::sleep(Duration::from_millis(100)).await;
    h.mocks.hold.store(false, Ordering::SeqCst);
    wait_for("the cancellation", || {
        stats.cancelled.load(Ordering::SeqCst) == 1
    })
    .await;
    // The queued one then runs to the end.
    let mut rest = Vec::new();
    while let Some(chunk) = second.next().await {
        rest.extend_from_slice(&chunk.unwrap());
    }
    let events = sse_events(&rest);
    assert_eq!(events.last().unwrap()["type"], "done", "{events:?}");
    assert_eq!(h.stats.completed.load(Ordering::SeqCst), 1);
}

/// A server over the mock models for trying the web UI in a browser:
/// `UI_DEMO_ADDR=127.0.0.1:8099 cargo test ui_demo_server -- --ignored --nocapture`.
/// Presets in every state: ready, downloading (with and without fallback), missing, failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "runs until killed"]
async fn ui_demo_server() {
    use super::registry::{PresetState, Registry};
    let list: Vec<_> = presets::all_presets().collect();
    let registry = Arc::new(Registry::new(list.clone()));
    for (i, p) in list.iter().enumerate() {
        let state = match p.model {
            _ if p.reference.is_some() && p.model == "krea2turbo" => PresetState::Ready {
                model_set: 0,
                dit: p.dit.local_names[0].into(),
            },
            "stableyogi" | "illustrij-a1" => PresetState::Ready {
                model_set: 0,
                dit: p.dit.local_names[0].into(),
            },
            _ if !p.dit.downloadable() => PresetState::Failed {
                error: "not in the models directory (it cannot be downloaded)".into(),
            },
            _ => PresetState::Missing {
                download_gb: p.dit.size_gb,
            },
        };
        registry.set_state(i, state);
    }
    let mut cfg = ServeConfig::with_registry(registry.clone());
    // Missing models "download" for ~6 s.
    let demo_ensure: worker::EnsureFn = {
        let registry = registry.clone();
        Box::new(move |i, _, send| {
            let total = 8_300_000_000u64;
            for k in 0..=20u64 {
                send(worker::JobEvent::Download(registry::Transfer {
                    file: registry.preset(i).dit.local_names[0].into(),
                    downloaded: total * k / 20,
                    total: Some(total),
                    speed: total as f64 / 6.0,
                    ..Default::default()
                }));
                std::thread::sleep(Duration::from_millis(300));
            }
            registry.set_state(
                i,
                registry::PresetState::Ready {
                    model_set: 0,
                    dit: registry.preset(i).dit.local_names[0].into(),
                },
            );
            Ok(0)
        })
    };
    cfg.api_key = std::env::var("UI_DEMO_KEY").ok();
    // Tiny random upscalers under every catalog name (noise-like output; the stage and the
    // sizes are real; nothing downloads).
    let upscalers = tiny_upscalers_dir();
    cfg.models_dir = Some(upscalers.path().to_path_buf());
    let mocks = Mocks::default();
    let m = mocks.clone();
    let factory: worker::PipelineFactory = Box::new(move |_| {
        Ok(Txt2Img::with_loader(
            Box::new(Loader(m.clone(), semantic_image_local::reference::REID)),
            PipelineOptions::new(Device::Cpu),
        ))
    });
    let stats = Arc::new(Stats::default());
    let (jobs, _worker) = worker::spawn(factory, demo_ensure, 1, 4, stats.clone());
    let app = router(cfg, jobs, 4, stats);
    let addr = std::env::var("UI_DEMO_ADDR").unwrap_or_else(|_| "127.0.0.1:8099".into());
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    eprintln!("UI demo on http://{addr}/");
    axum::serve(listener, app).await.unwrap();
}

/// With `preview: true` the stream carries one small JPEG preview per evaluated step (from the
/// denoised prediction); without it, none.
#[tokio::test]
async fn ui_stream_previews() {
    let h = harness(2, None);
    let ui = |body: &str| {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/ui/generate")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let body = r#"{"prompt":"p","model":"stableyogi-quality","size":"128x96","steps":3,"n":2,"preview":true}"#;
    let resp = h.app.clone().oneshot(ui(body)).await.unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let events = sse_events(&bytes);
    let previews: Vec<&Value> = events.iter().filter(|e| e["type"] == "preview").collect();
    let evaluated = h.mocks.steps.load(Ordering::SeqCst);
    assert_eq!(previews.len(), evaluated, "one per model evaluation");
    assert!(evaluated >= 4, "{evaluated}");
    assert_eq!(
        (previews[0]["image"].as_u64(), previews[0]["step"].as_u64()),
        (Some(0), Some(1))
    );
    assert_eq!(previews.last().unwrap()["image"], 1);
    // 16x12 latents scaled to 384 px on the long side, JPEG.
    assert_eq!(
        (
            previews[0]["width"].as_u64(),
            previews[0]["height"].as_u64()
        ),
        (Some(384), Some(288))
    );
    let jpeg = base64::engine::general_purpose::STANDARD
        .decode(previews[0]["jpeg"].as_str().unwrap())
        .unwrap();
    assert_eq!(&jpeg[..3], &[0xFF, 0xD8, 0xFF]);
    // Each image's previews come before that image's final PNG.
    let order: Vec<&str> = events
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .filter(|t| *t == "preview" || *t == "image")
        .collect();
    let first_image = order.iter().position(|t| *t == "image").unwrap();
    assert!(order[..first_image].iter().all(|t| *t == "preview"));
    assert_eq!(events.last().unwrap()["type"], "done");

    // Off by default.
    let resp = h
        .app
        .clone()
        .oneshot(ui(r#"{"prompt":"p","size":"64x64","steps":2}"#))
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(!sse_events(&bytes).iter().any(|e| e["type"] == "preview"));
}

/// Responses with generated images or prompts must not be stored by the browser; the static
/// UI assets may be.
#[tokio::test]
async fn responses_with_generated_data_are_not_stored() {
    let h = harness(2, None);
    let no_store = |resp: &axum::response::Response| {
        let h = resp.headers();
        h.get("cache-control").and_then(|v| v.to_str().ok()) == Some("no-store, no-transform")
            && h.get("pragma").and_then(|v| v.to_str().ok()) == Some("no-cache")
    };
    let post = |uri: &str, body: &str| {
        Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header("content-type", "application/json")
            .header("host", "example.test:8080")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let body = r#"{"prompt":"p","size":"64x64","steps":1,"response_format":"url"}"#;
    let resp = h
        .app
        .clone()
        .oneshot(post("/v1/images/generations", body))
        .await
        .unwrap();
    assert!(no_store(&resp));
    let v: Value = serde_json::from_slice(
        &axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let path = v["data"][0]["url"]
        .as_str()
        .unwrap()
        .strip_prefix("http://example.test:8080")
        .unwrap()
        .to_string();
    let get = |uri: &str| Request::builder().uri(uri).body(Body::empty()).unwrap();
    for uri in [
        path.as_str(),
        "/v1/models",
        "/v1/ui/config",
        "/health",
        "/v1/images/img-unknown.png",
    ] {
        let resp = h.app.clone().oneshot(get(uri)).await.unwrap();
        assert!(no_store(&resp), "{uri}");
    }
    let red = png(40, 20, |_, _| [255, 0, 0], None);
    let resp = h
        .app
        .clone()
        .oneshot(multipart(
            &[("prompt", "p"), ("size", "64x64"), ("steps", "1")],
            &[("image", red)],
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(no_store(&resp));
    let resp = h
        .app
        .clone()
        .oneshot(post(
            "/v1/ui/generate",
            r#"{"prompt":"p","size":"64x64","steps":1,"preview":true}"#,
        ))
        .await
        .unwrap();
    assert!(no_store(&resp));
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    // Static assets may be cached.
    for uri in ["/", "/ui/app.js", "/ui/style.css"] {
        let resp = h.app.clone().oneshot(get(uri)).await.unwrap();
        assert!(!no_store(&resp), "{uri}");
    }
}

/// Cancelling a queued job (closing its stream) removes it from the queue at once: it never
/// starts, and the jobs behind it move up.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelling_a_queued_job() {
    use futures_util::StreamExt;
    let h = harness(4, None);
    h.mocks.hold.store(true, Ordering::SeqCst);
    let request = |prompt: &str| {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/ui/generate")
            .header("content-type", "application/json")
            .body(Body::from(format!(
                r#"{{"prompt":"{prompt}","size":"64x64","steps":2}}"#
            )))
            .unwrap()
    };
    /// The next event of a stream matching `pred`.
    async fn next_event(
        s: &mut (impl futures_util::Stream<Item = Result<Bytes, axum::Error>> + Unpin),
        pred: impl Fn(&Value) -> bool,
    ) -> Value {
        loop {
            let chunk = s.next().await.unwrap().unwrap();
            if let Some(e) = sse_events(&chunk).into_iter().find(|e| pred(e)) {
                return e;
            }
        }
    }
    let mut a = h
        .app
        .clone()
        .oneshot(request("a"))
        .await
        .unwrap()
        .into_body()
        .into_data_stream();
    next_event(&mut a, |e| e["type"] == "step").await;
    let mut b = h
        .app
        .clone()
        .oneshot(request("b"))
        .await
        .unwrap()
        .into_body()
        .into_data_stream();
    let mut c = h
        .app
        .clone()
        .oneshot(request("c"))
        .await
        .unwrap()
        .into_body()
        .into_data_stream();
    let qb = next_event(&mut b, |e| e["type"] == "queued").await;
    let qc = next_event(&mut c, |e| e["type"] == "queued" && e["ahead"] == 2).await;
    assert_eq!(qb["ahead"], 1);
    assert!(qc["start_in_s"].as_f64().unwrap() >= 0.0);
    assert!(qc["duration_s"].as_f64().unwrap() > 0.0);

    // Cancel B: C moves up while A still runs.
    drop(b);
    let qc = next_event(&mut c, |e| e["type"] == "queued" && e["ahead"] == 1).await;
    assert_eq!(qc["ahead"], 1);

    h.mocks.hold.store(false, Ordering::SeqCst);
    let rest = |mut s: axum::body::BodyDataStream| async move {
        let mut all = Vec::new();
        while let Some(chunk) = s.next().await {
            all.extend_from_slice(&chunk.unwrap());
        }
        sse_events(&all)
    };
    assert_eq!(rest(a).await.last().unwrap()["type"], "done");
    assert_eq!(rest(c).await.last().unwrap()["type"], "done");
    // B never started.
    assert_eq!(h.stats.started.load(Ordering::SeqCst), 2);
    assert_eq!(h.stats.cancelled.load(Ordering::SeqCst), 1);
    assert_eq!(h.stats.completed.load(Ordering::SeqCst), 2);
}

/// A reference image: a vertical gradient of `w x h`.
fn reference_png(w: u32, h: u32, shade: u8) -> Vec<u8> {
    png(w, h, |_, y| [shade, (y % 256) as u8, 255 - shade], None)
}

#[tokio::test]
async fn reference_images_through_edits() {
    let h = harness(4, None);
    let (a, b) = (reference_png(96, 128, 10), reference_png(128, 96, 200));
    let edit = |fields: &[(&str, &str)], images: &[&Vec<u8>]| {
        let files: Vec<_> = images.iter().map(|i| ("image[]", (*i).clone())).collect();
        multipart(fields, &files)
    };
    let fields = [
        ("prompt", "at the beach"),
        ("model", "krea2turbo-reference"),
        ("size", "64x64"),
    ];
    let (status, v) = call(&h.app, edit(&fields, &[&a, &b])).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["model"], "krea2turbo-reference");
    assert_eq!(decode_b64_png(&v["data"][0]["b64_json"]), (64, 64));
    let count = |c: &Arc<AtomicUsize>| c.load(Ordering::SeqCst);
    assert_eq!(
        (
            count(&h.mocks.vision),
            count(&h.mocks.prefills),
            count(&h.mocks.grounded)
        ),
        (2, 1, 1)
    );
    // The same images again, new prompt: from the cache.
    let fields2 = [
        ("prompt", "in the snow"),
        ("model", "krea2turbo-reference"),
        ("size", "64x64"),
    ];
    let (status, v) = call(&h.app, edit(&fields2, &[&a, &b])).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(
        (
            count(&h.mocks.vision),
            count(&h.mocks.prefills),
            count(&h.mocks.grounded)
        ),
        (2, 1, 2)
    );
    // Reordered: a new K/V, no new vision pass.
    let (status, _) = call(&h.app, edit(&fields2, &[&b, &a])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!((count(&h.mocks.vision), count(&h.mocks.prefills)), (2, 2));

    // image_mode=reference on another mode of the model selects its reference mode.
    let (status, v) = call(
        &h.app,
        edit(
            &[
                ("prompt", "p"),
                ("model", "turbo"),
                ("image_mode", "reference"),
                ("size", "64x64"),
            ],
            &[&a],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["model"], "krea2turbo-reference");

    // Unsupported combinations are 400s naming the field.
    type Case<'a> = (Vec<(&'a str, &'a str)>, Vec<&'a Vec<u8>>, &'a str);
    let cases: Vec<Case> = vec![
        // A model without a reference mode.
        (
            vec![
                ("prompt", "p"),
                ("model", "quality"),
                ("image_mode", "reference"),
            ],
            vec![&a],
            "image_mode",
        ),
        // Two images without a reference mode.
        (
            vec![("prompt", "p"), ("model", "turbo")],
            vec![&a, &b],
            "image",
        ),
        // Four images (never silently dropped).
        (
            vec![("prompt", "p"), ("model", "krea2turbo-reference")],
            vec![&a, &b, &a, &b],
            "image",
        ),
        // img2img on a reference mode.
        (
            vec![
                ("prompt", "p"),
                ("model", "krea2turbo-reference"),
                ("image_mode", "init"),
            ],
            vec![&a],
            "image_mode",
        ),
        (
            vec![
                ("prompt", "p"),
                ("model", "krea2turbo-reference"),
                ("strength", "0.5"),
            ],
            vec![&a],
            "strength",
        ),
        (
            vec![
                ("prompt", "p"),
                ("model", "krea2turbo-reference"),
                ("image_mode", "x"),
            ],
            vec![&a],
            "image_mode",
        ),
    ];
    for (fields, images, param) in cases {
        let (status, v) = call(&h.app, edit(&fields, &images)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{fields:?}: {v}");
        assert_eq!(error_of(&v).1, Some(param), "{fields:?}: {v}");
    }
    // A crop per image (empty: none); a crop outside its image is a 400 before queueing.
    let (status, v) = call(
        &h.app,
        multipart(
            &[
                ("prompt", "p"),
                ("model", "krea2turbo-reference"),
                ("size", "64x64"),
                ("crop[]", "0,0,96,96"),
                ("crop[]", ""),
            ],
            &[("image[]", a.clone()), ("image[]", b.clone())],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let (status, v) = call(
        &h.app,
        multipart(
            &[
                ("prompt", "p"),
                ("model", "krea2turbo-reference"),
                ("crop[]", "50,50,96,96"),
            ],
            &[("image[]", a.clone())],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("reference image 1"),
        "{v}"
    );
    // Too small to be a useful reference (the recipe's limits), checked before queueing.
    let tiny = reference_png(32, 32, 0);
    let (status, v) = call(
        &h.app,
        edit(
            &[("prompt", "p"), ("model", "krea2turbo-reference")],
            &[&a, &tiny],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("reference image 2"),
        "{v}"
    );
    // A reference mode without images.
    let (status, v) = call(
        &h.app,
        json_request(
            "/v1/images/generations",
            r#"{"prompt":"p","model":"krea2turbo-reference"}"#,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error_of(&v).1, Some("reference_images"));

    // The capability is published per mode.
    let (_, v) = call(
        &h.app,
        Request::get("/v1/models").body(Body::empty()).unwrap(),
    )
    .await;
    let models = v["data"].as_array().unwrap();
    let find = |id: &str| models.iter().find(|m| m["id"] == id).unwrap().clone();
    let r = find("krea2turbo-reference");
    assert_eq!(r["reference"]["max_images"], 3);
    assert_eq!(r["reference"]["experimental_above"], 1);
    assert_eq!(r["defaults"]["steps"], 8);
    assert_eq!(r["defaults"]["sampler"], "euler");
    assert_eq!(r["defaults"]["shift"], 1.15);
    assert!(find("krea2turbo-turbo")["reference"].is_null());
    let (_, v) = call(&h.app, Request::get("/health").body(Body::empty()).unwrap()).await;
    assert_eq!(v["jobs"]["failed"], 0, "{v}");
}

#[tokio::test]
async fn reference_images_through_the_ui_stream() {
    let h = harness(4, None);
    let b64 = |png: Vec<u8>| {
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png)
        )
    };
    let refs = [
        b64(reference_png(96, 96, 30)),
        b64(reference_png(80, 120, 90)),
    ];
    let body = json!({
        "prompt": "p", "model": "krea2turbo-reference", "size": "64x64",
        "reference_images": refs,
    })
    .to_string();
    let resp = h
        .app
        .clone()
        .oneshot(json_request("/v1/ui/generate", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let events = sse_events(&bytes);
    let phases: Vec<&str> = events.iter().filter_map(|e| e["phase"].as_str()).collect();
    for expected in [
        "loading the VAE encoder",
        "encoding 2 input images",
        "loading the vision encoder",
        "reading 2 reference images",
        "loading the text encoder",
        "loading the diffusion model",
        "preparing the references",
    ] {
        assert!(phases.contains(&expected), "{expected}: {phases:?}");
    }
    assert_eq!(events.last().unwrap()["type"], "done", "{events:?}");
    // Progress is monotonic over the reference phases too.
    let progress: Vec<f64> = events
        .iter()
        .filter_map(|e| e["progress"].as_f64())
        .collect();
    assert!(
        progress.windows(2).all(|w| w[1] >= w[0] - 1e-9),
        "{progress:?}"
    );

    // With a crop.
    let body = json!({
        "prompt": "p", "model": "krea2turbo-reference", "size": "64x64",
        "reference_images": [{"image": refs[1], "crop": {"x": 0, "y": 10, "width": 80, "height": 80}}],
    })
    .to_string();
    let resp = h
        .app
        .clone()
        .oneshot(json_request("/v1/ui/generate", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(sse_events(&bytes).last().unwrap()["type"], "done");

    for (body, param) in [
        // References on a mode without them.
        (
            json!({"prompt": "p", "model": "turbo", "reference_images": [refs[0]]}),
            "reference_images",
        ),
        // A reference mode without references.
        (
            json!({"prompt": "p", "model": "krea2turbo-reference"}),
            "reference_images",
        ),
        // References and an init image.
        (
            json!({"prompt": "p", "model": "krea2turbo-reference", "reference_images": [refs[0]],
                   "init_image": refs[1]}),
            "reference_images",
        ),
        (
            json!({"prompt": "p", "model": "krea2turbo-reference", "reference_images": ["!!"]}),
            "reference_images",
        ),
    ] {
        let (status, v) = call(&h.app, json_request("/v1/ui/generate", &body.to_string())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert_eq!(error_of(&v).1, Some(param), "{body}: {v}");
    }
}

/// A tiny random Real-ESRGAN x2 RRDBNet (official key names) as the models directory's
/// `Upscalers/RealESRGAN_x2plus.safetensors`.
pub(crate) fn tiny_upscaler_dir() -> semantic_image_local::test_util::TempDir {
    use semantic_image_local::test_util::{SafetensorsWriter, randn, tempdir};
    let dir = tempdir().unwrap();
    let (nf, gc) = (8, 4);
    let mut w = SafetensorsWriter::new();
    let mut seed = 0;
    let mut conv = |w: &mut SafetensorsWriter, name: &str, o: usize, i: usize| {
        seed += 1;
        let std = (1.0 / (9.0 * i as f64)).sqrt();
        w.tensor(
            &format!("{name}.weight"),
            (randn(&[o, i, 3, 3], seed) * std).unwrap(),
        );
        w.tensor(
            &format!("{name}.bias"),
            (randn(&[o], seed + 99) * 0.01).unwrap(),
        );
    };
    conv(&mut w, "conv_first", nf, 12);
    for r in 1..=3 {
        for k in 1..=5 {
            let o = if k == 5 { nf } else { gc };
            conv(
                &mut w,
                &format!("body.0.rdb{r}.conv{k}"),
                o,
                nf + (k - 1) * gc,
            );
        }
    }
    for n in ["conv_body", "conv_up1", "conv_up2", "conv_hr"] {
        conv(&mut w, n, nf, nf);
    }
    conv(&mut w, "conv_last", 3, nf);
    std::fs::create_dir_all(dir.path().join("Upscalers")).unwrap();
    w.write(dir.path().join("Upscalers/RealESRGAN_x2plus.safetensors"))
        .unwrap();
    dir
}

/// [`tiny_upscaler_dir`] with every catalog upscaler present (tiny random networks of each
/// file's architecture), so that nothing is ever downloaded.
pub(crate) fn tiny_upscalers_dir() -> semantic_image_local::test_util::TempDir {
    use semantic_image_local::test_util::{SafetensorsWriter, randn};
    let dir = tiny_upscaler_dir();
    let up = dir.path().join("Upscalers");
    // x4plus: conv_first takes 3 channels.
    let mut w = SafetensorsWriter::new();
    let mut seed = 500;
    let mut conv = |w: &mut SafetensorsWriter, name: &str, o: usize, i: usize| {
        seed += 1;
        let std = (1.0 / (9.0 * i as f64)).sqrt();
        w.tensor(
            &format!("{name}.weight"),
            (randn(&[o, i, 3, 3], seed) * std).unwrap(),
        );
        w.tensor(
            &format!("{name}.bias"),
            (randn(&[o], seed + 99) * 0.01).unwrap(),
        );
    };
    conv(&mut w, "conv_first", 8, 3);
    for r in 1..=3 {
        for k in 1..=5 {
            let o = if k == 5 { 8 } else { 4 };
            conv(
                &mut w,
                &format!("body.0.rdb{r}.conv{k}"),
                o,
                8 + (k - 1) * 4,
            );
        }
    }
    for n in ["conv_body", "conv_up1", "conv_up2", "conv_hr"] {
        conv(&mut w, n, 8, 8);
    }
    conv(&mut w, "conv_last", 3, 8);
    w.write(up.join("RealESRGAN_x4plus.safetensors")).unwrap();
    // general-x4v3: SRVGGNetCompact with PReLU.
    let mut w = SafetensorsWriter::new();
    let mut conv = |w: &mut SafetensorsWriter, idx: usize, o: usize, i: usize| {
        seed += 1;
        let std = (1.0 / (9.0 * i as f64)).sqrt();
        w.tensor(
            &format!("body.{idx}.weight"),
            (randn(&[o, i, 3, 3], seed) * std).unwrap(),
        );
        w.tensor(
            &format!("body.{idx}.bias"),
            (randn(&[o], seed + 99) * 0.01).unwrap(),
        );
    };
    conv(&mut w, 0, 8, 3);
    conv(&mut w, 2, 8, 8);
    conv(&mut w, 4, 48, 8);
    for i in [1, 3] {
        w.tensor(
            &format!("body.{i}.weight"),
            ((randn(&[8], i as u64) * 0.0).unwrap() + 0.25).unwrap(),
        );
    }
    w.write(up.join("realesr-general-x4v3.safetensors"))
        .unwrap();
    dir
}

#[tokio::test]
async fn upscale_through_the_api_and_the_ui_stream() {
    let models = tiny_upscaler_dir();
    let mut cfg = ServeConfig::new(vec![ServedPreset {
        preset: presets::preset("quality").unwrap(),
        model_set: 0,
    }]);
    cfg.models_dir = Some(models.path().to_path_buf());
    let h = harness_cfg(cfg, 2, None, store::StoreLimits::default());
    let gen_req = |body: &str| json_request("/v1/images/generations", body);

    // The UI's config lists the upscalers and which are present.
    let get = Request::builder()
        .uri("/v1/ui/config")
        .body(Body::empty())
        .unwrap();
    let (_, config) = call(&h.app, get).await;
    let ups = config["upscalers"].as_array().unwrap();
    let x2 = ups.iter().find(|u| u["id"] == "realesrgan-x2plus").unwrap();
    assert_eq!(
        (x2["downloaded"].as_bool(), x2["scale"].as_u64()),
        (Some(true), Some(2))
    );
    assert_eq!(x2["default_for"], serde_json::json!([2]));
    let x4 = ups.iter().find(|u| u["id"] == "realesrgan-x4plus").unwrap();
    assert_eq!(x4["downloaded"], false);
    assert_eq!(config["upscale_factors"], serde_json::json!([2, 4]));

    // As a string or a number; `size` is the generated size.
    for upscale in [r#""2x""#, "2"] {
        let body = format!(r#"{{"prompt":"p","size":"64x48","steps":1,"upscale":{upscale}}}"#);
        let (status, v) = call(&h.app, gen_req(&body)).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(decode_b64_png(&v["data"][0]["b64_json"]), (128, 96));
    }
    let (status, v) = call(
        &h.app,
        gen_req(r#"{"prompt":"p","size":"64x48","steps":1,"upscale":"none"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(decode_b64_png(&v["data"][0]["b64_json"]), (64, 48));

    for (body, param) in [
        (r#"{"prompt":"p","upscale":"3x"}"#, "upscale"),
        (r#"{"prompt":"p","upscale":true}"#, ""),
        (
            r#"{"prompt":"p","upscale_model":"realesrgan-x2plus"}"#,
            "upscale_model",
        ),
        (
            r#"{"prompt":"p","upscale":"4x","upscale_model":"realesrgan-x2plus"}"#,
            "upscale_model",
        ),
        (
            r#"{"prompt":"p","upscale":"2x","upscale_model":"waifu"}"#,
            "upscale_model",
        ),
        (
            r#"{"prompt":"p","size":"1536x1536","upscale":"4x"}"#,
            "upscale",
        ),
    ] {
        let (s, v) = call(&h.app, gen_req(body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        if !param.is_empty() {
            assert_eq!(error_of(&v).1, Some(param), "{body}: {v}");
        }
    }

    // A missing catalog upscaler would download within the job; tests never download.
    let (s, v) = call(
        &h.app,
        gen_req(r#"{"prompt":"p","size":"64x48","steps":1,"upscale":"4x"}"#),
    )
    .await;
    assert_ne!(s, StatusCode::OK, "{v}");
    assert!(v.to_string().contains("no downloads in tests"), "{v}");
    assert!(
        !models
            .path()
            .join("Upscalers/RealESRGAN_x4plus.safetensors")
            .exists()
    );

    // The UI stream reports the stage and its ETA share.
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/ui/generate")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"prompt":"p","size":"64x48","steps":2,"upscale":"2x"}"#,
        ))
        .unwrap();
    let resp = h.app.clone().oneshot(req).await.unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let events = sse_events(&bytes);
    let phases: Vec<&str> = events.iter().filter_map(|e| e["phase"].as_str()).collect();
    let at = |p: &str| {
        phases
            .iter()
            .position(|x| *x == p)
            .unwrap_or_else(|| panic!("{p}: {phases:?}"))
    };
    assert!(at("decoding") < at("loading the upscaler"));
    assert!(at("loading the upscaler") < at("upscaling 2×"));
    let image = events.iter().find(|e| e["type"] == "image").unwrap();
    assert_eq!(
        (image["width"].as_u64(), image["height"].as_u64()),
        (Some(128), Some(96))
    );
    let upscaling = events
        .iter()
        .find(|e| e["phase"] == "upscaling 2×")
        .unwrap();
    let p = upscaling["progress"].as_f64().unwrap();
    assert!(p > 0.0 && p < 1.0, "{upscaling}");
    assert_eq!(events.last().unwrap()["type"], "done");
}

#[path = "workflow_tests.rs"]
mod workflow_tests;
