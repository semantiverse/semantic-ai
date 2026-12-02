//! The workflow endpoints (WORKFLOW_GRAPH_PLAN.md §10 "Server") over the mock pipelines, with
//! a models directory of header-only files.

use std::path::Path;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};

use super::*;

/// A models directory with a Krea 2 GGUF header, a GGUF text encoder and a VAE file.
fn models_dir() -> tempfile_dir::Dir {
    use semantic_image_local::test_util::{GgufWriter, SafetensorsWriter, randn};
    let dir = tempfile_dir::Dir::new();
    let p = dir.path();
    for sub in ["DiffusionModels", "TextEncoders", "VAE", "Workflows"] {
        std::fs::create_dir_all(p.join(sub)).unwrap();
    }
    let mut w = GgufWriter::new();
    for name in [
        "txtfusion.projector.weight",
        "first.weight",
        "blocks.0.attn.wq.weight",
        "tproj.1.weight",
    ] {
        w.tensor(
            &format!("model.diffusion_model.{name}"),
            &randn(&[2, 32], 0),
            semantic_image_local::convert::GgmlDType::F32,
        )
        .unwrap();
    }
    w.write(p.join("DiffusionModels/dit.gguf")).unwrap();
    let mut te = GgufWriter::new();
    te.tensor(
        "x",
        &randn(&[2, 32], 1),
        semantic_image_local::convert::GgmlDType::F32,
    )
    .unwrap();
    te.write(p.join("TextEncoders/te.gguf")).unwrap();
    let mut vae = SafetensorsWriter::new();
    vae.tensor("decoder.conv1.weight", randn(&[2, 2], 2));
    vae.write(p.join("VAE/vae.safetensors")).unwrap();
    dir
}

/// A tiny txt2img workflow on the models of [`models_dir`].
fn workflow() -> Value {
    json!({
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "dit.gguf"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "te.gguf", "type": "krea2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "a fox"}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "4": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 64, "height": 48, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": 1, "steps": 2, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["5", 0], "negative": ["6", 0],
            "latent_image": ["4", 0], "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}}
    })
}

/// The workflow as img2img from `LoadImage("photo.png")`.
fn img2img() -> Value {
    let mut w = workflow();
    w["10"] = json!({"class_type": "LoadImage", "inputs": {"image": "photo.png"}});
    w["11"] = json!({"class_type": "SIFitCover", "inputs": {"image": ["10", 0], "width": 64, "height": 48}});
    w["12"] = json!({"class_type": "VAEEncode", "inputs": {"pixels": ["11", 0], "vae": ["3", 0]}});
    w["7"]["inputs"]["latent_image"] = json!(["12", 0]);
    w["7"]["inputs"]["denoise"] = json!(0.5);
    w
}

fn harness_dir(dir: &Path, mode: workflows::WorkflowsMode) -> Harness {
    let mut cfg = ServeConfig::new(vec![ServedPreset {
        preset: presets::preset("quality").unwrap(),
        model_set: 0,
    }]);
    cfg.models_dir = Some(dir.to_path_buf());
    cfg.workflows = mode;
    cfg.workflow_presets = crate::workflow::discover(Some(dir));
    harness_cfg(cfg, 4, None, store::StoreLimits::default())
}

fn multipart_to(path: &str, fields: &[(&str, &str)], files: &[(&str, Vec<u8>)]) -> Request<Body> {
    let mut r = multipart(fields, files);
    *r.uri_mut() = path.parse().unwrap();
    r
}

async fn raw(app: &Router, req: Request<Body>) -> (StatusCode, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, bytes.to_vec())
}

#[tokio::test]
async fn nodes_validate_and_exports() {
    let dir = models_dir();
    let h = harness_dir(dir.path(), workflows::WorkflowsMode::On);
    let get = |uri: &str| Request::builder().uri(uri).body(Body::empty()).unwrap();
    let (status, v) = call(&h.app, get("/v1/workflows/nodes")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        v["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["class"] == "KSampler")
    );

    let (status, v) = call(
        &h.app,
        json_request("/v1/workflows/validate", &workflow().to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["ok"], true);
    assert!(v["summary"].as_str().unwrap().contains("txt2img 64x48"));
    assert!(v["plan_outline"].as_array().unwrap().len() > 4);
    // A missing file: still a valid workflow, with the file listed.
    let mut w = workflow();
    w["1"]["inputs"]["unet_name"] = json!("absent.gguf");
    let (status, v) = call(
        &h.app,
        json_request("/v1/workflows/validate", &w.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["ok"], false);
    assert!(
        v["missing_files"][0]
            .as_str()
            .unwrap()
            .contains("absent.gguf")
    );
    // UI format and unsupported nodes: 422 with the diagnostics.
    let ui = json!({"nodes": [], "links": []});
    let (status, v) = call(
        &h.app,
        json_request("/v1/workflows/validate", &ui.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(v["errors"][0]["code"], "UiFormat");
    let mut w = workflow();
    w["7"]["class_type"] = json!("SamplerCustomAdvanced");
    let (status, v) = call(
        &h.app,
        json_request("/v1/workflows/validate", &w.to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        v["errors"][0]["hint"]
            .as_str()
            .unwrap()
            .contains("KSampler")
    );

    // Preset exports are portable ComfyUI workflows.
    let (status, v) = call(&h.app, get("/v1/presets/quality/workflow")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["7"]["class_type"], "KSampler");
    assert!(!v.to_string().contains('/'), "file names only: {v}");
}

#[tokio::test]
async fn run_endpoint_images_errors_and_stream() {
    let dir = models_dir();
    let h = harness_dir(dir.path(), workflows::WorkflowsMode::On);
    let wf = workflow().to_string();
    let (status, v) = call(
        &h.app,
        multipart_to(
            "/v1/workflows/run",
            &[("workflow", &wf), ("prompt", "a cat"), ("n", "2")],
            &[],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["data"].as_array().unwrap().len(), 2);
    assert_eq!(decode_b64_png(&v["data"][0]["b64_json"]), (64, 48));
    assert_eq!(v["model"], "workflow");

    // img2img: the image part is named by LoadImage.image.
    let i2i = img2img().to_string();
    let (status, v) = call(
        &h.app,
        multipart_to("/v1/workflows/run", &[("workflow", &i2i)], &[]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error_of(&v).2, Some("MissingImage"));
    let (status, v) = call(
        &h.app,
        multipart_to(
            "/v1/workflows/run",
            &[("workflow", &i2i)],
            &[("photo.png", reference_png(80, 60, 90))],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");

    // Path traversal and absolute paths never resolve.
    for bad in ["../dit.gguf", "/etc/passwd"] {
        let mut w = workflow();
        w["1"]["inputs"]["unet_name"] = json!(bad);
        let (status, v) = call(
            &h.app,
            multipart_to("/v1/workflows/run", &[("workflow", &w.to_string())], &[]),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad}");
        assert_eq!(error_of(&v).2, Some("MissingFile"));
    }

    // The progress stream ends with the image and done.
    let (status, body) = raw(
        &h.app,
        multipart_to(
            "/v1/workflows/run",
            &[("workflow", &wf), ("stream", "true")],
            &[],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = sse_events(&body);
    assert!(events.iter().any(|e| e["type"] == "image"));
    assert_eq!(events.last().unwrap()["type"], "done");
    assert!(events.iter().any(|e| e["eta_s"].is_number()));
}

#[tokio::test]
async fn workflow_presets_and_modes() {
    let dir = models_dir();
    std::fs::write(
        dir.path().join("Workflows/My Fox.json"),
        workflow().to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("Workflows/My Fox.toml"),
        "name = \"Fox\"\nexample_prompt = \"a fox\"\n[bind]\nprompt = \"5.text\"\n",
    )
    .unwrap();
    let h = harness_dir(dir.path(), workflows::WorkflowsMode::On);
    let (_, v) = call(
        &h.app,
        Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    let wf = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "wf-my-fox")
        .cloned()
        .expect("the workflow preset is listed");
    assert_eq!(wf["name"], "Fox");
    let (status, v) = call(
        &h.app,
        json_request(
            "/v1/images/generations",
            r#"{"model": "wf-my-fox", "prompt": "a red fox", "size": "96x64"}"#,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(decode_b64_png(&v["data"][0]["b64_json"]), (96, 64));
    assert_eq!(v["model"], "wf-my-fox");

    // Model sets are interned: the same files give the same pipeline slot.
    let paths = |dit: &str| semantic_image_local::ModelPaths {
        dit: dit.into(),
        text_encoder: "te".into(),
        tokenizer: None,
        t5_tokenizer: None,
        loras: vec![],
        vae: "vae".into(),
        reference: None,
    };
    let reg = registry::Registry::new(vec![]);
    assert_eq!(reg.intern(paths("a")), reg.intern(paths("a")));
    assert_ne!(reg.intern(paths("a")), reg.intern(paths("b")));

    // --workflows off / validate-only.
    let off = harness_dir(dir.path(), workflows::WorkflowsMode::Off);
    let (status, _) = call(
        &off.app,
        json_request("/v1/workflows/validate", &workflow().to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let only = harness_dir(dir.path(), workflows::WorkflowsMode::ValidateOnly);
    let (status, _) = call(
        &only.app,
        json_request("/v1/workflows/validate", &workflow().to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        &only.app,
        multipart_to(
            "/v1/workflows/run",
            &[("workflow", &workflow().to_string())],
            &[],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

/// A temporary directory removed on drop (tests only).
mod tempfile_dir {
    pub struct Dir(std::path::PathBuf);

    impl Dir {
        pub fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "si-wf-test-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }

        pub fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}
