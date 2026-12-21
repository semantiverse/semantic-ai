//! Reference views (REFERENCE_PLAN.md): `PrepareReferences` (CPU, at plan time, with the cache
//! probe), `ReferenceLatents` (VAE encoder, latent-cache misses) and `VisionEncode` (vision
//! tower, vision-cache misses).

use std::time::Instant;

use candle_core::Tensor;
use semantic_image_core::reference::{CropRect, SourceImage};

use super::super::{InputImage, RefViews, Value};
use crate::pipeline::{BoxEncoder, CancelToken, PipelineOptions, Progress};
use crate::reference::{self, Cached, ModelIds, ReferenceImage, ReferenceRecipe};
use crate::{BoxVisionEncoder, Error, RefCache, Result, VisionFeatures};

/// A view of an input value with an optional crop, sized by the recipe.
fn view(value: &Value, crop: Option<CropRect>, recipe: &ReferenceRecipe) -> Result<ReferenceImage> {
    let prep = &recipe.prep;
    match (value, crop) {
        // Prepared by the request parser with the ReID sizing.
        (Value::Input(InputImage::Reference(r)), None) if recipe.name == reference::REID.name => {
            Ok(r.clone())
        }
        (Value::Input(InputImage::Reference(_)), None) => Err(Error::invalid_input(format!(
            "the {} recipe needs the source image, not a prepared reference view",
            recipe.name
        ))),
        (Value::Input(InputImage::Reference(_)), Some(_)) => Err(Error::invalid_input(
            "a prepared reference view cannot be cropped again",
        )),
        (Value::Input(InputImage::Source(s)), crop) => {
            ReferenceImage::with_prep(s.clone(), crop, prep)
        }
        (Value::Input(InputImage::Rgb(i)) | Value::Image(i), crop) => {
            ReferenceImage::with_prep(SourceImage::from_rgb(i.clone()), crop, prep)
        }
        (other, _) => Err(Error::invalid_input(format!(
            "a reference view must be an image, got {}",
            other.kind()
        ))),
    }
}

/// Prepares the ordered views with the recipe and computes their cache keys.
pub fn prepare(
    inputs: &[&Value],
    crops: &[Option<CropRect>],
    recipe: &ReferenceRecipe,
    ids: &ModelIds,
) -> Result<RefViews> {
    let views = inputs
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let image = view(v, crops.get(i).copied().flatten(), recipe)?;
            reference::prepare(&image, recipe)
        })
        .collect::<Result<Vec<_>>>()?;
    let latent_keys: Vec<_> = views
        .iter()
        .map(|v| reference::latent_key(&v.digest, ids))
        .collect();
    let vision_keys = views
        .iter()
        .map(|v| reference::vision_key(&v.digest, ids))
        .collect();
    let kv_key = reference::kv_key(&latent_keys, ids);
    let n = views.len();
    Ok(RefViews {
        views,
        latent_keys,
        vision_keys,
        kv_key,
        latents: vec![None; n],
        vision: vec![None; n],
    })
}

/// The cache probe (plan §7.2): the K/V if cached, and the per-view latent and vision hits.
pub fn probe(views: &mut RefViews, cache: &RefCache) -> Option<crate::RefKv> {
    let kv = match cache.get(&views.kv_key) {
        Some(Cached::Kv(kv)) => Some(kv),
        _ => None,
    };
    if kv.is_none() {
        for (i, k) in views.latent_keys.iter().enumerate() {
            if let Some(Cached::Latent(t)) = cache.get(k) {
                views.latents[i] = Some(t);
            }
        }
    }
    for (i, k) in views.vision_keys.iter().enumerate() {
        if let Some(Cached::Vision(f)) = cache.get(k) {
            views.vision[i] = Some(f);
        }
    }
    kv
}

/// The views' latents, encoding the cache misses.
pub fn latents(
    encoder: &BoxEncoder,
    opts: &PipelineOptions,
    views: &RefViews,
    cache: &RefCache,
    progress: &mut dyn FnMut(Progress),
    cancel: &CancelToken,
) -> Result<Vec<Tensor>> {
    let mut cached = views.latents.clone();
    let missing: Vec<usize> = (0..cached.len()).filter(|&i| cached[i].is_none()).collect();
    if !missing.is_empty() {
        let pixels: Vec<Tensor> = missing
            .iter()
            .map(|&i| views.views[i].vae_pixels.clone())
            .collect();
        let encoded = super::image::encode_pixels(encoder, opts, &pixels, progress, cancel)?;
        for (&i, latent) in missing.iter().zip(encoded) {
            // Long-lived: out of the encoder's pooled scratch buffers (`memory::compact`).
            let latent = crate::memory::compact(&latent)?;
            cache.insert(views.latent_keys[i], Cached::Latent(latent.clone()));
            cached[i] = Some(latent);
        }
    }
    Ok(cached.into_iter().map(|t| t.expect("filled")).collect())
}

/// The views' vision features, running the tower on the cache misses.
pub fn vision(
    tower: &BoxVisionEncoder,
    views: &RefViews,
    cache: &RefCache,
    progress: &mut dyn FnMut(Progress),
    cancel: &CancelToken,
) -> Result<Vec<VisionFeatures>> {
    let mut features = views.vision.clone();
    let missing: Vec<usize> = (0..features.len())
        .filter(|&i| features[i].is_none())
        .collect();
    progress(Progress::EncodingReferences {
        images: missing.len(),
    });
    let t = Instant::now();
    for &i in &missing {
        cancel.check()?;
        // Long-lived: out of the tower's pooled scratch buffers (`memory::compact`).
        let f = tower.encode(&views.views[i].vision)?.compact()?;
        cache.insert(views.vision_keys[i], Cached::Vision(f.clone()));
        features[i] = Some(f);
    }
    tracing::info!(
        "{} views through the vision tower in {:.1?}",
        missing.len(),
        t.elapsed()
    );
    Ok(features.into_iter().map(|f| f.expect("filled")).collect())
}
