//! Reference images for character consistency (`REFERENCE_PLAN.md`, work package D): the
//! recipe a model set supports, the per-view preparation, the component interfaces the
//! pipeline drives (vision tower, reference K/V), and the in-memory cache of per-view vision
//! features, reference latents and the ordered-set reference K/V.
//!
//! Stage order of a reference request (16 GB, one heavy model at a time):
//! VAE encode of the views (cache misses only) → release → vision tower (misses) → release →
//! text encoder with the image spans → release → denoiser with the ReID adapter, reference
//! K/V prefill (miss) and the steps → release → VAE decode.
//!
//! Nothing here touches the disk: the cache lives in memory only, bounded by bytes and age.

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use candle_core::Tensor;
use semantic_image_core::image_io::RgbImage;
pub use semantic_image_core::reference::{CropRect, VisionPixels};
use sha2::{Digest as _, Sha256};

use crate::Result;

/// The most reference images any recipe accepts.
pub const MAX_REFERENCES: usize = 3;

/// How a model set uses reference images (its capability, published per model × mode).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceRecipe {
    /// A stable name, part of every cache key (`reid-r32`).
    pub name: &'static str,
    /// The most views accepted.
    pub max_images: usize,
    /// The most views validated for identity (more are experimental).
    pub validated_images: usize,
    /// Whether the conditioning taps on image rows include the Qwen3-VL DeepStack additions
    /// (ComfyUI's intermediates) or not (transformers ≥ 5 `hidden_states`, what the adapter
    /// was trained on). See `te::Qwen3Model::forward_taps_multimodal`.
    pub deepstack_in_taps: bool,
    /// An inpainting recipe: the request's init image with its masked area painted black is
    /// the one view (no reference images of its own), then the result is composited.
    pub inpaint: bool,
    /// How a view is sized for the VAE and vision branches.
    pub prep: semantic_image_core::reference::RefRecipe,
}

/// ReID r32 (`yijunwang2/krea2-reid`): 384² area per view for both branches, the Krea
/// description template with numbered picture markers, isolated reference K/V at t = 0.
pub const REID: ReferenceRecipe = ReferenceRecipe {
    name: "reid-r32",
    max_images: MAX_REFERENCES,
    validated_images: 1,
    // ReID was trained with ai-toolkit 0.10.22 (transformers 5.5.3), stacking `hidden_states`.
    deepstack_in_taps: false,
    inpaint: false,
    prep: semantic_image_core::reference::RefRecipe {
        total_pixels: 0.140625 * 1024.0 * 1024.0,
        downscale_only: false,
        snap: 16,
        vision_max_pixels: 384.0 * 384.0,
        vision_factor: 32,
        vision_patch: 16,
        vision_mean: [0.5; 3],
        vision_std: [0.5; 3],
    },
};

/// Inpaint edit (`Cierpliwy/krea2-inpaint-edit`): one view, the image with the area to
/// repaint filled black, at the target's own size (the VAE branch only downscales, above 4 MP
/// as the model card's patched Ostris node allows references above 1 MP; vision 384²),
/// isolated reference K/V at t = 0 (trained with ai-toolkit's `kv_cache`).
pub const INPAINT_EDIT: ReferenceRecipe = ReferenceRecipe {
    name: "inpaint-edit",
    max_images: 1,
    validated_images: 1,
    deepstack_in_taps: false,
    inpaint: true,
    prep: semantic_image_core::reference::RefRecipe {
        total_pixels: 2048.0 * 2048.0,
        downscale_only: true,
        snap: 16,
        vision_max_pixels: 384.0 * 384.0,
        vision_factor: 32,
        vision_patch: 16,
        vision_mean: [0.5; 3],
        vision_std: [0.5; 3],
    },
};

/// The recipes by name.
pub const RECIPES: [ReferenceRecipe; 2] = [REID, INPAINT_EDIT];

/// A recipe by its name.
pub fn recipe_by_name(name: &str) -> Option<ReferenceRecipe> {
    RECIPES.into_iter().find(|r| r.name == name)
}

/// A SHA-256 digest, used as a cache key.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Digest(pub [u8; 32]);

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in &self.0[..6] {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl Digest {
    /// The digest of `parts`, each length-prefixed (so concatenations cannot collide).
    pub fn of(parts: &[&[u8]]) -> Self {
        let mut h = Sha256::new();
        for p in parts {
            h.update((p.len() as u64).to_le_bytes());
            h.update(p);
        }
        Self(h.finalize().into())
    }
}

/// One view, prepared for both branches.
#[derive(Debug, Clone)]
pub struct PreparedReference {
    /// The prepared pixels and recipe (identical uploads hit the cache).
    pub digest: Digest,
    /// `[1, 3, H, W]` f32 in `[0, 1]` on the CPU, ~384² area, sides multiples of 16.
    pub vae_pixels: Tensor,
    /// The vision branch's normalized pixels and patch grid.
    pub vision: VisionPixels,
}

/// A reference view, prepared when it is created: the optional crop applied and scaled to
/// the recipe's size (work package C). Only the prepared pixels are kept (~3.5 MB per view),
/// never the source, so queued requests stay small. Cheap to clone.
#[derive(Debug, Clone)]
pub struct ReferenceImage {
    view: std::sync::Arc<semantic_image_core::reference::PreparedView>,
}

impl PartialEq for ReferenceImage {
    fn eq(&self, other: &Self) -> bool {
        self.view.digest == other.view.digest
    }
}

impl ReferenceImage {
    /// Prepares `source` (decoded, oriented RGB) with an optional crop in its pixels. Fails on
    /// a crop outside the image, a side below 64 px or an aspect ratio beyond 4:1.
    pub fn new(
        source: semantic_image_core::reference::SourceImage,
        crop: Option<CropRect>,
    ) -> Result<Self> {
        Self::with_prep(source, crop, &REID.prep)
    }

    /// [`Self::new`] with a recipe's sizing.
    pub fn with_prep(
        source: semantic_image_core::reference::SourceImage,
        crop: Option<CropRect>,
        prep: &semantic_image_core::reference::RefRecipe,
    ) -> Result<Self> {
        use semantic_image_core::reference::{RefLimits, prepare_view};
        let limits = RefLimits {
            max_pixels: u64::MAX,
            max_side: u32::MAX,
            ..Default::default()
        };
        let view = prepare_view(&source, crop, prep, &limits)?;
        Ok(Self {
            view: std::sync::Arc::new(view),
        })
    }

    /// [`Self::new`] of RGB pixels without a crop.
    pub fn from_rgb(image: RgbImage) -> Result<Self> {
        Self::new(
            semantic_image_core::reference::SourceImage::from_rgb(image),
            None,
        )
    }

    pub fn view(&self) -> &semantic_image_core::reference::PreparedView {
        &self.view
    }

    /// The prepared (VAE branch) size.
    pub fn size(&self) -> (u32, u32) {
        (self.view.vae.width, self.view.vae.height)
    }
}

/// The tensors of a prepared view for both branches.
pub fn prepare(view: &ReferenceImage, recipe: &ReferenceRecipe) -> Result<PreparedReference> {
    let v = view.view();
    let (w, h) = (v.vae.width as usize, v.vae.height as usize);
    let vae_pixels = Tensor::from_vec(v.vae.data.clone(), (1, 3, h, w), &candle_core::Device::Cpu)?;
    Ok(PreparedReference {
        digest: Digest::of(&[b"reference-view", recipe.name.as_bytes(), &v.digest]),
        vae_pixels,
        vision: v.vision.clone(),
    })
}

/// The vision tower's output for one view (work package B).
#[derive(Debug, Clone)]
pub struct VisionFeatures {
    /// The main merger output, `[n, 2560]`, replacing the view's `n` image-pad embeddings.
    pub embeds: Tensor,
    /// The deepstack merger outputs (three), each `[n, 2560]`, added after text decoder
    /// blocks 0, 1, 2.
    pub deepstack: Vec<Tensor>,
    /// The merged grid `(height, width)`; `height * width == n`.
    pub grid: (usize, usize),
}

impl VisionFeatures {
    pub fn bytes(&self) -> usize {
        tensor_bytes(&self.embeds) + self.deepstack.iter().map(tensor_bytes).sum::<usize>()
    }

    /// Device bytes the tensors keep alive ([`crate::memory::held_bytes`]).
    pub fn held_bytes(&self) -> usize {
        use crate::memory::held_bytes;
        held_bytes(&self.embeds) + self.deepstack.iter().map(held_bytes).sum::<usize>()
    }

    /// The same features in storage of exactly their size ([`crate::memory::compact`]), for
    /// the cache.
    pub fn compact(&self) -> Result<Self> {
        use crate::memory::compact;
        Ok(Self {
            embeds: compact(&self.embeds)?,
            deepstack: self
                .deepstack
                .iter()
                .map(compact)
                .collect::<candle_core::Result<_>>()?,
            grid: self.grid,
        })
    }

    pub fn to_device(&self, device: &candle_core::Device) -> Result<Self> {
        Ok(Self {
            embeds: self.embeds.to_device(device)?,
            deepstack: self
                .deepstack
                .iter()
                .map(|t| t.to_device(device))
                .collect::<candle_core::Result<_>>()?,
            grid: self.grid,
        })
    }
}

/// The Qwen3-VL vision tower (work package B).
pub trait VisionEncoder {
    /// Encodes one prepared view (normalized pixels with an even 16-px patch grid).
    fn encode(&self, view: &VisionPixels) -> Result<VisionFeatures>;
}

pub type BoxVisionEncoder = Box<dyn VisionEncoder + Send>;

/// The reference K/V of an ordered set of views, prefilled by the denoiser (work package A).
/// Opaque to the pipeline; the denoiser stores its own type and downcasts it back. Cheap to
/// clone (shared).
#[derive(Clone)]
pub struct RefKv {
    value: Arc<dyn Any + Send + Sync>,
    bytes: usize,
}

impl fmt::Debug for RefKv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RefKv").field("bytes", &self.bytes).finish()
    }
}

impl RefKv {
    /// Wraps the denoiser's K/V; `bytes` is the device memory it keeps alive (for the cache
    /// budget; see [`crate::memory::held_bytes`]).
    pub fn new<T: Any + Send + Sync>(value: T, bytes: usize) -> Self {
        Self {
            value: Arc::new(value),
            bytes,
        }
    }

    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.value.downcast_ref()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Identifies the weights each cached value depends on (file fingerprints and settings).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelIds {
    /// The VAE file and the latent normalization.
    pub vae: String,
    /// The vision projector file and its dtype.
    pub vision: String,
    /// The diffusion model, the adapter and its strength, dtype and attention mode.
    pub denoiser: String,
}

/// The cache keys of one view.
pub fn latent_key(view: &Digest, ids: &ModelIds) -> Digest {
    Digest::of(&[b"latent", &view.0, ids.vae.as_bytes()])
}

pub fn vision_key(view: &Digest, ids: &ModelIds) -> Digest {
    Digest::of(&[b"vision", &view.0, ids.vision.as_bytes()])
}

/// The key of the ordered set's K/V: order matters (moving a view changes deeper K/V).
pub fn kv_key(latent_keys: &[Digest], ids: &ModelIds) -> Digest {
    let mut parts: Vec<&[u8]> = vec![b"ref-kv", ids.denoiser.as_bytes()];
    parts.extend(latent_keys.iter().map(|k| &k.0[..]));
    Digest::of(&parts)
}

/// A cached value.
#[derive(Debug, Clone)]
pub enum Cached {
    Latent(Tensor),
    Vision(VisionFeatures),
    Kv(RefKv),
}

impl Cached {
    /// The device memory the value keeps alive, what the budget counts: the backing buffers,
    /// not just the tensors' own bytes. Producers compact values before inserting them
    /// ([`crate::memory::compact`]), so the two agree.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Latent(t) => crate::memory::held_bytes(t),
            Self::Vision(v) => v.held_bytes(),
            Self::Kv(kv) => kv.bytes(),
        }
    }
}

/// Default budget of [`RefCache`]: 512 MiB.
pub const DEFAULT_CACHE_BYTES: usize = 512 << 20;
/// Default lifetime of a [`RefCache`] entry since its last use.
pub const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(30 * 60);

/// An in-memory LRU of reference conditioning keyed by content and model digests, bounded by
/// bytes and an idle TTL. Never persisted. Values in use by a job stay alive through their
/// own handles even if evicted, so eviction never disturbs a running job.
pub struct RefCache {
    budget: usize,
    ttl: Duration,
    inner: Mutex<CacheInner>,
}

#[derive(Default)]
struct CacheInner {
    entries: HashMap<Digest, CacheEntry>,
    bytes: usize,
    hits: u64,
    misses: u64,
}

struct CacheEntry {
    value: Cached,
    bytes: usize,
    used: Instant,
}

/// Cache counters, for `/health`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub entries: usize,
    pub bytes: usize,
    pub budget: usize,
    pub hits: u64,
    pub misses: u64,
}

impl fmt::Debug for RefCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RefCache")
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for RefCache {
    fn default() -> Self {
        Self::new(DEFAULT_CACHE_BYTES, DEFAULT_CACHE_TTL)
    }
}

impl RefCache {
    /// A cache of at most `budget` bytes whose entries expire `ttl` after their last use. A
    /// budget of 0 disables caching.
    pub fn new(budget: usize, ttl: Duration) -> Self {
        Self {
            budget,
            ttl,
            inner: Mutex::default(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, CacheInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn get(&self, key: &Digest) -> Option<Cached> {
        let mut inner = self.lock();
        let now = Instant::now();
        self.expire(&mut inner, now);
        match inner.entries.get_mut(key) {
            Some(e) => {
                e.used = now;
                let value = e.value.clone();
                inner.hits += 1;
                Some(value)
            }
            None => {
                inner.misses += 1;
                None
            }
        }
    }

    /// Stores `value` under `key`, evicting the least recently used entries to fit. A value
    /// larger than the whole budget is not stored.
    pub fn insert(&self, key: Digest, value: Cached) {
        let bytes = value.bytes();
        let mut inner = self.lock();
        let now = Instant::now();
        if let Some(old) = inner.entries.remove(&key) {
            inner.bytes -= old.bytes;
        }
        self.expire(&mut inner, now);
        if bytes > self.budget {
            return;
        }
        while inner.bytes + bytes > self.budget {
            let Some(oldest) = inner
                .entries
                .iter()
                .min_by_key(|(_, e)| e.used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            let e = inner.entries.remove(&oldest).expect("present");
            inner.bytes -= e.bytes;
        }
        inner.bytes += bytes;
        inner.entries.insert(
            key,
            CacheEntry {
                value,
                bytes,
                used: now,
            },
        );
    }

    fn expire(&self, inner: &mut CacheInner, now: Instant) {
        let ttl = self.ttl;
        let mut freed = 0;
        inner.entries.retain(|_, e| {
            let keep = now.duration_since(e.used) < ttl;
            if !keep {
                freed += e.bytes;
            }
            keep
        });
        inner.bytes -= freed;
    }

    /// Drops everything.
    pub fn clear(&self) {
        let mut inner = self.lock();
        inner.entries.clear();
        inner.bytes = 0;
    }

    pub fn stats(&self) -> CacheStats {
        let mut inner = self.lock();
        self.expire(&mut inner, Instant::now());
        CacheStats {
            entries: inner.entries.len(),
            bytes: inner.bytes,
            budget: self.budget,
            hits: inner.hits,
            misses: inner.misses,
        }
    }
}

pub fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count() * t.dtype().size_in_bytes()
}

/// A model file's identity for cache keys: the SHA-256 of its content, computed once per
/// process for each (path, size, modification time) and remembered (~4 s for an 8 GB file).
/// A missing file is identified by its path only.
pub fn file_id(path: &std::path::Path) -> String {
    use std::io::Read;
    type Memo = HashMap<(std::path::PathBuf, u64, u128), String>;
    static MEMO: Mutex<Option<Memo>> = Mutex::new(None);
    let Ok(meta) = std::fs::metadata(path) else {
        return format!("missing:{}", path.display());
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let key = (path.to_path_buf(), meta.len(), mtime);
    if let Some(id) = MEMO
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .get(&key)
    {
        return id.clone();
    }
    let t = Instant::now();
    let digest = std::fs::File::open(path).and_then(|mut f| {
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 8 << 20];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Ok(h.finalize())
    });
    let id = match digest {
        Ok(d) => d.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        Err(_) => format!("unreadable:{}:{}:{mtime}", path.display(), meta.len()),
    };
    tracing::info!("hashed {} in {:.1?}", path.display(), t.elapsed());
    MEMO.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .insert(key, id.clone());
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    fn latent(n: usize) -> Cached {
        Cached::Latent(Tensor::zeros(n, DType::F32, &Device::Cpu).unwrap())
    }

    fn key(i: u8) -> Digest {
        Digest::of(&[&[i]])
    }

    #[test]
    fn cache_evicts_least_recently_used_within_budget() {
        let cache = RefCache::new(1000, Duration::from_secs(60));
        cache.insert(key(1), latent(100)); // 400 B
        cache.insert(key(2), latent(100));
        assert!(cache.get(&key(1)).is_some()); // 1 is now newer than 2
        cache.insert(key(3), latent(100)); // 1200 > 1000: evicts 2
        assert!(cache.get(&key(2)).is_none());
        assert!(cache.get(&key(1)).is_some());
        assert!(cache.get(&key(3)).is_some());
        let s = cache.stats();
        assert_eq!((s.entries, s.bytes), (2, 800));
        // Larger than the budget: not stored, nothing evicted.
        cache.insert(key(4), latent(300));
        assert_eq!(cache.stats().entries, 2);
        // Re-inserting replaces without double counting.
        cache.insert(key(1), latent(50));
        assert_eq!(cache.stats().bytes, 600);
    }

    /// The budget counts the storage a value holds: a view into a larger tensor holds its
    /// parent until compacted.
    #[test]
    fn cache_counts_held_bytes() {
        let parent = Tensor::arange(0f32, 100., &Device::Cpu).unwrap();
        let view = parent.narrow(0, 10, 10).unwrap();
        drop(parent);
        assert_eq!(Cached::Latent(view.clone()).bytes(), 400);
        let compact = crate::memory::compact(&view).unwrap();
        assert_eq!(Cached::Latent(compact.clone()).bytes(), 40);
        assert_eq!(
            compact.to_vec1::<f32>().unwrap(),
            view.to_vec1::<f32>().unwrap()
        );
        let cache = RefCache::new(1000, Duration::from_secs(60));
        cache.insert(key(1), Cached::Latent(compact));
        assert_eq!(cache.stats().bytes, 40);
    }

    #[test]
    fn cache_entries_expire() {
        let cache = RefCache::new(1000, Duration::from_millis(30));
        cache.insert(key(1), latent(10));
        std::thread::sleep(Duration::from_millis(50));
        assert!(cache.get(&key(1)).is_none());
        assert_eq!(cache.stats().bytes, 0);
        // A zero budget caches nothing.
        let off = RefCache::new(0, Duration::from_secs(60));
        off.insert(key(1), latent(1));
        assert!(off.get(&key(1)).is_none());
    }

    #[test]
    fn keys_depend_on_content_order_and_models() {
        let a = RgbImage::new(64, 64, vec![1; 64 * 64 * 3]).unwrap();
        let b = RgbImage::new(64, 64, vec![2; 64 * 64 * 3]).unwrap();
        let pa = prepare(&ReferenceImage::from_rgb(a.clone()).unwrap(), &REID).unwrap();
        let pb = prepare(&ReferenceImage::from_rgb(b.clone()).unwrap(), &REID).unwrap();
        assert_eq!(
            pa.digest,
            prepare(&ReferenceImage::from_rgb(a.clone()).unwrap(), &REID)
                .unwrap()
                .digest
        );
        // A crop is part of the view.
        let wide = RgbImage::new(128, 64, vec![1; 128 * 64 * 3]).unwrap();
        let source = semantic_image_core::reference::SourceImage::from_rgb(wide.clone());
        let full = ReferenceImage::from_rgb(wide).unwrap();
        let crop = |x| {
            Some(CropRect {
                x,
                y: 0,
                width: 64,
                height: 64,
            })
        };
        let cropped = ReferenceImage::new(source.clone(), crop(0)).unwrap();
        assert_ne!(full, cropped);
        assert_eq!(cropped.size(), (384, 384));
        assert!(ReferenceImage::new(source, crop(100)).is_err());
        assert_ne!(pa.digest, pb.digest);
        let ids = ModelIds::default();
        let (la, lb) = (latent_key(&pa.digest, &ids), latent_key(&pb.digest, &ids));
        assert_ne!(kv_key(&[la, lb], &ids), kv_key(&[lb, la], &ids));
        let other = ModelIds {
            denoiser: "other".into(),
            ..ids.clone()
        };
        assert_ne!(kv_key(&[la], &ids), kv_key(&[la], &other));
        assert_ne!(latent_key(&pa.digest, &ids), vision_key(&pa.digest, &ids));
    }

    #[test]
    fn preparation_keeps_aspect_and_multiples() {
        let image = RgbImage::new(600, 900, vec![128; 600 * 900 * 3]).unwrap();
        let p = prepare(&ReferenceImage::from_rgb(image).unwrap(), &REID).unwrap();
        let (_, _, h, w) = p.vae_pixels.dims4().unwrap();
        assert!(w % 16 == 0 && h % 16 == 0 && h > w, "{w}x{h}");
        assert!(((w * h) as f64 / (384.0 * 384.0) - 1.0).abs() < 0.1);
        let v = &p.vision;
        assert!(v.grid_w.is_multiple_of(2) && v.grid_h.is_multiple_of(2) && v.grid_h > v.grid_w);
    }
}
