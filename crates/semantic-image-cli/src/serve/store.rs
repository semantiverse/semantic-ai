//! The in-memory store behind `response_format=url`: the server never writes generated images
//! (or anything else) to disk.
//!
//! Images get random 128-bit ids, expire after a TTL, and the least recently used ones are
//! evicted when the store exceeds its size cap.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axum::body::Bytes;

/// Limits of an [`ImageStore`].
#[derive(Debug, Clone, Copy)]
pub struct StoreLimits {
    /// How long an image can be fetched after it was generated.
    pub ttl: Duration,
    /// The most PNG bytes kept; the least recently used images go first.
    pub max_bytes: usize,
}

impl Default for StoreLimits {
    fn default() -> Self {
        Self {
            ttl: Duration::from_secs(3600),
            max_bytes: 256 << 20,
        }
    }
}

struct Entry {
    png: Bytes,
    created: Instant,
    last_used: Instant,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Entry>,
    bytes: usize,
}

/// A bounded, expiring map of PNG images by id.
pub struct ImageStore {
    limits: StoreLimits,
    inner: Mutex<Inner>,
}

impl ImageStore {
    pub fn new(limits: StoreLimits) -> Self {
        Self {
            limits,
            inner: Mutex::default(),
        }
    }

    /// Stores a PNG and returns its new id (32 hex digits).
    pub fn insert(&self, png: Bytes) -> String {
        self.insert_at(png, Instant::now())
    }

    fn insert_at(&self, png: Bytes, now: Instant) -> String {
        let id = random_id();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::expire(&mut inner, self.limits.ttl, now);
        inner.bytes += png.len();
        inner.entries.insert(
            id.clone(),
            Entry {
                png,
                created: now,
                last_used: now,
            },
        );
        // Evict the least recently used until the cap holds (an image larger than the cap
        // evicts everything else and stays alone).
        while inner.bytes > self.limits.max_bytes && inner.entries.len() > 1 {
            let oldest = inner
                .entries
                .iter()
                .filter(|(k, _)| **k != id)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
                .expect("more than one entry");
            let removed = inner.entries.remove(&oldest).expect("present");
            inner.bytes -= removed.png.len();
        }
        id
    }

    /// The PNG of an id, unless it expired or was evicted.
    pub fn get(&self, id: &str) -> Option<Bytes> {
        self.get_at(id, Instant::now())
    }

    fn get_at(&self, id: &str, now: Instant) -> Option<Bytes> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::expire(&mut inner, self.limits.ttl, now);
        let entry = inner.entries.get_mut(id)?;
        entry.last_used = now;
        Some(entry.png.clone())
    }

    /// `(images, bytes)` currently held.
    pub fn usage(&self) -> (usize, usize) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (inner.entries.len(), inner.bytes)
    }

    fn expire(inner: &mut Inner, ttl: Duration, now: Instant) {
        let mut freed = 0;
        inner.entries.retain(|_, e| {
            let keep = now.saturating_duration_since(e.created) < ttl;
            if !keep {
                freed += e.png.len();
            }
            keep
        });
        inner.bytes -= freed;
    }
}

/// 128 random bits as 32 hex digits.
fn random_id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the system random source failed");
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttl_and_lru() {
        let store = ImageStore::new(StoreLimits {
            ttl: Duration::from_secs(60),
            max_bytes: 30,
        });
        let t0 = Instant::now();
        let a = store.insert_at(Bytes::from(vec![1; 10]), t0);
        let b = store.insert_at(Bytes::from(vec![2; 10]), t0);
        assert_eq!(a.len(), 32);
        assert_ne!(a, b);
        // Using `a` makes `b` the least recently used.
        assert!(store.get_at(&a, t0 + Duration::from_secs(1)).is_some());
        let c = store.insert_at(Bytes::from(vec![3; 15]), t0 + Duration::from_secs(2));
        assert!(store.get_at(&b, t0 + Duration::from_secs(3)).is_none());
        assert!(store.get_at(&a, t0 + Duration::from_secs(3)).is_some());
        assert_eq!(store.usage(), (2, 25));
        // Expired after the TTL.
        assert!(store.get_at(&c, t0 + Duration::from_secs(61)).is_some());
        assert!(store.get_at(&a, t0 + Duration::from_secs(61)).is_none());
        assert!(store.get_at(&c, t0 + Duration::from_secs(63)).is_none());
        assert_eq!(store.usage(), (0, 0));
        assert!(store.get("nope").is_none());
    }
}
