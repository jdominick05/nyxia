//! Bounded, thread-safe, single-flight decompressed `.szvd` chunk cache.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::error::{VfsError, VfsResult};

/// Default per-reader byte budget for decompressed `.szvd` chunks (384 MiB).
pub const DEFAULT_CHUNK_CACHE_BYTES: usize = 384 * 1024 * 1024;

/// Upper bound accepted from `NYXIA_VFS_CHUNK_CACHE_MB` (4096 MiB).
pub const MAX_ENV_CHUNK_CACHE_MB: usize = 4096;

const CHUNK_CACHE_MB_ENV: &str = "NYXIA_VFS_CHUNK_CACHE_MB";
const FAST_READ_ENV: &str = "NYXIA_VFS_FAST_READ";
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Parse an optional `NYXIA_VFS_FAST_READ` value indicating whether cache-miss
/// reads on the live runtime `.szvd` mount may skip per-chunk BLAKE3 digest
/// re-verification.
///
/// Returns `true` only for ASCII case-insensitive `"1"`, `"true"`, `"yes"`, or
/// `"on"` (after trimming whitespace). All other values — including unset, empty,
/// `"0"`, and `"false"` — return `false` (strict verification enabled).
#[must_use]
pub fn parse_fast_read_env(value: Option<&OsStr>) -> bool {
    let Some(text) = value.and_then(OsStr::to_str) else {
        return false;
    };
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Return whether opt-in `.szvd` fast-read mode is requested via
/// `NYXIA_VFS_FAST_READ` (default `false`).
#[must_use]
pub fn default_fast_read() -> bool {
    parse_fast_read_env(std::env::var_os(FAST_READ_ENV).as_deref())
}

/// Parse an optional `NYXIA_VFS_CHUNK_CACHE_MB` value into a cache byte budget.
///
/// Leading and trailing whitespace is trimmed. `0` returns `Some(0)` (caching
/// disabled). Values above [`MAX_ENV_CHUNK_CACHE_MB`] are clamped before
/// converting to bytes so huge `u64` inputs cannot overflow. `None`, empty,
/// non-UTF-8, negative, malformed, or `u64`-overflowing inputs return `None`.
#[must_use]
pub fn parse_chunk_cache_bytes_env(value: Option<&OsStr>) -> Option<usize> {
    let text = value?.to_str()?.trim();
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mb = text.parse::<u64>().ok()?;
    let clamped_mb = mb.min(MAX_ENV_CHUNK_CACHE_MB as u64);
    let bytes = clamped_mb.checked_mul(BYTES_PER_MIB)?;
    usize::try_from(bytes).ok()
}

/// Return the default per-reader `.szvd` chunk cache budget in bytes.
///
/// Reads `NYXIA_VFS_CHUNK_CACHE_MB` on each call and falls back to
/// [`DEFAULT_CHUNK_CACHE_BYTES`] when unset, empty, or malformed.
#[must_use]
pub fn default_chunk_cache_bytes() -> usize {
    parse_chunk_cache_bytes_env(std::env::var_os(CHUNK_CACHE_MB_ENV).as_deref())
        .unwrap_or(DEFAULT_CHUNK_CACHE_BYTES)
}

/// Snapshot of [`SzvdReader`](crate::SzvdReader) decompressed chunk cache statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChunkCacheStats {
    /// Requests satisfied directly from the in-memory chunk cache.
    pub hits: u64,
    /// Requests that missed the in-memory chunk cache (equal to `loads + coalesced`).
    pub misses: u64,
    /// Misses that waited on another thread's in-flight load of the same chunk.
    pub coalesced: u64,
    /// Actual chunk loads executed after missing the cache (including failed loads).
    pub loads: u64,
    /// Actual Zstd chunk decompressions executed (`ChunkKind::Zstd` only).
    pub decompressions: u64,
    /// Cached chunks evicted due to the byte budget.
    pub evictions: u64,
    /// Current memory occupied by cached chunk payloads in bytes.
    pub bytes_used: usize,
    /// Configured maximum cache capacity in bytes (`0` means caching is disabled).
    pub max_bytes: usize,
    /// Number of chunks currently resident in the cache.
    pub cached_chunks: usize,
}

/// Cloneable representation of [`VfsError`] used to fan out a single-flight
/// failure to all waiting threads without changing the public error type.
#[derive(Debug, Clone)]
enum SharedError {
    NotFound(String),
    InvalidPath(String),
    KindMismatch {
        path: String,
        expected: &'static str,
    },
    InvalidHandle,
    InvalidFormat(String),
    IntegrityMismatch(String),
    Unsupported(&'static str),
    Cancelled,
    Io {
        kind: std::io::ErrorKind,
        message: String,
    },
}

impl SharedError {
    fn from_vfs_error(err: &VfsError) -> Self {
        match err {
            VfsError::NotFound(s) => Self::NotFound(s.clone()),
            VfsError::InvalidPath(s) => Self::InvalidPath(s.clone()),
            VfsError::KindMismatch { path, expected } => Self::KindMismatch {
                path: path.clone(),
                expected,
            },
            VfsError::InvalidHandle => Self::InvalidHandle,
            VfsError::InvalidFormat(s) => Self::InvalidFormat(s.clone()),
            VfsError::IntegrityMismatch(s) => Self::IntegrityMismatch(s.clone()),
            VfsError::Unsupported(s) => Self::Unsupported(s),
            VfsError::Cancelled => Self::Cancelled,
            VfsError::Io(e) => Self::Io {
                kind: e.kind(),
                message: e.to_string(),
            },
        }
    }

    fn panicked() -> Self {
        Self::InvalidFormat("chunk decompression panicked".into())
    }

    fn to_vfs_error(&self) -> VfsError {
        match self {
            Self::NotFound(s) => VfsError::NotFound(s.clone()),
            Self::InvalidPath(s) => VfsError::InvalidPath(s.clone()),
            Self::KindMismatch { path, expected } => VfsError::KindMismatch {
                path: path.clone(),
                expected,
            },
            Self::InvalidHandle => VfsError::InvalidHandle,
            Self::InvalidFormat(s) => VfsError::InvalidFormat(s.clone()),
            Self::IntegrityMismatch(s) => VfsError::IntegrityMismatch(s.clone()),
            Self::Unsupported(s) => VfsError::Unsupported(s),
            Self::Cancelled => VfsError::Cancelled,
            Self::Io { kind, message } => VfsError::Io(std::io::Error::new(*kind, message.clone())),
        }
    }
}

enum InFlightOutcome {
    Pending,
    Ready(Arc<[u8]>),
    Failed(SharedError),
}

struct InFlightSlot {
    outcome: Mutex<InFlightOutcome>,
    ready: Condvar,
}

impl InFlightSlot {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(InFlightOutcome::Pending),
            ready: Condvar::new(),
        }
    }

    fn resolve(&self, outcome: InFlightOutcome) {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        *guard = outcome;
        drop(guard);
        self.ready.notify_all();
    }

    fn wait(&self) -> VfsResult<Arc<[u8]>> {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match &*guard {
                InFlightOutcome::Pending => {
                    guard = self.ready.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                InFlightOutcome::Ready(data) => return Ok(Arc::clone(data)),
                InFlightOutcome::Failed(err) => return Err(err.to_vfs_error()),
            }
        }
    }
}

struct LruNode {
    data: Arc<[u8]>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Deterministic O(1) byte-budgeted LRU map keyed by chunk index.
///
/// `head` is the most recently used entry; `tail` is the least recently used.
struct LruMap {
    map: HashMap<usize, LruNode>,
    head: Option<usize>,
    tail: Option<usize>,
    bytes_used: usize,
    max_bytes: usize,
}

impl LruMap {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            head: None,
            tail: None,
            bytes_used: 0,
            max_bytes,
        }
    }

    fn get(&mut self, key: usize) -> Option<Arc<[u8]>> {
        let node = self.map.get(&key)?;
        let data = Arc::clone(&node.data);
        if self.head != Some(key) {
            let _ = self.unlink(key);
            self.push_front(key, Arc::clone(&data));
        }
        Some(data)
    }

    fn insert(&mut self, key: usize, data: Arc<[u8]>, evictions: &mut u64) {
        let len = data.len();
        if self.max_bytes == 0 || len > self.max_bytes {
            return;
        }
        if self.map.contains_key(&key) {
            let _ = self.unlink(key);
        }
        while self.bytes_used.saturating_add(len) > self.max_bytes {
            let Some(oldest) = self.tail else {
                break;
            };
            if self.unlink(oldest).is_some() {
                *evictions += 1;
            } else {
                break;
            }
        }
        self.push_front(key, data);
    }

    fn unlink(&mut self, key: usize) -> Option<LruNode> {
        let node = self.map.remove(&key)?;
        match node.prev {
            Some(prev) => {
                if let Some(p) = self.map.get_mut(&prev) {
                    p.next = node.next;
                }
            }
            None => {
                self.head = node.next;
            }
        }
        match node.next {
            Some(next) => {
                if let Some(n) = self.map.get_mut(&next) {
                    n.prev = node.prev;
                }
            }
            None => {
                self.tail = node.prev;
            }
        }
        self.bytes_used = self.bytes_used.saturating_sub(node.data.len());
        Some(node)
    }

    fn push_front(&mut self, key: usize, data: Arc<[u8]>) {
        let old_head = self.head;
        let len = data.len();
        let node = LruNode {
            data,
            prev: None,
            next: old_head,
        };
        if let Some(h) = old_head
            && let Some(hn) = self.map.get_mut(&h)
        {
            hn.prev = Some(key);
        } else {
            self.tail = Some(key);
        }
        self.head = Some(key);
        self.bytes_used = self.bytes_used.saturating_add(len);
        self.map.insert(key, node);
    }

    fn clear(&mut self) {
        self.map.clear();
        self.head = None;
        self.tail = None;
        self.bytes_used = 0;
    }
}

struct CacheInner {
    lru: LruMap,
    in_flight: HashMap<usize, Arc<InFlightSlot>>,
    hits: u64,
    misses: u64,
    coalesced: u64,
    loads: u64,
    decompressions: u64,
    evictions: u64,
}

enum Lookup {
    Hit(Arc<[u8]>),
    Wait(Arc<InFlightSlot>),
    Lead(Arc<InFlightSlot>),
}

/// Thread-safe byte-budgeted LRU cache with per-chunk single-flight coalescing.
///
/// Lock ordering invariant: `self.inner` and `InFlightSlot::outcome` are never
/// held simultaneously, preventing deadlocks while keeping chunk I/O and
/// decompression fully parallel across distinct chunk indices.
pub(crate) struct ChunkCache {
    max_bytes: usize,
    inner: Mutex<CacheInner>,
    // Used only when `max_bytes == 0` (bypass mode) to report accurate counts
    // without touching the cache mutex.
    disabled_misses: AtomicU64,
    disabled_loads: AtomicU64,
    disabled_decompressions: AtomicU64,
}

struct LeaderGuard<'a> {
    cache: &'a ChunkCache,
    chunk_idx: usize,
    slot: Arc<InFlightSlot>,
    finished: bool,
}

impl<'a> LeaderGuard<'a> {
    fn finish_ok(mut self, data: Arc<[u8]>) -> Arc<[u8]> {
        self.finished = true;
        {
            let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = &mut *inner;
            inner.in_flight.remove(&self.chunk_idx);
            inner
                .lru
                .insert(self.chunk_idx, Arc::clone(&data), &mut inner.evictions);
        }
        self.slot.resolve(InFlightOutcome::Ready(Arc::clone(&data)));
        data
    }

    fn finish_err(mut self, err: VfsError) -> VfsError {
        self.finished = true;
        let shared = SharedError::from_vfs_error(&err);
        {
            let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.in_flight.remove(&self.chunk_idx);
        }
        self.slot.resolve(InFlightOutcome::Failed(shared));
        err
    }
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Leader unwound with a panic: clean up in-flight entry without
            // caching anything and wake all waiters cleanly with an error.
            {
                let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.in_flight.remove(&self.chunk_idx);
            }
            self.slot
                .resolve(InFlightOutcome::Failed(SharedError::panicked()));
        }
    }
}

impl ChunkCache {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            inner: Mutex::new(CacheInner {
                lru: LruMap::new(max_bytes),
                in_flight: HashMap::new(),
                hits: 0,
                misses: 0,
                coalesced: 0,
                loads: 0,
                decompressions: 0,
                evictions: 0,
            }),
            disabled_misses: AtomicU64::new(0),
            disabled_loads: AtomicU64::new(0),
            disabled_decompressions: AtomicU64::new(0),
        }
    }

    pub(crate) fn get_or_load<F>(
        &self,
        chunk_idx: usize,
        is_zstd: bool,
        load: F,
    ) -> VfsResult<Arc<[u8]>>
    where
        F: FnOnce() -> VfsResult<Arc<[u8]>>,
    {
        if self.max_bytes == 0 {
            self.disabled_misses.fetch_add(1, Ordering::Relaxed);
            self.disabled_loads.fetch_add(1, Ordering::Relaxed);
            if is_zstd {
                self.disabled_decompressions.fetch_add(1, Ordering::Relaxed);
            }
            return load();
        }

        let lookup = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(data) = inner.lru.get(chunk_idx) {
                inner.hits += 1;
                Lookup::Hit(data)
            } else if let Some(slot) = inner.in_flight.get(&chunk_idx).cloned() {
                inner.misses += 1;
                inner.coalesced += 1;
                Lookup::Wait(slot)
            } else {
                inner.misses += 1;
                inner.loads += 1;
                if is_zstd {
                    inner.decompressions += 1;
                }
                let slot = Arc::new(InFlightSlot::new());
                inner.in_flight.insert(chunk_idx, Arc::clone(&slot));
                Lookup::Lead(slot)
            }
        };

        match lookup {
            Lookup::Hit(data) => Ok(data),
            Lookup::Wait(slot) => slot.wait(),
            Lookup::Lead(slot) => {
                let guard = LeaderGuard {
                    cache: self,
                    chunk_idx,
                    slot,
                    finished: false,
                };
                match load() {
                    Ok(data) => Ok(guard.finish_ok(data)),
                    Err(err) => Err(guard.finish_err(err)),
                }
            }
        }
    }

    pub(crate) fn stats(&self) -> ChunkCacheStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        ChunkCacheStats {
            hits: inner.hits,
            misses: inner.misses + self.disabled_misses.load(Ordering::Relaxed),
            coalesced: inner.coalesced,
            loads: inner.loads + self.disabled_loads.load(Ordering::Relaxed),
            decompressions: inner.decompressions
                + self.disabled_decompressions.load(Ordering::Relaxed),
            evictions: inner.evictions,
            bytes_used: inner.lru.bytes_used,
            max_bytes: self.max_bytes,
            cached_chunks: inner.lru.map.len(),
        }
    }

    pub(crate) fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.lru.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn cache_hit_avoids_reload_and_respects_lru_eviction() {
        let cache = ChunkCache::new(8);
        let loads = AtomicUsize::new(0);

        let a = cache
            .get_or_load(0, true, || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::<[u8]>::from([1u8; 4]))
            })
            .unwrap();
        assert_eq!(&*a, &[1u8; 4]);

        let a2 = cache
            .get_or_load(0, true, || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::<[u8]>::from([9u8; 4]))
            })
            .unwrap();
        assert_eq!(&*a2, &[1u8; 4]);
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        // Insert chunk 1 -> [1, 0] (8/8 bytes).
        cache
            .get_or_load(1, true, || Ok(Arc::<[u8]>::from([2u8; 4])))
            .unwrap();
        // Touch chunk 0 -> [0, 1] so chunk 1 becomes LRU.
        cache
            .get_or_load(0, true, || unreachable!("chunk 0 should be cached"))
            .unwrap();
        // Insert chunk 2 -> evicts chunk 1, keeps chunk 0.
        cache
            .get_or_load(2, true, || Ok(Arc::<[u8]>::from([3u8; 4])))
            .unwrap();

        let stats = cache.stats();
        assert_eq!(stats.bytes_used, 8);
        assert_eq!(stats.cached_chunks, 2);
        assert_eq!(stats.evictions, 1);

        // Chunk 0 is still a hit.
        let got0 = cache
            .get_or_load(0, true, || unreachable!("chunk 0 must remain cached"))
            .unwrap();
        assert_eq!(&*got0, &[1u8; 4]);

        // Chunk 1 was evicted, so it reloads.
        let mut reloaded_1 = false;
        cache
            .get_or_load(1, true, || {
                reloaded_1 = true;
                Ok(Arc::<[u8]>::from([2u8; 4]))
            })
            .unwrap();
        assert!(reloaded_1);
        assert!(cache.stats().bytes_used <= 8);
    }

    #[test]
    fn oversize_chunk_is_not_cached_and_does_not_evict_smaller_entries() {
        let cache = ChunkCache::new(8);
        cache
            .get_or_load(0, true, || Ok(Arc::<[u8]>::from([7u8; 4])))
            .unwrap();
        let big = cache
            .get_or_load(1, true, || Ok(Arc::<[u8]>::from([8u8; 16])))
            .unwrap();
        assert_eq!(big.len(), 16);

        let stats = cache.stats();
        assert_eq!(stats.bytes_used, 4);
        assert_eq!(stats.cached_chunks, 1);
        assert_eq!(stats.evictions, 0);

        // Chunk 0 is still resident.
        let got0 = cache
            .get_or_load(0, true, || unreachable!("chunk 0 must stay cached"))
            .unwrap();
        assert_eq!(&*got0, &[7u8; 4]);
    }

    #[test]
    fn single_flight_coalesces_concurrent_requests_for_same_chunk() {
        let cache = Arc::new(ChunkCache::new(1024));
        let loads = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let l = Arc::clone(&loads);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_load(42, true, || {
                    l.fetch_add(1, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(40));
                    Ok(Arc::<[u8]>::from(vec![0xABu8; 64]))
                })
                .unwrap()
            }));
        }

        for h in handles {
            let data = h.join().unwrap();
            assert_eq!(data.len(), 64);
            assert!(data.iter().all(|&b| b == 0xAB));
        }

        assert_eq!(loads.load(Ordering::SeqCst), 1);
        let stats = cache.stats();
        assert_eq!(stats.loads, 1);
        assert_eq!(stats.decompressions, 1);
        assert_eq!(stats.coalesced, 7);
        assert_eq!(stats.misses, 8);
        assert_eq!(stats.hits, 0);
    }

    #[test]
    fn distinct_chunks_load_concurrently_without_serializing() {
        let cache = Arc::new(ChunkCache::new(1024));
        let pair_barrier = crate::test_wait::BoundedBarrier::new(2);
        let _abort = pair_barrier.abort_guard();

        let c1 = Arc::clone(&cache);
        let b1 = Arc::clone(&pair_barrier);
        let t1 = thread::spawn(move || {
            c1.get_or_load(1, true, || {
                // If chunk 1 blocked chunk 2, this bounded barrier would time out.
                b1.wait("distinct chunks load concurrently (chunk 1)");
                Ok(Arc::<[u8]>::from([1u8; 16]))
            })
            .unwrap()
        });

        let c2 = Arc::clone(&cache);
        let b2 = Arc::clone(&pair_barrier);
        let t2 = thread::spawn(move || {
            c2.get_or_load(2, true, || {
                b2.wait("distinct chunks load concurrently (chunk 2)");
                Ok(Arc::<[u8]>::from([2u8; 16]))
            })
            .unwrap()
        });

        assert_eq!(&*t1.join().unwrap(), &[1u8; 16]);
        assert_eq!(&*t2.join().unwrap(), &[2u8; 16]);
        assert_eq!(cache.stats().cached_chunks, 2);
    }

    #[test]
    fn cache_hit_does_not_block_on_inflight_other_chunk() {
        let cache = Arc::new(ChunkCache::new(1024));
        cache
            .get_or_load(10, true, || Ok(Arc::<[u8]>::from([0x11u8; 8])))
            .unwrap();

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        let c_slow = Arc::clone(&cache);
        let slow = thread::spawn(move || {
            c_slow
                .get_or_load(20, true, || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(Arc::<[u8]>::from([0x22u8; 8]))
                })
                .unwrap()
        });

        entered_rx.recv().unwrap();
        // Cache hit on chunk 10 must complete while chunk 20 is blocked in-flight.
        let hit = cache
            .get_or_load(10, true, || unreachable!("must hit cache"))
            .unwrap();
        assert_eq!(&*hit, &[0x11u8; 8]);

        release_tx.send(()).unwrap();
        assert_eq!(&*slow.join().unwrap(), &[0x22u8; 8]);
    }

    #[test]
    fn error_fans_out_to_all_waiters_and_never_poisons_cache() {
        let cache = Arc::new(ChunkCache::new(1024));
        let loads = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(6));

        let mut handles = Vec::new();
        for _ in 0..6 {
            let c = Arc::clone(&cache);
            let l = Arc::clone(&loads);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_load(7, true, || {
                    l.fetch_add(1, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(30));
                    Err(VfsError::IntegrityMismatch("bad digest".into()))
                })
            }));
        }

        for h in handles {
            let res = h.join().unwrap();
            assert!(
                matches!(res, Err(VfsError::IntegrityMismatch(ref msg)) if msg == "bad digest")
            );
        }

        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(cache.stats().cached_chunks, 0);
        assert_eq!(cache.stats().bytes_used, 0);

        // Subsequent request retries cleanly instead of reading a poisoned entry.
        let recovered = cache
            .get_or_load(7, true, || Ok(Arc::<[u8]>::from([5u8; 4])))
            .unwrap();
        assert_eq!(&*recovered, &[5u8; 4]);
        assert_eq!(cache.stats().cached_chunks, 1);
    }

    #[test]
    fn leader_panic_cleans_up_inflight_and_wakes_waiters() {
        let cache = Arc::new(ChunkCache::new(1024));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (go_panic_tx, go_panic_rx) = std::sync::mpsc::channel();

        let c_leader = Arc::clone(&cache);
        let leader = thread::spawn(move || {
            c_leader.get_or_load(99, true, || {
                entered_tx.send(()).unwrap();
                go_panic_rx.recv().unwrap();
                panic!("simulated decompression panic");
            })
        });

        entered_rx.recv().unwrap();
        let c_waiter = Arc::clone(&cache);
        let waiter = thread::spawn(move || {
            c_waiter.get_or_load(99, true, || unreachable!("waiter must coalesce"))
        });

        // Give waiter a moment to register on the in-flight slot.
        thread::sleep(Duration::from_millis(25));
        go_panic_tx.send(()).unwrap();

        assert!(leader.join().is_err());
        let waiter_res = waiter.join().unwrap();
        assert!(matches!(waiter_res, Err(VfsError::InvalidFormat(_))));
        assert_eq!(cache.stats().cached_chunks, 0);

        // Cache remains usable after the panic.
        let ok = cache
            .get_or_load(99, true, || Ok(Arc::<[u8]>::from([0x33u8; 4])))
            .unwrap();
        assert_eq!(&*ok, &[0x33u8; 4]);
    }

    #[test]
    fn default_chunk_cache_bytes_is_384_mib() {
        assert_eq!(DEFAULT_CHUNK_CACHE_BYTES, 384 * 1024 * 1024);
        assert_eq!(MAX_ENV_CHUNK_CACHE_MB, 4096);
    }

    #[test]
    fn parse_chunk_cache_bytes_env_handles_valid_zero_clamped_and_invalid() {
        let max_bytes = usize::try_from((MAX_ENV_CHUNK_CACHE_MB as u64) * BYTES_PER_MIB).ok();

        // Missing, empty, and whitespace-only inputs fall back to default.
        assert_eq!(parse_chunk_cache_bytes_env(None), None);
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new(""))), None);
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("   \t\n "))),
            None
        );

        // Zero disables caching explicitly.
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("0"))), Some(0));
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("  0\n"))),
            Some(0)
        );

        // Valid values (with optional surrounding whitespace).
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("1"))),
            Some(1024 * 1024)
        );
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new(" 256 "))),
            Some(256 * 1024 * 1024)
        );
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("384"))),
            Some(DEFAULT_CHUNK_CACHE_BYTES)
        );

        // Exact max and values above max clamp before multiplying.
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("4096"))),
            max_bytes
        );
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("4097"))),
            max_bytes
        );
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("999999"))),
            max_bytes
        );
        let u64_max_str = u64::MAX.to_string();
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new(&u64_max_str))),
            max_bytes
        );

        // Overflow beyond u64, negative, signed, fractional, and malformed values return None.
        assert_eq!(
            parse_chunk_cache_bytes_env(Some(OsStr::new("999999999999999999999999999999"))),
            None
        );
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("-1"))), None);
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("-64"))), None);
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("+64"))), None);
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("12.5"))), None);
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("64MB"))), None);
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("abc"))), None);
        assert_eq!(parse_chunk_cache_bytes_env(Some(OsStr::new("1 2"))), None);
    }

    #[test]
    fn parse_chunk_cache_bytes_env_rejects_non_utf8() {
        #[cfg(windows)]
        let invalid = {
            use std::ffi::OsString;
            use std::os::windows::ffi::OsStringExt;
            OsString::from_wide(&[0xD800])
        };
        #[cfg(unix)]
        let invalid = {
            use std::ffi::OsString;
            use std::os::unix::ffi::OsStringExt;
            OsString::from_vec(vec![0xFF, 0xFE])
        };
        #[cfg(any(windows, unix))]
        assert_eq!(parse_chunk_cache_bytes_env(Some(invalid.as_os_str())), None);
    }

    #[test]
    fn parse_fast_read_env_accepts_only_explicit_truthy_values() {
        assert!(!parse_fast_read_env(None));
        for truthy in ["1", "true", "TRUE", "True", "yes", "YES", "on", "  on \n"] {
            assert!(
                parse_fast_read_env(Some(OsStr::new(truthy))),
                "expected truthy for {truthy:?}"
            );
        }
        for falsy in ["", "   ", "0", "false", "no", "off", "2", "true1", "maybe"] {
            assert!(
                !parse_fast_read_env(Some(OsStr::new(falsy))),
                "expected falsy for {falsy:?}"
            );
        }
    }
}
