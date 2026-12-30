//! Shader bytes retained by pipeline templates: pending bytecode and resolved SPIR-V words.
//!
//! A charge is a field of the value that owns the bytes, so it is released on success,
//! translation failure and teardown alike. Declare the charge before the `Arc`s it counts: fields
//! drop in declaration order, and the word sets are keyed by address.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

/// Retained shader byte counters. Production uses [`BlobLedger::process`].
#[derive(Debug, Default)]
pub(crate) struct BlobLedger {
    pending_bytes: AtomicU64,
    pending_unique_bytes: AtomicU64,
    spirv_bytes: AtomicU64,
    pending_digests: Mutex<HashMap<[u8; 32], Shared>>,
    spirv_sets: Mutex<HashMap<usize, Shared>>,
    released_words: AtomicU64,
    reloaded_words: AtomicU64,
    reloads: AtomicU64,
    reload_us: AtomicU64,
    release_us: AtomicU64,
    private_compressed_bytes: AtomicU64,
}

/// What releasing the words of materialized pipelines did. All but `private_compressed_bytes` are
/// running totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpirvReleaseStats {
    /// Words freed because every pipeline holding them had materialized.
    pub released_words: u64,
    /// Words asked for again after release.
    pub reloaded_words: u64,
    pub reload_count: u64,
    /// Time spent getting them back.
    pub reload_us: u64,
    /// Time spent releasing, mostly compressing words translation had rewritten.
    pub release_us: u64,
    /// Compressed copies held now that the shader cache does not own.
    pub private_compressed_bytes: u64,
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

#[derive(Clone, Copy, Debug)]
struct Shared {
    refs: usize,
    bytes: u64,
}

fn retain<K: Eq + Hash>(map: &Mutex<HashMap<K, Shared>>, key: K, bytes: u64, total: &AtomicU64) {
    let mut map = map.lock().unwrap_or_else(|p| p.into_inner());
    let entry = map.entry(key).or_insert(Shared { refs: 0, bytes });
    if entry.refs == 0 {
        total.fetch_add(entry.bytes, Ordering::Relaxed);
    }
    entry.refs += 1;
}

/// Drop one reference; `true` if it was the last one.
fn release<K: Eq + Hash>(map: &Mutex<HashMap<K, Shared>>, key: &K, total: &AtomicU64) -> bool {
    let mut map = map.lock().unwrap_or_else(|p| p.into_inner());
    let Some(entry) = map.get_mut(key) else {
        return false;
    };
    entry.refs -= 1;
    if entry.refs != 0 {
        return false;
    }
    total.fetch_sub(entry.bytes, Ordering::Relaxed);
    map.remove(key);
    true
}

impl BlobLedger {
    /// The process-wide ledger.
    pub(crate) fn process() -> &'static Arc<Self> {
        static PROCESS: LazyLock<Arc<BlobLedger>> = LazyLock::new(Arc::default);
        &PROCESS
    }

    /// `(pending total, pending unique by digest, resolved SPIR-V unique by allocation)` bytes.
    pub(crate) fn bytes(&self) -> (u64, u64, u64) {
        (
            self.pending_bytes.load(Ordering::Relaxed),
            self.pending_unique_bytes.load(Ordering::Relaxed),
            self.spirv_bytes.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn release_stats(&self) -> SpirvReleaseStats {
        SpirvReleaseStats {
            released_words: self.released_words.load(Ordering::Relaxed),
            reloaded_words: self.reloaded_words.load(Ordering::Relaxed),
            reload_count: self.reloads.load(Ordering::Relaxed),
            reload_us: self.reload_us.load(Ordering::Relaxed),
            release_us: self.release_us.load(Ordering::Relaxed),
            private_compressed_bytes: self.private_compressed_bytes.load(Ordering::Relaxed),
        }
    }

    /// Count one module's release. `freed_words` is `None` if another pipeline still holds them.
    pub(crate) fn record_release(&self, freed_words: Option<usize>, started: Instant) {
        if let Some(words) = freed_words {
            self.released_words
                .fetch_add(words as u64, Ordering::Relaxed);
        }
        self.release_us
            .fetch_add(elapsed_us(started), Ordering::Relaxed);
    }

    pub(crate) fn record_reload(&self, words: usize, started: Instant) {
        self.reloaded_words
            .fetch_add(words as u64, Ordering::Relaxed);
        self.reloads.fetch_add(1, Ordering::Relaxed);
        self.reload_us
            .fetch_add(elapsed_us(started), Ordering::Relaxed);
    }

    /// Bytes of those `(allocation address, bytes)` vectors that resolved pipelines also hold.
    pub(super) fn resolved_bytes_of(&self, words: &[(usize, u64)]) -> u64 {
        let held = self.spirv_sets.lock().unwrap_or_else(|p| p.into_inner());
        words
            .iter()
            .filter(|(key, _)| held.contains_key(key))
            .map(|&(_, bytes)| bytes)
            .sum()
    }

    /// Non-blocking variant of [`Self::resolved_bytes_of`]. Returns `None` if `spirv_sets` is
    /// currently locked.
    pub(super) fn try_resolved_bytes_of(&self, words: &[(usize, u64)]) -> Option<u64> {
        let held = match self.spirv_sets.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(
            words
                .iter()
                .filter(|(key, _)| held.contains_key(key))
                .map(|&(_, bytes)| bytes)
                .sum(),
        )
    }
}

/// Bytecode retained by one pending translation. The default charge counts nothing.
#[derive(Debug, Default)]
pub(crate) struct PendingBlobCharge {
    ledger: Option<Arc<BlobLedger>>,
    blobs: [Option<([u8; 32], u64)>; 2],
}

impl PendingBlobCharge {
    /// Count up to two `(bytecode digest, length)` blobs.
    pub(crate) fn new(
        ledger: &Arc<BlobLedger>,
        first: ([u8; 32], usize),
        second: Option<([u8; 32], usize)>,
    ) -> Self {
        let blobs = [
            Some((first.0, first.1 as u64)),
            second.map(|(digest, len)| (digest, len as u64)),
        ];
        for &(digest, bytes) in blobs.iter().flatten() {
            ledger.pending_bytes.fetch_add(bytes, Ordering::Relaxed);
            retain(
                &ledger.pending_digests,
                digest,
                bytes,
                &ledger.pending_unique_bytes,
            );
        }
        Self {
            ledger: Some(Arc::clone(ledger)),
            blobs,
        }
    }

    /// The ledger this charge counts in.
    pub(crate) fn ledger(&self) -> Option<&Arc<BlobLedger>> {
        self.ledger.as_ref()
    }

    /// Count the words produced from this translation in the same ledger.
    pub(crate) fn resolved(&self, words: &[&Arc<Vec<u32>>]) -> SpirvCharge {
        self.ledger
            .as_ref()
            .map_or_else(SpirvCharge::default, |ledger| {
                SpirvCharge::new(ledger, words)
            })
    }
}

impl Drop for PendingBlobCharge {
    fn drop(&mut self) {
        let Some(ledger) = &self.ledger else {
            return;
        };
        for (digest, bytes) in self.blobs.iter().flatten() {
            ledger.pending_bytes.fetch_sub(*bytes, Ordering::Relaxed);
            release(
                &ledger.pending_digests,
                digest,
                &ledger.pending_unique_bytes,
            );
        }
    }
}

/// SPIR-V word vectors retained by one resolved pipeline. The default charge counts nothing.
#[derive(Debug, Default)]
pub(crate) struct SpirvCharge {
    ledger: Option<Arc<BlobLedger>>,
    sets: [Option<usize>; 2],
}

impl SpirvCharge {
    /// Count up to two word vectors; vectors shared between pipelines count once.
    pub(crate) fn new(ledger: &Arc<BlobLedger>, words: &[&Arc<Vec<u32>>]) -> Self {
        debug_assert!(words.len() <= 2);
        let mut sets = [None; 2];
        for (slot, words) in sets.iter_mut().zip(words) {
            let key = Arc::as_ptr(words) as usize;
            let bytes = (words.capacity() * size_of::<u32>()) as u64;
            retain(&ledger.spirv_sets, key, bytes, &ledger.spirv_bytes);
            *slot = Some(key);
        }
        Self {
            ledger: Some(Arc::clone(ledger)),
            sets,
        }
    }
}

impl SpirvCharge {
    /// Stop counting now; `true` if no other resolved pipeline still holds the words.
    pub(crate) fn retire(mut self) -> bool {
        self.release_sets()
    }

    fn release_sets(&mut self) -> bool {
        let Some(ledger) = &self.ledger else {
            return false;
        };
        let mut last = false;
        for key in self.sets.iter_mut().filter_map(Option::take) {
            last |= release(&ledger.spirv_sets, &key, &ledger.spirv_bytes);
        }
        last
    }
}

impl Drop for SpirvCharge {
    fn drop(&mut self) {
        self.release_sets();
    }
}

/// A private compressed copy of released words, counted while it lives.
#[derive(Debug)]
pub(crate) struct PrivateCopyCharge {
    ledger: Arc<BlobLedger>,
    bytes: u64,
}

impl PrivateCopyCharge {
    pub(crate) fn new(ledger: &Arc<BlobLedger>, bytes: usize) -> Self {
        let bytes = bytes as u64;
        ledger
            .private_compressed_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        Self {
            ledger: Arc::clone(ledger),
            bytes,
        }
    }
}

impl Drop for PrivateCopyCharge {
    fn drop(&mut self) {
        self.ledger
            .private_compressed_bytes
            .fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
