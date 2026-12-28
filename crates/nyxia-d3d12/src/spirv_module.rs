//! The SPIR-V words of one resolved pipeline stage, released once a host pipeline exists.
//!
//! A translated module is held as words until its template materializes. Release keeps a zstd
//! copy instead: the shader cache's own, when translation used the cached module unchanged, or a
//! private one when translation rewrote the words. A later reader (a new graphics topology
//! variant, or a retry) decompresses that copy and drops the words again when it is done. Release
//! is one-way, so the words are never re-installed.
//!
//! Words stay resident when no copy would be smaller (the shader cache keeps small and
//! incompressible modules as raw words in the same allocation) and for modules a caller supplied
//! to a born-resolved template.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use gantry_host_api::{GpuError, GpuResult};

use crate::mem_ledger::{BlobLedger, PendingBlobCharge, PrivateCopyCharge, SpirvCharge};
use crate::shader_word_store::SpirvWordStore;

/// Where the words come back from after release.
enum Backing {
    /// Never released.
    Pinned,
    /// The shader cache's store of exactly these words.
    Cached(SpirvWordStore),
    /// Translation rewrote the words; a private copy is compressed at release.
    Derived,
}

enum State {
    Resident {
        // Declared before `words`: the ledger counts by allocation address.
        charge: SpirvCharge,
        words: Arc<Vec<u32>>,
        backing: Backing,
    },
    Released {
        store: SpirvWordStore,
        /// Ledger count of a private compressed copy.
        _private: Option<PrivateCopyCharge>,
    },
}

/// SPIR-V words of one stage of a resolved pipeline.
pub struct SpirvModule {
    word_count: usize,
    /// Ledger that counts releases and reloads.
    ledger: Option<Arc<BlobLedger>>,
    state: Mutex<State>,
}

impl SpirvModule {
    /// Words a caller supplied; they are never released.
    pub(crate) fn pinned(words: Arc<Vec<u32>>) -> Self {
        let ledger = BlobLedger::process();
        Self {
            word_count: words.len(),
            ledger: Some(Arc::clone(ledger)),
            state: Mutex::new(State::Resident {
                charge: SpirvCharge::new(ledger, &[&words]),
                words,
                backing: Backing::Pinned,
            }),
        }
    }

    /// Words produced by a translation, counted in the ledger of its pending bytecode. `cached`
    /// is the shader cache's store of exactly these words, `None` if translation rewrote them.
    pub(crate) fn translated(
        pending: &PendingBlobCharge,
        words: Arc<Vec<u32>>,
        cached: Option<SpirvWordStore>,
    ) -> Self {
        debug_assert!(
            cached
                .as_ref()
                .is_none_or(|s| s.word_count() == words.len())
        );
        Self {
            word_count: words.len(),
            ledger: pending.ledger().cloned(),
            state: Mutex::new(State::Resident {
                charge: pending.resolved(&[&words]),
                words,
                backing: cached.map_or(Backing::Derived, Backing::Cached),
            }),
        }
    }

    /// Wrap a stage's final words, reusing the shader cache's store when no rewrite replaced them.
    /// `cached` keeps the cached vector alive, so an equal address means the same vector.
    pub(crate) fn from_stage(
        pending: &PendingBlobCharge,
        words: Arc<Vec<u32>>,
        cached: Option<(Arc<Vec<u32>>, SpirvWordStore)>,
    ) -> Self {
        let store = cached
            .filter(|(original, _)| Arc::ptr_eq(original, &words))
            .map(|(_, store)| store);
        Self::translated(pending, words, store)
    }

    /// Number of words, resident or not.
    pub(crate) fn word_count(&self) -> usize {
        self.word_count
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The words, decompressed (and counted) if they were released. The only failure is running
    /// out of memory for the copy, which stays retryable.
    pub(crate) fn words(&self) -> GpuResult<Arc<Vec<u32>>> {
        let store = match &*self.lock() {
            State::Resident { words, .. } => return Ok(Arc::clone(words)),
            State::Released { store, .. } => store.clone(),
        };
        // Decompress with the lock released.
        let started = Instant::now();
        let words = store.materialize().map_err(|_| GpuError::OutOfMemory)?;
        if let Some(ledger) = &self.ledger {
            ledger.record_reload(self.word_count, started);
        }
        Ok(words)
    }

    /// Drop the words if a compressed copy can stand in for them. Call once a host pipeline has
    /// been created from them.
    pub(crate) fn release(&self) {
        let started = Instant::now();
        let (words, cached) = match &*self.lock() {
            State::Resident {
                words,
                backing: Backing::Cached(store),
                ..
            } => (Arc::clone(words), Some(store.clone())),
            State::Resident {
                words,
                backing: Backing::Derived,
                ..
            } => (Arc::clone(words), None),
            State::Resident {
                backing: Backing::Pinned,
                ..
            }
            | State::Released { .. } => return,
        };
        let private = cached.is_none();
        // Compress with the lock released.
        let store = cached.unwrap_or_else(|| SpirvWordStore::from_words(Arc::clone(&words)));

        let mut state = self.lock();
        let State::Resident { backing, .. } = &mut *state else {
            return;
        };
        if matches!(store, SpirvWordStore::Raw(_)) {
            // Nothing smaller to keep: do not try again.
            *backing = Backing::Pinned;
            return;
        }
        let private = private
            .then(|| self.ledger.as_ref())
            .flatten()
            .map(|ledger| PrivateCopyCharge::new(ledger, store.in_memory_compressed_bytes()));
        let released = State::Released {
            store,
            _private: private,
        };
        if let State::Resident { charge, .. } = std::mem::replace(&mut *state, released)
            && let Some(ledger) = &self.ledger
        {
            let last_holder = charge.retire();
            ledger.record_release(last_holder.then_some(self.word_count), started);
        }
    }

    /// Weak handle to the words while they are resident.
    #[cfg(test)]
    pub(crate) fn resident(&self) -> Option<std::sync::Weak<Vec<u32>>> {
        match &*self.lock() {
            State::Resident { words, .. } => Some(Arc::downgrade(words)),
            State::Released { .. } => None,
        }
    }
}

/// A valid instruction stream (a compute `main` of `LocalSize 4 5 6`, then `OpNop`) large enough for the shader cache
/// to hold it compressed, so a template translating it can release the words.
#[cfg(test)]
pub(crate) fn large_spirv(tag: u32) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0600, tag, 8, 0];
    let main = u32::from_le_bytes(*b"main");
    words.extend_from_slice(&[(5 << 16) | 15, 5, 1, main, 0]); // OpEntryPoint GLCompute
    words.extend_from_slice(&[(6 << 16) | 16, 1, 17, 4, 5, 6]); // OpExecutionMode LocalSize
    words.resize(4096, 0x0001_0000);
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module large and repetitive enough to be stored compressed.
    fn compressible(tag: u32) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0600, tag, 1, 0];
        words.resize(4096, 0x0004_0015);
        words
    }

    fn pending(ledger: &Arc<BlobLedger>) -> PendingBlobCharge {
        PendingBlobCharge::new(ledger, ([7; 32], 16), None)
    }

    #[test]
    fn cached_words_are_freed_and_come_back_identical() {
        let ledger = Arc::new(BlobLedger::default());
        let pending = pending(&ledger);
        let words = Arc::new(compressible(1));
        let expected = (*words).clone();
        let store = SpirvWordStore::from_words(Arc::clone(&words));
        let module = SpirvModule::translated(&pending, words, Some(store));
        let weak = module.resident().expect("resident");
        assert_eq!(ledger.bytes().2, 4096 * 4);

        module.release();
        module.release();
        assert!(weak.upgrade().is_none(), "release frees the words");
        assert_eq!(ledger.bytes().2, 0);
        let stats = ledger.release_stats();
        assert_eq!((stats.released_words, stats.reload_count), (4096, 0));
        assert_eq!(stats.private_compressed_bytes, 0, "the cache owns the copy");

        assert_eq!(module.word_count(), 4096);
        let back = module.words().expect("reload");
        assert_eq!(*back, expected);
        let reloaded = Arc::downgrade(&back);
        drop(back);
        assert!(reloaded.upgrade().is_none(), "a reload is not retained");
        let stats = ledger.release_stats();
        assert_eq!((stats.reload_count, stats.reloaded_words), (1, 4096));
        assert_eq!(ledger.bytes().2, 0);
    }

    #[test]
    fn derived_words_keep_a_private_copy_counted_until_drop() {
        let ledger = Arc::new(BlobLedger::default());
        let pending = pending(&ledger);
        let module = SpirvModule::translated(&pending, Arc::new(compressible(2)), None);
        let weak = module.resident().expect("resident");

        module.release();
        assert!(weak.upgrade().is_none());
        let held = ledger.release_stats().private_compressed_bytes;
        assert!(held > 0 && held < 4096 * 4, "{held}");
        assert_eq!(*module.words().expect("reload"), compressible(2));

        drop(module);
        assert_eq!(ledger.release_stats().private_compressed_bytes, 0);
    }

    #[test]
    fn a_rewritten_stage_does_not_borrow_the_cache_copy() {
        let ledger = Arc::new(BlobLedger::default());
        let pending = pending(&ledger);
        let original = Arc::new(compressible(5));
        let store = SpirvWordStore::from_words(Arc::clone(&original));
        let cached = Some((original, store));
        let module = SpirvModule::from_stage(&pending, Arc::new(compressible(6)), cached);
        module.release();
        assert!(ledger.release_stats().private_compressed_bytes > 0);
        assert_eq!(*module.words().expect("reload"), compressible(6));
    }

    #[test]
    fn small_modules_stay_resident() {
        let ledger = Arc::new(BlobLedger::default());
        let pending = pending(&ledger);
        let words = Arc::new(vec![0x0723_0203, 0x0001_0600, 0, 1, 0]);
        let store = SpirvWordStore::from_words(Arc::clone(&words));
        for backing in [Some(store), None] {
            let module = SpirvModule::translated(&pending, Arc::clone(&words), backing);
            module.release();
            assert!(module.resident().is_some());
        }
        let stats = ledger.release_stats();
        assert_eq!(
            (stats.released_words, stats.private_compressed_bytes),
            (0, 0)
        );
    }

    #[test]
    fn words_shared_by_two_pipelines_are_freed_and_counted_once() {
        let ledger = Arc::new(BlobLedger::default());
        let pending = pending(&ledger);
        let words = Arc::new(compressible(3));
        let store = SpirvWordStore::from_words(Arc::clone(&words));
        let first = SpirvModule::translated(&pending, Arc::clone(&words), Some(store.clone()));
        let second = SpirvModule::translated(&pending, words, Some(store));
        let weak = first.resident().expect("resident");

        first.release();
        assert!(
            weak.upgrade().is_some(),
            "the other pipeline still holds them"
        );
        assert_eq!(ledger.bytes().2, 4096 * 4);
        assert_eq!(ledger.release_stats().released_words, 0);

        second.release();
        assert!(weak.upgrade().is_none());
        assert_eq!(ledger.bytes().2, 0);
        assert_eq!(ledger.release_stats().released_words, 4096);
    }

    #[test]
    fn racing_release_and_reads_agree() {
        let ledger = Arc::new(BlobLedger::default());
        let pending = pending(&ledger);
        let expected = compressible(4);
        for _ in 0..16 {
            let module = SpirvModule::translated(&pending, Arc::new(expected.clone()), None);
            let barrier = std::sync::Barrier::new(8);
            std::thread::scope(|scope| {
                for i in 0..8 {
                    let (module, barrier, expected) = (&module, &barrier, &expected);
                    scope.spawn(move || {
                        barrier.wait();
                        if i % 2 == 0 {
                            module.release();
                        }
                        assert_eq!(*module.words().expect("words"), *expected);
                    });
                }
            });
            assert!(module.resident().is_none());
        }
        assert_eq!(ledger.bytes().2, 0);
        assert_eq!(ledger.release_stats().released_words, 16 * 4096);
        assert_eq!(ledger.release_stats().private_compressed_bytes, 0);
    }
}
