//! What each slot of a descriptor heap held when it was last brought to the host.

use std::sync::atomic::{AtomicU64, Ordering};

/// The second token word that each slot was last judged by, `0` for none. Empty for a heap that
/// does not keep them.
///
/// There is no lock, as the scan of a whole heap would hold it for a millisecond and more while
/// other threads need a word or two. What keeps it right is the order:
///
/// - Who changes a slot stores its word last, after the slot, the host's descriptor and the
///   mirror.
/// - Who compares reads the word first and the slot after it. If both are equal, the host is up to
///   date. The other way round, a slot read before a change and a word read after it would pass
///   for a new change back to the old descriptor.
/// - A sync commits a slot only if its word is still the one it read, with the slot held in
///   [`SlotOrder`](super::SlotOrder).
#[derive(Debug, Default)]
pub struct SyncedWords(Box<[AtomicU64]>);

impl SyncedWords {
    /// `count` words of `0`, or `None` when there is no memory for them.
    pub(crate) fn try_new(count: usize) -> Option<Self> {
        let mut words = Vec::new();
        words.try_reserve_exact(count).ok()?;
        words.resize_with(count, AtomicU64::default);
        Some(Self(words.into_boxed_slice()))
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn get(&self, slot: usize) -> Option<u64> {
        self.0.get(slot).map(load)
    }

    /// Does nothing for a slot without a word.
    pub(crate) fn set(&self, slot: usize, word: u64) {
        if let Some(current) = self.0.get(slot) {
            current.store(word, Ordering::Release);
        }
    }

    pub(super) fn as_slice(&self) -> &[AtomicU64] {
        &self.0
    }
}

/// Read a word. What is read from the slot after this is no older than the word.
#[inline(always)]
pub(super) fn load(word: &AtomicU64) -> u64 {
    word.load(Ordering::Acquire)
}

/// Read a word with `Relaxed` ordering. Callers must issue an `Acquire` fence after a batch of
/// relaxed loads before reading any mirror or side-table state published before those words.
#[inline(always)]
pub(super) fn load_relaxed(word: &AtomicU64) -> u64 {
    word.load(Ordering::Relaxed)
}

/// Write a word with `Relaxed` ordering. Callers must issue a `Release` fence after updating the
/// mirror and every side table, and before calling this for the batch.
#[inline(always)]
pub(super) fn store_relaxed(word: &AtomicU64, value: u64) {
    word.store(value, Ordering::Relaxed);
}

impl From<Vec<u64>> for SyncedWords {
    fn from(words: Vec<u64>) -> Self {
        Self(words.into_iter().map(AtomicU64::new).collect())
    }
}
