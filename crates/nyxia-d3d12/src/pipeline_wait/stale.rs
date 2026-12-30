//! What a left-out dispatch would have written. It holds last frame's contents, or nothing, so an
//! `ExecuteIndirect` that reads its arguments or count there is left out too: garbage there can
//! fault or hang the card.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::UNKNOWN_KEPT_PRESENTS;

/// Merged, disjoint `start -> end` ranges of guest addresses.
#[derive(Default)]
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn overlaps(&self, address: u64, len: u64) -> bool {
        self.0
            .range(..address.saturating_add(len.max(1)))
            .next_back()
            .is_some_and(|(_, &e)| address < e)
    }

    fn add(&mut self, address: u64, len: u64) {
        let (mut start, mut end) = (address, address.saturating_add(len.max(1)));
        while let Some((&s, &e)) = self.0.range(..=end).next_back() {
            if e < start {
                break;
            }
            self.0.remove(&s);
            start = start.min(s);
            end = end.max(e);
        }
        self.0.insert(start, end);
    }
}

/// What a dispatch may write, as its bindings tell it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Writes {
    /// `(guest address, bytes)`.
    pub(crate) ranges: Vec<(u64, u64)>,
    /// It may write anywhere.
    pub(crate) unknown: bool,
}

#[derive(Default)]
struct Entry {
    device: usize,
    ranges: Ranges,
    unknown: bool,
    compiled: bool,
    /// Present count at which an `unknown` one is dropped.
    expires: Option<u64>,
}

/// Keyed by the pipeline template.
static STALE: Mutex<Option<HashMap<usize, Entry>>> = Mutex::new(None);
/// So that a run with nothing stale takes no lock.
static ENTRIES: AtomicUsize = AtomicUsize::new(0);

fn entries() -> MutexGuard<'static, Option<HashMap<usize, Entry>>> {
    STALE.lock().unwrap_or_else(|p| p.into_inner())
}

/// A dispatch of the pipeline on `device` is waiting or left out.
pub(crate) fn mark(pipeline: usize, device: usize, writes: &Writes) {
    if writes.ranges.is_empty() && !writes.unknown {
        return;
    }
    let mut all = entries();
    let all = all.get_or_insert_with(HashMap::new);
    let entry = all.entry(pipeline).or_default();
    entry.device = device;
    entry.unknown |= writes.unknown;
    entry.expires = None;
    for &(address, len) in &writes.ranges {
        entry.ranges.add(address, len);
    }
    ENTRIES.store(all.len(), Ordering::Release);
}

fn forget(pipeline: usize) {
    let mut all = entries();
    if let Some(all) = all.as_mut() {
        all.remove(&pipeline);
        ENTRIES.store(all.len(), Ordering::Release);
    }
}

/// Forget every stale entry recorded for `device` (called when that device tears down).
pub(super) fn clear_device(device: usize) {
    if ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut all = entries();
    if let Some(all) = all.as_mut() {
        all.retain(|_, entry| entry.device != device);
        ENTRIES.store(all.len(), Ordering::Release);
    }
}

/// Clear all stale entries between tests holding `TEST_LOCK`.
#[cfg(test)]
pub(crate) fn clear_all() {
    let mut all = entries();
    if let Some(all) = all.as_mut() {
        all.clear();
    }
    ENTRIES.store(0, Ordering::Release);
}

/// The pipeline is bound and ready: its dispatch runs again.
pub(crate) fn ran(pipeline: usize) {
    if ENTRIES.load(Ordering::Acquire) != 0 {
        forget(pipeline);
    }
}

/// The compile ended. A pipeline that cannot be made is left out for good, as ever.
pub(crate) fn compiled(pipeline: usize, ok: bool) {
    if ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
    if !ok {
        forget(pipeline);
    } else if let Some(entry) = entries().as_mut().and_then(|all| all.get_mut(&pipeline)) {
        entry.compiled = true;
    }
}

/// Whether anything is stale.
pub(crate) fn any() -> bool {
    ENTRIES.load(Ordering::Acquire) != 0
}

/// Whether `len` bytes at a guest address may be stale. An unknown address is, while anything is.
pub(crate) fn blocks(address: u64, len: u64, presents: u64) -> bool {
    let mut all = entries();
    let Some(all) = all.as_mut() else {
        return false;
    };
    all.retain(|_, entry| {
        !(entry.compiled && entry.unknown) || {
            let expires = *entry
                .expires
                .get_or_insert(presents + UNKNOWN_KEPT_PRESENTS);
            presents < expires
        }
    });
    ENTRIES.store(all.len(), Ordering::Release);
    all.values()
        .any(|entry| entry.unknown || address == 0 || entry.ranges.overlaps(address, len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_merge_and_tell_an_overlap_from_a_neighbour() {
        let mut ranges = Ranges::default();
        ranges.add(100, 100);
        ranges.add(300, 100);
        ranges.add(200, 50);
        assert_eq!(ranges.0.len(), 2);
        assert!(ranges.overlaps(249, 11) && !ranges.overlaps(250, 50));
        assert!(!ranges.overlaps(0, 100) && ranges.overlaps(0, 101));
        ranges.add(0, 1000);
        assert_eq!(ranges.0.len(), 1);
    }
}
