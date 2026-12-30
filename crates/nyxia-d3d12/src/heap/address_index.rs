//! Address-indexed descriptor heap table for O(log H) CPU handle resolution and overlap checks.
//!
//! All live descriptor heaps have validated, non-empty, mutually disjoint CPU address ranges
//! `[base, base + byte_len)` that remain immutable for the lifetime of the [`HeapEntry`].
//! Keeping a `BTreeMap` keyed by `base` alongside the numeric ID map lets
//! [`HeapTable::resolve_cpu_handle`], [`HeapTable::overlaps`], and [`HeapTable::find_heap_id`]
//! avoid scanning every live heap when a device holds many CPU staging, RTV, or DSV heaps.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::sync::Arc;

use rustc_hash::FxBuildHasher;

use super::encoding::DESCRIPTOR_HANDLE_INCREMENT;
use super::registry::ResolvedCpuDescriptor;
use super::storage::HeapEntry;

struct HeapAddressSpan {
    byte_len: usize,
    heap_id: u32,
    entry: Arc<HeapEntry>,
}

/// Live descriptor heaps indexed both by numeric heap ID and by CPU backing base address.
///
/// Invariants maintained under the owning `RwLock`:
/// - Every span in `by_base` satisfies `base != 0`, `byte_len > 0`,
///   `base.checked_add(byte_len).is_some()`, and is disjoint from every other span in `by_base`.
/// - `by_id` and `by_base` hold the same set of live heaps.
pub(super) struct HeapTable {
    by_id: HashMap<u32, Arc<HeapEntry>, FxBuildHasher>,
    by_base: BTreeMap<usize, HeapAddressSpan>,
}

impl HeapTable {
    pub(super) fn new() -> Self {
        Self {
            by_id: HashMap::with_hasher(FxBuildHasher),
            by_base: BTreeMap::new(),
        }
    }

    pub(super) fn get(&self, id: u32) -> Option<&Arc<HeapEntry>> {
        self.by_id.get(&id)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &Arc<HeapEntry>> {
        self.by_id.values()
    }

    /// Return `true` if `[base, base + byte_len)` is invalid or overlaps any live heap range.
    ///
    /// Because all entries in `by_base` are mutually disjoint and ordered by `base`, only the
    /// greatest span starting at or before `base` and the smallest span starting after `base`
    /// can intersect `[base, base + byte_len)`.
    pub(super) fn overlaps(&self, base: usize, byte_len: usize) -> bool {
        if base == 0 || byte_len == 0 {
            return true;
        }
        let Some(end) = base.checked_add(byte_len) else {
            return true;
        };
        if let Some((&prev_base, prev_span)) = self.by_base.range(..=base).next_back()
            && prev_base
                .checked_add(prev_span.byte_len)
                .is_none_or(|prev_end| prev_end > base)
        {
            return true;
        }
        if let Some((&next_base, _)) = self
            .by_base
            .range((Bound::Excluded(base), Bound::Unbounded))
            .next()
            && next_base < end
        {
            return true;
        }
        false
    }

    /// Insert a heap whose `(base, byte_len)` range has already been validated and checked
    /// disjoint under the owning write lock.
    pub(super) fn insert(&mut self, id: u32, base: usize, byte_len: usize, entry: Arc<HeapEntry>) {
        self.by_id.insert(id, Arc::clone(&entry));
        self.by_base.insert(
            base,
            HeapAddressSpan {
                byte_len,
                heap_id: id,
                entry,
            },
        );
    }

    /// Remove a heap by numeric ID from both the ID map and the address index.
    pub(super) fn remove(&mut self, id: u32) -> Option<Arc<HeapEntry>> {
        let entry = self.by_id.remove(&id)?;
        if let Some((base, _)) = entry.cpu_range()
            && self
                .by_base
                .get(&base)
                .is_some_and(|span| span.heap_id == id)
        {
            self.by_base.remove(&base);
        }
        Some(entry)
    }

    /// Resolve a raw CPU descriptor handle address to a live heap slot in O(log H) time.
    ///
    /// Never dereferences `ptr`. Because live ranges are disjoint, only the greatest base `<= ptr`
    /// can contain `ptr`.
    pub(super) fn resolve_cpu_handle(&self, ptr: usize) -> Option<ResolvedCpuDescriptor> {
        if ptr == 0 {
            return None;
        }
        let (&base, span) = self.by_base.range(..=ptr).next_back()?;
        let offset = ptr - base;
        if offset >= span.byte_len || !offset.is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT) {
            return None;
        }
        let slot = offset / DESCRIPTOR_HANDLE_INCREMENT;
        if slot >= span.entry.desc.num_descriptors as usize {
            return None;
        }
        Some(ResolvedCpuDescriptor {
            heap_id: span.heap_id,
            slot: slot as u32,
            entry: Arc::clone(&span.entry),
        })
    }

    /// Return the numeric heap ID of `entry` by pointer identity, or `0` if not registered.
    pub(super) fn find_heap_id(&self, entry: &HeapEntry) -> u32 {
        let target = entry as *const HeapEntry;
        if let Some((base, _)) = entry.cpu_range()
            && let Some(span) = self.by_base.get(&base)
            && Arc::as_ptr(&span.entry) == target
        {
            return span.heap_id;
        }
        for (&id, candidate) in &self.by_id {
            if Arc::as_ptr(candidate) == target {
                return id;
            }
        }
        0
    }

    #[cfg(test)]
    pub(super) fn by_base_len(&self) -> usize {
        self.by_base.len()
    }
}
