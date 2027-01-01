//! Size-classed interval index over live guest virtual address ranges tracked by
//! [`super::UploadTracker`].
//!
//! Splits tracked intervals into four size classes (`<= 64 KiB`, `<= 1 MiB`, `<= 16 MiB`,
//! `> 16 MiB`) backed by `BTreeMap<u64, Vec<VaIndexEntry>>` keyed by start address, so a single
//! giant resource never widens the search window for smaller textures or buffers.

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use super::ResourceInner;
use super::xbox_texture::XboxTextureGuestBacking;

const SIZE_CLASS_COUNT: usize = 4;
const SIZE_CLASS_LIMITS: [u64; SIZE_CLASS_COUNT - 1] = [64 << 10, 1 << 20, 16 << 20];

#[inline]
fn size_class_for(len: u64) -> usize {
    for (idx, &limit) in SIZE_CLASS_LIMITS.iter().enumerate() {
        if len <= limit {
            return idx;
        }
    }
    SIZE_CLASS_COUNT - 1
}

/// Target object associated with an indexed guest virtual address interval.
pub(super) enum VaTarget {
    InlineTexture(Weak<XboxTextureGuestBacking>),
    PlacedTexture(Weak<ResourceInner>),
    Buffer(Weak<ResourceInner>),
}

impl VaTarget {
    #[inline]
    fn matches_inline_ptr(&self, ptr: *const XboxTextureGuestBacking) -> bool {
        matches!(self, Self::InlineTexture(w) if w.as_ptr() == ptr)
    }

    #[inline]
    fn matches_resource_ptr(&self, ptr: *const ResourceInner) -> bool {
        match self {
            Self::PlacedTexture(w) | Self::Buffer(w) => w.as_ptr() == ptr,
            Self::InlineTexture(_) => false,
        }
    }

    #[inline]
    fn is_alive(&self) -> bool {
        match self {
            Self::InlineTexture(w) => w.strong_count() > 0,
            Self::PlacedTexture(w) | Self::Buffer(w) => w.strong_count() > 0,
        }
    }
}

struct VaIndexEntry {
    end: u64,
    target: VaTarget,
}

#[derive(Default)]
struct SizeClassMap {
    by_start: BTreeMap<u64, Vec<VaIndexEntry>>,
    max_len: u64,
}

impl SizeClassMap {
    fn insert(&mut self, start: u64, len: u64, target: VaTarget) {
        let Some(end) = start.checked_add(len) else {
            return;
        };
        let bucket = self.by_start.entry(start).or_default();
        let duplicate = match &target {
            VaTarget::InlineTexture(w) => {
                let ptr = w.as_ptr();
                bucket
                    .iter()
                    .any(|e| e.end == end && e.target.matches_inline_ptr(ptr))
            }
            VaTarget::PlacedTexture(w) | VaTarget::Buffer(w) => {
                let ptr = w.as_ptr();
                bucket
                    .iter()
                    .any(|e| e.end == end && e.target.matches_resource_ptr(ptr))
            }
        };
        if duplicate {
            return;
        }
        bucket.push(VaIndexEntry { end, target });
        if len > self.max_len {
            self.max_len = len;
        }
    }

    fn remove_inline(&mut self, start: u64, ptr: *const XboxTextureGuestBacking) -> bool {
        let Some(bucket) = self.by_start.get_mut(&start) else {
            return false;
        };
        let before = bucket.len();
        bucket.retain(|e| !e.target.matches_inline_ptr(ptr));
        let removed = bucket.len() != before;
        if bucket.is_empty() {
            self.by_start.remove(&start);
            if self.by_start.is_empty() {
                self.max_len = 0;
            }
        }
        removed
    }

    fn collect_overlapping(
        &mut self,
        q_start: u64,
        q_end: u64,
        inline_out: &mut Vec<Arc<XboxTextureGuestBacking>>,
        placed_out: &mut Vec<Arc<ResourceInner>>,
        buffers_out: &mut Vec<Arc<ResourceInner>>,
    ) {
        if self.by_start.is_empty() || self.max_len == 0 || q_start >= q_end {
            return;
        }
        let lo = q_start.saturating_sub(self.max_len.saturating_sub(1));
        let mut empty_keys = Vec::new();
        for (&start, bucket) in self.by_start.range_mut(lo..q_end) {
            bucket.retain(|entry| {
                if !entry.target.is_alive() {
                    return false;
                }
                if entry.end > q_start {
                    match &entry.target {
                        VaTarget::InlineTexture(w) => {
                            let Some(b) = w.upgrade() else {
                                return false;
                            };
                            if b.is_destroyed() {
                                return false;
                            }
                            inline_out.push(b);
                        }
                        VaTarget::PlacedTexture(w) => {
                            let Some(r) = w.upgrade() else {
                                return false;
                            };
                            if r.xbox_texture_backing
                                .as_ref()
                                .is_none_or(|b| b.is_destroyed())
                            {
                                return false;
                            }
                            placed_out.push(r);
                        }
                        VaTarget::Buffer(w) => {
                            let Some(r) = w.upgrade() else {
                                return false;
                            };
                            buffers_out.push(r);
                        }
                    }
                }
                true
            });
            if bucket.is_empty() {
                empty_keys.push(start);
            }
        }
        for key in empty_keys {
            self.by_start.remove(&key);
        }
        if self.by_start.is_empty() {
            self.max_len = 0;
        }
    }
}

/// Result of querying overlapping live resources for one or more notified guest-write spans.
#[derive(Default)]
pub(super) struct OverlappingTargets {
    pub(super) inline_textures: Vec<Arc<XboxTextureGuestBacking>>,
    pub(super) placed_textures: Vec<Arc<ResourceInner>>,
    pub(super) buffers: Vec<Arc<ResourceInner>>,
}

/// Interval index mapping live guest virtual ranges to weak `UploadTracker` entries.
#[derive(Default)]
pub(super) struct VaRangeIndex {
    classes: [SizeClassMap; SIZE_CLASS_COUNT],
}

impl VaRangeIndex {
    pub(super) fn insert_inline_texture(&mut self, backing: &Arc<XboxTextureGuestBacking>) {
        let start = backing.base_addr as u64;
        let len = backing.layout.total_size as u64;
        if start == 0 || len == 0 || start.checked_add(len).is_none() {
            return;
        }
        let class = size_class_for(len);
        self.classes[class].insert(start, len, VaTarget::InlineTexture(Arc::downgrade(backing)));
    }

    pub(super) fn remove_inline_texture(&mut self, backing: &Arc<XboxTextureGuestBacking>) {
        let start = backing.base_addr as u64;
        let len = backing.layout.total_size as u64;
        if start == 0 || len == 0 {
            return;
        }
        let class = size_class_for(len);
        let _ = self.classes[class].remove_inline(start, Arc::as_ptr(backing));
    }

    pub(super) fn insert_placed_texture(&mut self, res: &Arc<ResourceInner>) {
        let Some(backing) = res.xbox_texture_backing.as_ref() else {
            return;
        };
        let start = backing.base_addr as u64;
        let len = backing.layout.total_size as u64;
        if start == 0 || len == 0 || start.checked_add(len).is_none() {
            return;
        }
        let class = size_class_for(len);
        self.classes[class].insert(start, len, VaTarget::PlacedTexture(Arc::downgrade(res)));
    }

    pub(super) fn insert_buffer(&mut self, res: &Arc<ResourceInner>, addr: usize, size: usize) {
        let start = addr as u64;
        let len = size as u64;
        if start == 0 || len == 0 || start.checked_add(len).is_none() {
            return;
        }
        let class = size_class_for(len);
        self.classes[class].insert(start, len, VaTarget::Buffer(Arc::downgrade(res)));
    }

    /// Collect all live tracked inline textures, placed textures, and `GuestVaSync` buffers
    /// overlapping any of the sorted, coalesced `(guest_va, byte_len)` spans.
    ///
    /// Deduplicates results when multiple notified spans hit the same resource.
    pub(super) fn collect_overlapping_all(
        &mut self,
        ranges: &[(u64, usize)],
    ) -> OverlappingTargets {
        let mut out = OverlappingTargets::default();
        for &(start, len) in ranges {
            if start == 0 || len == 0 {
                continue;
            }
            let Some(end) = start.checked_add(len as u64) else {
                continue;
            };
            for class in &mut self.classes {
                class.collect_overlapping(
                    start,
                    end,
                    &mut out.inline_textures,
                    &mut out.placed_textures,
                    &mut out.buffers,
                );
            }
        }
        if ranges.len() > 1 {
            if out.inline_textures.len() > 1 {
                out.inline_textures.sort_unstable_by_key(Arc::as_ptr);
                out.inline_textures.dedup_by_key(|b| Arc::as_ptr(b));
            }
            if out.placed_textures.len() > 1 {
                out.placed_textures.sort_unstable_by_key(Arc::as_ptr);
                out.placed_textures.dedup_by_key(|r| Arc::as_ptr(r));
            }
            if out.buffers.len() > 1 {
                out.buffers.sort_unstable_by_key(Arc::as_ptr);
                out.buffers.dedup_by_key(|r| Arc::as_ptr(r));
            }
        }
        out
    }
}

/// Sort and coalesce overlapping or adjacent `(guest_va, byte_len)` spans in place.
///
/// Drops zero-address, zero-length, and overflowing entries.
pub(super) fn coalesce_write_ranges(ranges: &mut Vec<(u64, usize)>) {
    ranges.retain(|&(va, len)| va != 0 && len > 0 && va.checked_add(len as u64).is_some());
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by_key(|&(va, len)| (va, len));
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (next_va, next_len) = ranges[read];
        let (cur_va, cur_len) = ranges[write];
        let cur_end = cur_va.saturating_add(cur_len as u64);
        let next_end = next_va.saturating_add(next_len as u64);
        if next_va <= cur_end {
            if let Ok(merged_len) = usize::try_from(cur_end.max(next_end).saturating_sub(cur_va)) {
                ranges[write].1 = merged_len;
            } else {
                write += 1;
                ranges[write] = (next_va, next_len);
            }
        } else {
            write += 1;
            ranges[write] = (next_va, next_len);
        }
    }
    ranges.truncate(write + 1);
}
