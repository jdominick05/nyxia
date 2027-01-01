//! Size-classed interval index over live guest virtual address ranges tracked by
//! [`super::UploadTracker`].
//!
//! Splits tracked intervals into four size classes (`<= 64 KiB`, `<= 1 MiB`, `<= 16 MiB`,
//! `> 16 MiB`) backed by `BTreeMap<u64, Vec<VaIndexEntry>>` keyed by start address, so a single
//! giant resource never widens the search window for smaller textures or buffers.

use std::collections::{BTreeMap, HashSet};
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
    fn matches_placed_ptr(&self, ptr: *const ResourceInner) -> bool {
        matches!(self, Self::PlacedTexture(w) if w.as_ptr() == ptr)
    }

    #[inline]
    fn matches_buffer_ptr(&self, ptr: *const ResourceInner) -> bool {
        matches!(self, Self::Buffer(w) if w.as_ptr() == ptr)
    }

    /// Resolve the live [`XboxTextureGuestBacking`] pointer for texture targets.
    /// Returns `None` for buffers and dead weak references.
    #[inline]
    fn live_backing_ptr(&self) -> Option<*const XboxTextureGuestBacking> {
        match self {
            Self::InlineTexture(w) => (w.strong_count() > 0).then(|| w.as_ptr()),
            Self::PlacedTexture(w) => w
                .upgrade()
                .and_then(|r| r.xbox_texture_backing.as_ref().map(Arc::as_ptr)),
            Self::Buffer(_) => None,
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
    fn recompute_max_len(&mut self) {
        self.max_len = self
            .by_start
            .iter()
            .flat_map(|(&start, bucket)| bucket.iter().map(move |e| e.end.saturating_sub(start)))
            .max()
            .unwrap_or(0);
    }

    fn insert(
        &mut self,
        start: u64,
        len: u64,
        target: VaTarget,
        backing_ptr: Option<*const XboxTextureGuestBacking>,
    ) {
        let Some(end) = start.checked_add(len) else {
            return;
        };
        let bucket = self.by_start.entry(start).or_default();
        match &target {
            VaTarget::InlineTexture(w) => {
                let ptr = w.as_ptr();
                let duplicate = bucket.iter().any(|e| {
                    e.end == end
                        && ((e.target.is_alive() && e.target.matches_inline_ptr(ptr))
                            || matches!(&e.target, VaTarget::PlacedTexture(_))
                                && e.target.live_backing_ptr() == Some(ptr))
                });
                if duplicate {
                    return;
                }
            }
            VaTarget::PlacedTexture(w) => {
                let ptr = w.as_ptr();
                let mut replaced_inline = false;
                for entry in bucket.iter_mut() {
                    if entry.end != end {
                        continue;
                    }
                    if entry.target.is_alive() && entry.target.matches_placed_ptr(ptr) {
                        return;
                    }
                    if backing_ptr.is_some()
                        && matches!(&entry.target, VaTarget::InlineTexture(_))
                        && entry.target.live_backing_ptr() == backing_ptr
                    {
                        entry.target = VaTarget::PlacedTexture(Weak::clone(w));
                        replaced_inline = true;
                        break;
                    }
                }
                if replaced_inline {
                    // Ensure no additional duplicate inline entry remains in the same bucket.
                    bucket.retain(|e| {
                        !(e.end == end
                            && matches!(&e.target, VaTarget::InlineTexture(_))
                            && e.target.live_backing_ptr() == backing_ptr)
                    });
                    return;
                }
            }
            VaTarget::Buffer(w) => {
                let ptr = w.as_ptr();
                let duplicate = bucket.iter().any(|e| {
                    e.end == end && e.target.is_alive() && e.target.matches_buffer_ptr(ptr)
                });
                if duplicate {
                    return;
                }
            }
        }
        bucket.push(VaIndexEntry { end, target });
        if len > self.max_len {
            self.max_len = len;
        }
    }

    fn remove_matching(
        &mut self,
        start: u64,
        end: u64,
        mut predicate: impl FnMut(&VaTarget) -> bool,
    ) -> bool {
        let Some(bucket) = self.by_start.get_mut(&start) else {
            return false;
        };
        let before = bucket.len();
        let removed_len = end.saturating_sub(start);
        let mut dropped_max = false;
        bucket.retain(|e| {
            if e.end == end && predicate(&e.target) {
                if removed_len == self.max_len {
                    dropped_max = true;
                }
                false
            } else {
                true
            }
        });
        let removed = bucket.len() != before;
        if bucket.is_empty() {
            self.by_start.remove(&start);
        }
        if self.by_start.is_empty() {
            self.max_len = 0;
        } else if removed && dropped_max {
            self.recompute_max_len();
        }
        removed
    }

    fn prune_dead_and_recompute_max_len(&mut self) -> usize {
        let mut pruned = 0usize;
        let mut new_max = 0u64;
        let mut empty_keys = Vec::new();
        for (&start, bucket) in &mut self.by_start {
            let before = bucket.len();
            bucket.retain(|entry| {
                let alive = match &entry.target {
                    VaTarget::InlineTexture(w) => w.upgrade().is_some_and(|b| !b.is_destroyed()),
                    VaTarget::PlacedTexture(w) => w.upgrade().is_some_and(|r| {
                        r.xbox_texture_backing
                            .as_ref()
                            .is_some_and(|b| !b.is_destroyed())
                    }),
                    VaTarget::Buffer(w) => w.strong_count() > 0,
                };
                if alive {
                    let len = entry.end.saturating_sub(start);
                    if len > new_max {
                        new_max = len;
                    }
                }
                alive
            });
            pruned = pruned.saturating_add(before.saturating_sub(bucket.len()));
            if bucket.is_empty() {
                empty_keys.push(start);
            }
        }
        for key in empty_keys {
            self.by_start.remove(&key);
        }
        self.max_len = new_max;
        pruned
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
        let mut dropped_max = false;
        for (&start, bucket) in self.by_start.range_mut(lo..q_end) {
            bucket.retain(|entry| {
                let keep = if !entry.target.is_alive() {
                    false
                } else if entry.end > q_start {
                    match &entry.target {
                        VaTarget::InlineTexture(w) => {
                            if let Some(b) = w.upgrade()
                                && !b.is_destroyed()
                            {
                                inline_out.push(b);
                                true
                            } else {
                                false
                            }
                        }
                        VaTarget::PlacedTexture(w) => {
                            if let Some(r) = w.upgrade()
                                && r.xbox_texture_backing
                                    .as_ref()
                                    .is_some_and(|b| !b.is_destroyed())
                            {
                                placed_out.push(r);
                                true
                            } else {
                                false
                            }
                        }
                        VaTarget::Buffer(w) => {
                            if let Some(r) = w.upgrade() {
                                buffers_out.push(r);
                                true
                            } else {
                                false
                            }
                        }
                    }
                } else {
                    true
                };
                if !keep && entry.end.saturating_sub(start) == self.max_len {
                    dropped_max = true;
                }
                keep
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
        } else if dropped_max {
            self.recompute_max_len();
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
        let backing_ptr = Arc::as_ptr(backing);
        self.classes[class].insert(
            start,
            len,
            VaTarget::InlineTexture(Arc::downgrade(backing)),
            Some(backing_ptr),
        );
    }

    pub(super) fn remove_inline_texture(&mut self, backing: &Arc<XboxTextureGuestBacking>) {
        let start = backing.base_addr as u64;
        let len = backing.layout.total_size as u64;
        if start == 0 || len == 0 {
            return;
        }
        let Some(end) = start.checked_add(len) else {
            return;
        };
        let class = size_class_for(len);
        let ptr = Arc::as_ptr(backing);
        let _ = self.classes[class].remove_matching(start, end, |t| t.matches_inline_ptr(ptr));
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
        let backing_ptr = Arc::as_ptr(backing);
        self.classes[class].insert(
            start,
            len,
            VaTarget::PlacedTexture(Arc::downgrade(res)),
            Some(backing_ptr),
        );
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn remove_placed_texture(&mut self, res: &Arc<ResourceInner>) {
        let Some(backing) = res.xbox_texture_backing.as_ref() else {
            return;
        };
        let start = backing.base_addr as u64;
        let len = backing.layout.total_size as u64;
        if start == 0 || len == 0 {
            return;
        }
        let Some(end) = start.checked_add(len) else {
            return;
        };
        let class = size_class_for(len);
        let ptr = Arc::as_ptr(res);
        let _ = self.classes[class].remove_matching(start, end, |t| t.matches_placed_ptr(ptr));
    }

    pub(super) fn insert_buffer(&mut self, res: &Arc<ResourceInner>, addr: usize, size: usize) {
        let start = addr as u64;
        let len = size as u64;
        if start == 0 || len == 0 || start.checked_add(len).is_none() {
            return;
        }
        let class = size_class_for(len);
        self.classes[class].insert(start, len, VaTarget::Buffer(Arc::downgrade(res)), None);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn remove_buffer(&mut self, res: &Arc<ResourceInner>, addr: usize, size: usize) {
        let start = addr as u64;
        let len = size as u64;
        if start == 0 || len == 0 {
            return;
        }
        let Some(end) = start.checked_add(len) else {
            return;
        };
        let class = size_class_for(len);
        let ptr = Arc::as_ptr(res);
        let _ = self.classes[class].remove_matching(start, end, |t| t.matches_buffer_ptr(ptr));
    }

    /// Sweep all size classes, drop dead `Weak` entries and destroyed backings, and recompute
    /// each class's `max_len` tightly. Returns the number of entries removed.
    pub(super) fn prune_dead_and_recompute_max_len(&mut self) -> usize {
        let mut pruned = 0usize;
        for class in &mut self.classes {
            pruned = pruned.saturating_add(class.prune_dead_and_recompute_max_len());
        }
        pruned
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.classes
            .iter()
            .map(|c| c.by_start.values().map(Vec::len).sum::<usize>())
            .sum()
    }

    #[cfg(test)]
    pub(super) fn max_len_for_size(&self, len: u64) -> u64 {
        self.classes[size_class_for(len)].max_len
    }

    /// Collect all live tracked inline textures, placed textures, and `GuestVaSync` buffers
    /// overlapping any of the sorted, coalesced `(guest_va, byte_len)` spans.
    ///
    /// Deduplicates results across multiple notified spans and across `placed_textures` vs
    /// `inline_textures` (preferring the placed entry when both resolve to the same backing).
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
        if !out.placed_textures.is_empty() && !out.inline_textures.is_empty() {
            let placed_backings: HashSet<*const XboxTextureGuestBacking> = out
                .placed_textures
                .iter()
                .filter_map(|r| r.xbox_texture_backing.as_ref().map(Arc::as_ptr))
                .collect();
            if !placed_backings.is_empty() {
                out.inline_textures
                    .retain(|b| !placed_backings.contains(&Arc::as_ptr(b)));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exports::GuestVirtualAllocation;
    use crate::resource::{
        GuestVaSync, ResourceHandle, UploadTracker, compute_xbox_texture_layout,
        new_resource_with_guest_va_sync, new_resource_with_xbox_texture_backing,
    };
    use crate::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
    };

    fn make_backing(
        host: &Arc<dyn HostGpu>,
        tracker: &UploadTracker,
        base: usize,
        width: u32,
        height: u32,
    ) -> (
        Arc<XboxTextureGuestBacking>,
        D3D12_RESOURCE_DESC,
        gantry_host_api::TextureId,
    ) {
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: u64::from(width),
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("valid tiled layout");
        let total = layout.total_size;
        let tex_id = host
            .create_texture(
                &TextureDesc::texture_2d(
                    width,
                    height,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        sampled: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .with_mips(layout.mip_levels)
                .starting_in(ResourceState::ShaderResource),
            )
            .unwrap();
        let query = Arc::new(move |addr: usize| {
            (addr >= base && addr < base.saturating_add(total)).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: total,
                region_base: base,
                region_size: total,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        });
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            query,
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            ResourceState::ShaderResource,
            Arc::clone(tracker.staging_reaper()),
        ));
        (backing, rd, tex_id)
    }

    fn make_placed_tex(
        host: &Arc<dyn HostGpu>,
        tracker: &UploadTracker,
        backing: &Arc<XboxTextureGuestBacking>,
        rd: D3D12_RESOURCE_DESC,
        tex_id: gantry_host_api::TextureId,
    ) -> crate::com::ComPtr<crate::resource::ID3D12Resource> {
        new_resource_with_xbox_texture_backing(
            Arc::clone(host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_DEFAULT,
                ..D3D12_HEAP_PROPERTIES::default()
            },
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            backing.base_addr as u64,
            tracker,
            Arc::clone(backing),
            Box::new(|| {}),
        )
    }

    fn make_buffer(
        host: &Arc<dyn HostGpu>,
        tracker: &UploadTracker,
        base: usize,
        size: usize,
    ) -> crate::com::ComPtr<crate::resource::ID3D12Resource> {
        let buf_id = host
            .create_buffer(
                &BufferDesc::new(
                    size as u64,
                    BufferUsage {
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        let desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: size as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let query = Arc::new(move |addr: usize| {
            (addr >= base && addr < base.saturating_add(size)).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: size,
                region_base: base,
                region_size: size,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        });
        new_resource_with_guest_va_sync(
            Arc::clone(host),
            ResourceHandle::Buffer(buf_id),
            desc,
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_UPLOAD,
                ..D3D12_HEAP_PROPERTIES::default()
            },
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            base as u64,
            tracker,
            GuestVaSync::with_initial(base, size, query, vec![0u8; size]),
        )
    }

    #[test]
    fn cross_kind_placed_and_inline_dedup_in_both_orders() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
        let (backing, rd, tex_id) = make_backing(&host, &tracker, 0x1000_0000, 64, 64);
        let placed = make_placed_tex(&host, &tracker, &backing, rd, tex_id);
        let total = backing.layout.total_size;

        // Order A: placed first, then inline -> single entry, placed preferred.
        let mut idx_a = VaRangeIndex::default();
        idx_a.insert_placed_texture(&placed.state.inner);
        idx_a.insert_inline_texture(&backing);
        assert_eq!(idx_a.len(), 1);
        let hits_a = idx_a.collect_overlapping_all(&[(0x1000_0000, total)]);
        assert_eq!(hits_a.placed_textures.len(), 1);
        assert!(hits_a.inline_textures.is_empty());

        // Order B: inline first, then placed -> replaced in place, single entry, placed preferred.
        let mut idx_b = VaRangeIndex::default();
        idx_b.insert_inline_texture(&backing);
        idx_b.insert_placed_texture(&placed.state.inner);
        assert_eq!(idx_b.len(), 1);
        let hits_b = idx_b.collect_overlapping_all(&[(0x1000_0000, total)]);
        assert_eq!(hits_b.placed_textures.len(), 1);
        assert!(hits_b.inline_textures.is_empty());
    }

    #[test]
    fn collect_overlapping_all_dedups_cross_kind_defense_in_depth() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
        let (backing, rd, tex_id) = make_backing(&host, &tracker, 0x2000_0000, 64, 64);
        let placed = make_placed_tex(&host, &tracker, &backing, rd, tex_id);
        let total = backing.layout.total_size as u64;

        let mut idx = VaRangeIndex::default();
        let class = size_class_for(total);
        idx.classes[class]
            .by_start
            .entry(0x2000_0000)
            .or_default()
            .extend([
                VaIndexEntry {
                    end: 0x2000_0000 + total,
                    target: VaTarget::InlineTexture(Arc::downgrade(&backing)),
                },
                VaIndexEntry {
                    end: 0x2000_0000 + total,
                    target: VaTarget::PlacedTexture(Arc::downgrade(&placed.state.inner)),
                },
            ]);
        idx.classes[class].max_len = total;

        let hits = idx.collect_overlapping_all(&[(0x2000_0000, total as usize)]);
        assert_eq!(hits.placed_textures.len(), 1);
        assert!(hits.inline_textures.is_empty());
    }

    #[test]
    fn remove_placed_and_buffer_shrink_max_len() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

        // All three live in size class 0 (`<= 64 KiB`).
        let (small_b, small_rd, small_id) = make_backing(&host, &tracker, 0x3000_0000, 32, 32);
        let small_len = small_b.layout.total_size as u64;
        let small_placed = make_placed_tex(&host, &tracker, &small_b, small_rd, small_id);

        let (large_b, large_rd, large_id) = make_backing(&host, &tracker, 0x3100_0000, 128, 128);
        let large_len = large_b.layout.total_size as u64;
        assert!(large_len > small_len && large_len <= 64 << 10);
        let large_placed = make_placed_tex(&host, &tracker, &large_b, large_rd, large_id);

        let mid_len = (small_len + large_len) / 2;
        let buf = make_buffer(&host, &tracker, 0x3200_0000, mid_len as usize);

        let mut idx = VaRangeIndex::default();
        idx.insert_placed_texture(&small_placed.state.inner);
        idx.insert_placed_texture(&large_placed.state.inner);
        idx.insert_buffer(&buf.state.inner, 0x3200_0000, mid_len as usize);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.max_len_for_size(small_len), large_len);

        idx.remove_placed_texture(&large_placed.state.inner);
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.max_len_for_size(small_len), mid_len);

        idx.remove_buffer(&buf.state.inner, 0x3200_0000, mid_len as usize);
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.max_len_for_size(small_len), small_len);

        idx.remove_placed_texture(&small_placed.state.inner);
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.max_len_for_size(small_len), 0);
    }

    #[test]
    fn prune_dead_and_recompute_max_len_drops_dead_and_destroyed() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

        let (small_b, _, _) = make_backing(&host, &tracker, 0x4000_0000, 32, 32);
        let small_len = small_b.layout.total_size as u64;
        let (dead_placed_b, dead_placed_rd, dead_placed_id) =
            make_backing(&host, &tracker, 0x4100_0000, 128, 128);
        let large_len = dead_placed_b.layout.total_size as u64;
        let dead_placed = make_placed_tex(
            &host,
            &tracker,
            &dead_placed_b,
            dead_placed_rd,
            dead_placed_id,
        );
        let (destroyed_b, _, _) = make_backing(&host, &tracker, 0x4200_0000, 128, 128);

        let mut idx = VaRangeIndex::default();
        idx.insert_inline_texture(&small_b);
        idx.insert_placed_texture(&dead_placed.state.inner);
        idx.insert_inline_texture(&destroyed_b);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.max_len_for_size(small_len), large_len);

        drop(dead_placed);
        destroyed_b.mark_destroyed();

        let pruned = idx.prune_dead_and_recompute_max_len();
        assert_eq!(pruned, 2);
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.max_len_for_size(small_len), small_len);
    }
}
