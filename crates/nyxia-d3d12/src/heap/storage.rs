//! CPU descriptor slot storage, backing allocations, and `HeapEntry`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use gantry_host_api::descriptor::Descriptor;
use gantry_host_api::resource::Format;
use gantry_host_api::{BufferId, DescriptorHeapId, TextureId, TextureViewId};

use rustc_hash::FxBuildHasher;

use crate::com::{E_OUTOFMEMORY, HRESULT};
use crate::exports::{DirtyPagePoll, WatchedBufferMemory};
use crate::placement::PlacementBacking;
use crate::resource::coalesce_dirty_pages;
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};

use super::encoding::{DESCRIPTOR_HANDLE_INCREMENT, MAX_DESCRIPTOR_HEAP_DESCRIPTORS};
#[cfg(doc)]
use super::registry::DescriptorRegistry;

/// One CPU-addressable 32-byte descriptor slot in a heap's backing storage.
///
/// Backed by four [`AtomicU64`] words so Xbox-origin opaque descriptor token writes and
/// concurrent guest CPU reads/copies are data-race-free under Rust's memory model.
/// On Windows-origin devices the words remain zero.
#[repr(C, align(32))]
pub(crate) struct CpuDescriptorSlotStorage {
    words: [AtomicU64; 4],
}

impl CpuDescriptorSlotStorage {
    #[inline]
    fn zeroed() -> Self {
        Self {
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    #[inline]
    pub(super) fn write_words(&self, words: [u64; 4]) {
        // Publish payload and checksum before the magic word with Release ordering.
        self.words[3].store(words[3], Ordering::Relaxed);
        self.words[2].store(words[2], Ordering::Relaxed);
        self.words[1].store(words[1], Ordering::Relaxed);
        self.words[0].store(words[0], Ordering::Release);
    }

    #[inline]
    pub(crate) fn load_word0(&self) -> u64 {
        self.words[0].load(Ordering::Acquire)
    }
}

const _: () = assert!(
    size_of::<CpuDescriptorSlotStorage>() == DESCRIPTOR_HANDLE_INCREMENT
        && align_of::<CpuDescriptorSlotStorage>() == DESCRIPTOR_HANDLE_INCREMENT
);

#[cfg(test)]
thread_local! {
    static TEST_ALLOC_EVENTS: std::cell::RefCell<Vec<&'static str>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn record_test_alloc_event(event: &'static str) {
    TEST_ALLOC_EVENTS.with(|events| events.borrow_mut().push(event));
}

#[cfg(test)]
pub(crate) fn take_test_alloc_events() -> Vec<&'static str> {
    TEST_ALLOC_EVENTS.with(|events| events.borrow_mut().split_off(0))
}

/// Fallibly allocate only the local CPU-side descriptor mirror (`Vec<CpuDescriptorSlot>`).
///
/// Used for placed heaps, where guest memory owns the 32-byte CPU descriptor range and Nyxia
/// allocates no [`CpuDescriptorSlotStorage`]. Capacity failure maps to `E_OUTOFMEMORY`.
pub(crate) fn try_alloc_descriptor_heap_mirror(
    count: u32,
) -> Result<Vec<CpuDescriptorSlot>, HRESULT> {
    if count > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return Err(E_OUTOFMEMORY);
    }
    #[cfg(test)]
    record_test_alloc_event("mirror-alloc");
    let count = count as usize;
    let mut mirror = Vec::new();
    mirror.try_reserve_exact(count).map_err(|_| E_OUTOFMEMORY)?;
    mirror.resize(count, CpuDescriptorSlot::Empty);
    Ok(mirror)
}

/// Fallibly allocate CPU-addressable descriptor backing and its CPU-side mirror.
///
/// Both allocations use `try_reserve_exact`; capacity failure maps to `E_OUTOFMEMORY`.
pub(crate) fn try_alloc_descriptor_heap_storage(
    count: u32,
) -> Result<(Box<[CpuDescriptorSlotStorage]>, Vec<CpuDescriptorSlot>), HRESULT> {
    if count > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return Err(E_OUTOFMEMORY);
    }
    #[cfg(test)]
    record_test_alloc_event("storage-alloc");
    let count_usize = count as usize;
    let mut storage = Vec::new();
    storage
        .try_reserve_exact(count_usize)
        .map_err(|_| E_OUTOFMEMORY)?;
    storage.resize_with(count_usize, CpuDescriptorSlotStorage::zeroed);
    let mirror = try_alloc_descriptor_heap_mirror(count)?;
    Ok((storage.into_boxed_slice(), mirror))
}

/// Fallibly allocate the compact `last_synced` token-id array for an Xbox shader-visible heap.
///
/// Non-shader-visible, RTV/DSV, and Windows-origin heaps return an empty `Vec` (0 extra bytes).
pub(crate) fn try_alloc_descriptor_heap_last_synced(
    desc: &D3D12_DESCRIPTOR_HEAP_DESC,
    allocate: bool,
) -> Result<super::SyncedWords, HRESULT> {
    let shader_visible = desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    let shader_type = desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    if !allocate || !shader_visible || !shader_type {
        return Ok(Default::default());
    }
    if desc.num_descriptors > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return Err(E_OUTOFMEMORY);
    }
    super::SyncedWords::try_new(desc.num_descriptors as usize).ok_or(E_OUTOFMEMORY)
}

/// Allocate a local descriptor-heap backing while cleaning up a created host heap on failure.
///
/// `allocate` performs the fallible local storage/mirror allocation. If it returns `Err(hr)`,
/// `release_host_heap` is called exactly once for a `Some(host_heap)` ID and never for `None`,
/// then `Err(hr)` is returned unchanged. On success the host heap is left live and no release
/// callback runs.
pub(crate) fn try_alloc_descriptor_heap_backing_or_release<B, A, R>(
    host_heap: Option<DescriptorHeapId>,
    allocate: A,
    release_host_heap: R,
) -> Result<B, HRESULT>
where
    A: FnOnce() -> Result<B, HRESULT>,
    R: FnOnce(DescriptorHeapId),
{
    match allocate() {
        Ok(allocated) => Ok(allocated),
        Err(hr) => {
            if let Some(id) = host_heap {
                release_host_heap(id);
            }
            Err(hr)
        }
    }
}

/// Allocate local descriptor heap storage while cleaning up a created host heap on failure.
///
/// Compatibility wrapper over [`try_alloc_descriptor_heap_backing_or_release`] retained for
/// existing callers and tests.
#[cfg(test)]
pub(crate) fn try_alloc_descriptor_heap_storage_or_release<A, R>(
    count: u32,
    host_heap: Option<DescriptorHeapId>,
    allocate: A,
    release_host_heap: R,
) -> Result<(Box<[CpuDescriptorSlotStorage]>, Vec<CpuDescriptorSlot>), HRESULT>
where
    A: FnOnce(u32) -> Result<(Box<[CpuDescriptorSlotStorage]>, Vec<CpuDescriptorSlot>), HRESULT>,
    R: FnOnce(DescriptorHeapId),
{
    try_alloc_descriptor_heap_backing_or_release(host_heap, || allocate(count), release_host_heap)
}

/// Descriptor stored in a CPU-managed slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpuDescriptorSlot {
    /// Empty / unwritten slot.
    Empty,
    /// Explicitly initialized null render-target view (`CreateRenderTargetView(NULL, desc, dest)`).
    NullRtv,
    /// Explicitly initialized null depth-stencil view (`CreateDepthStencilView(NULL, desc, dest)`).
    NullDsv,
    /// Render target view.
    Rtv {
        /// Gantry texture view ID.
        view: TextureViewId,
        /// Underlying texture ID.
        texture: TextureId,
        /// View format.
        format: Format,
        /// Width in texels.
        width: u32,
        /// Height in texels.
        height: u32,
        /// Base mip slice used to create the view.
        mip: u32,
    },
    /// Depth/stencil view.
    Dsv {
        /// Gantry texture view ID.
        view: TextureViewId,
        /// Underlying texture ID.
        texture: TextureId,
        /// View format.
        format: Format,
        /// Base mip slice used to create the view.
        mip: u32,
        /// First array slice used to create the view.
        base_layer: u32,
        /// Number of array slices covered by the view.
        layer_count: u32,
        /// Backing resource `DXGI_FORMAT` (for diagnostics).
        res_dxgi_fmt: u32,
        /// Backing resource `D3D12_RESOURCE_FLAGS` (for diagnostics).
        res_flags: u32,
    },
    /// Shader-visible or staging CBV/SRV/UAV/Sampler descriptor.
    Shader(Descriptor),
}

/// Host-owned CPU descriptor backing: either write-watched OS pages (when available for Xbox
/// shader-visible heaps) or a plain heap allocation.
pub(crate) enum OwnedHeapBacking {
    Heap(Box<[CpuDescriptorSlotStorage]>),
    Watched {
        memory: Box<dyn WatchedBufferMemory>,
        num_descriptors: usize,
    },
}

impl OwnedHeapBacking {
    #[inline]
    pub(crate) fn as_ptr(&self) -> *const CpuDescriptorSlotStorage {
        match self {
            Self::Heap(storage) => storage.as_ptr(),
            Self::Watched { memory, .. } => memory.base_addr() as *const CpuDescriptorSlotStorage,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Heap(storage) => storage.len(),
            Self::Watched {
                num_descriptors, ..
            } => *num_descriptors,
        }
    }

    #[inline]
    pub(crate) fn get(&self, index: usize) -> Option<&CpuDescriptorSlotStorage> {
        self.as_slice().get(index)
    }

    #[inline]
    pub(crate) fn get_range(
        &self,
        range: std::ops::Range<usize>,
    ) -> Option<&[CpuDescriptorSlotStorage]> {
        self.as_slice().get(range)
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[CpuDescriptorSlotStorage] {
        match self {
            Self::Heap(storage) => storage,
            Self::Watched {
                memory,
                num_descriptors,
            } => {
                if *num_descriptors == 0 {
                    return &[];
                }
                // SAFETY: `OwnedHeapBacking::Watched` is constructed only when
                // `memory.base_addr()` is non-null, 32-byte aligned, and
                // `memory.capacity() >= num_descriptors * 32`, remaining committed until dropped.
                unsafe {
                    std::slice::from_raw_parts(
                        memory.base_addr() as *const CpuDescriptorSlotStorage,
                        *num_descriptors,
                    )
                }
            }
        }
    }

    #[inline]
    pub(crate) fn is_watched(&self) -> bool {
        matches!(self, Self::Watched { .. })
    }

    /// Poll dirty OS pages with reset-before-read and coalesce them into merged `(start_slot,
    /// count)` descriptor ranges. Returns `None` on unwatched heaps or dirty-tracking overflow
    /// (signalling the caller to perform a full scan).
    pub(crate) fn poll_dirty_slot_ranges(&self, total_slots: u32) -> Option<Vec<(u32, u32)>> {
        let Self::Watched {
            memory,
            num_descriptors,
        } = self
        else {
            return None;
        };
        let logical_bytes = (*num_descriptors).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)?;
        let mut addrs = match memory.poll_dirty_pages(true) {
            DirtyPagePoll::Pages(addrs) => addrs,
            DirtyPagePoll::Overflow => return None,
        };
        if addrs.is_empty() {
            return Some(Vec::new());
        }
        let spans = coalesce_dirty_pages(
            &mut addrs,
            memory.base_addr(),
            memory.capacity(),
            memory.page_size(),
            logical_bytes,
        )?;
        let total = total_slots as usize;
        let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
        for span in spans {
            let start_slot = (span.start / DESCRIPTOR_HANDLE_INCREMENT).min(total);
            let end_slot = span.end.div_ceil(DESCRIPTOR_HANDLE_INCREMENT).min(total);
            if start_slot >= end_slot {
                continue;
            }
            let s = start_slot as u32;
            let e = end_slot as u32;
            if let Some(last) = ranges.last_mut() {
                let last_end = last.0.saturating_add(last.1);
                if s <= last_end {
                    last.1 = last_end.max(e).saturating_sub(last.0);
                    continue;
                }
            }
            ranges.push((s, e - s));
        }
        Some(ranges)
    }
}

/// Mutually exclusive CPU backing for one descriptor heap entry.
pub(crate) enum HeapCpuBacking {
    /// Host-owned, zero-initialized 32-byte descriptor slots allocated by Nyxia.
    Owned(OwnedHeapBacking),
    /// Guest-owned placement address/range registered by value; never read/written/freed.
    Placed(PlacementBacking),
}

/// Subresource metadata recorded for a `TEXTURE2D` / `TEXTURE2DARRAY` UAV descriptor slot.
///
/// Stored in a sparse side table on [`HeapEntry`] so existing [`CpuDescriptorSlot::Shader`]
/// matches remain unchanged and non-UAV heaps incur zero extra slot allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UavTextureSubresource {
    /// First mip level addressed by the view.
    pub base_mip: u32,
    /// First array slice addressed by the view.
    pub base_layer: u32,
    /// Number of array slices addressed by the view.
    pub layer_count: u32,
}

/// Sparse buffer-view provenance metadata recorded on `CBV_SRV_UAV` descriptor slots so
/// `ShadowArena` mode can reconcile descriptor-table buffer views against
/// [`crate::cmdlist::SlabOwnershipMap`] without touching `is_rtas` views (`#1066`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferViewMeta {
    /// Backing host buffer ID (e.g. UMA slab `BufferId`), or `None` when unresolved / RTAS.
    pub slab_id: Option<BufferId>,
    /// Byte offset inside `slab_id`.
    pub slab_offset: u64,
    /// Logical byte size of the view (`0` for RTAS or null views).
    pub size: u64,
    /// Structured buffer stride in bytes (`0` for raw/typed views).
    pub stride: u32,
    /// Typed buffer view format (`None` for raw/structured views).
    pub format: Option<Format>,
    /// `true` for UAV buffer views (`CreateUnorderedAccessView*`).
    pub is_uav: bool,
    /// `true` for raytracing acceleration structure SRVs (must stay raw guest VA for `F_va`).
    pub is_rtas: bool,
    /// Original guest virtual address of the view (`0` when unknown / Windows host BDA).
    pub guest_va: u64,
    /// Original host BDA written before any shadow redirection.
    pub guest_host_bda: u64,
    /// Whether the host descriptor slot currently points at `S_shadow`.
    pub currently_shadow: bool,
}

impl BufferViewMeta {
    /// Normalize mutable shadow state for immutable Xbox descriptor-token deduplication.
    #[inline]
    #[must_use]
    pub(crate) const fn normalized_for_token(mut self) -> Self {
        self.currently_shadow = false;
        self
    }
}

/// MSB packed into [`HeapEntry::last_reconciled_shadow_gen`] indicating that at least one
/// `buffer_view_meta` slot on this heap currently points at `S_shadow` (`#1084`).
pub(crate) const SHADOW_RECONCILED_PATCHED_FLAG: u64 = 1u64 << 63;

/// Mask extracting the reconciled `ShadowArenaOwner::generation()` bits from
/// [`HeapEntry::last_reconciled_shadow_gen`] (`#1084`).
pub(crate) const SHADOW_RECONCILED_GEN_MASK: u64 = !SHADOW_RECONCILED_PATCHED_FLAG;

/// A side table keyed by slot index, written for every descriptor a submission mirrors: the
/// hasher is the cheap one, the keys being small integers.
pub(crate) type SlotMap<V> = HashMap<u32, V, FxBuildHasher>;

/// Inline small set of descriptor slot indices for reverse indexes (`texture_view_slots`,
/// `buffer_bda_slots`). Avoids a heap-allocated `HashSet` for the common single-slot case.
#[derive(Clone, Debug, Default)]
pub(crate) enum SlotSet {
    #[default]
    Empty,
    One(u32),
    Many(Box<HashSet<u32, FxBuildHasher>>),
}

impl SlotSet {
    #[inline]
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Many(set) => set.len(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn contains(&self, slot: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::One(only) => *only == slot,
            Self::Many(set) => set.contains(&slot),
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, slot: u32) -> bool {
        match self {
            Self::Empty => {
                *self = Self::One(slot);
                true
            }
            Self::One(existing) => {
                if *existing == slot {
                    return false;
                }
                let mut set = HashSet::with_capacity_and_hasher(2, FxBuildHasher);
                set.insert(*existing);
                set.insert(slot);
                *self = Self::Many(Box::new(set));
                true
            }
            Self::Many(set) => set.insert(slot),
        }
    }

    #[inline]
    pub(crate) fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::One(existing) => {
                if *existing == slot {
                    *self = Self::Empty;
                    true
                } else {
                    false
                }
            }
            Self::Many(set) => {
                if !set.remove(&slot) {
                    return false;
                }
                match set.len() {
                    0 => *self = Self::Empty,
                    1 => {
                        if let Some(&only) = set.iter().next() {
                            *self = Self::One(only);
                        }
                    }
                    _ => {}
                }
                true
            }
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> SlotSetIter<'_> {
        match self {
            Self::Empty => SlotSetIter::Empty,
            Self::One(slot) => SlotSetIter::One(std::iter::once(*slot)),
            Self::Many(set) => SlotSetIter::Many(set.iter()),
        }
    }
}

pub(crate) enum SlotSetIter<'a> {
    Empty,
    One(std::iter::Once<u32>),
    Many(std::collections::hash_set::Iter<'a, u32>),
}

impl Iterator for SlotSetIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::One(iter) => iter.next(),
            Self::Many(iter) => iter.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::One(iter) => iter.size_hint(),
            Self::Many(iter) => iter.size_hint(),
        }
    }
}

impl ExactSizeIterator for SlotSetIter<'_> {}

pub(crate) enum SlotSetIntoIter {
    Empty,
    One(std::iter::Once<u32>),
    Many(std::collections::hash_set::IntoIter<u32>),
}

impl Iterator for SlotSetIntoIter {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::One(iter) => iter.next(),
            Self::Many(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::One(iter) => iter.size_hint(),
            Self::Many(iter) => iter.size_hint(),
        }
    }
}

impl ExactSizeIterator for SlotSetIntoIter {}

impl<'a> IntoIterator for &'a SlotSet {
    type Item = u32;
    type IntoIter = SlotSetIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for SlotSet {
    type Item = u32;
    type IntoIter = SlotSetIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => SlotSetIntoIter::Empty,
            Self::One(slot) => SlotSetIntoIter::One(std::iter::once(slot)),
            Self::Many(set) => SlotSetIntoIter::Many((*set).into_iter()),
        }
    }
}

/// The slots that name each texture view.
pub(crate) type ViewSlots = HashMap<TextureViewId, SlotSet, FxBuildHasher>;

/// Sparse reverse index mapping each non-zero host buffer device address to the slots naming it.
pub(crate) type BufferBdaSlots = BTreeMap<u64, SlotSet>;

/// Per-heap backing entry stored in [`DescriptorRegistry`].
pub struct HeapEntry {
    /// Heap description.
    pub desc: D3D12_DESCRIPTOR_HEAP_DESC,
    /// Optional Gantry `HostGpu` descriptor heap (for `CBV_SRV_UAV` and `SAMPLER`),
    /// wrapped in [`crate::host_handle::OwnedDescriptorHeap`] so retaining `Arc<HeapEntry>`
    /// keeps the host heap alive until the last reference drops and retires to the
    /// device-scoped [`crate::host_handle::DeferredHostHandleReaper`].
    pub host_heap: Option<Arc<crate::host_handle::OwnedDescriptorHeap>>,
    /// Who may write which slot, on the host and in `slots`.
    pub order: super::SlotOrder,
    /// CPU-side slot mirror (used for RTV/DSV and descriptor validation).
    pub slots: RwLock<Vec<CpuDescriptorSlot>>,
    /// Sparse reverse index mapping each live [`TextureViewId`] stored in `CBV_SRV_UAV` `slots`
    /// (`Descriptor::Texture` / `Descriptor::StorageTexture`) to the slot indices referencing it,
    /// eliminating full-heap linear scans during [`DescriptorRegistry::scrub_texture_views`].
    ///
    /// Lock order: acquired strictly AFTER `slots` (never reverse).
    pub(crate) texture_view_slots: RwLock<ViewSlots>,
    /// Sparse reverse index mapping each non-zero host buffer device address stored in
    /// `CBV_SRV_UAV` `slots` (`Descriptor::Buffer`) to the slot indices referencing it, enabling
    /// O(log N + K) range invalidation and reap-time host scrubbing without scanning full heaps.
    ///
    /// Lock order: acquired strictly AFTER `slots` and `texture_view_slots` (never reverse).
    pub(crate) buffer_bda_slots: RwLock<BufferBdaSlots>,
    /// Sparse per-slot subresource metadata for `TEXTURE2D` / `TEXTURE2DARRAY` UAV views.
    pub(crate) uav_subresources: RwLock<SlotMap<UavTextureSubresource>>,
    /// Sparse per-slot buffer-view metadata for `ShadowArena` descriptor reconciliation (`#1066`).
    pub(crate) buffer_view_meta: RwLock<SlotMap<BufferViewMeta>>,
    /// Last `ShadowArenaOwner::generation()` reconciled on this heap (`0` = never / dirty).
    pub(crate) last_reconciled_shadow_gen: AtomicU64,
    /// Compact packed `(token_id | (generation << 32))` mirror state for Xbox shader-visible
    /// CBV/SRV/UAV and Sampler heaps; empty (0 bytes) for CPU-only, RTV/DSV, and Windows heaps.
    pub(crate) last_synced: super::SyncedWords,
    pub(crate) cpu_backing: HeapCpuBacking,
    pub(crate) com_ptr: AtomicUsize,
    /// Which of a placed heap's pages were written, where that is tracked.
    pub(crate) tracking: super::tracked::HeapTracking,
}

impl HeapEntry {
    /// Return the underlying host [`DescriptorHeapId`], if this heap has host backing.
    #[inline]
    #[must_use]
    pub fn host_heap_id(&self) -> Option<DescriptorHeapId> {
        self.host_heap.as_ref().map(|h| h.id())
    }

    /// Last `ShadowArenaOwner::generation()` reconciled onto this heap (`0` = never / dirty),
    /// excluding the packed [`SHADOW_RECONCILED_PATCHED_FLAG`] bit (`#1084`).
    #[inline]
    #[must_use]
    pub(crate) fn last_reconciled_shadow_gen(&self) -> u64 {
        self.last_reconciled_shadow_gen.load(Ordering::Acquire) & SHADOW_RECONCILED_GEN_MASK
    }

    /// Whether at least one `buffer_view_meta` slot on this heap currently points at `S_shadow`
    /// (`#1084`).
    #[inline]
    #[must_use]
    pub(crate) fn has_shadow_patched_slots(&self) -> bool {
        (self.last_reconciled_shadow_gen.load(Ordering::Acquire) & SHADOW_RECONCILED_PATCHED_FLAG)
            != 0
    }

    /// Store the reconciled `ShadowArenaOwner::generation()` together with whether any slot on
    /// this heap currently points at `S_shadow` (`#1084`).
    #[inline]
    pub(crate) fn set_reconciled_shadow_state(&self, shadow_gen: u64, has_patched: bool) {
        let mut packed = shadow_gen & SHADOW_RECONCILED_GEN_MASK;
        if has_patched {
            packed |= SHADOW_RECONCILED_PATCHED_FLAG;
        }
        self.last_reconciled_shadow_gen
            .store(packed, Ordering::Release);
    }

    /// Update only the `has_shadow_patched_slots` bit without advancing the reconciled generation
    /// (used when a partial pass skipped a slot and the next submit must retry) (`#1084`).
    #[inline]
    pub(crate) fn set_shadow_patched_flag(&self, has_patched: bool) {
        if has_patched {
            self.last_reconciled_shadow_gen
                .fetch_or(SHADOW_RECONCILED_PATCHED_FLAG, Ordering::AcqRel);
        } else {
            self.last_reconciled_shadow_gen
                .fetch_and(!SHADOW_RECONCILED_PATCHED_FLAG, Ordering::AcqRel);
        }
    }

    /// Mark this heap's reconciled shadow generation dirty (`0`) while preserving
    /// [`SHADOW_RECONCILED_PATCHED_FLAG`] so previously patched slots remain tracked (`#1084`).
    #[inline]
    pub(crate) fn clear_reconciled_shadow_gen_preserving_patched(&self) {
        self.last_reconciled_shadow_gen
            .fetch_and(SHADOW_RECONCILED_PATCHED_FLAG, Ordering::AcqRel);
    }

    /// Update `texture_view_slots` when `slots[slot]` transitions from `old` to `new`.
    ///
    /// Lock order: caller holds `self.slots.write()`, never reverse.
    pub(crate) fn track_texture_view_slot_change(
        &self,
        slot: u32,
        old: CpuDescriptorSlot,
        new: CpuDescriptorSlot,
    ) {
        let old_view = slot_texture_view_id(old);
        let new_view = slot_texture_view_id(new);
        if old_view == new_view {
            return;
        }
        let mut index = self
            .texture_view_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        apply_texture_view_slot_change(&mut index, slot, old_view, new_view);
    }

    /// Update `buffer_bda_slots` when `slots[slot]` transitions from `old` to `new`.
    ///
    /// Lock order: caller holds `self.slots.write()` (and not `buffer_bda_slots`), never reverse.
    pub(crate) fn track_buffer_bda_slot_change(
        &self,
        slot: u32,
        old: CpuDescriptorSlot,
        new: CpuDescriptorSlot,
    ) {
        let old_bda = slot_buffer_bda(old);
        let new_bda = slot_buffer_bda(new);
        if old_bda == new_bda {
            return;
        }
        let mut index = self
            .buffer_bda_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        apply_buffer_bda_slot_change(&mut index, slot, old_bda, new_bda);
    }

    /// Replace `slots[slot]` with `new_slot` and keep `texture_view_slots` and `buffer_bda_slots`
    /// synchronized under the caller's `slots` write lock.
    #[inline]
    pub(crate) fn replace_slot_tracked(
        &self,
        slots: &mut [CpuDescriptorSlot],
        slot: u32,
        new_slot: CpuDescriptorSlot,
    ) -> bool {
        let Some(target) = slots.get_mut(slot as usize) else {
            return false;
        };
        let old = *target;
        *target = new_slot;
        self.track_texture_view_slot_change(slot, old, new_slot);
        self.track_buffer_bda_slot_change(slot, old, new_slot);
        if matches!(new_slot, CpuDescriptorSlot::Empty) {
            self.mark_slot_empty(slot);
        } else {
            self.mark_slot_written(slot);
        }
        true
    }

    /// Lock-free written-slot tracker for host-backed descriptor heaps (`None` for CPU-only
    /// heaps without a host descriptor heap).
    #[inline]
    pub(crate) fn written_slots(&self) -> Option<&crate::heap::WrittenSlotTracker> {
        self.host_heap
            .as_deref()
            .map(|h| h.written_slots(self.desc.num_descriptors))
    }

    /// Mark `slot` as proven written to the host and non-`Empty`.
    ///
    /// Caller must hold `self.slots` (read or write lock).
    #[inline]
    pub(crate) fn mark_slot_written(&self, slot: u32) {
        if let Some(tracker) = self.written_slots() {
            tracker.mark_written_slot(slot);
        }
    }

    /// Mark `slot` as unwritten (`CpuDescriptorSlot::Empty`).
    ///
    /// Caller must hold `self.slots.write()`.
    #[inline]
    pub(crate) fn mark_slot_empty(&self, slot: u32) {
        if let Some(tracker) = self.written_slots() {
            tracker.mark_empty_slot(slot);
        }
    }

    /// Convenience helper for tests inserting descriptors directly into a [`HeapEntry`] while
    /// keeping `texture_view_slots` synchronized with `slots`.
    #[cfg(test)]
    pub(crate) fn set_slot_tracked(&self, slot: u32, new_slot: CpuDescriptorSlot) -> bool {
        let mut slots = self.slots.write().unwrap_or_else(|p| p.into_inner());
        self.replace_slot_tracked(&mut slots, slot, new_slot)
    }

    /// Record or clear subresource metadata for a UAV descriptor slot.
    pub fn set_uav_subresource(&self, slot: u32, sub: Option<UavTextureSubresource>) {
        if sub.is_none()
            && self
                .uav_subresources
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty()
        {
            return;
        }
        let mut map = self
            .uav_subresources
            .write()
            .unwrap_or_else(|p| p.into_inner());
        match sub {
            Some(meta) => {
                map.insert(slot, meta);
            }
            None => {
                map.remove(&slot);
            }
        }
    }

    /// Look up subresource metadata for a UAV descriptor slot, if present.
    #[must_use]
    pub fn get_uav_subresource(&self, slot: u32) -> Option<UavTextureSubresource> {
        self.uav_subresources
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&slot)
            .copied()
    }

    /// Copy UAV subresource metadata from `[src_start..src_start + count)` in `src` to
    /// `[dst_start..dst_start + count)` in `self`, clearing destination entries whose source
    /// slot has no metadata.
    pub fn copy_uav_subresources_from(
        &self,
        src: &HeapEntry,
        src_start: u32,
        dst_start: u32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let snapshot: Vec<Option<UavTextureSubresource>> = {
            let src_map = src
                .uav_subresources
                .read()
                .unwrap_or_else(|p| p.into_inner());
            (0..count)
                .map(|i| src_map.get(&(src_start + i)).copied())
                .collect()
        };
        let mut dst_map = self
            .uav_subresources
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for (i, meta) in snapshot.into_iter().enumerate() {
            let dst_slot = dst_start + i as u32;
            match meta {
                Some(m) => {
                    dst_map.insert(dst_slot, m);
                }
                None => {
                    dst_map.remove(&dst_slot);
                }
            }
        }
    }

    /// Record or clear sparse buffer-view metadata for a `CBV_SRV_UAV` descriptor slot (`#1066`).
    pub fn set_buffer_view_meta(&self, slot: u32, meta: Option<BufferViewMeta>) {
        if meta.is_none()
            && self
                .buffer_view_meta
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty()
        {
            return;
        }
        let mut map = self
            .buffer_view_meta
            .write()
            .unwrap_or_else(|p| p.into_inner());
        match meta {
            Some(m) => {
                map.insert(slot, m);
                // Force next shadow reconciliation pass to inspect the newly written slot while
                // preserving the flag tracking whether other slots currently point at `S_shadow`.
                self.clear_reconciled_shadow_gen_preserving_patched();
            }
            None => {
                map.remove(&slot);
            }
        }
    }

    /// Look up sparse buffer-view metadata for `slot`, if present (`#1066`).
    #[must_use]
    pub fn get_buffer_view_meta(&self, slot: u32) -> Option<BufferViewMeta> {
        self.buffer_view_meta
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&slot)
            .copied()
    }

    /// Copy sparse buffer-view metadata from `[src_start..src_start + count)` in `src` to
    /// `[dst_start..dst_start + count)` in `self`, clearing destination entries whose source
    /// slot has no metadata (`#1066`).
    pub fn copy_buffer_view_meta_from(
        &self,
        src: &HeapEntry,
        src_start: u32,
        dst_start: u32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let snapshot: Vec<Option<BufferViewMeta>> = {
            let src_map = src
                .buffer_view_meta
                .read()
                .unwrap_or_else(|p| p.into_inner());
            if src_map.is_empty() {
                // Fast check: clear destination only if `self` actually holds entries.
                drop(src_map);
                let mut dst_map = self
                    .buffer_view_meta
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                if !dst_map.is_empty() {
                    for i in 0..count {
                        dst_map.remove(&(dst_start + i));
                    }
                }
                return;
            }
            (0..count)
                .map(|i| src_map.get(&(src_start + i)).copied())
                .collect()
        };
        let mut inserted_any = false;
        let mut dst_map = self
            .buffer_view_meta
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for (i, meta) in snapshot.into_iter().enumerate() {
            let dst_slot = dst_start + i as u32;
            match meta {
                Some(m) => {
                    dst_map.insert(dst_slot, m);
                    inserted_any = true;
                }
                None => {
                    dst_map.remove(&dst_slot);
                }
            }
        }
        if inserted_any {
            self.clear_reconciled_shadow_gen_preserving_patched();
        }
    }

    /// Address of the first CPU descriptor slot in this heap's backing storage.
    ///
    /// For an owned heap this is the host-allocated 32-byte-aligned slot storage pointer; for
    /// a placed heap it is the guest-owned placement address registered by value.
    #[must_use]
    pub fn cpu_base(&self) -> usize {
        match &self.cpu_backing {
            HeapCpuBacking::Owned(storage) => storage.as_ptr() as usize,
            HeapCpuBacking::Placed(backing) => backing.address,
        }
    }

    /// Validated `(base, byte_len)` CPU range of this heap, or `None` if an invariant is broken.
    ///
    /// Fails closed without panicking so registry lookups and overlap checks never accept a
    /// malformed range.
    #[must_use]
    pub(crate) fn cpu_range(&self) -> Option<(usize, usize)> {
        let expected_len = usize::try_from(self.desc.num_descriptors)
            .ok()?
            .checked_mul(DESCRIPTOR_HANDLE_INCREMENT)?;
        if expected_len == 0 {
            return None;
        }
        let (base, byte_len) = match &self.cpu_backing {
            HeapCpuBacking::Owned(storage) => (
                storage.as_ptr() as usize,
                storage.len().checked_mul(DESCRIPTOR_HANDLE_INCREMENT)?,
            ),
            HeapCpuBacking::Placed(backing) => (backing.address, backing.byte_len),
        };
        if base == 0
            || byte_len != expected_len
            || byte_len % DESCRIPTOR_HANDLE_INCREMENT != 0
            || base % DESCRIPTOR_HANDLE_INCREMENT != 0
        {
            return None;
        }
        base.checked_add(byte_len)?;
        Some((base, byte_len))
    }

    /// Whether this entry uses guest-owned placement backing.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_placed(&self) -> bool {
        matches!(self.cpu_backing, HeapCpuBacking::Placed(_))
    }

    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self {
            order: super::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 0,
                flags: 0,
                node_mask: 0,
            },
            host_heap: None,
            slots: RwLock::new(Vec::new()),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: RwLock::default(),
            buffer_view_meta: RwLock::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: Default::default(),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(Box::new([]))),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        }
    }

    /// Update the cached `last_synced` token word for `slot` when this heap tracks it.
    /// Call it last, after the slot itself has changed.
    #[inline]
    pub(crate) fn set_last_synced_word(&self, slot: u32, packed_w1: u64) {
        self.last_synced.set(slot as usize, packed_w1);
    }

    /// Static heap kind label for bounded diagnostic tracing.
    pub(super) const fn trace_kind(&self) -> &'static str {
        match self.desc.ty {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => "cbv_srv_uav",
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => "sampler",
            _ => "other",
        }
    }
}

/// Extract the [`TextureViewId`] referenced by a `CBV_SRV_UAV` shader texture descriptor slot.
#[inline]
pub(crate) fn slot_texture_view_id(slot: CpuDescriptorSlot) -> Option<TextureViewId> {
    match slot {
        CpuDescriptorSlot::Shader(Descriptor::Texture(view) | Descriptor::StorageTexture(view)) => {
            Some(view)
        }
        _ => None,
    }
}

/// Apply one `(old_view -> new_view)` transition for `slot` to a heap's reverse index.
#[inline]
pub(crate) fn apply_texture_view_slot_change(
    index: &mut ViewSlots,
    slot: u32,
    old_view: Option<TextureViewId>,
    new_view: Option<TextureViewId>,
) {
    if old_view == new_view {
        return;
    }
    if let Some(prev) = old_view
        && let Some(slot_set) = index.get_mut(&prev)
    {
        slot_set.remove(slot);
        if slot_set.is_empty() {
            index.remove(&prev);
        }
    }
    if let Some(next) = new_view {
        index.entry(next).or_default().insert(slot);
    }
}

/// Extract the non-zero host buffer device address referenced by a `CBV_SRV_UAV` shader buffer
/// descriptor slot (covers CBV, SRV, and UAV buffer views; ignores null `address == 0` and
/// size-0 RTAS SRVs, which store a guest VA rather than a host BDA).
#[inline]
pub(crate) fn slot_buffer_bda(slot: CpuDescriptorSlot) -> Option<u64> {
    match slot {
        CpuDescriptorSlot::Shader(Descriptor::Buffer(view))
            if view.address != 0 && view.size != 0 =>
        {
            Some(view.address)
        }
        _ => None,
    }
}

/// Apply one `(old_bda -> new_bda)` transition for `slot` to a heap's buffer-address reverse
/// index, removing empty address keys so the map stays compact.
#[inline]
pub(crate) fn apply_buffer_bda_slot_change(
    index: &mut BufferBdaSlots,
    slot: u32,
    old_bda: Option<u64>,
    new_bda: Option<u64>,
) {
    if old_bda == new_bda {
        return;
    }
    if let Some(prev) = old_bda
        && let Some(slot_set) = index.get_mut(&prev)
    {
        slot_set.remove(slot);
        if slot_set.is_empty() {
            index.remove(&prev);
        }
    }
    if let Some(next) = new_bda {
        index.entry(next).or_default().insert(slot);
    }
}

#[cfg(test)]
mod slot_set_tests {
    use super::SlotSet;

    #[test]
    fn slot_set_transitions_and_duplicates() {
        let mut set = SlotSet::default();
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert!(!set.contains(10));
        assert!(!set.remove(10));
        assert_eq!(set.iter().collect::<Vec<_>>(), Vec::<u32>::new());

        // 0 -> 1
        assert!(set.insert(10));
        assert!(matches!(set, SlotSet::One(10)));
        assert!(!set.is_empty());
        assert_eq!(set.len(), 1);
        assert!(set.contains(10));
        assert!(!set.contains(20));

        // Duplicate insert in One & remove non-member
        assert!(!set.insert(10));
        assert!(!set.remove(20));
        assert!(matches!(set, SlotSet::One(10)));
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![10]);

        // 1 -> 2 (promote to Many)
        assert!(set.insert(20));
        assert!(matches!(set, SlotSet::Many(_)));
        assert_eq!(set.len(), 2);
        assert!(set.contains(10) && set.contains(20));

        // Duplicate insert in Many & remove non-member
        assert!(!set.insert(20));
        assert!(!set.remove(30));
        assert_eq!(set.len(), 2);

        // 2 -> 3 -> 2
        assert!(set.insert(30));
        assert_eq!(set.len(), 3);
        let mut items: Vec<u32> = (&set).into_iter().collect();
        items.sort_unstable();
        assert_eq!(items, vec![10, 20, 30]);
        assert!(set.remove(20));
        assert_eq!(set.len(), 2);
        assert!(matches!(set, SlotSet::Many(_)));

        // 2 -> 1 (demote back to One)
        assert!(set.remove(10));
        assert!(matches!(set, SlotSet::One(30)));
        assert_eq!(set.len(), 1);
        assert!(set.contains(30));
        assert!(!set.contains(10));

        // Duplicate remove of already-removed member
        assert!(!set.remove(10));
        assert_eq!(set.len(), 1);

        // 1 -> 0
        assert!(set.remove(30));
        assert!(matches!(set, SlotSet::Empty));
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert_eq!(set.into_iter().collect::<Vec<_>>(), Vec::<u32>::new());

        // IntoIterator for One and Many
        let mut one = SlotSet::default();
        one.insert(7);
        assert_eq!(one.into_iter().collect::<Vec<_>>(), vec![7]);

        let mut many = SlotSet::default();
        many.insert(3);
        many.insert(9);
        let mut out: Vec<u32> = many.into_iter().collect();
        out.sort_unstable();
        assert_eq!(out, vec![3, 9]);
    }
}
