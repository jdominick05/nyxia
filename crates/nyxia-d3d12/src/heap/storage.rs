//! CPU descriptor slot storage, backing allocations, and `HeapEntry`.

use std::collections::{HashMap, HashSet, hash_map};
use std::marker::PhantomData;
use std::mem::{MaybeUninit, align_of, size_of};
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

    #[inline]
    pub(crate) fn load_words(&self) -> [u64; 4] {
        // Load the magic word with Acquire before payload and checksum, pairing with `write_words`.
        let w0 = self.words[0].load(Ordering::Acquire);
        let w1 = self.words[1].load(Ordering::Relaxed);
        let w2 = self.words[2].load(Ordering::Relaxed);
        let w3 = self.words[3].load(Ordering::Relaxed);
        [w0, w1, w2, w3]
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

/// Number of slot bits covered by one [`SlotMap`] page (`1 << 8` = 256 slots).
const SLOT_MAP_PAGE_SHIFT: u32 = 8;
const SLOT_MAP_PAGE_LEN: usize = 1 << SLOT_MAP_PAGE_SHIFT;
const SLOT_MAP_PAGE_MASK: usize = SLOT_MAP_PAGE_LEN - 1;
/// Number of `u64` words in a page's occupancy bitmask (`256 / 64 = 4`).
const SLOT_MAP_MASK_WORDS: usize = SLOT_MAP_PAGE_LEN / 64;
/// Maximum number of empty pages retained in [`SlotMap`]'s freelist to avoid alloc/free churn.
const SLOT_MAP_FREELIST_CAP: usize = 64;
/// Maximum number of empty 32-byte pages retained in [`PagedSlotBitSet`]'s freelist.
const BITSET_FREELIST_CAP: usize = 8;
/// Upper bound on outer page pointers for a descriptor heap (`MAX_DESCRIPTOR_HEAP_DESCRIPTORS / 256`).
const MAX_SLOT_MAP_PAGES: usize =
    (MAX_DESCRIPTOR_HEAP_DESCRIPTORS as usize).div_ceil(SLOT_MAP_PAGE_LEN);

struct SlotPage<V> {
    /// Occupancy bitmask: bit `offset & 63` of `mask[offset >> 6]` is `1` iff `entries[offset]`
    /// holds an initialized `(slot, value)`.
    mask: [u64; SLOT_MAP_MASK_WORDS],
    /// Stores `(slot, value)` per slot so `iter()` can return `(&u32, &V)` matching the previous
    /// `HashMap` side-table contract without changing external callers.
    entries: Box<[MaybeUninit<(u32, V)>; SLOT_MAP_PAGE_LEN]>,
}

impl<V> SlotPage<V> {
    fn new_uninit() -> Self {
        let mut entries = Vec::<MaybeUninit<(u32, V)>>::with_capacity(SLOT_MAP_PAGE_LEN);
        // SAFETY: `MaybeUninit<T>` requires no initialization; slots remain logically
        // uninitialized until their occupancy bit is set in `mask`.
        unsafe { entries.set_len(SLOT_MAP_PAGE_LEN) };
        let entries: Box<[MaybeUninit<(u32, V)>; SLOT_MAP_PAGE_LEN]> = entries
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self {
            mask: [0; SLOT_MAP_MASK_WORDS],
            entries,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.mask == [0; SLOT_MAP_MASK_WORDS]
    }

    #[inline]
    fn get(&self, offset: usize) -> Option<&V> {
        let word = offset >> 6;
        let bit = 1u64 << (offset & 63);
        if self.mask[word] & bit == 0 {
            return None;
        }
        // SAFETY: The occupancy bit is set, so `entries[offset]` is initialized.
        Some(unsafe { &self.entries[offset].assume_init_ref().1 })
    }

    #[inline]
    fn get_mut(&mut self, offset: usize) -> Option<&mut V> {
        let word = offset >> 6;
        let bit = 1u64 << (offset & 63);
        if self.mask[word] & bit == 0 {
            return None;
        }
        // SAFETY: The occupancy bit is set, so `entries[offset]` is initialized.
        Some(unsafe { &mut self.entries[offset].assume_init_mut().1 })
    }

    #[inline]
    fn insert(&mut self, offset: usize, slot: u32, value: V) -> Option<V> {
        let word = offset >> 6;
        let bit = 1u64 << (offset & 63);
        if self.mask[word] & bit != 0 {
            // SAFETY: The occupancy bit is set, so `entries[offset]` is initialized.
            let entry = unsafe { self.entries[offset].assume_init_mut() };
            entry.0 = slot;
            Some(std::mem::replace(&mut entry.1, value))
        } else {
            self.entries[offset].write((slot, value));
            self.mask[word] |= bit;
            None
        }
    }

    #[inline]
    fn remove(&mut self, offset: usize) -> Option<V> {
        let word = offset >> 6;
        let bit = 1u64 << (offset & 63);
        if self.mask[word] & bit == 0 {
            return None;
        }
        self.mask[word] &= !bit;
        // SAFETY: Bit was set before clearing; clearing first transfers ownership cleanly.
        let (_, old) = unsafe { self.entries[offset].assume_init_read() };
        Some(old)
    }

    #[inline]
    fn iter(&self) -> SlotPageIter<'_, V> {
        SlotPageIter {
            mask: self.mask,
            word_idx: 0,
            entries: &self.entries,
        }
    }

    #[inline]
    fn values_mut(&mut self) -> SlotPageValuesMut<'_, V> {
        SlotPageValuesMut {
            mask: self.mask,
            word_idx: 0,
            entries: self.entries.as_mut_ptr(),
            _marker: PhantomData,
        }
    }
}

impl<V> Drop for SlotPage<V> {
    fn drop(&mut self) {
        for word_idx in 0..SLOT_MAP_MASK_WORDS {
            let mut bits = self.mask[word_idx];
            self.mask[word_idx] = 0;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (word_idx << 6) | bit;
                // SAFETY: Bit `idx` was set in `self.mask`, so `self.entries[idx]` is
                // initialized. Clearing the mask word first prevents double-drop on unwind.
                unsafe { self.entries[idx].assume_init_drop() };
            }
        }
    }
}

impl<V: Clone> Clone for SlotPage<V> {
    fn clone(&self) -> Self {
        let mut cloned = Self::new_uninit();
        for word_idx in 0..SLOT_MAP_MASK_WORDS {
            let mut bits = self.mask[word_idx];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (word_idx << 6) | bit;
                // SAFETY: Bit `idx` is set in `self.mask`, so `self.entries[idx]` is initialized.
                let (slot, value) = unsafe { self.entries[idx].assume_init_ref() };
                cloned.entries[idx].write((*slot, value.clone()));
                // Set occupancy bit only after `value.clone()` succeeds for unwind safety.
                cloned.mask[word_idx] |= 1u64 << bit;
            }
        }
        cloned
    }
}

struct SlotPageIter<'a, V> {
    mask: [u64; SLOT_MAP_MASK_WORDS],
    word_idx: usize,
    entries: &'a [MaybeUninit<(u32, V)>; SLOT_MAP_PAGE_LEN],
}

impl<'a, V> Iterator for SlotPageIter<'a, V> {
    type Item = (&'a u32, &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.word_idx < SLOT_MAP_MASK_WORDS {
            let bits = self.mask[self.word_idx];
            if bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                self.mask[self.word_idx] = bits & (bits - 1);
                let idx = (self.word_idx << 6) | bit;
                // SAFETY: Bit `idx` was copied from the page's occupancy mask and is cleared
                // before yielding, so `entries[idx]` is initialized and visited once.
                let (slot, value) = unsafe { self.entries[idx].assume_init_ref() };
                return Some((slot, value));
            }
            self.word_idx += 1;
        }
        None
    }
}

struct SlotPageValuesMut<'a, V> {
    mask: [u64; SLOT_MAP_MASK_WORDS],
    word_idx: usize,
    entries: *mut MaybeUninit<(u32, V)>,
    _marker: PhantomData<&'a mut SlotPage<V>>,
}

impl<'a, V> Iterator for SlotPageValuesMut<'a, V> {
    type Item = &'a mut V;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.word_idx < SLOT_MAP_MASK_WORDS {
            let bits = self.mask[self.word_idx];
            if bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                self.mask[self.word_idx] = bits & (bits - 1);
                let idx = (self.word_idx << 6) | bit;
                // SAFETY: `self.mask` starts as a copy of the page's occupancy mask and each bit
                // is cleared before yielding, so `idx` is initialized, in bounds (< 256), and
                // yielded at most once, guaranteeing disjoint `&mut V` references for `'a`.
                let entry = unsafe { (*self.entries.add(idx)).assume_init_mut() };
                return Some(&mut entry.1);
            }
            self.word_idx += 1;
        }
        None
    }
}

/// Two-level paged direct-indexed side table keyed by descriptor slot index.
///
/// Allocates 256-slot bitmask-tracked `MaybeUninit` pages lazily with zero hashing, probing, or
/// page zero-initialization, retains up to [`SLOT_MAP_FREELIST_CAP`] empty pages for reuse across
/// cycling descriptor rings, and rejects slots at or above [`MAX_DESCRIPTOR_HEAP_DESCRIPTORS`] so
/// the outer page pointer vector stays bounded.
pub(crate) struct SlotMap<V> {
    pages: Vec<Option<Box<SlotPage<V>>>>,
    freelist: Vec<Box<SlotPage<V>>>,
    len: usize,
}

impl<V: Clone> Clone for SlotMap<V> {
    fn clone(&self) -> Self {
        Self {
            pages: self.pages.clone(),
            freelist: Vec::new(),
            len: self.len,
        }
    }
}

impl<V: std::fmt::Debug> std::fmt::Debug for SlotMap<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<V> Default for SlotMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

/// How far ahead `SlotMap::{insert_batch, remove_batch}` prefetches upcoming entries on x86_64.
#[cfg(target_arch = "x86_64")]
const SLOT_MAP_PREFETCH_AHEAD: usize = 8;

impl<V> SlotMap<V> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            pages: Vec::new(),
            freelist: Vec::new(),
            len: 0,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn allocated_pages(&self) -> usize {
        self.pages.iter().filter(|page| page.is_some()).count()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn freelist_len(&self) -> usize {
        self.freelist.len()
    }

    #[inline]
    pub(crate) fn get(&self, slot: &u32) -> Option<&V> {
        let s = *slot;
        let page_idx = (s >> SLOT_MAP_PAGE_SHIFT) as usize;
        let offset = (s as usize) & SLOT_MAP_PAGE_MASK;
        self.pages.get(page_idx)?.as_deref()?.get(offset)
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, slot: &u32) -> Option<&mut V> {
        let s = *slot;
        let page_idx = (s >> SLOT_MAP_PAGE_SHIFT) as usize;
        let offset = (s as usize) & SLOT_MAP_PAGE_MASK;
        self.pages
            .get_mut(page_idx)?
            .as_deref_mut()?
            .get_mut(offset)
    }

    #[inline]
    pub(crate) fn contains_key(&self, slot: &u32) -> bool {
        self.get(slot).is_some()
    }

    #[inline]
    pub(crate) fn insert(&mut self, slot: u32, value: V) -> Option<V> {
        let page_idx = (slot >> SLOT_MAP_PAGE_SHIFT) as usize;
        if page_idx >= MAX_SLOT_MAP_PAGES {
            return None;
        }
        let offset = (slot as usize) & SLOT_MAP_PAGE_MASK;
        if page_idx >= self.pages.len() {
            self.pages.resize_with(page_idx + 1, || None);
        }
        let freelist = &mut self.freelist;
        let page = self.pages[page_idx].get_or_insert_with(|| {
            freelist
                .pop()
                .unwrap_or_else(|| Box::new(SlotPage::new_uninit()))
        });
        let old = page.insert(offset, slot, value);
        if old.is_none() {
            self.len += 1;
        }
        old
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn prefetch_slot(&self, slot: u32) {
        let page_idx = (slot >> SLOT_MAP_PAGE_SHIFT) as usize;
        if let Some(page) = self.pages.get(page_idx).and_then(Option::as_deref) {
            let offset = (slot as usize) & SLOT_MAP_PAGE_MASK;
            // SAFETY: `offset < SLOT_MAP_PAGE_LEN`, strictly inside `page.entries`.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    page.entries.as_ptr().add(offset).cast(),
                );
            }
        }
    }

    /// Insert a batch of `(slot, value)` pairs, caching the active 256-slot page across
    /// consecutive same-page entries and prefetching upcoming entries on x86_64.
    pub(crate) fn insert_batch(&mut self, items: &[(u32, V)])
    where
        V: Copy,
    {
        let total = items.len();
        let mut idx = 0;
        while idx < total {
            #[cfg(target_arch = "x86_64")]
            if let Some(&(next_slot, _)) = items.get(idx + SLOT_MAP_PREFETCH_AHEAD) {
                self.prefetch_slot(next_slot);
            }
            let (slot, value) = items[idx];
            let page_idx = (slot >> SLOT_MAP_PAGE_SHIFT) as usize;
            if page_idx >= MAX_SLOT_MAP_PAGES {
                idx += 1;
                continue;
            }
            if page_idx >= self.pages.len() {
                self.pages.resize_with(page_idx + 1, || None);
            }
            let freelist = &mut self.freelist;
            let page = self.pages[page_idx].get_or_insert_with(|| {
                freelist
                    .pop()
                    .unwrap_or_else(|| Box::new(SlotPage::new_uninit()))
            });
            let mut cur_slot = slot;
            let mut cur_val = value;
            loop {
                let offset = (cur_slot as usize) & SLOT_MAP_PAGE_MASK;
                if page.insert(offset, cur_slot, cur_val).is_none() {
                    self.len += 1;
                }
                idx += 1;
                if idx >= total {
                    break;
                }
                #[cfg(target_arch = "x86_64")]
                if let Some(&(next_slot, _)) = items.get(idx + SLOT_MAP_PREFETCH_AHEAD) {
                    let np = (next_slot >> SLOT_MAP_PAGE_SHIFT) as usize;
                    if np == page_idx {
                        let no = (next_slot as usize) & SLOT_MAP_PAGE_MASK;
                        // SAFETY: `no < SLOT_MAP_PAGE_LEN`, strictly inside `page.entries`.
                        unsafe {
                            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                page.entries.as_ptr().add(no).cast(),
                            );
                        }
                    }
                }
                let (ns, nv) = items[idx];
                if (ns >> SLOT_MAP_PAGE_SHIFT) as usize != page_idx {
                    break;
                }
                cur_slot = ns;
                cur_val = nv;
            }
        }
    }

    /// Remove a batch of slots, caching the active 256-slot page across consecutive same-page
    /// entries, deferring empty-page recycling until leaving the page, and prefetching upcoming
    /// entries on x86_64.
    pub(crate) fn remove_batch(&mut self, slots: &[u32]) {
        if self.len == 0 {
            return;
        }
        let total = slots.len();
        let mut idx = 0;
        while idx < total && self.len != 0 {
            #[cfg(target_arch = "x86_64")]
            if let Some(&next_slot) = slots.get(idx + SLOT_MAP_PREFETCH_AHEAD) {
                self.prefetch_slot(next_slot);
            }
            let slot = slots[idx];
            let page_idx = (slot >> SLOT_MAP_PAGE_SHIFT) as usize;
            let became_empty =
                if let Some(page) = self.pages.get_mut(page_idx).and_then(Option::as_deref_mut) {
                    let mut cur_slot = slot;
                    loop {
                        let offset = (cur_slot as usize) & SLOT_MAP_PAGE_MASK;
                        if page.remove(offset).is_some() {
                            self.len -= 1;
                        }
                        idx += 1;
                        if idx >= total || self.len == 0 {
                            break;
                        }
                        let ns = slots[idx];
                        if (ns >> SLOT_MAP_PAGE_SHIFT) as usize != page_idx {
                            break;
                        }
                        cur_slot = ns;
                    }
                    page.is_empty()
                } else {
                    idx += 1;
                    while idx < total && (slots[idx] >> SLOT_MAP_PAGE_SHIFT) as usize == page_idx {
                        idx += 1;
                    }
                    false
                };
            if became_empty
                && let Some(empty_page) = self.pages[page_idx].take()
                && self.freelist.len() < SLOT_MAP_FREELIST_CAP
            {
                self.freelist.push(empty_page);
            }
        }
    }

    #[inline]
    pub(crate) fn remove(&mut self, slot: &u32) -> Option<V> {
        let s = *slot;
        let page_idx = (s >> SLOT_MAP_PAGE_SHIFT) as usize;
        let offset = (s as usize) & SLOT_MAP_PAGE_MASK;
        let (old, became_empty) = {
            let page = self.pages.get_mut(page_idx)?.as_deref_mut()?;
            let old = page.remove(offset)?;
            (old, page.is_empty())
        };
        self.len -= 1;
        if became_empty
            && let Some(empty_page) = self.pages[page_idx].take()
            && self.freelist.len() < SLOT_MAP_FREELIST_CAP
        {
            self.freelist.push(empty_page);
        }
        Some(old)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.pages.clear();
        self.freelist.clear();
        self.len = 0;
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&u32, &V)> {
        self.pages.iter().flatten().flat_map(|page| page.iter())
    }

    #[inline]
    pub(crate) fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, value)| value)
    }

    #[inline]
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.pages
            .iter_mut()
            .flatten()
            .flat_map(|page| page.values_mut())
    }
}

/// Inline capacity for [`SlotSet`] before spilling to a heap-allocated `HashSet`.
const SLOT_SET_INLINE_CAP: usize = 4;
/// Demote [`SlotSet::Many`] back to [`SlotSet::Inline`] only at or below this count so
/// oscillation around the inline boundary does not reallocate.
const SLOT_SET_DEMOTE_LEN: usize = 2;

/// Inline small set of descriptor slot indices for reverse indexes (`texture_view_slots`).
/// Keeps up to [`SLOT_SET_INLINE_CAP`] aliases inline with zero heap
/// allocation and demotes back from `Many` only at `<= SLOT_SET_DEMOTE_LEN` for hysteresis.
#[derive(Clone, Debug, Default)]
pub(crate) enum SlotSet {
    #[default]
    Empty,
    /// Invariant: `1 <= len as usize <= SLOT_SET_INLINE_CAP`, distinct entries in `slots[..len]`,
    /// unused tail entries zeroed.
    Inline([u32; SLOT_SET_INLINE_CAP], u8),
    /// Invariant: `set.len() > SLOT_SET_DEMOTE_LEN`.
    Many(Box<HashSet<u32, FxBuildHasher>>),
}

impl SlotSet {
    #[inline]
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Inline(_, len) => *len as usize,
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
            Self::Inline(slots, len) => slots[..*len as usize].contains(&slot),
            Self::Many(set) => set.contains(&slot),
        }
    }

    #[inline]
    pub(crate) const fn single(slot: u32) -> Self {
        let mut slots = [0u32; SLOT_SET_INLINE_CAP];
        slots[0] = slot;
        Self::Inline(slots, 1)
    }

    #[inline]
    pub(crate) fn insert(&mut self, slot: u32) -> bool {
        match self {
            Self::Empty => {
                let mut slots = [0u32; SLOT_SET_INLINE_CAP];
                slots[0] = slot;
                *self = Self::Inline(slots, 1);
                true
            }
            Self::Inline(slots, len_byte) => {
                let len = *len_byte as usize;
                if slots[..len].contains(&slot) {
                    return false;
                }
                if len < SLOT_SET_INLINE_CAP {
                    slots[len] = slot;
                    *len_byte = (len + 1) as u8;
                    return true;
                }
                let mut set =
                    HashSet::with_capacity_and_hasher(SLOT_SET_INLINE_CAP * 2, FxBuildHasher);
                for &existing in slots.iter() {
                    set.insert(existing);
                }
                set.insert(slot);
                *self = Self::Many(Box::new(set));
                true
            }
            Self::Many(set) => set.insert(slot),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::Inline(slots, len_byte) => {
                let len = *len_byte as usize;
                let Some(pos) = slots[..len].iter().position(|&existing| existing == slot) else {
                    return false;
                };
                let last = len - 1;
                if last == 0 {
                    *self = Self::Empty;
                } else {
                    slots[pos] = slots[last];
                    slots[last] = 0;
                    *len_byte = last as u8;
                }
                true
            }
            Self::Many(set) => {
                if !set.remove(&slot) {
                    return false;
                }
                let len = set.len();
                if len == 0 {
                    *self = Self::Empty;
                } else if len <= SLOT_SET_DEMOTE_LEN {
                    let mut slots = [0u32; SLOT_SET_INLINE_CAP];
                    for (dst, &val) in slots.iter_mut().zip(set.iter()) {
                        *dst = val;
                    }
                    *self = Self::Inline(slots, len as u8);
                }
                true
            }
        }
    }

    /// Remove `slot` if present and return `true` iff the set became empty as a result.
    #[inline]
    fn remove_and_check_empty(&mut self, slot: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::Inline(slots, len_byte) => {
                let len = *len_byte as usize;
                if len == 1 {
                    if slots[0] == slot {
                        *self = Self::Empty;
                        return true;
                    }
                    return false;
                }
                let Some(pos) = slots[..len].iter().position(|&existing| existing == slot) else {
                    return false;
                };
                let last = len - 1;
                slots[pos] = slots[last];
                slots[last] = 0;
                *len_byte = last as u8;
                false
            }
            Self::Many(set) => {
                if !set.remove(&slot) {
                    return false;
                }
                let len = set.len();
                if len == 0 {
                    *self = Self::Empty;
                    return true;
                }
                if len <= SLOT_SET_DEMOTE_LEN {
                    let mut slots = [0u32; SLOT_SET_INLINE_CAP];
                    for (dst, &val) in slots.iter_mut().zip(set.iter()) {
                        *dst = val;
                    }
                    *self = Self::Inline(slots, len as u8);
                }
                false
            }
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> SlotSetIter<'_> {
        match self {
            Self::Empty => SlotSetIter::Empty,
            Self::Inline(slots, len) => SlotSetIter::Inline(slots[..*len as usize].iter().copied()),
            Self::Many(set) => SlotSetIter::Many(set.iter()),
        }
    }
}

pub(crate) enum SlotSetIter<'a> {
    Empty,
    Inline(std::iter::Copied<std::slice::Iter<'a, u32>>),
    Many(std::collections::hash_set::Iter<'a, u32>),
}

impl Iterator for SlotSetIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::Inline(iter) => iter.next(),
            Self::Many(iter) => iter.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::Inline(iter) => iter.size_hint(),
            Self::Many(iter) => iter.size_hint(),
        }
    }
}

impl ExactSizeIterator for SlotSetIter<'_> {}

pub(crate) enum SlotSetIntoIter {
    Empty,
    Inline {
        slots: [u32; SLOT_SET_INLINE_CAP],
        idx: u8,
        len: u8,
    },
    Many(std::collections::hash_set::IntoIter<u32>),
}

impl Iterator for SlotSetIntoIter {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::Inline { slots, idx, len } => {
                if *idx < *len {
                    let value = slots[*idx as usize];
                    *idx += 1;
                    Some(value)
                } else {
                    None
                }
            }
            Self::Many(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::Inline { idx, len, .. } => {
                let rem = len.saturating_sub(*idx) as usize;
                (rem, Some(rem))
            }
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
            Self::Inline(slots, len) => SlotSetIntoIter::Inline { slots, idx: 0, len },
            Self::Many(set) => SlotSetIntoIter::Many((*set).into_iter()),
        }
    }
}

/// Number of direct-indexed entries per [`ViewSlots`] page (`1 << 8` = 256).
const VIEW_SLOTS_PAGE_SHIFT: u32 = 8;
const VIEW_SLOTS_PAGE_SIZE: usize = 1 << VIEW_SLOTS_PAGE_SHIFT;
const VIEW_SLOTS_PAGE_MASK: usize = VIEW_SLOTS_PAGE_SIZE - 1;
/// Upper bound on direct-indexed `TextureViewId::index()` values (`1 << 20` = 1,048,576 views).
/// Larger indices (such as synthetic test IDs) route directly to `overflow`.
const VIEW_SLOTS_MAX_DIRECT_INDEX: u32 = 1 << 20;
/// Maximum number of empty pages retained in [`ViewSlots`]'s freelist to avoid alloc/free churn.
const VIEW_SLOTS_FREELIST_CAP: usize = 32;
/// How far ahead `ViewSlots::apply_changes` prefetches upcoming direct-table entries on x86_64.
#[cfg(target_arch = "x86_64")]
const VIEW_SLOTS_PREFETCH_AHEAD: usize = 8;

#[derive(Clone, Debug, Default)]
struct ViewSlotEntry {
    /// Generation of the owning [`TextureViewId`]; meaningful only when `!slots.is_empty()`.
    generation: u32,
    /// Descriptor slots referencing this texture view (`SlotSet::Empty` means vacant).
    slots: SlotSet,
}

const _: () = assert!(size_of::<ViewSlotEntry>() <= 64);

#[derive(Clone, Debug)]
struct ViewSlotsPage {
    occupied: u16,
    entries: Box<[ViewSlotEntry; VIEW_SLOTS_PAGE_SIZE]>,
}

impl ViewSlotsPage {
    fn new_empty() -> Self {
        let mut entries = Vec::with_capacity(VIEW_SLOTS_PAGE_SIZE);
        entries.resize_with(VIEW_SLOTS_PAGE_SIZE, ViewSlotEntry::default);
        let entries: Box<[ViewSlotEntry; VIEW_SLOTS_PAGE_SIZE]> = entries
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self {
            occupied: 0,
            entries,
        }
    }
}

/// Direct-indexed reverse index mapping each live [`TextureViewId`] to the descriptor slots
/// referencing it.
///
/// Keyed by `TextureViewId::index()` in lazily allocated 256-entry pages up to
/// [`VIEW_SLOTS_MAX_DIRECT_INDEX`] so descriptor commit updates avoid hashing over large live view
/// sets. Out-of-range indices and concurrent same-index/different-generation entries fall back to
/// `overflow`.
///
/// Invariants:
/// - Every occupied direct entry and every `overflow` entry has `!slots.is_empty()`.
/// - A given [`TextureViewId`] never exists in both `pages` and `overflow` simultaneously.
/// - For each allocated page, `occupied` equals the number of non-empty entries and `occupied > 0`.
/// - `len` equals the total number of live keys across `pages` and `overflow`.
#[derive(Default)]
pub(crate) struct ViewSlots {
    pages: Vec<Option<ViewSlotsPage>>,
    freelist: Vec<ViewSlotsPage>,
    overflow: HashMap<TextureViewId, SlotSet, FxBuildHasher>,
    len: usize,
}

impl Clone for ViewSlots {
    fn clone(&self) -> Self {
        Self {
            pages: self.pages.clone(),
            freelist: Vec::new(),
            overflow: self.overflow.clone(),
            len: self.len,
        }
    }
}

impl std::fmt::Debug for ViewSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl ViewSlots {
    #[inline]
    const fn direct_coords(view: TextureViewId) -> Option<(usize, usize)> {
        let idx = view.index();
        if idx >= VIEW_SLOTS_MAX_DIRECT_INDEX {
            return None;
        }
        Some((
            (idx >> VIEW_SLOTS_PAGE_SHIFT) as usize,
            (idx as usize) & VIEW_SLOTS_PAGE_MASK,
        ))
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn allocated_pages(&self) -> usize {
        self.pages.iter().filter(|page| page.is_some()).count()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn freelist_len(&self) -> usize {
        self.freelist.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    #[inline]
    pub(crate) fn get(&self, view: &TextureViewId) -> Option<&SlotSet> {
        let v = *view;
        if let Some((page_idx, offset)) = Self::direct_coords(v)
            && let Some(page) = self.pages.get(page_idx).and_then(Option::as_ref)
        {
            let entry = &page.entries[offset];
            if !entry.slots.is_empty() && entry.generation == v.generation() {
                return Some(&entry.slots);
            }
        }
        if self.overflow.is_empty() {
            return None;
        }
        self.overflow.get(&v)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contains_key(&self, view: &TextureViewId) -> bool {
        self.get(view).is_some()
    }

    #[inline]
    fn insert_overflow_slot(&mut self, view: TextureViewId, slot: u32) {
        match self.overflow.entry(view) {
            hash_map::Entry::Occupied(mut occ) => {
                occ.get_mut().insert(slot);
            }
            hash_map::Entry::Vacant(vac) => {
                let mut set = SlotSet::Empty;
                set.insert(slot);
                vac.insert(set);
                self.len += 1;
            }
        }
    }

    #[inline]
    fn recycle_page(&mut self, page_idx: usize) {
        if let Some(empty_page) = self.pages[page_idx].take()
            && self.freelist.len() < VIEW_SLOTS_FREELIST_CAP
        {
            self.freelist.push(empty_page);
        }
    }

    /// Record `slot` as referencing `view`.
    #[inline]
    pub(crate) fn insert_slot(&mut self, view: TextureViewId, slot: u32) {
        let Some((page_idx, offset)) = Self::direct_coords(view) else {
            self.insert_overflow_slot(view, slot);
            return;
        };
        let has_overflow = !self.overflow.is_empty();
        if let Some(page) = self.pages.get_mut(page_idx).and_then(Option::as_mut) {
            let entry = &mut page.entries[offset];
            if !entry.slots.is_empty() {
                if entry.generation == view.generation() {
                    entry.slots.insert(slot);
                } else {
                    self.insert_overflow_slot(view, slot);
                }
                return;
            }
            if !has_overflow {
                entry.generation = view.generation();
                entry.slots = SlotSet::single(slot);
                page.occupied += 1;
                self.len += 1;
                return;
            }
        }
        if has_overflow && let Some(set) = self.overflow.get_mut(&view) {
            set.insert(slot);
            return;
        }
        if page_idx >= self.pages.len() {
            self.pages.resize_with(page_idx + 1, || None);
        }
        let freelist = &mut self.freelist;
        let page = self.pages[page_idx]
            .get_or_insert_with(|| freelist.pop().unwrap_or_else(ViewSlotsPage::new_empty));
        let entry = &mut page.entries[offset];
        entry.generation = view.generation();
        entry.slots = SlotSet::single(slot);
        page.occupied += 1;
        self.len += 1;
    }

    /// Remove `slot` from `view`, pruning empty entries and recycling empty pages.
    #[inline]
    pub(crate) fn remove_slot(&mut self, view: TextureViewId, slot: u32) {
        if let Some((page_idx, offset)) = Self::direct_coords(view)
            && let Some(page) = self.pages.get_mut(page_idx).and_then(Option::as_mut)
        {
            let entry = &mut page.entries[offset];
            if !entry.slots.is_empty() && entry.generation == view.generation() {
                if entry.slots.remove_and_check_empty(slot) {
                    entry.generation = 0;
                    page.occupied -= 1;
                    self.len -= 1;
                    if page.occupied == 0 {
                        self.recycle_page(page_idx);
                    }
                }
                return;
            }
        }
        if !self.overflow.is_empty()
            && let hash_map::Entry::Occupied(mut occ) = self.overflow.entry(view)
            && occ.get_mut().remove_and_check_empty(slot)
        {
            occ.remove();
            self.len -= 1;
        }
    }

    /// Remove `view` and return its [`SlotSet`] if present, recycling its page when empty.
    #[inline]
    pub(crate) fn remove(&mut self, view: &TextureViewId) -> Option<SlotSet> {
        let v = *view;
        if let Some((page_idx, offset)) = Self::direct_coords(v)
            && let Some(page) = self.pages.get_mut(page_idx).and_then(Option::as_mut)
        {
            let entry = &mut page.entries[offset];
            if !entry.slots.is_empty() && entry.generation == v.generation() {
                let removed = std::mem::take(&mut entry.slots);
                entry.generation = 0;
                page.occupied -= 1;
                self.len -= 1;
                if page.occupied == 0 {
                    self.recycle_page(page_idx);
                }
                return Some(removed);
            }
        }
        if self.overflow.is_empty() {
            return None;
        }
        let removed = self.overflow.remove(&v)?;
        self.len -= 1;
        Some(removed)
    }

    /// Iterate over all live `(TextureViewId, &SlotSet)` entries across direct pages and overflow.
    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (TextureViewId, &SlotSet)> {
        let direct = self
            .pages
            .iter()
            .enumerate()
            .filter_map(|(page_idx, page)| page.as_ref().map(|p| (page_idx, p)))
            .flat_map(|(page_idx, page)| {
                let base_idx = (page_idx << VIEW_SLOTS_PAGE_SHIFT) as u32;
                page.entries
                    .iter()
                    .enumerate()
                    .filter_map(move |(offset, entry)| {
                        if entry.slots.is_empty() {
                            None
                        } else {
                            Some((
                                TextureViewId::new(base_idx | (offset as u32), entry.generation),
                                &entry.slots,
                            ))
                        }
                    })
            });
        let overflow = self.overflow.iter().map(|(&view, slots)| (view, slots));
        direct.chain(overflow)
    }

    /// Apply one `(old_view -> new_view)` transition for `slot`.
    #[inline]
    pub(crate) fn apply_change(
        &mut self,
        slot: u32,
        old_view: Option<TextureViewId>,
        new_view: Option<TextureViewId>,
    ) {
        if old_view == new_view {
            return;
        }
        if let Some(prev) = old_view {
            self.remove_slot(prev, slot);
        }
        if let Some(next) = new_view {
            self.insert_slot(next, slot);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn prefetch_direct(&self, view: TextureViewId) {
        if let Some((page_idx, offset)) = Self::direct_coords(view)
            && let Some(page) = self.pages.get(page_idx).and_then(Option::as_ref)
        {
            // SAFETY: `offset < VIEW_SLOTS_PAGE_SIZE`, strictly inside `page.entries`.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    page.entries.as_ptr().add(offset).cast(),
                );
            }
        }
    }

    /// Apply a batch of `(slot, old_view, new_view)` transitions, prefetching upcoming direct
    /// entries on x86_64 and reusing one page borrow across consecutive same-page direct inserts
    /// and removes while `overflow` is empty.
    pub(crate) fn apply_changes(
        &mut self,
        changes: &[(u32, Option<TextureViewId>, Option<TextureViewId>)],
    ) {
        let total = changes.len();
        let mut idx = 0;
        while idx < total {
            #[cfg(target_arch = "x86_64")]
            if let Some(&(_, next_old, next_new)) = changes.get(idx + VIEW_SLOTS_PREFETCH_AHEAD) {
                if let Some(view) = next_old {
                    self.prefetch_direct(view);
                }
                if let Some(view) = next_new {
                    self.prefetch_direct(view);
                }
            }
            let (slot, old_view, new_view) = changes[idx];
            if old_view == new_view {
                idx += 1;
                continue;
            }
            if self.overflow.is_empty() {
                match (old_view, new_view) {
                    (None, Some(first_view)) => {
                        if let Some((page_idx, offset)) = Self::direct_coords(first_view) {
                            if page_idx >= self.pages.len() {
                                self.pages.resize_with(page_idx + 1, || None);
                            }
                            let freelist = &mut self.freelist;
                            let page = self.pages[page_idx].get_or_insert_with(|| {
                                freelist.pop().unwrap_or_else(ViewSlotsPage::new_empty)
                            });
                            let mut cur_offset = offset;
                            let mut cur_view = first_view;
                            let mut cur_slot = slot;
                            let mut overflow_spill = None;
                            loop {
                                let entry = &mut page.entries[cur_offset];
                                if entry.slots.is_empty() {
                                    entry.generation = cur_view.generation();
                                    entry.slots = SlotSet::single(cur_slot);
                                    page.occupied += 1;
                                    self.len += 1;
                                } else if entry.generation == cur_view.generation() {
                                    entry.slots.insert(cur_slot);
                                } else {
                                    overflow_spill = Some((cur_view, cur_slot));
                                    idx += 1;
                                    break;
                                }
                                idx += 1;
                                if idx >= total {
                                    break;
                                }
                                let (ns, no_old, no_new) = changes[idx];
                                if let (None, Some(nv)) = (no_old, no_new)
                                    && let Some((np, no)) = Self::direct_coords(nv)
                                    && np == page_idx
                                {
                                    cur_slot = ns;
                                    cur_view = nv;
                                    cur_offset = no;
                                    #[cfg(target_arch = "x86_64")]
                                    if let Some(&(_, None, Some(pv))) =
                                        changes.get(idx + VIEW_SLOTS_PREFETCH_AHEAD)
                                        && let Some((pp, po)) = Self::direct_coords(pv)
                                        && pp == page_idx
                                    {
                                        // SAFETY: `po < VIEW_SLOTS_PAGE_SIZE`, inside `page.entries`.
                                        unsafe {
                                            std::arch::x86_64::_mm_prefetch::<
                                                { std::arch::x86_64::_MM_HINT_T0 },
                                            >(
                                                page.entries.as_ptr().add(po).cast()
                                            );
                                        }
                                    }
                                } else {
                                    break;
                                }
                            }
                            if let Some((spill_view, spill_slot)) = overflow_spill {
                                self.insert_overflow_slot(spill_view, spill_slot);
                            }
                            continue;
                        }
                    }
                    (Some(first_view), None) => {
                        if let Some((page_idx, offset)) = Self::direct_coords(first_view) {
                            let became_empty = if let Some(page) =
                                self.pages.get_mut(page_idx).and_then(Option::as_mut)
                            {
                                let mut cur_offset = offset;
                                let mut cur_view = first_view;
                                let mut cur_slot = slot;
                                loop {
                                    let entry = &mut page.entries[cur_offset];
                                    if !entry.slots.is_empty()
                                        && entry.generation == cur_view.generation()
                                        && entry.slots.remove_and_check_empty(cur_slot)
                                    {
                                        entry.generation = 0;
                                        page.occupied -= 1;
                                        self.len -= 1;
                                    }
                                    idx += 1;
                                    if idx >= total || page.occupied == 0 {
                                        break;
                                    }
                                    let (ns, no_old, no_new) = changes[idx];
                                    if let (Some(ov), None) = (no_old, no_new)
                                        && let Some((np, no)) = Self::direct_coords(ov)
                                        && np == page_idx
                                    {
                                        cur_slot = ns;
                                        cur_view = ov;
                                        cur_offset = no;
                                        #[cfg(target_arch = "x86_64")]
                                        if let Some(&(_, Some(pv), None)) =
                                            changes.get(idx + VIEW_SLOTS_PREFETCH_AHEAD)
                                            && let Some((pp, po)) = Self::direct_coords(pv)
                                            && pp == page_idx
                                        {
                                            // SAFETY: `po < VIEW_SLOTS_PAGE_SIZE`, inside `page.entries`.
                                            unsafe {
                                                std::arch::x86_64::_mm_prefetch::<
                                                    { std::arch::x86_64::_MM_HINT_T0 },
                                                >(
                                                    page.entries.as_ptr().add(po).cast()
                                                );
                                            }
                                        }
                                    } else {
                                        break;
                                    }
                                }
                                page.occupied == 0
                            } else {
                                idx += 1;
                                while idx < total {
                                    let (_, no_old, no_new) = changes[idx];
                                    if let (Some(ov), None) = (no_old, no_new)
                                        && let Some((np, _)) = Self::direct_coords(ov)
                                        && np == page_idx
                                    {
                                        idx += 1;
                                    } else {
                                        break;
                                    }
                                }
                                false
                            };
                            if became_empty {
                                self.recycle_page(page_idx);
                            }
                            continue;
                        }
                    }
                    (Some(prev), Some(next)) => {
                        if let (Some((prev_page, prev_off)), Some((next_page, next_off))) =
                            (Self::direct_coords(prev), Self::direct_coords(next))
                        {
                            if prev_page == next_page {
                                if prev_page >= self.pages.len() {
                                    self.pages.resize_with(prev_page + 1, || None);
                                }
                                let freelist = &mut self.freelist;
                                let page = self.pages[prev_page].get_or_insert_with(|| {
                                    freelist.pop().unwrap_or_else(ViewSlotsPage::new_empty)
                                });
                                let prev_entry = &mut page.entries[prev_off];
                                if !prev_entry.slots.is_empty()
                                    && prev_entry.generation == prev.generation()
                                    && prev_entry.slots.remove_and_check_empty(slot)
                                {
                                    prev_entry.generation = 0;
                                    page.occupied -= 1;
                                    self.len -= 1;
                                }
                                let next_entry = &mut page.entries[next_off];
                                let overflow_spill = if next_entry.slots.is_empty() {
                                    next_entry.generation = next.generation();
                                    next_entry.slots = SlotSet::single(slot);
                                    page.occupied += 1;
                                    self.len += 1;
                                    false
                                } else if next_entry.generation == next.generation() {
                                    next_entry.slots.insert(slot);
                                    false
                                } else {
                                    true
                                };
                                let became_empty = page.occupied == 0;
                                if became_empty {
                                    self.recycle_page(prev_page);
                                }
                                if overflow_spill {
                                    self.insert_overflow_slot(next, slot);
                                }
                            } else {
                                let became_empty = if let Some(page) =
                                    self.pages.get_mut(prev_page).and_then(Option::as_mut)
                                {
                                    let prev_entry = &mut page.entries[prev_off];
                                    if !prev_entry.slots.is_empty()
                                        && prev_entry.generation == prev.generation()
                                        && prev_entry.slots.remove_and_check_empty(slot)
                                    {
                                        prev_entry.generation = 0;
                                        page.occupied -= 1;
                                        self.len -= 1;
                                    }
                                    page.occupied == 0
                                } else {
                                    false
                                };
                                if became_empty {
                                    self.recycle_page(prev_page);
                                }
                                if next_page >= self.pages.len() {
                                    self.pages.resize_with(next_page + 1, || None);
                                }
                                let freelist = &mut self.freelist;
                                let page = self.pages[next_page].get_or_insert_with(|| {
                                    freelist.pop().unwrap_or_else(ViewSlotsPage::new_empty)
                                });
                                let next_entry = &mut page.entries[next_off];
                                let overflow_spill = if next_entry.slots.is_empty() {
                                    next_entry.generation = next.generation();
                                    next_entry.slots = SlotSet::single(slot);
                                    page.occupied += 1;
                                    self.len += 1;
                                    false
                                } else if next_entry.generation == next.generation() {
                                    next_entry.slots.insert(slot);
                                    false
                                } else {
                                    true
                                };
                                if overflow_spill {
                                    self.insert_overflow_slot(next, slot);
                                }
                            }
                            idx += 1;
                            continue;
                        }
                    }
                    (None, None) => unreachable!(),
                }
            }
            self.apply_change(slot, old_view, new_view);
            idx += 1;
        }
    }
}

/// Coarse address-region bucket shift for [`BufferBdaSlots`] (`1 << 22` = 4 MiB per bucket).
pub(super) const BDA_BUCKET_SHIFT: u32 = 22;
/// Sentinel representing an absent or zero buffer device address bucket in [`BdaBucketChange`].
/// Safe because `bda_bucket(addr) = addr >> BDA_BUCKET_SHIFT` is strictly `< (1 << 42)`.
pub(super) const NO_BDA_BUCKET: u64 = u64::MAX;

/// Pre-bucketed `(slot, old_bucket -> new_bucket)` transition for
/// [`BufferBdaSlots::apply_bucket_changes`].
///
/// Stores 4 MiB bucket keys directly (using [`NO_BDA_BUCKET`] for absent/zero) so batch commit
/// skips repeated `bda_bucket_opt` shifts and shrinks each scratch entry from 40 to 24 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BdaBucketChange {
    pub(super) slot: u32,
    pub(super) old_bucket: u64,
    pub(super) new_bucket: u64,
}

const _: () = assert!(size_of::<BdaBucketChange>() <= 24);

/// One chronological insert or remove targeting a single 4 MiB [`BufferBdaSlots`] bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BdaBucketOp {
    bucket: u64,
    slot: u32,
    /// `(change_index << 1) | is_insert`, preserving exact per-bucket chronological order even
    /// when a single slot transitions multiple times within one batch.
    seq: u32,
}

const _: () = assert!(size_of::<BdaBucketOp>() <= 16);

/// Minimum batch size where [`BufferBdaSlots::apply_bucket_changes_with_scratch`] groups and sorts
/// per-bucket ops so each distinct bucket is looked up at most once per batch.
const BDA_BUCKET_GROUP_MIN: usize = 64;
/// Inline capacity for [`BucketSlots`] before promoting to a [`PagedSlotBitSet`].
const BUCKET_SLOTS_INLINE_CAP: usize = 8;
/// Demote [`BucketSlots::Bitset`] back to [`BucketSlots::Inline`] only at or below this count so
/// oscillation around the inline boundary does not reallocate.
const BUCKET_SLOTS_DEMOTE_LEN: usize = 4;

#[inline]
const fn bda_bucket(bda: u64) -> u64 {
    bda >> BDA_BUCKET_SHIFT
}

#[inline]
pub(super) const fn bda_bucket_opt(bda: Option<u64>) -> Option<u64> {
    match bda {
        Some(addr) if addr != 0 => Some(bda_bucket(addr)),
        _ => None,
    }
}

#[inline]
const fn split_bitset_slot(slot: u32) -> (usize, usize, u64) {
    let page_idx = (slot >> SLOT_MAP_PAGE_SHIFT) as usize;
    let offset = (slot as usize) & SLOT_MAP_PAGE_MASK;
    let word_idx = offset >> 6;
    let bit_mask = 1u64 << (offset & 63);
    (page_idx, word_idx, bit_mask)
}

/// Two-level paged bitset of descriptor slot indices (`0..MAX_DESCRIPTOR_HEAP_DESCRIPTORS`).
///
/// Uses 256-slot `[u64; 4]` (32-byte) pages allocated lazily with a bounded freelist mirroring
/// [`SlotMap`], giving O(1) direct-indexed set/clear with zero hashing and fast
/// `trailing_zeros()` iteration over populated words.
#[derive(Clone, Debug, Default)]
struct PagedSlotBitSet {
    pages: Vec<Option<Box<[u64; SLOT_MAP_MASK_WORDS]>>>,
    freelist: Vec<Box<[u64; SLOT_MAP_MASK_WORDS]>>,
    len: usize,
}

impl PagedSlotBitSet {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    #[inline]
    fn freelist_len(&self) -> usize {
        self.freelist.len()
    }

    #[cfg(test)]
    #[inline]
    fn contains(&self, slot: u32) -> bool {
        let (page_idx, word_idx, bit_mask) = split_bitset_slot(slot);
        self.pages
            .get(page_idx)
            .and_then(Option::as_deref)
            .is_some_and(|page| page[word_idx] & bit_mask != 0)
    }

    #[inline]
    fn insert(&mut self, slot: u32) -> bool {
        let (page_idx, word_idx, bit_mask) = split_bitset_slot(slot);
        if page_idx >= MAX_SLOT_MAP_PAGES {
            return false;
        }
        if page_idx >= self.pages.len() {
            self.pages.resize_with(page_idx + 1, || None);
        }
        let freelist = &mut self.freelist;
        let page = self.pages[page_idx].get_or_insert_with(|| {
            freelist
                .pop()
                .unwrap_or_else(|| Box::new([0; SLOT_MAP_MASK_WORDS]))
        });
        let word = &mut page[word_idx];
        if *word & bit_mask != 0 {
            return false;
        }
        *word |= bit_mask;
        self.len += 1;
        true
    }

    #[inline]
    fn remove(&mut self, slot: u32) -> bool {
        let (page_idx, word_idx, bit_mask) = split_bitset_slot(slot);
        let Some(page_opt) = self.pages.get_mut(page_idx) else {
            return false;
        };
        let became_empty = {
            let Some(page) = page_opt.as_deref_mut() else {
                return false;
            };
            let word = &mut page[word_idx];
            if *word & bit_mask == 0 {
                return false;
            }
            *word &= !bit_mask;
            self.len -= 1;
            *word == 0 && *page == [0; SLOT_MAP_MASK_WORDS]
        };
        if became_empty
            && let Some(empty_page) = page_opt.take()
            && self.freelist.len() < BITSET_FREELIST_CAP
        {
            self.freelist.push(empty_page);
        }
        true
    }

    #[inline]
    fn for_each<F: FnMut(u32)>(&self, mut f: F) {
        for (page_idx, page_opt) in self.pages.iter().enumerate() {
            let Some(page) = page_opt.as_deref() else {
                continue;
            };
            let page_base = (page_idx as u32) << SLOT_MAP_PAGE_SHIFT;
            for (word_idx, &word) in page.iter().enumerate() {
                let mut bits = word;
                if bits == 0 {
                    continue;
                }
                let word_base = page_base | ((word_idx as u32) << 6);
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    bits &= bits - 1;
                    f(word_base | bit);
                }
            }
        }
    }

    #[inline]
    fn drain_into_inline(&mut self) -> ([u32; BUCKET_SLOTS_INLINE_CAP], u8) {
        let mut inline = [0u32; BUCKET_SLOTS_INLINE_CAP];
        let mut n = 0usize;
        self.for_each(|slot| {
            if n < BUCKET_SLOTS_INLINE_CAP {
                inline[n] = slot;
                n += 1;
            }
        });
        debug_assert_eq!(n, self.len);
        (inline, n as u8)
    }

    fn remove_if<F: FnMut(u32) -> bool>(&mut self, mut pred: F, out: &mut Vec<u32>) {
        for (page_idx, page_opt) in self.pages.iter_mut().enumerate() {
            let became_empty = {
                let Some(page) = page_opt.as_deref_mut() else {
                    continue;
                };
                let page_base = (page_idx as u32) << SLOT_MAP_PAGE_SHIFT;
                let mut any_word_non_empty = false;
                for (word_idx, word) in page.iter_mut().enumerate() {
                    let mut bits = *word;
                    if bits == 0 {
                        continue;
                    }
                    let word_base = page_base | ((word_idx as u32) << 6);
                    let mut keep_bits = bits;
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        let mask = 1u64 << bit;
                        bits &= bits - 1;
                        let slot = word_base | bit;
                        if pred(slot) {
                            keep_bits &= !mask;
                            out.push(slot);
                            self.len -= 1;
                        }
                    }
                    *word = keep_bits;
                    if keep_bits != 0 {
                        any_word_non_empty = true;
                    }
                }
                !any_word_non_empty
            };
            if became_empty
                && let Some(empty_page) = page_opt.take()
                && self.freelist.len() < BITSET_FREELIST_CAP
            {
                self.freelist.push(empty_page);
            }
        }
    }
}

/// Hybrid slot set for one 4 MiB [`BufferBdaSlots`] region bucket.
///
/// Stores up to [`BUCKET_SLOTS_INLINE_CAP`] descriptor slot indices inline with zero heap
/// allocations, promotes to [`PagedSlotBitSet`] for hot ring/slab buckets, and demotes back at
/// `<= BUCKET_SLOTS_DEMOTE_LEN` for hysteresis.
#[derive(Clone, Debug)]
enum BucketSlots {
    /// Invariant: `len as usize <= BUCKET_SLOTS_INLINE_CAP`, distinct entries in `slots[..len]`,
    /// unused tail entries zeroed.
    Inline([u32; BUCKET_SLOTS_INLINE_CAP], u8),
    /// Invariant: `bitset.len() > BUCKET_SLOTS_DEMOTE_LEN`.
    Bitset(Box<PagedSlotBitSet>),
}

impl Default for BucketSlots {
    #[inline]
    fn default() -> Self {
        Self::Inline([0; BUCKET_SLOTS_INLINE_CAP], 0)
    }
}

impl BucketSlots {
    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline(_, len) => *len as usize,
            Self::Bitset(bitset) => bitset.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Inline(_, len) => *len == 0,
            Self::Bitset(bitset) => bitset.is_empty(),
        }
    }

    #[cfg(test)]
    #[inline]
    fn contains(&self, slot: u32) -> bool {
        match self {
            Self::Inline(slots, len) => slots[..*len as usize].contains(&slot),
            Self::Bitset(bitset) => bitset.contains(slot),
        }
    }

    #[inline]
    fn insert(&mut self, slot: u32) -> bool {
        if slot >= MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
            return false;
        }
        match self {
            Self::Inline(slots, len) => {
                let n = *len as usize;
                if slots[..n].contains(&slot) {
                    return false;
                }
                if n < BUCKET_SLOTS_INLINE_CAP {
                    slots[n] = slot;
                    *len = (n + 1) as u8;
                    return true;
                }
                let mut bitset = Box::new(PagedSlotBitSet::default());
                for &existing in &slots[..n] {
                    bitset.insert(existing);
                }
                let inserted = bitset.insert(slot);
                *self = Self::Bitset(bitset);
                inserted
            }
            Self::Bitset(bitset) => bitset.insert(slot),
        }
    }

    #[inline]
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::Inline(slots, len) => {
                let n = *len as usize;
                let Some(pos) = slots[..n].iter().position(|&s| s == slot) else {
                    return false;
                };
                let last = n - 1;
                slots[pos] = slots[last];
                slots[last] = 0;
                *len = last as u8;
                true
            }
            Self::Bitset(bitset) => {
                if !bitset.remove(slot) {
                    return false;
                }
                if bitset.len() > 0 && bitset.len() <= BUCKET_SLOTS_DEMOTE_LEN {
                    let (inline, n) = bitset.drain_into_inline();
                    *self = Self::Inline(inline, n);
                }
                true
            }
        }
    }

    #[inline]
    fn for_each<F: FnMut(u32)>(&self, mut f: F) {
        match self {
            Self::Inline(slots, len) => {
                for &slot in &slots[..*len as usize] {
                    f(slot);
                }
            }
            Self::Bitset(bitset) => bitset.for_each(f),
        }
    }

    #[inline]
    fn drain_all(self, out: &mut Vec<u32>) {
        self.for_each(|slot| out.push(slot));
    }

    fn remove_if<F: FnMut(u32) -> bool>(&mut self, mut pred: F, out: &mut Vec<u32>) {
        match self {
            Self::Inline(slots, len) => {
                let mut i = 0usize;
                let mut n = *len as usize;
                while i < n {
                    let slot = slots[i];
                    if pred(slot) {
                        out.push(slot);
                        n -= 1;
                        slots[i] = slots[n];
                        slots[n] = 0;
                    } else {
                        i += 1;
                    }
                }
                *len = n as u8;
            }
            Self::Bitset(bitset) => {
                bitset.remove_if(pred, out);
                if bitset.len() > 0 && bitset.len() <= BUCKET_SLOTS_DEMOTE_LEN {
                    let (inline, n) = bitset.drain_into_inline();
                    *self = Self::Inline(inline, n);
                }
            }
        }
    }
}

/// Sparse reverse index mapping each 4 MiB host buffer device address bucket to the descriptor
/// slots referencing buffers in that bucket.
///
/// Keyed solely by `bda >> BDA_BUCKET_SHIFT` (4 MiB regions) with hybrid inline/paged-bitset
/// buckets so dynamic ring buffer offset rotations inside the same 4 MiB slab become an O(1)
/// no-op with zero map lookups, allocations, or bit writes, and cross-bucket updates avoid inner
/// hashing. Both retirement invalidation and reap-time scrubbing validate exact
/// `slot_buffer_bda(slots[s])` membership against target `[base, end)` intervals under the heap's
/// `slots` lock, preserving live sibling buffers sharing a boundary 4 MiB bucket.
///
/// Invariant: every bucket in `buckets` is non-empty.
#[derive(Clone, Debug, Default)]
pub(crate) struct BufferBdaSlots {
    buckets: HashMap<u64, BucketSlots, FxBuildHasher>,
}

impl BufferBdaSlots {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn bucket_len(&self, bda: u64) -> Option<usize> {
        if bda == 0 {
            return None;
        }
        self.buckets.get(&bda_bucket(bda)).map(BucketSlots::len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contains_bucket(&self, bda: u64) -> bool {
        bda != 0 && self.buckets.contains_key(&bda_bucket(bda))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contains_slot(&self, bda: u64, slot: u32) -> bool {
        bda != 0
            && self
                .buckets
                .get(&bda_bucket(bda))
                .is_some_and(|bucket| bucket.contains(slot))
    }

    #[cfg(test)]
    pub(crate) fn bucket_slots(&self, bda: u64) -> Option<Vec<u32>> {
        if bda == 0 {
            return None;
        }
        let bucket = self.buckets.get(&bda_bucket(bda))?;
        let mut slots = Vec::with_capacity(bucket.len());
        bucket.for_each(|slot| slots.push(slot));
        slots.sort_unstable();
        Some(slots)
    }

    #[cfg(test)]
    pub(crate) fn bucket_keys(&self) -> impl Iterator<Item = &u64> {
        self.buckets.keys()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.buckets.clear();
    }

    #[inline]
    fn insert_slot_in_bucket(&mut self, key: u64, slot: u32) {
        if slot >= MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
            return;
        }
        self.buckets.entry(key).or_default().insert(slot);
    }

    #[inline]
    fn remove_slot_in_bucket(&mut self, key: u64, slot: u32) {
        if let hash_map::Entry::Occupied(mut bucket_entry) = self.buckets.entry(key) {
            let bucket = bucket_entry.get_mut();
            bucket.remove(slot);
            if bucket.is_empty() {
                bucket_entry.remove();
            }
        }
    }

    /// Record `slot` as referencing non-zero `bda`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn insert_slot(&mut self, bda: u64, slot: u32) {
        if bda == 0 {
            return;
        }
        self.insert_slot_in_bucket(bda_bucket(bda), slot);
    }

    /// Remove `slot` from non-zero `bda`'s bucket, pruning the bucket when empty.
    #[cfg(test)]
    #[inline]
    pub(crate) fn remove_slot(&mut self, bda: u64, slot: u32) {
        if bda == 0 {
            return;
        }
        self.remove_slot_in_bucket(bda_bucket(bda), slot);
    }

    /// Apply one `(old_bda -> new_bda)` transition for `slot`.
    ///
    /// Transitions that stay inside the same 4 MiB bucket (including identical BDAs and zero/None
    /// pairs) return immediately with zero map lookups or writes.
    #[inline]
    pub(crate) fn apply_change(&mut self, slot: u32, old_bda: Option<u64>, new_bda: Option<u64>) {
        let prev_bucket = bda_bucket_opt(old_bda);
        let next_bucket = bda_bucket_opt(new_bda);
        if prev_bucket == next_bucket {
            return;
        }
        if let Some(prev) = prev_bucket {
            self.remove_slot_in_bucket(prev, slot);
        }
        if let Some(next) = next_bucket {
            self.insert_slot_in_bucket(next, slot);
        }
    }

    fn drain_bucket_changes(
        bucket: &mut BucketSlots,
        key: u64,
        changes: &[(u32, Option<u64>, Option<u64>)],
        mut i: usize,
    ) -> usize {
        while i < changes.len() {
            let (s, old_b, new_b) = changes[i];
            let p = bda_bucket_opt(old_b);
            let n = bda_bucket_opt(new_b);
            if p == n {
                i += 1;
                continue;
            }
            match (p, n) {
                (None, Some(na)) if na == key => {
                    bucket.insert(s);
                }
                (Some(pa), None) if pa == key => {
                    bucket.remove(s);
                }
                _ => break,
            }
            i += 1;
        }
        i
    }

    fn skip_absent_bucket_removes(
        key: u64,
        changes: &[(u32, Option<u64>, Option<u64>)],
        mut i: usize,
    ) -> usize {
        while i < changes.len() {
            let (_, old_b, new_b) = changes[i];
            let p = bda_bucket_opt(old_b);
            let n = bda_bucket_opt(new_b);
            if p == n || (p == Some(key) && n.is_none()) {
                i += 1;
            } else {
                break;
            }
        }
        i
    }

    fn drain_bucket_changes_raw(
        bucket: &mut BucketSlots,
        key: u64,
        changes: &[BdaBucketChange],
        mut i: usize,
    ) -> usize {
        while i < changes.len() {
            let c = changes[i];
            if c.old_bucket == c.new_bucket {
                i += 1;
                continue;
            }
            if c.old_bucket == NO_BDA_BUCKET && c.new_bucket == key {
                bucket.insert(c.slot);
            } else if c.old_bucket == key && c.new_bucket == NO_BDA_BUCKET {
                bucket.remove(c.slot);
            } else {
                break;
            }
            i += 1;
        }
        i
    }

    fn skip_absent_bucket_removes_raw(
        key: u64,
        changes: &[BdaBucketChange],
        mut i: usize,
    ) -> usize {
        while i < changes.len() {
            let c = changes[i];
            if c.old_bucket == c.new_bucket
                || (c.old_bucket == key && c.new_bucket == NO_BDA_BUCKET)
            {
                i += 1;
            } else {
                break;
            }
        }
        i
    }

    /// Apply a batch of pre-bucketed [`BdaBucketChange`] transitions, grouping interleaved updates
    /// by bucket via `ops` when the batch is large enough so each distinct bucket is looked up in
    /// the map at most once per batch while preserving exact chronological per-bucket order.
    pub(super) fn apply_bucket_changes_with_scratch(
        &mut self,
        changes: &[BdaBucketChange],
        ops: &mut Vec<BdaBucketOp>,
    ) {
        if changes.len() < BDA_BUCKET_GROUP_MIN || changes.len() > (u32::MAX as usize) / 2 {
            self.apply_bucket_changes(changes);
            return;
        }
        ops.clear();
        ops.reserve(changes.len());
        let mut sorted = true;
        let mut prev_bucket = 0u64;
        let mut seen_any = false;
        let mut run_switches = 0usize;
        for (idx, c) in changes.iter().enumerate() {
            if c.old_bucket == c.new_bucket {
                continue;
            }
            let base_seq = (idx as u32) << 1;
            if c.old_bucket != NO_BDA_BUCKET {
                if seen_any && c.old_bucket != prev_bucket {
                    run_switches += 1;
                    if c.old_bucket < prev_bucket {
                        sorted = false;
                    }
                }
                prev_bucket = c.old_bucket;
                seen_any = true;
                ops.push(BdaBucketOp {
                    bucket: c.old_bucket,
                    slot: c.slot,
                    seq: base_seq,
                });
            }
            if c.new_bucket != NO_BDA_BUCKET {
                if seen_any && c.new_bucket != prev_bucket {
                    run_switches += 1;
                    if c.new_bucket < prev_bucket {
                        sorted = false;
                    }
                }
                prev_bucket = c.new_bucket;
                seen_any = true;
                ops.push(BdaBucketOp {
                    bucket: c.new_bucket,
                    slot: c.slot,
                    seq: base_seq | 1,
                });
            }
        }
        if ops.is_empty() {
            return;
        }
        if !sorted && run_switches > 0 {
            ops.sort_unstable_by_key(|op| (op.bucket, op.seq));
        }
        self.apply_sorted_bucket_ops(ops);
    }

    fn apply_sorted_bucket_ops(&mut self, ops: &[BdaBucketOp]) {
        let mut i = 0;
        while i < ops.len() {
            let bucket_key = ops[i].bucket;
            let mut j = i + 1;
            while j < ops.len() && ops[j].bucket == bucket_key {
                j += 1;
            }
            let run = &ops[i..j];
            match self.buckets.entry(bucket_key) {
                hash_map::Entry::Occupied(mut occ) => {
                    let bucket = occ.get_mut();
                    Self::apply_ops_to_bucket(bucket, run);
                    if bucket.is_empty() {
                        occ.remove();
                    }
                }
                hash_map::Entry::Vacant(vac) => {
                    if let Some(first_ins) = run
                        .iter()
                        .position(|op| op.seq & 1 != 0 && op.slot < MAX_DESCRIPTOR_HEAP_DESCRIPTORS)
                    {
                        let bucket = vac.insert(BucketSlots::default());
                        Self::apply_ops_to_bucket(bucket, &run[first_ins..]);
                        if bucket.is_empty() {
                            self.buckets.remove(&bucket_key);
                        }
                    }
                }
            }
            i = j;
        }
    }

    fn apply_ops_to_bucket(bucket: &mut BucketSlots, run: &[BdaBucketOp]) {
        for op in run {
            if op.seq & 1 != 0 {
                bucket.insert(op.slot);
            } else {
                bucket.remove(op.slot);
            }
        }
    }

    /// Apply a batch of pre-bucketed [`BdaBucketChange`] transitions without re-computing
    /// `bda_bucket_opt` inside inner loops.
    pub(super) fn apply_bucket_changes(&mut self, changes: &[BdaBucketChange]) {
        let mut i = 0;
        while i < changes.len() {
            let c = changes[i];
            let p = c.old_bucket;
            let n = c.new_bucket;
            if p == n {
                i += 1;
                continue;
            }
            let key = if p == NO_BDA_BUCKET {
                n
            } else if n == NO_BDA_BUCKET {
                p
            } else {
                let run_start = i;
                let mut run_end = i + 1;
                while run_end < changes.len() {
                    let next = changes[run_end];
                    if next.old_bucket == next.new_bucket
                        || (next.old_bucket == p && next.new_bucket == n)
                    {
                        run_end += 1;
                    } else {
                        break;
                    }
                }
                if run_end == run_start + 1 {
                    self.remove_slot_in_bucket(p, c.slot);
                    self.insert_slot_in_bucket(n, c.slot);
                } else {
                    let mut any_valid_insert = false;
                    if let hash_map::Entry::Occupied(mut occ) = self.buckets.entry(p) {
                        let bucket = occ.get_mut();
                        for &item in &changes[run_start..run_end] {
                            if item.old_bucket == p && item.new_bucket == n {
                                bucket.remove(item.slot);
                                any_valid_insert |= item.slot < MAX_DESCRIPTOR_HEAP_DESCRIPTORS;
                            }
                        }
                        if bucket.is_empty() {
                            occ.remove();
                        }
                    } else {
                        any_valid_insert = changes[run_start..run_end].iter().any(|&item| {
                            item.slot < MAX_DESCRIPTOR_HEAP_DESCRIPTORS
                                && item.old_bucket == p
                                && item.new_bucket == n
                        });
                    }
                    if any_valid_insert {
                        let bucket = self.buckets.entry(n).or_default();
                        for &item in &changes[run_start..run_end] {
                            if item.slot < MAX_DESCRIPTOR_HEAP_DESCRIPTORS
                                && item.old_bucket == p
                                && item.new_bucket == n
                            {
                                bucket.insert(item.slot);
                            }
                        }
                    }
                }
                i = run_end;
                continue;
            };
            let remove_empty = match self.buckets.entry(key) {
                hash_map::Entry::Occupied(mut occ) => {
                    let bucket = occ.get_mut();
                    i = Self::drain_bucket_changes_raw(bucket, key, changes, i);
                    if bucket.is_empty() {
                        occ.remove();
                    }
                    false
                }
                hash_map::Entry::Vacant(vac) => {
                    if n != NO_BDA_BUCKET {
                        let bucket = vac.insert(BucketSlots::default());
                        i = Self::drain_bucket_changes_raw(bucket, key, changes, i);
                        bucket.is_empty()
                    } else {
                        i = Self::skip_absent_bucket_removes_raw(key, changes, i + 1);
                        false
                    }
                }
            };
            if remove_empty {
                self.buckets.remove(&key);
            }
        }
    }

    /// Apply a batch of `(slot, old_bda, new_bda)` transitions while skipping same-bucket
    /// rotations in O(1) and caching the active bucket lookup across consecutive entries targeting
    /// the same 4 MiB slab.
    pub(crate) fn apply_changes(&mut self, changes: &[(u32, Option<u64>, Option<u64>)]) {
        let mut i = 0;
        while i < changes.len() {
            let (slot, old_bda, new_bda) = changes[i];
            let prev_bucket = bda_bucket_opt(old_bda);
            let next_bucket = bda_bucket_opt(new_bda);
            if prev_bucket == next_bucket {
                i += 1;
                continue;
            }
            let key = match (prev_bucket, next_bucket) {
                (None, Some(n)) => n,
                (Some(p), None) => p,
                (Some(p), Some(n)) => {
                    // Advance across consecutive transitions sharing the same (p -> n) pair
                    // (plus interleaved same-bucket no-ops) so each map bucket is looked up
                    // at most once per run.
                    let run_start = i;
                    let mut run_end = i + 1;
                    while run_end < changes.len() {
                        let (_, ob, nb) = changes[run_end];
                        let pb = bda_bucket_opt(ob);
                        let nbb = bda_bucket_opt(nb);
                        if pb == nbb || (pb == Some(p) && nbb == Some(n)) {
                            run_end += 1;
                        } else {
                            break;
                        }
                    }
                    if run_end == run_start + 1 {
                        self.remove_slot_in_bucket(p, slot);
                        self.insert_slot_in_bucket(n, slot);
                    } else {
                        let mut any_valid_insert = false;
                        if let hash_map::Entry::Occupied(mut occ) = self.buckets.entry(p) {
                            let bucket = occ.get_mut();
                            for &(s, ob, nb) in &changes[run_start..run_end] {
                                if bda_bucket_opt(ob) == Some(p) && bda_bucket_opt(nb) == Some(n) {
                                    bucket.remove(s);
                                    any_valid_insert |= s < MAX_DESCRIPTOR_HEAP_DESCRIPTORS;
                                }
                            }
                            if bucket.is_empty() {
                                occ.remove();
                            }
                        } else {
                            any_valid_insert =
                                changes[run_start..run_end].iter().any(|&(s, ob, nb)| {
                                    s < MAX_DESCRIPTOR_HEAP_DESCRIPTORS
                                        && bda_bucket_opt(ob) == Some(p)
                                        && bda_bucket_opt(nb) == Some(n)
                                });
                        }
                        if any_valid_insert {
                            let bucket = self.buckets.entry(n).or_default();
                            for &(s, ob, nb) in &changes[run_start..run_end] {
                                if s < MAX_DESCRIPTOR_HEAP_DESCRIPTORS
                                    && bda_bucket_opt(ob) == Some(p)
                                    && bda_bucket_opt(nb) == Some(n)
                                {
                                    bucket.insert(s);
                                }
                            }
                        }
                    }
                    i = run_end;
                    continue;
                }
                (None, None) => unreachable!(),
            };
            let remove_empty = match self.buckets.entry(key) {
                hash_map::Entry::Occupied(mut occ) => {
                    let bucket = occ.get_mut();
                    i = Self::drain_bucket_changes(bucket, key, changes, i);
                    if bucket.is_empty() {
                        occ.remove();
                    }
                    false
                }
                hash_map::Entry::Vacant(vac) => {
                    if next_bucket.is_some() {
                        let bucket = vac.insert(BucketSlots::default());
                        i = Self::drain_bucket_changes(bucket, key, changes, i);
                        bucket.is_empty()
                    } else {
                        i = Self::skip_absent_bucket_removes(key, changes, i + 1);
                        false
                    }
                }
            };
            if remove_empty {
                self.buckets.remove(&key);
            }
        }
    }

    /// Visit every candidate slot in buckets intersecting `[base, end)`.
    ///
    /// Callers must verify exact `slot_buffer_bda(slots[s])` membership in `[base, end)` because
    /// boundary buckets may also contain slots referencing live sibling buffers.
    pub(crate) fn for_each_in_range<F: FnMut(u32)>(&self, base: u64, end: u64, mut f: F) {
        if base >= end || self.buckets.is_empty() {
            return;
        }
        let first_bucket = bda_bucket(base);
        let last_bucket = bda_bucket(end - 1);
        let span = last_bucket - first_bucket;
        if span == 0 {
            if let Some(bucket) = self.buckets.get(&first_bucket) {
                bucket.for_each(&mut f);
            }
        } else if span < self.buckets.len() as u64 {
            for key in first_bucket..=last_bucket {
                if let Some(bucket) = self.buckets.get(&key) {
                    bucket.for_each(&mut f);
                }
            }
        } else {
            for (&key, bucket) in &self.buckets {
                if key >= first_bucket && key <= last_bucket {
                    bucket.for_each(&mut f);
                }
            }
        }
    }

    /// Remove slots covered by `[base, end)`, appending removed slots to `out` and pruning empty
    /// buckets.
    ///
    /// Strictly interior buckets (`first_bucket < key < last_bucket`) are drained completely;
    /// boundary buckets filter each slot through `matches_slot` so live sibling buffers sharing a
    /// boundary 4 MiB bucket stay indexed.
    pub(crate) fn remove_range<F: FnMut(u32) -> bool>(
        &mut self,
        base: u64,
        end: u64,
        mut matches_slot: F,
        out: &mut Vec<u32>,
    ) {
        if base >= end || self.buckets.is_empty() {
            return;
        }
        let first_bucket = bda_bucket(base);
        let last_bucket = bda_bucket(end - 1);
        let span = last_bucket - first_bucket;
        if span == 0 {
            if let hash_map::Entry::Occupied(mut occ) = self.buckets.entry(first_bucket) {
                let bucket = occ.get_mut();
                bucket.remove_if(&mut matches_slot, out);
                if bucket.is_empty() {
                    occ.remove();
                }
            }
        } else if span < self.buckets.len() as u64 {
            for key in first_bucket..=last_bucket {
                if let hash_map::Entry::Occupied(mut occ) = self.buckets.entry(key) {
                    let bucket = occ.get_mut();
                    if key > first_bucket && key < last_bucket {
                        std::mem::take(bucket).drain_all(out);
                        occ.remove();
                    } else {
                        bucket.remove_if(&mut matches_slot, out);
                        if bucket.is_empty() {
                            occ.remove();
                        }
                    }
                }
            }
        } else {
            self.buckets.retain(|&bucket_key, bucket| {
                if bucket_key > first_bucket && bucket_key < last_bucket {
                    std::mem::take(bucket).drain_all(out);
                    false
                } else if bucket_key == first_bucket || bucket_key == last_bucket {
                    bucket.remove_if(&mut matches_slot, out);
                    !bucket.is_empty()
                } else {
                    true
                }
            });
        }
    }
}

/// Side-table `RwLock<SlotMap<V>>` paired with an atomic `non_empty` flag so hot paths can skip
/// locking empty tables with a single `Ordering::Acquire` load.
///
/// Any caller that inserts or removes entries MUST acquire the lock through [`Self::write_tracked`]
/// so `non_empty` stays synchronized with `Ordering::Release` before the write lock drops.
pub(crate) struct TrackedSlotMap<V> {
    lock: RwLock<SlotMap<V>>,
    non_empty: std::sync::atomic::AtomicBool,
}

impl<V> Default for TrackedSlotMap<V> {
    #[inline]
    fn default() -> Self {
        Self {
            lock: RwLock::new(SlotMap::new()),
            non_empty: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl<V> std::ops::Deref for TrackedSlotMap<V> {
    type Target = RwLock<SlotMap<V>>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.lock
    }
}

impl<V> TrackedSlotMap<V> {
    #[inline]
    pub(crate) fn has_entries(&self) -> bool {
        self.non_empty.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn is_empty_fast(&self) -> bool {
        !self.non_empty.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn write_tracked(&self) -> TrackedSlotMapWriteGuard<'_, V> {
        let guard = self.lock.write().unwrap_or_else(|p| p.into_inner());
        let was_non_empty = !guard.is_empty();
        TrackedSlotMapWriteGuard {
            guard,
            non_empty: &self.non_empty,
            was_non_empty,
        }
    }
}

/// Exclusive write guard for [`TrackedSlotMap`] that updates its atomic `non_empty` flag with
/// `Ordering::Release` before releasing the lock whenever emptiness changed.
pub(crate) struct TrackedSlotMapWriteGuard<'a, V> {
    guard: std::sync::RwLockWriteGuard<'a, SlotMap<V>>,
    non_empty: &'a std::sync::atomic::AtomicBool,
    was_non_empty: bool,
}

impl<V> std::ops::Deref for TrackedSlotMapWriteGuard<'_, V> {
    type Target = SlotMap<V>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<V> std::ops::DerefMut for TrackedSlotMapWriteGuard<'_, V> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl<V> Drop for TrackedSlotMapWriteGuard<'_, V> {
    #[inline]
    fn drop(&mut self) {
        let now_non_empty = !self.guard.is_empty();
        if now_non_empty != self.was_non_empty {
            self.non_empty.store(now_non_empty, Ordering::Release);
        }
    }
}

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
    /// Sparse reverse index mapping each 4 MiB host buffer device address bucket stored in
    /// `CBV_SRV_UAV` `slots` (`Descriptor::Buffer`) to the slot indices referencing it, enabling
    /// O(log N + K) range invalidation and reap-time host scrubbing without scanning full heaps.
    ///
    /// Lock order: acquired strictly AFTER `slots` and `texture_view_slots` (never reverse).
    pub(crate) buffer_bda_slots: RwLock<BufferBdaSlots>,
    /// Sparse per-slot subresource metadata for `TEXTURE2D` / `TEXTURE2DARRAY` UAV views.
    pub(crate) uav_subresources: TrackedSlotMap<UavTextureSubresource>,
    /// Sparse per-slot buffer-view metadata for `ShadowArena` descriptor reconciliation (`#1066`).
    pub(crate) buffer_view_meta: TrackedSlotMap<BufferViewMeta>,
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
        self.track_texture_view_id_change(
            slot,
            slot_texture_view_id(old),
            slot_texture_view_id(new),
        );
    }

    /// Update `texture_view_slots` using pre-extracted `(old_view, new_view)` IDs.
    ///
    /// Lock order: caller holds `self.slots.write()`, never reverse.
    #[inline]
    pub(crate) fn track_texture_view_id_change(
        &self,
        slot: u32,
        old_view: Option<TextureViewId>,
        new_view: Option<TextureViewId>,
    ) {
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
        self.track_buffer_bda_value_change(slot, slot_buffer_bda(old), slot_buffer_bda(new));
    }

    /// Update `buffer_bda_slots` using pre-extracted `(old_bda, new_bda)` addresses.
    ///
    /// Lock order: caller holds `self.slots.write()` (and not `buffer_bda_slots`), never reverse.
    #[inline]
    pub(crate) fn track_buffer_bda_value_change(
        &self,
        slot: u32,
        old_bda: Option<u64>,
        new_bda: Option<u64>,
    ) {
        if bda_bucket_opt(old_bda) == bda_bucket_opt(new_bda) {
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

    /// Lock-free check whether `uav_subresources` currently holds any entry.
    #[inline]
    #[must_use]
    pub(crate) fn has_uav_subresources(&self) -> bool {
        self.uav_subresources.has_entries()
    }

    /// Lock-free check whether `buffer_view_meta` currently holds any entry.
    #[inline]
    #[must_use]
    pub(crate) fn has_buffer_view_meta(&self) -> bool {
        self.buffer_view_meta.has_entries()
    }

    /// Record or clear subresource metadata for a UAV descriptor slot.
    ///
    /// Callers must keep this paired with the matching texture descriptor kind in `slots` (the
    /// commit path filters removal probes by the previous slot kind under `SlotOrder`).
    /// Out-of-range slots (`slot >= self.desc.num_descriptors`) are ignored so the paged side
    /// table stays bounded by heap size.
    pub fn set_uav_subresource(&self, slot: u32, sub: Option<UavTextureSubresource>) {
        if slot >= self.desc.num_descriptors {
            return;
        }
        if sub.is_none() && self.uav_subresources.is_empty_fast() {
            return;
        }
        let mut map = self.uav_subresources.write_tracked();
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
        if self.uav_subresources.is_empty_fast() {
            return None;
        }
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
        if src.uav_subresources.is_empty_fast() {
            if !self.uav_subresources.is_empty_fast() {
                let mut dst_map = self.uav_subresources.write_tracked();
                if !dst_map.is_empty() {
                    for i in 0..count {
                        dst_map.remove(&(dst_start + i));
                    }
                }
            }
            return;
        }
        let snapshot: Vec<Option<UavTextureSubresource>> = {
            let src_map = src
                .uav_subresources
                .read()
                .unwrap_or_else(|p| p.into_inner());
            if src_map.is_empty() {
                drop(src_map);
                if !self.uav_subresources.is_empty_fast() {
                    let mut dst_map = self.uav_subresources.write_tracked();
                    if !dst_map.is_empty() {
                        for i in 0..count {
                            dst_map.remove(&(dst_start + i));
                        }
                    }
                }
                return;
            }
            (0..count)
                .map(|i| src_map.get(&(src_start + i)).copied())
                .collect()
        };
        let mut dst_map = self.uav_subresources.write_tracked();
        for (i, meta) in snapshot.into_iter().enumerate() {
            let dst_slot = dst_start + i as u32;
            if dst_slot >= self.desc.num_descriptors {
                continue;
            }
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
    ///
    /// Callers must keep this paired with the matching buffer descriptor kind in `slots` (the
    /// commit path filters removal probes by the previous slot kind under `SlotOrder`).
    /// Out-of-range slots (`slot >= self.desc.num_descriptors`) are ignored so the paged side
    /// table stays bounded by heap size.
    pub fn set_buffer_view_meta(&self, slot: u32, meta: Option<BufferViewMeta>) {
        if slot >= self.desc.num_descriptors {
            return;
        }
        if meta.is_none() && self.buffer_view_meta.is_empty_fast() {
            return;
        }
        let mut map = self.buffer_view_meta.write_tracked();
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
        if self.buffer_view_meta.is_empty_fast() {
            return None;
        }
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
        if src.buffer_view_meta.is_empty_fast() {
            if !self.buffer_view_meta.is_empty_fast() {
                let mut dst_map = self.buffer_view_meta.write_tracked();
                if !dst_map.is_empty() {
                    for i in 0..count {
                        dst_map.remove(&(dst_start + i));
                    }
                }
            }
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
                if !self.buffer_view_meta.is_empty_fast() {
                    let mut dst_map = self.buffer_view_meta.write_tracked();
                    if !dst_map.is_empty() {
                        for i in 0..count {
                            dst_map.remove(&(dst_start + i));
                        }
                    }
                }
                return;
            }
            (0..count)
                .map(|i| src_map.get(&(src_start + i)).copied())
                .collect()
        };
        let mut inserted_any = false;
        let mut dst_map = self.buffer_view_meta.write_tracked();
        for (i, meta) in snapshot.into_iter().enumerate() {
            let dst_slot = dst_start + i as u32;
            if dst_slot >= self.desc.num_descriptors {
                continue;
            }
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
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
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
    index.apply_change(slot, old_view, new_view);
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
/// index, removing empty address keys and buckets so the index stays compact.
#[inline]
pub(crate) fn apply_buffer_bda_slot_change(
    index: &mut BufferBdaSlots,
    slot: u32,
    old_bda: Option<u64>,
    new_bda: Option<u64>,
) {
    index.apply_change(slot, old_bda, new_bda);
}

#[cfg(test)]
mod slot_set_tests {
    use super::{SLOT_SET_DEMOTE_LEN, SLOT_SET_INLINE_CAP, SlotSet};

    #[test]
    fn slot_set_transitions_hysteresis_and_duplicates() {
        let mut set = SlotSet::default();
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert!(!set.contains(10));
        assert!(!set.remove(10));
        assert_eq!(set.iter().collect::<Vec<_>>(), Vec::<u32>::new());

        // 0 -> 1..=4 stay Inline with zero heap allocation.
        for (i, slot) in [10u32, 20, 30, 40].into_iter().enumerate() {
            assert!(set.insert(slot));
            assert!(matches!(set, SlotSet::Inline(_, _)));
            assert!(!set.is_empty());
            assert_eq!(set.len(), i + 1);
            assert!(set.contains(slot));
        }
        assert_eq!(set.len(), SLOT_SET_INLINE_CAP);
        assert!(!set.contains(50));

        // Duplicate insert in Inline & remove non-member.
        assert!(!set.insert(20));
        assert!(!set.remove(99));
        assert!(matches!(set, SlotSet::Inline(_, 4)));
        let mut inline_items: Vec<u32> = set.iter().collect();
        inline_items.sort_unstable();
        assert_eq!(inline_items, vec![10, 20, 30, 40]);

        // Swap-remove inside Inline preserves remaining entries.
        assert!(set.remove(20));
        assert!(matches!(set, SlotSet::Inline(_, 3)));
        assert!(!set.contains(20));
        assert!(set.insert(25));
        assert!(matches!(set, SlotSet::Inline(_, 4)));

        // 4 -> 5 promotes to Many.
        assert!(set.insert(50));
        assert!(matches!(set, SlotSet::Many(_)));
        assert_eq!(set.len(), 5);
        assert!(
            set.contains(10)
                && set.contains(25)
                && set.contains(30)
                && set.contains(40)
                && set.contains(50)
        );

        // Duplicate insert in Many & remove non-member.
        assert!(!set.insert(50));
        assert!(!set.remove(99));
        assert_eq!(set.len(), 5);

        // Hysteresis: 5 -> 4 -> 3 stay Many so oscillation around 4/5 does not reallocate.
        assert!(set.remove(25));
        assert_eq!(set.len(), 4);
        assert!(matches!(set, SlotSet::Many(_)));
        assert!(set.insert(60));
        assert_eq!(set.len(), 5);
        assert!(matches!(set, SlotSet::Many(_)));
        assert!(set.remove(60));
        assert!(set.remove(10));
        assert_eq!(set.len(), 3);
        assert!(matches!(set, SlotSet::Many(_)));

        let mut items: Vec<u32> = (&set).into_iter().collect();
        items.sort_unstable();
        assert_eq!(items, vec![30, 40, 50]);

        // 3 -> 2 demotes back to Inline at SLOT_SET_DEMOTE_LEN.
        assert!(set.remove(40));
        assert_eq!(set.len(), SLOT_SET_DEMOTE_LEN);
        assert!(matches!(set, SlotSet::Inline(_, 2)));
        assert!(set.contains(30) && set.contains(50));
        assert!(!set.contains(40));

        // Duplicate remove of already-removed member.
        assert!(!set.remove(40));
        assert_eq!(set.len(), 2);

        // 2 -> 1 -> 0
        assert!(set.remove(30));
        assert!(matches!(set, SlotSet::Inline(_, 1)));
        assert!(set.contains(50));
        assert!(set.remove(50));
        assert!(matches!(set, SlotSet::Empty));
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert_eq!(set.into_iter().collect::<Vec<_>>(), Vec::<u32>::new());

        // ExactSizeIterator for Inline and Many (both borrowed and owned).
        let mut inline = SlotSet::default();
        inline.insert(7);
        inline.insert(11);
        inline.insert(13);
        let mut iter = inline.iter();
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.next(), Some(7));
        assert_eq!(iter.len(), 2);
        let mut owned_iter = inline.into_iter();
        assert_eq!(owned_iter.len(), 3);
        assert_eq!(owned_iter.next(), Some(7));
        assert_eq!(owned_iter.len(), 2);
        assert_eq!(owned_iter.collect::<Vec<_>>(), vec![11, 13]);

        let mut many = SlotSet::default();
        for s in [3u32, 9, 15, 21, 27] {
            many.insert(s);
        }
        assert!(matches!(many, SlotSet::Many(_)));
        let mut out: Vec<u32> = many.into_iter().collect();
        out.sort_unstable();
        assert_eq!(out, vec![3, 9, 15, 21, 27]);
    }
}

#[cfg(test)]
mod buffer_bda_slots_tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{
        BDA_BUCKET_SHIFT, BUCKET_SLOTS_DEMOTE_LEN, BUCKET_SLOTS_INLINE_CAP, BucketSlots,
        BufferBdaSlots, MAX_DESCRIPTOR_HEAP_DESCRIPTORS, ViewSlots, apply_buffer_bda_slot_change,
        apply_texture_view_slot_change, bda_bucket,
    };
    use gantry_host_api::TextureViewId;

    const BUCKET_SIZE: u64 = 1u64 << BDA_BUCKET_SHIFT;

    fn collect_range(index: &BufferBdaSlots, base: u64, end: u64) -> Vec<u32> {
        let mut slots = Vec::new();
        index.for_each_in_range(base, end, |slot| slots.push(slot));
        slots.sort_unstable();
        slots
    }

    #[test]
    fn single_bucket_and_multi_slot_same_bucket() {
        let mut index = BufferBdaSlots::default();
        assert!(index.is_empty());
        assert_eq!(index.bucket_count(), 0);

        let a = BUCKET_SIZE + 0x100;
        let b = BUCKET_SIZE + 0x200;
        // Zero BDA is ignored.
        index.insert_slot(0, 99);
        assert!(index.is_empty());
        assert!(index.bucket_len(0).is_none());
        assert!(!index.contains_bucket(0));

        // Out-of-bounds slot index is ignored cleanly without creating an empty bucket.
        index.insert_slot(a, MAX_DESCRIPTOR_HEAP_DESCRIPTORS);
        assert!(index.is_empty());
        assert_eq!(index.bucket_count(), 0);

        index.insert_slot(a, 1);
        index.insert_slot(a, 2);
        index.insert_slot(b, 3);
        // Duplicate insert in same bucket does not inflate bucket length.
        index.insert_slot(b, 1);
        assert_eq!(index.bucket_count(), 1);
        assert_eq!(index.bucket_len(a), Some(3));
        assert_eq!(index.bucket_slots(a), Some(vec![1, 2, 3]));
        assert!(index.contains_slot(b, 3));

        // Removing slots decrements bucket length and prunes the bucket only when empty.
        index.remove_slot(a, 1);
        assert_eq!(index.bucket_len(a), Some(2));
        assert_eq!(index.bucket_count(), 1);

        index.remove_slot(a, 2);
        assert_eq!(index.bucket_len(a), Some(1));
        assert!(index.contains_slot(b, 3));
        assert_eq!(index.bucket_count(), 1);

        index.remove_slot(b, 3);
        assert!(index.is_empty());
        assert_eq!(index.bucket_count(), 0);
        assert_eq!(index.bucket_keys().count(), 0);
    }

    #[test]
    fn bucket_slots_promote_demote_hysteresis_and_sparse_high_slots() {
        let mut bucket = BucketSlots::default();
        assert!(bucket.is_empty());
        assert_eq!(bucket.len(), 0);
        assert!(matches!(bucket, BucketSlots::Inline(_, 0)));

        // Out-of-bounds slot is rejected without promoting.
        assert!(!bucket.insert(MAX_DESCRIPTOR_HEAP_DESCRIPTORS));
        assert!(bucket.is_empty());

        let sparse_slots = [
            0u32,
            63,
            64,
            255,
            256,
            350_000,
            1_245_183,
            MAX_DESCRIPTOR_HEAP_DESCRIPTORS - 1,
        ];
        assert_eq!(sparse_slots.len(), BUCKET_SLOTS_INLINE_CAP);
        for (idx, &slot) in sparse_slots.iter().enumerate() {
            assert!(bucket.insert(slot));
            assert!(matches!(bucket, BucketSlots::Inline(_, _)));
            assert_eq!(bucket.len(), idx + 1);
            assert!(bucket.contains(slot));
        }
        // Duplicate insert in Inline.
        assert!(!bucket.insert(256));
        assert!(matches!(bucket, BucketSlots::Inline(_, 8)));

        // 9th distinct slot promotes to paged Bitset.
        assert!(bucket.insert(512));
        assert!(matches!(bucket, BucketSlots::Bitset(_)));
        assert_eq!(bucket.len(), 9);
        assert!(!bucket.insert(512));
        assert!(!bucket.insert(MAX_DESCRIPTOR_HEAP_DESCRIPTORS));
        for &slot in sparse_slots.iter().chain([512u32].iter()) {
            assert!(bucket.contains(slot));
        }

        // Remove & re-insert across page boundary exercises the empty-page freelist.
        assert!(bucket.remove(350_000));
        assert_eq!(bucket.len(), 8);
        assert!(matches!(bucket, BucketSlots::Bitset(ref b) if b.freelist_len() == 1));
        assert!(!bucket.contains(350_000));
        assert!(bucket.insert(700_000));
        assert!(matches!(bucket, BucketSlots::Bitset(ref b) if b.freelist_len() == 0));
        assert!(bucket.contains(700_000));

        // Hysteresis: 9 -> 8 -> 7 -> 6 -> 5 stay in Bitset.
        for &drop_slot in &[700_000u32, 63, 64, 255] {
            assert!(bucket.remove(drop_slot));
            assert!(matches!(bucket, BucketSlots::Bitset(_)));
        }
        assert_eq!(bucket.len(), 5);
        assert!(bucket.insert(63));
        assert!(matches!(bucket, BucketSlots::Bitset(_)));
        assert!(bucket.remove(63));

        // 5 -> 4 demotes back to Inline.
        assert!(bucket.remove(256));
        assert_eq!(bucket.len(), BUCKET_SLOTS_DEMOTE_LEN);
        assert!(matches!(bucket, BucketSlots::Inline(_, 4)));
        let mut remaining = Vec::new();
        bucket.for_each(|s| remaining.push(s));
        remaining.sort_unstable();
        assert_eq!(
            remaining,
            vec![0, 512, 1_245_183, MAX_DESCRIPTOR_HEAP_DESCRIPTORS - 1]
        );

        // Drain to empty.
        for s in remaining {
            assert!(bucket.remove(s));
        }
        assert!(bucket.is_empty());
    }

    #[test]
    fn boundary_bucket_remove_range_preserves_live_sibling_and_prunes_after_both() {
        for count_per_buf in [2usize, 12usize] {
            let mut index = BufferBdaSlots::default();
            let mut slot_to_bda = BTreeMap::new();
            let base_a = BUCKET_SIZE * 7 + 0x1000;
            let end_a = base_a + 0x2000;
            let base_b = BUCKET_SIZE * 7 + 0x4000;
            let end_b = base_b + 0x2000;

            let mut expected_a = Vec::new();
            let mut expected_b = Vec::new();
            for i in 0..count_per_buf {
                let sa = (i * 3) as u32;
                let sb = (i * 3 + 1000) as u32;
                let ba = base_a + (i as u64) * 64;
                let bb = base_b + (i as u64) * 64;
                index.insert_slot(ba, sa);
                index.insert_slot(bb, sb);
                slot_to_bda.insert(sa, ba);
                slot_to_bda.insert(sb, bb);
                expected_a.push(sa);
                expected_b.push(sb);
            }
            assert_eq!(index.bucket_count(), 1);
            assert_eq!(index.bucket_len(base_a), Some(count_per_buf * 2));

            // Removing buffer A removes only A's slots; sibling B stays intact in the same bucket.
            let mut removed = Vec::new();
            index.remove_range(
                base_a,
                end_a,
                |s| {
                    slot_to_bda
                        .get(&s)
                        .is_some_and(|&bda| base_a <= bda && bda < end_a)
                },
                &mut removed,
            );
            removed.sort_unstable();
            assert_eq!(removed, expected_a);
            assert_eq!(index.bucket_count(), 1);
            assert_eq!(index.bucket_slots(base_b), Some(expected_b.clone()));

            // Removing sibling B later finds all of B's slots and prunes the bucket completely.
            removed.clear();
            index.remove_range(
                base_b,
                end_b,
                |s| {
                    slot_to_bda
                        .get(&s)
                        .is_some_and(|&bda| base_b <= bda && bda < end_b)
                },
                &mut removed,
            );
            removed.sort_unstable();
            assert_eq!(removed, expected_b);
            assert!(index.is_empty());
            assert_eq!(index.bucket_count(), 0);
        }
    }

    #[test]
    fn cross_bucket_range_queries_and_multi_bucket_removal() {
        let mut index = BufferBdaSlots::default();
        let b0_hi = BUCKET_SIZE - 1;
        let b1_lo = BUCKET_SIZE;
        let b1_mid = BUCKET_SIZE + 0x400;
        let b2_lo = BUCKET_SIZE * 2;
        let b2_mid = BUCKET_SIZE * 2 + 0x800;
        let b3_lo = BUCKET_SIZE * 3;
        let b3_hi = BUCKET_SIZE * 4 - 1;

        let slot_to_bda = BTreeMap::from([
            (10u32, b0_hi),
            (11, b1_lo),
            (12, b1_mid),
            (13, b2_lo),
            (14, b2_mid),
            (15, b3_lo),
            (16, b3_hi),
        ]);
        for (&slot, &bda) in &slot_to_bda {
            index.insert_slot(bda, slot);
        }
        assert_eq!(index.bucket_count(), 4);

        // Empty / inverted ranges.
        assert_eq!(collect_range(&index, b1_lo, b1_lo), Vec::<u32>::new());
        assert_eq!(collect_range(&index, b2_lo, b1_lo), Vec::<u32>::new());

        // Bucket-granular candidate iteration includes all slots in intersecting buckets.
        assert_eq!(collect_range(&index, b1_lo, b2_lo), vec![11, 12]);
        assert_eq!(collect_range(&index, b0_hi, b1_lo), vec![10]);
        assert_eq!(collect_range(&index, b1_lo, b1_lo + 1), vec![11, 12]);
        assert_eq!(collect_range(&index, b1_mid, b3_lo), vec![11, 12, 13, 14]);
        assert_eq!(
            collect_range(&index, b1_mid, b3_hi),
            vec![11, 12, 13, 14, 15, 16]
        );

        // Remove interior + partial edge buckets; `b1_lo` and `b3_hi` must survive.
        let mut removed = Vec::new();
        index.remove_range(
            b1_mid,
            b3_hi,
            |s| {
                slot_to_bda
                    .get(&s)
                    .is_some_and(|&bda| b1_mid <= bda && bda < b3_hi)
            },
            &mut removed,
        );
        removed.sort_unstable();
        assert_eq!(removed, vec![12, 13, 14, 15]);
        // Interior bucket 2 is completely empty and pruned; edge buckets retain survivors.
        assert_eq!(index.bucket_count(), 3);
        assert!(index.contains_slot(b0_hi, 10));
        assert!(index.contains_slot(b1_lo, 11));
        assert!(!index.contains_slot(b1_mid, 12));
        assert!(!index.contains_bucket(b2_lo));
        assert!(!index.contains_slot(b3_lo, 15));
        assert!(index.contains_slot(b3_hi, 16));

        // Remove with `base >= end` is a no-op.
        removed.clear();
        index.remove_range(b3_hi, b3_hi, |_| true, &mut removed);
        assert!(removed.is_empty());
        assert_eq!(index.bucket_count(), 3);

        index.clear();
        assert!(index.is_empty());
        assert_eq!(index.bucket_count(), 0);
    }

    #[test]
    fn range_end_u64_max_is_overflow_safe_and_exclusive() {
        let mut index = BufferBdaSlots::default();
        let before = u64::MAX - 16;
        let max_minus_1 = u64::MAX - 1;
        let max_val = u64::MAX;

        let slot_to_bda = BTreeMap::from([(1u32, before), (2, max_minus_1), (3, max_val)]);
        for (&slot, &bda) in &slot_to_bda {
            index.insert_slot(bda, slot);
        }

        assert_eq!(collect_range(&index, before, max_val), vec![1, 2, 3]);
        let mut removed = Vec::new();
        index.remove_range(
            before,
            max_val,
            |s| {
                slot_to_bda
                    .get(&s)
                    .is_some_and(|&bda| before <= bda && bda < max_val)
            },
            &mut removed,
        );
        removed.sort_unstable();
        assert_eq!(removed, vec![1, 2]);
        assert!(!index.contains_slot(before, 1));
        assert!(!index.contains_slot(max_minus_1, 2));
        assert!(index.contains_slot(max_val, 3));
        assert_eq!(index.bucket_count(), 1);
    }

    #[test]
    fn apply_change_noop_same_bucket_and_cross_bucket_moves() {
        let mut index = BufferBdaSlots::default();
        let a = BUCKET_SIZE + 0x10;
        let b = BUCKET_SIZE + 0x20;
        let c = BUCKET_SIZE * 5 + 0x30;

        // Same-BDA and same-bucket transitions on empty index are O(1) no-ops.
        apply_buffer_bda_slot_change(&mut index, 0, Some(a), Some(a));
        apply_buffer_bda_slot_change(&mut index, 0, Some(a), Some(b));
        assert!(index.is_empty());

        // None -> Some
        apply_buffer_bda_slot_change(&mut index, 0, None, Some(a));
        assert_eq!(index.bucket_count(), 1);
        assert!(index.contains_slot(a, 0));

        // Same-BDA and same-bucket transitions leave membership intact.
        apply_buffer_bda_slot_change(&mut index, 0, Some(a), Some(a));
        apply_buffer_bda_slot_change(&mut index, 0, Some(a), Some(b));
        assert_eq!(index.bucket_len(b), Some(1));
        assert!(index.contains_slot(b, 0));

        // Cross-bucket move `b -> c` prunes `b`'s bucket and creates `c`'s bucket.
        apply_buffer_bda_slot_change(&mut index, 0, Some(b), Some(c));
        assert!(!index.contains_bucket(b));
        assert!(index.contains_slot(c, 0));
        assert_eq!(index.bucket_count(), 1);

        // Some -> None prunes everything.
        apply_buffer_bda_slot_change(&mut index, 0, Some(c), None);
        assert!(index.is_empty());
        assert_eq!(index.bucket_count(), 0);
    }

    #[test]
    fn apply_changes_batches_same_bucket_cross_bucket_and_prunes_empty() {
        let mut index = BufferBdaSlots::default();
        let b1_a = BUCKET_SIZE + 0x10;
        let b1_b = BUCKET_SIZE + 0x20;
        let b1_c = BUCKET_SIZE + 0x30;
        let b2_a = BUCKET_SIZE * 2 + 0x10;
        let b3_absent = BUCKET_SIZE * 3 + 0x40;

        index.apply_changes(&[
            (0, None, Some(b1_a)),
            (1, None, Some(b1_a)),
            (2, None, Some(b1_b)),
            (0, Some(b1_a), Some(b1_c)), // same-bucket no-op
            (1, Some(b1_a), Some(b2_a)), // cross-bucket move
            (3, Some(b3_absent), None),
            (4, Some(b3_absent + 0x10), None),
            (5, Some(b1_b), Some(b1_b)), // no-op
            (6, None, Some(0)),          // zero BDA ignored
        ]);
        assert_eq!(index.bucket_count(), 2);
        assert_eq!(index.bucket_slots(b1_a), Some(vec![0, 2]));
        assert_eq!(index.bucket_slots(b2_a), Some(vec![1]));

        // Removing all entries in bucket 1 prunes it cleanly, leaving bucket 2.
        index.apply_changes(&[(2, Some(b1_b), None), (0, Some(b1_c), None)]);
        assert_eq!(index.bucket_count(), 1);
        assert_eq!(index.bucket_slots(b2_a), Some(vec![1]));

        // Removing last entry in bucket 2 prunes everything.
        index.apply_changes(&[(1, Some(b2_a), None)]);
        assert!(index.is_empty());
        assert_eq!(index.bucket_count(), 0);
    }

    #[test]
    fn apply_changes_batches_cross_bucket_some_to_some_runs() {
        let mut batched = BufferBdaSlots::default();
        let mut single = BufferBdaSlots::default();
        let b1 = BUCKET_SIZE + 0x100;
        let b1_alt = BUCKET_SIZE + 0x200;
        let b2 = BUCKET_SIZE * 2 + 0x100;
        let b2_alt = BUCKET_SIZE * 2 + 0x300;
        let b3 = BUCKET_SIZE * 3 + 0x100;
        let b4 = BUCKET_SIZE * 4 + 0x100;

        for s in 0..12u32 {
            batched.insert_slot(b1, s);
            single.insert_slot(b1, s);
        }
        // Contiguous (b1 -> b2) run with interleaved same-bucket no-ops, duplicate slot, and OOB.
        let moves = [
            (0, Some(b1), Some(b2)),
            (1, Some(b1_alt), Some(b2_alt)),
            (2, Some(b1), Some(b1_alt)), // same-bucket no-op inside run
            (0, Some(b1), Some(b2)),     // duplicate inside run
            (MAX_DESCRIPTOR_HEAP_DESCRIPTORS, Some(b1), Some(b2)),
            (3, Some(b1), Some(b2)),
            // Different destination bucket splits the run cleanly.
            (4, Some(b1), Some(b3)),
            (5, Some(b1), Some(b3)),
            // Moves from an absent bucket still insert valid destination slots.
            (20, Some(b4), Some(b3)),
            (21, Some(b4), Some(b3)),
        ];
        batched.apply_changes(&moves);
        for &(slot, prev, next) in &moves {
            single.apply_change(slot, prev, next);
        }
        let b_keys: BTreeSet<u64> = batched.bucket_keys().copied().collect();
        let s_keys: BTreeSet<u64> = single.bucket_keys().copied().collect();
        assert_eq!(b_keys, s_keys);
        for key in b_keys {
            let addr = key << BDA_BUCKET_SHIFT;
            assert_eq!(batched.bucket_slots(addr), single.bucket_slots(addr));
        }

        // Drain the remaining slots in b1 (slot 2 stayed after the no-op, plus 6..12).
        let drain_b1: Vec<(u32, Option<u64>, Option<u64>)> =
            (6..12u32).map(|s| (s, Some(b1), Some(b2))).collect();
        batched.apply_changes(&drain_b1);
        assert_eq!(batched.bucket_slots(b1), Some(vec![2]));
        batched.apply_changes(&[(2, Some(b1), Some(b2))]);
        assert!(!batched.contains_bucket(b1));
        assert_eq!(
            batched.bucket_slots(b2),
            Some(vec![0, 1, 2, 3, 6, 7, 8, 9, 10, 11])
        );
        assert_eq!(batched.bucket_slots(b3), Some(vec![4, 5, 20, 21]));
    }

    #[test]
    fn apply_changes_matches_single_apply_change_reference() {
        let mut batched = BufferBdaSlots::default();
        let mut batched_raw = BufferBdaSlots::default();
        let mut single = BufferBdaSlots::default();
        let mut slot_state: BTreeMap<u32, u64> = BTreeMap::new();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut changes = Vec::with_capacity(600);
        for _ in 0..600 {
            let slot = (next_u64() % 24) as u32;
            let slot = if slot == 23 { 350_000 } else { slot };
            let prev = slot_state.get(&slot).copied();
            let op = next_u64() % 10;
            let next = match op {
                0..=3 => {
                    // Same-bucket rotation (or initial insert if empty).
                    let bucket = prev.map(bda_bucket).unwrap_or(1 + (next_u64() % 4));
                    Some((bucket << BDA_BUCKET_SHIFT) + (next_u64() % 0x10_000))
                }
                4..=6 => {
                    // Cross-bucket move or insert.
                    let bucket = 1 + (next_u64() % 4);
                    Some((bucket << BDA_BUCKET_SHIFT) + (next_u64() % 0x10_000))
                }
                7..=8 => None,
                _ => Some(0),
            };
            changes.push((slot, prev, next));
            match next.filter(|&a| a != 0) {
                Some(addr) => {
                    slot_state.insert(slot, addr);
                }
                None => {
                    slot_state.remove(&slot);
                }
            }
        }

        let raw_changes: Vec<super::BdaBucketChange> = changes
            .iter()
            .map(|&(slot, prev, next)| super::BdaBucketChange {
                slot,
                old_bucket: super::bda_bucket_opt(prev).unwrap_or(super::NO_BDA_BUCKET),
                new_bucket: super::bda_bucket_opt(next).unwrap_or(super::NO_BDA_BUCKET),
            })
            .collect();
        let mut batched_grouped = BufferBdaSlots::default();
        let mut ops_scratch = Vec::new();
        batched.apply_changes(&changes);
        batched_raw.apply_bucket_changes(&raw_changes);
        batched_grouped.apply_bucket_changes_with_scratch(&raw_changes, &mut ops_scratch);
        for &(slot, prev, next) in &changes {
            single.apply_change(slot, prev, next);
        }

        let batched_buckets: BTreeSet<u64> = batched.bucket_keys().copied().collect();
        let raw_buckets: BTreeSet<u64> = batched_raw.bucket_keys().copied().collect();
        let grouped_buckets: BTreeSet<u64> = batched_grouped.bucket_keys().copied().collect();
        let single_buckets: BTreeSet<u64> = single.bucket_keys().copied().collect();
        assert_eq!(batched_buckets, single_buckets);
        assert_eq!(raw_buckets, single_buckets);
        assert_eq!(grouped_buckets, single_buckets);
        for key in batched_buckets {
            let addr = key << BDA_BUCKET_SHIFT;
            assert_eq!(batched.bucket_slots(addr), single.bucket_slots(addr));
            assert_eq!(batched_raw.bucket_slots(addr), single.bucket_slots(addr));
            assert_eq!(
                batched_grouped.bucket_slots(addr),
                single.bucket_slots(addr)
            );
        }

        let mut expected_by_bucket: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        for (&slot, &addr) in &slot_state {
            expected_by_bucket
                .entry(bda_bucket(addr))
                .or_default()
                .push(slot);
        }
        assert_eq!(batched.bucket_count(), expected_by_bucket.len());
        for (key, mut expected_slots) in expected_by_bucket {
            expected_slots.sort_unstable();
            assert_eq!(
                batched.bucket_slots(key << BDA_BUCKET_SHIFT),
                Some(expected_slots)
            );
        }
    }

    #[test]
    fn apply_bucket_changes_with_scratch_handles_duplicates_vacant_removes_and_large_interleaving()
    {
        let mut grouped = BufferBdaSlots::default();
        let mut single = BufferBdaSlots::default();
        let mut ops = Vec::new();
        let mut changes = Vec::new();
        let no = super::NO_BDA_BUCKET;

        // Interleave 20 buckets across >64 entries with duplicate slots, cycles (None->A->None,
        // A->B->A), remove-only vacant buckets, and an out-of-range slot index.
        for i in 0..80u32 {
            let b = 1 + u64::from(i % 20);
            changes.push(super::BdaBucketChange {
                slot: i,
                old_bucket: no,
                new_bucket: b,
            });
        }
        // Remove-only on vacant bucket 999 must not leave an empty bucket in the map.
        changes.push(super::BdaBucketChange {
            slot: 7,
            old_bucket: 999,
            new_bucket: no,
        });
        // Out-of-range slot insert on vacant bucket 888 must not allocate a bucket.
        changes.push(super::BdaBucketChange {
            slot: MAX_DESCRIPTOR_HEAP_DESCRIPTORS,
            old_bucket: no,
            new_bucket: 888,
        });
        // Cycle slot 5: bucket 6 -> 12 -> 6 -> absent.
        changes.push(super::BdaBucketChange {
            slot: 5,
            old_bucket: 6,
            new_bucket: 12,
        });
        changes.push(super::BdaBucketChange {
            slot: 5,
            old_bucket: 12,
            new_bucket: 6,
        });
        changes.push(super::BdaBucketChange {
            slot: 5,
            old_bucket: 6,
            new_bucket: no,
        });
        // Cycle slot 200 on vacant bucket 500: None -> 500 -> None (must prune 500).
        changes.push(super::BdaBucketChange {
            slot: 200,
            old_bucket: no,
            new_bucket: 500,
        });
        changes.push(super::BdaBucketChange {
            slot: 200,
            old_bucket: 500,
            new_bucket: no,
        });
        // Re-insert slot 1 into bucket 1 after removing it.
        changes.push(super::BdaBucketChange {
            slot: 1,
            old_bucket: 2,
            new_bucket: 1,
        });

        grouped.apply_bucket_changes_with_scratch(&changes, &mut ops);
        for c in &changes {
            let old_addr = (c.old_bucket != no).then_some(c.old_bucket << BDA_BUCKET_SHIFT);
            let new_addr = (c.new_bucket != no).then_some(c.new_bucket << BDA_BUCKET_SHIFT);
            single.apply_change(c.slot, old_addr, new_addr);
        }

        let g_keys: BTreeSet<u64> = grouped.bucket_keys().copied().collect();
        let s_keys: BTreeSet<u64> = single.bucket_keys().copied().collect();
        assert_eq!(g_keys, s_keys);
        assert!(!g_keys.contains(&999));
        assert!(!g_keys.contains(&888));
        assert!(!g_keys.contains(&500));
        for key in g_keys {
            let addr = key << BDA_BUCKET_SHIFT;
            assert_eq!(grouped.bucket_slots(addr), single.bucket_slots(addr));
        }

        // Exercise `for_each_in_range` and `remove_range` with span == 0, small span, and large span.
        let mut seen = Vec::new();
        grouped.for_each_in_range(1 << BDA_BUCKET_SHIFT, 2 << BDA_BUCKET_SHIFT, |s| {
            seen.push(s)
        });
        seen.sort_unstable();
        assert_eq!(seen, grouped.bucket_slots(1 << BDA_BUCKET_SHIFT).unwrap());

        let mut removed = Vec::new();
        grouped.remove_range(
            1 << BDA_BUCKET_SHIFT,
            2 << BDA_BUCKET_SHIFT,
            |_| true,
            &mut removed,
        );
        assert!(!grouped.contains_bucket(1 << BDA_BUCKET_SHIFT));

        // Huge span (>> bucket count) exercises the map-scan fallback in both methods.
        let mut big_seen = Vec::new();
        grouped.for_each_in_range(0, 10_000 << BDA_BUCKET_SHIFT, |s| big_seen.push(s));
        assert!(!big_seen.is_empty());
        let mut big_removed = Vec::new();
        grouped.remove_range(0, 10_000 << BDA_BUCKET_SHIFT, |_| true, &mut big_removed);
        assert!(grouped.is_empty());
    }

    #[test]
    fn apply_texture_view_slot_change_prunes_empty_entries() {
        let mut views = ViewSlots::default();
        let v1 = TextureViewId::new(1, 1);
        let v2 = TextureViewId::new(2, 1);

        apply_texture_view_slot_change(&mut views, 4, None, Some(v1));
        apply_texture_view_slot_change(&mut views, 5, None, Some(v1));
        assert_eq!(views.get(&v1).map(|s| s.len()), Some(2));

        // Same-view no-op.
        apply_texture_view_slot_change(&mut views, 4, Some(v1), Some(v1));
        assert_eq!(views.get(&v1).map(|s| s.len()), Some(2));

        // Move slot 4 to v2: v1 keeps slot 5.
        apply_texture_view_slot_change(&mut views, 4, Some(v1), Some(v2));
        assert_eq!(views.get(&v1).map(|s| s.len()), Some(1));
        assert_eq!(views.get(&v2).map(|s| s.len()), Some(1));

        // Remove slot 5 from v1: v1 is pruned.
        apply_texture_view_slot_change(&mut views, 5, Some(v1), None);
        assert!(!views.contains_key(&v1));
        assert_eq!(views.get(&v2).map(|s| s.len()), Some(1));
    }
}

#[cfg(test)]
mod view_slots_tests {
    use std::collections::BTreeMap;

    use gantry_host_api::TextureViewId;

    use super::{
        VIEW_SLOTS_FREELIST_CAP, VIEW_SLOTS_MAX_DIRECT_INDEX, VIEW_SLOTS_PAGE_SIZE, ViewSlots,
        apply_texture_view_slot_change,
    };

    fn sorted_snapshot(views: &ViewSlots) -> BTreeMap<(u32, u32), Vec<u32>> {
        let mut out = BTreeMap::new();
        for (view, slots) in views.iter() {
            let mut list: Vec<u32> = slots.iter().collect();
            list.sort_unstable();
            assert!(!list.is_empty(), "iter must never yield empty SlotSet");
            let prev = out.insert((view.index(), view.generation()), list);
            assert!(prev.is_none(), "iter must never yield duplicate views");
        }
        assert_eq!(out.len(), views.len());
        out
    }

    #[test]
    fn basic_insert_duplicate_remove_prune_len_and_iter() {
        let mut views = ViewSlots::default();
        assert!(views.is_empty());
        assert_eq!(views.len(), 0);
        assert_eq!(views.allocated_pages(), 0);
        assert_eq!(views.overflow_len(), 0);
        assert_eq!(views.iter().count(), 0);

        let v1 = TextureViewId::new(10, 0);
        let v2 = TextureViewId::new(11, 3);
        assert!(!views.contains_key(&v1));
        assert!(views.get(&v1).is_none());
        assert!(views.remove(&v1).is_none());
        views.remove_slot(v1, 99);

        // Generation 0 is handled cleanly (vacancy is tracked by SlotSet::Empty).
        views.insert_slot(v1, 4);
        views.insert_slot(v1, 4); // duplicate slot
        views.insert_slot(v1, 7);
        views.insert_slot(v2, 9);
        assert!(!views.is_empty());
        assert_eq!(views.len(), 2);
        assert_eq!(views.allocated_pages(), 1);
        assert_eq!(views.overflow_len(), 0);
        assert!(views.contains_key(&v1));
        assert!(views.contains_key(&v2));
        assert_eq!(views.get(&v1).map(|s| s.len()), Some(2));
        assert_eq!(views.get(&v2).map(|s| s.len()), Some(1));

        // Removing absent slot is a no-op.
        views.remove_slot(v1, 99);
        assert_eq!(views.len(), 2);
        assert_eq!(views.get(&v1).map(|s| s.len()), Some(2));

        // Snapshot matches expected views and slots.
        let snap = sorted_snapshot(&views);
        assert_eq!(snap.get(&(10, 0)), Some(&vec![4, 7]));
        assert_eq!(snap.get(&(11, 3)), Some(&vec![9]));

        // Clone preserves live contents without duplicating freelist.
        let cloned = views.clone();
        assert_eq!(sorted_snapshot(&cloned), snap);
        assert_eq!(cloned.freelist_len(), 0);

        // Remove one slot from v1, then the last slot prunes v1.
        views.remove_slot(v1, 4);
        assert_eq!(views.len(), 2);
        views.remove_slot(v1, 7);
        assert_eq!(views.len(), 1);
        assert!(!views.contains_key(&v1));
        assert!(views.get(&v1).is_none());
        assert_eq!(views.allocated_pages(), 1);

        // Remove v2 outright returns its SlotSet and recycles the now-empty page.
        let removed = views.remove(&v2).expect("v2 present");
        assert_eq!(removed.iter().collect::<Vec<_>>(), vec![9]);
        assert!(views.is_empty());
        assert_eq!(views.len(), 0);
        assert_eq!(views.allocated_pages(), 0);
        assert_eq!(views.freelist_len(), 1);
        assert!(views.remove(&v2).is_none());
    }

    #[test]
    fn same_index_different_generation_coexistence_without_duplication() {
        let mut views = ViewSlots::default();
        let v1 = TextureViewId::new(5, 1);
        let v2 = TextureViewId::new(5, 2);
        let v3 = TextureViewId::new(5, 0);

        // v1 lands in direct; v2 collides on index 5 and lands in overflow.
        views.insert_slot(v1, 10);
        views.insert_slot(v2, 20);
        assert_eq!(views.len(), 2);
        assert_eq!(views.allocated_pages(), 1);
        assert_eq!(views.overflow_len(), 1);
        assert_eq!(
            views.get(&v1).map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![10])
        );
        assert_eq!(
            views.get(&v2).map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![20])
        );
        assert!(!views.contains_key(&v3));
        assert!(views.get(&v3).is_none());

        // Removing absent generation leaves both intact.
        views.remove_slot(v3, 10);
        assert!(views.remove(&v3).is_none());
        assert_eq!(views.len(), 2);

        // Remove v1: direct[5] becomes empty and its page is recycled, while v2 stays in overflow.
        views.remove_slot(v1, 10);
        assert_eq!(views.len(), 1);
        assert!(!views.contains_key(&v1));
        assert_eq!(views.allocated_pages(), 0);
        assert_eq!(views.overflow_len(), 1);
        assert!(views.contains_key(&v2));
        assert_eq!(
            views.get(&v2).map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![20])
        );

        // Adding another slot to v2 must update overflow rather than duplicating into direct.
        views.insert_slot(v2, 21);
        assert_eq!(views.len(), 1);
        assert_eq!(views.allocated_pages(), 0);
        assert_eq!(views.overflow_len(), 1);
        let snap = sorted_snapshot(&views);
        assert_eq!(snap.get(&(5, 2)), Some(&vec![20, 21]));

        // Reinserting v1 lands in direct without duplicating or disturbing v2.
        views.insert_slot(v1, 11);
        assert_eq!(views.len(), 2);
        assert_eq!(views.allocated_pages(), 1);
        assert_eq!(views.overflow_len(), 1);
        let snap = sorted_snapshot(&views);
        assert_eq!(snap.get(&(5, 1)), Some(&vec![11]));
        assert_eq!(snap.get(&(5, 2)), Some(&vec![20, 21]));

        // Removing a slot from v2 modifies overflow only.
        views.remove_slot(v2, 20);
        assert_eq!(views.len(), 2);
        assert_eq!(
            views.get(&v2).map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![21])
        );
        assert_eq!(
            views.get(&v1).map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![11])
        );

        // Reinserting v2 adds to overflow again; remove(&v2) removes from overflow only.
        views.insert_slot(v2, 22);
        let removed_v2 = views.remove(&v2).expect("v2 present in overflow");
        let mut removed_slots: Vec<u32> = removed_v2.iter().collect();
        removed_slots.sort_unstable();
        assert_eq!(removed_slots, vec![21, 22]);
        assert_eq!(views.len(), 1);
        assert_eq!(views.overflow_len(), 0);
        assert_eq!(views.allocated_pages(), 1);
        assert!(views.contains_key(&v1));

        // Remove v1 last.
        assert_eq!(
            views.remove(&v1).map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![11])
        );
        assert!(views.is_empty());
        assert_eq!(views.allocated_pages(), 0);
        assert_eq!(views.overflow_len(), 0);
    }

    #[test]
    fn sparse_page_recycling_and_out_of_range_overflow() {
        let mut views = ViewSlots::default();
        let p0_first = TextureViewId::new(0, 0);
        let p0_last = TextureViewId::new((VIEW_SLOTS_PAGE_SIZE - 1) as u32, 0);
        let p1_first = TextureViewId::new(VIEW_SLOTS_PAGE_SIZE as u32, 0);
        let direct_last = TextureViewId::new(VIEW_SLOTS_MAX_DIRECT_INDEX - 1, 2);
        let overflow_first = TextureViewId::new(VIEW_SLOTS_MAX_DIRECT_INDEX, 1);
        let overflow_max = TextureViewId::new(u32::MAX, 7);

        views.insert_slot(p0_first, 1);
        views.insert_slot(p0_last, 2);
        views.insert_slot(p1_first, 3);
        views.insert_slot(direct_last, 4);
        views.insert_slot(overflow_first, 5);
        views.insert_slot(overflow_max, 6);

        assert_eq!(views.len(), 6);
        assert_eq!(views.allocated_pages(), 3);
        assert_eq!(views.overflow_len(), 2);

        // Verify all entries round-trip through iter() and get().
        let snap = sorted_snapshot(&views);
        assert_eq!(snap.len(), 6);
        assert_eq!(snap.get(&(0, 0)), Some(&vec![1]));
        assert_eq!(
            snap.get(&((VIEW_SLOTS_PAGE_SIZE - 1) as u32, 0)),
            Some(&vec![2])
        );
        assert_eq!(snap.get(&(VIEW_SLOTS_PAGE_SIZE as u32, 0)), Some(&vec![3]));
        assert_eq!(
            snap.get(&(VIEW_SLOTS_MAX_DIRECT_INDEX - 1, 2)),
            Some(&vec![4])
        );
        assert_eq!(snap.get(&(VIEW_SLOTS_MAX_DIRECT_INDEX, 1)), Some(&vec![5]));
        assert_eq!(snap.get(&(u32::MAX, 7)), Some(&vec![6]));

        // Removing one of two entries on page 0 keeps page 0 allocated.
        views.remove_slot(p0_first, 1);
        assert_eq!(views.allocated_pages(), 3);
        // Removing the remaining entry frees page 0 into freelist.
        views.remove_slot(p0_last, 2);
        assert_eq!(views.allocated_pages(), 2);
        assert_eq!(views.freelist_len(), 1);

        // Reusing a different sparse page pops from freelist.
        let p5 = TextureViewId::new((VIEW_SLOTS_PAGE_SIZE * 5 + 13) as u32, 9);
        views.insert_slot(p5, 7);
        assert_eq!(views.allocated_pages(), 3);
        assert_eq!(views.freelist_len(), 0);

        // Freelist stays bounded to VIEW_SLOTS_FREELIST_CAP.
        let many_pages: Vec<TextureViewId> = (0..VIEW_SLOTS_FREELIST_CAP + 4)
            .map(|i| TextureViewId::new(((i + 10) * VIEW_SLOTS_PAGE_SIZE) as u32, 1))
            .collect();
        for &v in &many_pages {
            views.insert_slot(v, 42);
        }
        for &v in &many_pages {
            views.remove_slot(v, 42);
        }
        assert_eq!(views.freelist_len(), VIEW_SLOTS_FREELIST_CAP);

        // Overflow removals clean up cleanly.
        assert_eq!(
            views
                .remove(&overflow_first)
                .map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![5])
        );
        views.remove_slot(overflow_max, 6);
        assert_eq!(views.overflow_len(), 0);
        assert!(views.remove(&overflow_max).is_none());
    }

    #[test]
    fn apply_changes_matches_single_item_apply_change() {
        let mut batched = ViewSlots::default();
        let mut single = ViewSlots::default();

        let v0 = TextureViewId::new(0, 0);
        let v1_g1 = TextureViewId::new(1, 1);
        let v1_g2 = TextureViewId::new(1, 2);
        let v255 = TextureViewId::new(255, 4);
        let v256 = TextureViewId::new(256, 0);
        let v_hi = TextureViewId::new(VIEW_SLOTS_MAX_DIRECT_INDEX + 9, 5);
        let v_max = TextureViewId::new(u32::MAX, 3);
        let views = [v0, v1_g1, v1_g2, v255, v256, v_hi, v_max];

        // Construct a long mixed batch (> PREFETCH_AHEAD) covering inserts, replaces, clears,
        // no-ops, absent removals, same-index/different-generation collisions, and overflow.
        let mut changes = Vec::new();
        for i in 0..64u32 {
            let slot = i % 17;
            let old_view = match i % 4 {
                0 => None,
                _ => Some(views[(i as usize) % views.len()]),
            };
            let new_view = match i % 5 {
                0 => None,
                1 => old_view, // no-op
                _ => Some(views[((i as usize) * 3 + 1) % views.len()]),
            };
            changes.push((slot, old_view, new_view));
        }
        // Explicitly clear all direct entries then re-touch colliding overflow view.
        changes.push((1, None, Some(v1_g1)));
        changes.push((2, None, Some(v1_g2)));
        changes.push((1, Some(v1_g1), None));
        changes.push((3, None, Some(v1_g2)));
        changes.push((4, Some(v1_g2), Some(v1_g1)));
        changes.push((5, Some(v_hi), Some(v_max)));
        changes.push((6, Some(v_max), None));

        batched.apply_changes(&changes);
        for &(slot, old_view, new_view) in &changes {
            apply_texture_view_slot_change(&mut single, slot, old_view, new_view);
        }

        assert_eq!(sorted_snapshot(&batched), sorted_snapshot(&single));
        assert_eq!(batched.len(), single.len());
    }

    #[test]
    fn view_slots_apply_changes_handles_same_page_runs_missing_page_and_overflow_spill() {
        let mut batched = ViewSlots::default();
        let mut single = ViewSlots::default();
        let v = |idx: u32, g: u32| TextureViewId::new(idx, g);
        let changes = vec![
            // Remove run on absent page (page 5).
            (1, Some(v(5 * 256 + 1, 1)), None),
            (2, Some(v(5 * 256 + 2, 1)), None),
            // Same-page insert run (page 0).
            (10, None, Some(v(1, 1))),
            (11, None, Some(v(2, 1))),
            (12, None, Some(v(2, 1))),
            (13, None, Some(v(3, 1))),
            // Same-page (Some -> Some) swap.
            (10, Some(v(1, 1)), Some(v(4, 1))),
            // Same-page remove run that empties and recycles page 0 after draining.
            (11, Some(v(2, 1)), None),
            (12, Some(v(2, 1)), None),
            (13, Some(v(3, 1)), None),
            (10, Some(v(4, 1)), None),
            // Re-insert into recycled page 0, then trigger same-index/diff-gen overflow spill.
            (20, None, Some(v(5, 1))),
            (21, None, Some(v(5, 2))),
            (22, None, Some(v(6, 1))),
            // Overflow now non-empty: ensure subsequent swap and remove match reference.
            (21, Some(v(5, 2)), Some(v(7, 1))),
            (20, Some(v(5, 1)), None),
        ];
        batched.apply_changes(&changes);
        for &(slot, old_v, new_v) in &changes {
            single.apply_change(slot, old_v, new_v);
        }
        assert_eq!(batched.len(), single.len());
        assert_eq!(batched.overflow_len(), single.overflow_len());
        assert_eq!(sorted_snapshot(&batched), sorted_snapshot(&single));
    }
}

#[cfg(test)]
mod slot_map_tests {
    use super::{MAX_DESCRIPTOR_HEAP_DESCRIPTORS, SLOT_MAP_PAGE_LEN, SlotMap};

    #[test]
    fn empty_insert_overwrite_get_remove_and_bounds() {
        let mut map = SlotMap::<u64>::default();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
        assert_eq!(map.allocated_pages(), 0);
        assert_eq!(map.get(&0), None);
        assert_eq!(map.get_mut(&0), None);
        assert!(!map.contains_key(&0));
        assert_eq!(map.remove(&0), None);
        assert_eq!(map.iter().count(), 0);
        assert_eq!(map.values().count(), 0);
        assert_eq!(map.values_mut().count(), 0);

        // Insert & overwrite: len stays 1 on overwrite.
        assert_eq!(map.insert(7, 100), None);
        assert!(!map.is_empty());
        assert_eq!(map.len(), 1);
        assert_eq!(map.allocated_pages(), 1);
        assert_eq!(map.get(&7), Some(&100));
        assert!(map.contains_key(&7));

        assert_eq!(map.insert(7, 200), Some(100));
        assert_eq!(map.len(), 1);
        assert_eq!(map.allocated_pages(), 1);
        assert_eq!(map.get(&7), Some(&200));

        // get_mut mutates in place.
        *map.get_mut(&7).expect("present") += 5;
        assert_eq!(map.get(&7), Some(&205));

        // Remove absent does not touch len or pages.
        assert_eq!(map.remove(&8), None);
        assert_eq!(map.len(), 1);
        assert_eq!(map.allocated_pages(), 1);

        // Removing the last entry frees the page into the bounded freelist.
        assert_eq!(map.remove(&7), Some(205));
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
        assert_eq!(map.allocated_pages(), 0);
        assert_eq!(map.freelist_len(), 1);
        assert_eq!(map.remove(&7), None);

        // Reinserting reuses the freelist page instead of allocating a fresh one.
        assert_eq!(map.insert(SLOT_MAP_PAGE_LEN as u32 + 3, 99), None);
        assert_eq!(map.allocated_pages(), 1);
        assert_eq!(map.freelist_len(), 0);
        assert_eq!(map.remove(&(SLOT_MAP_PAGE_LEN as u32 + 3)), Some(99));
        assert_eq!(map.allocated_pages(), 0);
        assert_eq!(map.freelist_len(), 1);

        // Out-of-range slots are rejected cleanly without growing pages.
        assert_eq!(map.insert(MAX_DESCRIPTOR_HEAP_DESCRIPTORS, 1), None);
        assert_eq!(map.insert(u32::MAX, 2), None);
        assert!(map.is_empty());
        assert_eq!(map.allocated_pages(), 0);
        assert_eq!(map.get(&u32::MAX), None);
        assert_eq!(map.remove(&u32::MAX), None);
    }

    #[test]
    fn page_boundaries_multi_page_iteration_deallocation_and_clear() {
        let mut map = SlotMap::<u32>::new();
        let last_p0 = (SLOT_MAP_PAGE_LEN - 1) as u32; // 255
        let first_p1 = SLOT_MAP_PAGE_LEN as u32; // 256
        let p3_slot = (SLOT_MAP_PAGE_LEN * 3 + 17) as u32;

        map.insert(p3_slot, 30);
        map.insert(first_p1, 20);
        map.insert(last_p0, 10);
        map.insert(0, 1);

        // Only touched pages (0, 1, 3) are allocated; page 2 stays None.
        assert_eq!(map.len(), 4);
        assert_eq!(map.allocated_pages(), 3);

        // Iteration yields strictly ascending (slot, value) pairs.
        let collected: Vec<(u32, u32)> = map.iter().map(|(&k, &v)| (k, v)).collect();
        assert_eq!(
            collected,
            vec![(0, 1), (last_p0, 10), (first_p1, 20), (p3_slot, 30)]
        );
        assert_eq!(
            map.values().copied().collect::<Vec<_>>(),
            vec![1, 10, 20, 30]
        );

        for value in map.values_mut() {
            *value *= 2;
        }
        assert_eq!(
            map.values().copied().collect::<Vec<_>>(),
            vec![2, 20, 40, 60]
        );

        // Removing one of two entries on page 0 keeps page 0 allocated.
        assert_eq!(map.remove(&0), Some(2));
        assert_eq!(map.len(), 3);
        assert_eq!(map.allocated_pages(), 3);

        // Removing last entry on page 1 frees page 1 only.
        assert_eq!(map.remove(&first_p1), Some(40));
        assert_eq!(map.len(), 2);
        assert_eq!(map.allocated_pages(), 2);
        assert_eq!(map.get(&last_p0), Some(&20));
        assert_eq!(map.get(&p3_slot), Some(&60));

        // Clear releases all remaining pages and resets len.
        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
        assert_eq!(map.allocated_pages(), 0);
        assert_eq!(map.iter().count(), 0);
    }

    #[test]
    fn non_clone_values_work_without_stack_overflow() {
        struct NonClone(#[allow(dead_code)] [u64; 8]);
        let mut map = SlotMap::<NonClone>::default();
        assert!(map.insert(0, NonClone([42; 8])).is_none());
        assert!(map.insert(4096, NonClone([99; 8])).is_none());
        assert_eq!(map.get(&0).map(|v| v.0[0]), Some(42));
        assert_eq!(map.get(&4096).map(|v| v.0[0]), Some(99));
        assert_eq!(map.allocated_pages(), 2);
        assert!(map.remove(&4096).is_some());
        assert_eq!(map.allocated_pages(), 1);
    }

    #[test]
    fn maybe_uninit_drop_runs_exactly_once_for_occupied_slots_and_freelist_is_capped() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct DropCounter {
            slot: u32,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
                let _ = self.slot;
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut map = SlotMap::<DropCounter>::new();

        // Populate across `SLOT_MAP_FREELIST_CAP + 1` pages (plus overwrite one slot, which must
        // drop the replaced value).
        let page_count = super::SLOT_MAP_FREELIST_CAP as u32 + 1;
        for page in 0..page_count {
            let slot = page * SLOT_MAP_PAGE_LEN as u32 + (page * 7 % SLOT_MAP_PAGE_LEN as u32);
            map.insert(
                slot,
                DropCounter {
                    slot,
                    drops: Arc::clone(&drops),
                },
            );
        }
        // Overwrite slot 0.
        let replaced = map.insert(
            0,
            DropCounter {
                slot: 0,
                drops: Arc::clone(&drops),
            },
        );
        assert!(replaced.is_some());
        drop(replaced);
        assert_eq!(drops.load(Ordering::Relaxed), 1);

        // Drain all pages; freelist must cap at SLOT_MAP_FREELIST_CAP.
        for page in 0..page_count {
            let slot = page * SLOT_MAP_PAGE_LEN as u32 + (page * 7 % SLOT_MAP_PAGE_LEN as u32);
            assert!(map.remove(&slot).is_some());
        }
        assert_eq!(drops.load(Ordering::Relaxed), page_count as usize + 1);
        assert_eq!(map.allocated_pages(), 0);
        assert_eq!(map.freelist_len(), super::SLOT_MAP_FREELIST_CAP);

        // Populate again across multiple word boundaries inside page 0 and drop the whole map.
        for offset in [0u32, 63, 64, 127, 128, 191, 192, 255] {
            map.insert(
                offset,
                DropCounter {
                    slot: offset,
                    drops: Arc::clone(&drops),
                },
            );
        }
        assert_eq!(map.len(), 8);
        assert_eq!(map.allocated_pages(), 1);
        drop(map);
        assert_eq!(drops.load(Ordering::Relaxed), page_count as usize + 9);
    }

    #[test]
    fn clone_and_debug_preserve_occupied_entries_only() {
        let mut map = SlotMap::<u32>::new();
        map.insert(0, 10);
        map.insert(65, 20);
        map.insert(SLOT_MAP_PAGE_LEN as u32 + 129, 30);
        let cloned = map.clone();
        assert_eq!(cloned.len(), 3);
        assert_eq!(cloned.freelist_len(), 0);
        assert_eq!(
            cloned.iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>(),
            map.iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>()
        );
        let dbg = format!("{cloned:?}");
        assert!(dbg.contains("65: 20"));
    }

    #[test]
    fn slot_and_buffer_meta_sizes() {
        use super::{CpuDescriptorSlot, Descriptor};
        assert_eq!(std::mem::size_of::<CpuDescriptorSlot>(), 48);
        assert_eq!(std::mem::size_of::<Option<Descriptor>>(), 48);
        assert_eq!(std::mem::size_of::<Descriptor>(), 48);
        assert_eq!(std::mem::size_of::<super::BufferViewMeta>(), 56);
        assert_eq!(
            super::SLOT_MAP_PAGE_LEN,
            256,
            "SlotMap pages must be 256 slots"
        );
    }

    #[test]
    fn tracked_slot_map_tracks_empty_non_empty_transitions() {
        let map = super::TrackedSlotMap::<u32>::default();
        assert!(map.is_empty_fast());
        assert!(!map.has_entries());

        {
            let mut guard = map.write_tracked();
            guard.insert(3, 10);
            guard.insert(7, 20);
        }
        assert!(map.has_entries());
        assert!(!map.is_empty_fast());

        {
            let mut guard = map.write_tracked();
            guard.remove(&3);
        }
        assert!(map.has_entries());

        {
            let mut guard = map.write_tracked();
            guard.remove(&7);
        }
        assert!(!map.has_entries());
        assert!(map.is_empty_fast());
    }

    #[test]
    fn slot_map_insert_and_remove_batch_match_single_ops_and_recycle() {
        let mut map = SlotMap::<u32>::new();
        let page_len = SLOT_MAP_PAGE_LEN as u32;
        let inserts = vec![
            (0u32, 10),
            (1, 11),
            (255, 12),
            (page_len, 20),
            (page_len + 5, 21),
            (page_len + 5, 22), // overwrite same slot in same page
            (0, 100),           // overwrite earlier page
            (super::MAX_DESCRIPTOR_HEAP_DESCRIPTORS, 999), // out of bounds ignored
        ];
        map.insert_batch(&inserts);
        assert_eq!(map.len(), 5);
        assert_eq!(map.get(&0), Some(&100));
        assert_eq!(map.get(&1), Some(&11));
        assert_eq!(map.get(&255), Some(&12));
        assert_eq!(map.get(&page_len), Some(&20));
        assert_eq!(map.get(&(page_len + 5)), Some(&22));
        assert_eq!(map.get(&super::MAX_DESCRIPTOR_HEAP_DESCRIPTORS), None);
        assert_eq!(map.allocated_pages(), 2);

        // Removing absent/unallocated page slots must be a no-op; removing all occupied slots on
        // page 1 must recycle it to the freelist.
        map.remove_batch(&[
            page_len * 5,
            page_len * 5 + 1,
            page_len,
            page_len + 99,
            page_len + 5,
            1,
        ]);
        assert_eq!(map.len(), 2);
        assert_eq!(map.allocated_pages(), 1);
        assert_eq!(map.freelist_len(), 1);
        assert_eq!(map.get(&0), Some(&100));
        assert_eq!(map.get(&255), Some(&12));
        assert_eq!(map.get(&1), None);
        assert_eq!(map.get(&page_len), None);
    }

    #[test]
    fn view_slots_apply_changes_cross_page_replace_and_recycle() {
        use super::{SlotSet, TextureViewId, ViewSlots};
        let mut vs = ViewSlots::default();
        let v_a = TextureViewId::new(1, 1);
        let v_b = TextureViewId::new(300, 2); // distinct page
        let v_c = TextureViewId::new(600, 3); // distinct page
        let v_c_other_gen = TextureViewId::new(600, 4); // overflow spill on same index

        vs.apply_changes(&[(0, None, Some(v_a)), (1, None, Some(v_a))]);
        assert_eq!(vs.len(), 1);
        assert_eq!(vs.allocated_pages(), 1);

        // Cross-page replace keeping old page live, then recycling it when last slot moves.
        vs.apply_changes(&[
            (0, Some(v_a), Some(v_b)),
            (1, Some(v_a), Some(v_c)),
            (2, None, Some(v_c_other_gen)),
            (3, Some(v_b), Some(v_c)), // removing slot 3 from v_b is a no-op
        ]);
        assert!(!vs.contains_key(&v_a));
        assert_eq!(vs.get(&v_b).map(SlotSet::len), Some(1));
        assert_eq!(vs.get(&v_c).map(SlotSet::len), Some(2));
        assert_eq!(vs.get(&v_c_other_gen).map(SlotSet::len), Some(1));
        assert_eq!(vs.overflow_len(), 1);
        assert_eq!(vs.allocated_pages(), 2); // v_a's page recycled and reused by v_c
        assert_eq!(vs.freelist_len(), 0);
        assert_eq!(vs.len(), 3);
    }
}
