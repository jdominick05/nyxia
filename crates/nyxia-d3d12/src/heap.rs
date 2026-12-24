//! `ID3D12DescriptorHeap` COM object and device CPU/GPU descriptor handle tables.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use gantry_host_api::descriptor::{
    AddressMode, BorderColor, BufferView, CompareOp, Descriptor, DescriptorRange, Filter,
    SamplerBorder, SamplerDesc, SamplerReduction,
};
use gantry_host_api::resource::{Format, MemoryClass};
use gantry_host_api::{DescriptorHeapId, HeapId, HostGpu, TextureId, TextureViewId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID, HRESULT,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE_CHILD, IID_ID3D12HEAP, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::exports::{
    DirtyPagePoll, GuestMemoryPinner, VirtualAllocationQueryCallback, WatchedBufferMemory,
};
use crate::placement::PlacementBacking;
use crate::resource::{
    coalesce_dirty_pages, is_committed_writable_guest_range, is_readable_page_protection,
};
use crate::trace::trace_xbox_desc_mirror;
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_DESC,
};

/// Fixed descriptor handle increment size (32 bytes per slot).
pub const DESCRIPTOR_HANDLE_INCREMENT: usize = 32;

/// Maximum descriptor slot index encodable in the low 32 bits of an opaque GPU handle.
///
/// The largest slot offset `(count - 1) * 32` must remain within `u32`.
pub const MAX_DESCRIPTOR_GPU_HANDLE_SLOTS: u32 = 1 << 27;

/// Implementation safety cap for one descriptor heap allocation.
///
/// Chosen above the observed large shader-visible heap size (~1.25M slots) and below the GPU
/// handle encoding limit. For an unplaced host-owned heap, CPU slot storage is exactly 32
/// bytes per slot and the CPU mirror adds `count * size_of::<CpuDescriptorSlot>()` bytes, so
/// eager local backing is `count * (32 + size_of::<CpuDescriptorSlot>())` bytes (storage alone
/// is 64 MiB at the 2,097,152-slot cap). For a placed heap, guest memory owns the
/// `count * 32` descriptor bytes and Nyxia allocates only the local mirror,
/// `count * size_of::<CpuDescriptorSlot>()` bytes. Counts above this cap fail closed with
/// `E_OUTOFMEMORY` before host creation or local allocation.
pub const MAX_DESCRIPTOR_HEAP_DESCRIPTORS: u32 = 1 << 21;

const _: () = assert!(MAX_DESCRIPTOR_HEAP_DESCRIPTORS <= MAX_DESCRIPTOR_GPU_HANDLE_SLOTS);

/// 64-bit magic identifying a Nyxia-owned 32-byte opaque Xbox CPU descriptor token (`"NYXDESC1"`).
pub const XBOX_DESC_TOKEN_MAGIC: u64 = 0x4E59_5844_4553_4331;

/// Golden-ratio constant mixed into the 32-byte descriptor token integrity checksum.
const XBOX_DESC_TOKEN_CHECKSUM_KEY: u64 = 0x9E37_79B9_7F4A_7C15;

/// Bounded capacity of the device-scoped immutable Xbox descriptor token table.
pub const MAX_XBOX_DESC_TOKENS: usize = 2_000_000;

/// Maximum region-walk iterations when scanning a placed guest descriptor heap range.
const MAX_PLACED_SCAN_STEPS: usize = 1 << 16;

/// Compute the 64-bit integrity checksum for a 32-byte Xbox CPU descriptor token.
#[inline]
pub(crate) const fn xbox_desc_token_checksum(w0: u64, w1: u64) -> u64 {
    w0 ^ w1.rotate_left(17) ^ XBOX_DESC_TOKEN_CHECKSUM_KEY
}

/// Encode `(token_id, generation)` into a 32-byte `[u64; 4]` opaque Xbox CPU descriptor token.
#[inline]
pub(crate) const fn encode_xbox_desc_token(token_id: u32, generation: u32) -> [u64; 4] {
    let w0 = XBOX_DESC_TOKEN_MAGIC;
    let w1 = (token_id as u64) | ((generation as u64) << 32);
    let w2 = xbox_desc_token_checksum(w0, w1);
    [w0, w1, w2, 0]
}

/// Decode and integrity-check a 32-byte `[u64; 4]` opaque Xbox CPU descriptor token.
///
/// Returns `(token_id, generation, packed_w1)` on success.
#[inline]
pub(crate) const fn decode_xbox_desc_token(words: [u64; 4]) -> Option<(u32, u32, u64)> {
    let [w0, w1, w2, w3] = words;
    if w0 != XBOX_DESC_TOKEN_MAGIC || w1 == 0 || w3 != 0 {
        return None;
    }
    if w2 != xbox_desc_token_checksum(w0, w1) {
        return None;
    }
    let token_id = w1 as u32;
    let generation = (w1 >> 32) as u32;
    if token_id == 0 || generation == 0 {
        return None;
    }
    Some((token_id, generation, w1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DescriptorKey {
    Buffer(BufferView),
    Texture(TextureViewId),
    StorageTexture(TextureViewId),
    Sampler {
        filter: Filter,
        mip_filter: Filter,
        address_u: AddressMode,
        address_v: AddressMode,
        address_w: AddressMode,
        mip_lod_bias_bits: u32,
        max_anisotropy: u32,
        compare: Option<CompareOp>,
        min_lod_bits: u32,
        max_lod_bits: u32,
        border_color: BorderColor,
    },
    SamplerEx {
        min_filter: Filter,
        mag_filter: Filter,
        mip_filter: Filter,
        reduction: SamplerReduction,
        address_u: AddressMode,
        address_v: AddressMode,
        address_w: AddressMode,
        mip_lod_bias_bits: u32,
        max_anisotropy: u32,
        compare: Option<CompareOp>,
        min_lod_bits: u32,
        max_lod_bits: u32,
        border: SamplerBorder,
    },
}

impl DescriptorKey {
    fn from_descriptor(desc: Descriptor) -> Option<Self> {
        match desc {
            Descriptor::Buffer(bv) => Some(Self::Buffer(bv)),
            Descriptor::Texture(id) => Some(Self::Texture(id)),
            Descriptor::StorageTexture(id) => Some(Self::StorageTexture(id)),
            Descriptor::Sampler(s) => Some(Self::Sampler {
                filter: s.filter,
                mip_filter: s.mip_filter,
                address_u: s.address_u,
                address_v: s.address_v,
                address_w: s.address_w,
                mip_lod_bias_bits: s.mip_lod_bias.to_bits(),
                max_anisotropy: s.max_anisotropy,
                compare: s.compare,
                min_lod_bits: s.min_lod.to_bits(),
                max_lod_bits: s.max_lod.to_bits(),
                border_color: s.border_color,
            }),
            Descriptor::SamplerEx(s) => Some(Self::SamplerEx {
                min_filter: s.min_filter,
                mag_filter: s.mag_filter,
                mip_filter: s.mip_filter,
                reduction: s.reduction,
                address_u: s.address_u,
                address_v: s.address_v,
                address_w: s.address_w,
                mip_lod_bias_bits: s.mip_lod_bias.to_bits(),
                max_anisotropy: s.max_anisotropy,
                compare: s.compare,
                min_lod_bits: s.min_lod.to_bits(),
                max_lod_bits: s.max_lod.to_bits(),
                border: s.border,
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DescriptorTokenKey {
    heap_type: u32,
    desc: DescriptorKey,
    uav_subresource: Option<UavTextureSubresource>,
}

#[derive(Clone, Copy, Debug)]
struct DescriptorTokenRecord {
    generation: u32,
    heap_type: u32,
    desc: Descriptor,
    uav_subresource: Option<UavTextureSubresource>,
}

/// Process-wide monotonic generator producing unique non-zero per-registry token generations so
/// tokens copied across separate devices never alias.
static NEXT_TOKEN_REGISTRY_GEN: AtomicU32 = AtomicU32::new(1);

fn allocate_registry_generation() -> u32 {
    loop {
        let cur = NEXT_TOKEN_REGISTRY_GEN.load(Ordering::Relaxed);
        let next = if cur == u32::MAX { 1 } else { cur + 1 };
        if NEXT_TOKEN_REGISTRY_GEN
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return cur;
        }
    }
}

/// Immutable append-only device-scoped token table with value deduplication.
///
/// Entries for destroyed texture views may be cleared to `None` so raw-copied guest tokens can
/// never re-materialize a destroyed [`TextureViewId`] into a live host descriptor heap.
struct DescriptorTokenTable {
    generation: u32,
    records: Vec<Option<DescriptorTokenRecord>>,
    dedup: HashMap<DescriptorTokenKey, u32>,
}

impl DescriptorTokenTable {
    fn new() -> Self {
        Self {
            generation: allocate_registry_generation(),
            records: Vec::new(),
            dedup: HashMap::new(),
        }
    }

    fn intern(
        &mut self,
        heap_type: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
    ) -> Option<(u32, u32)> {
        let key = DescriptorTokenKey {
            heap_type,
            desc: DescriptorKey::from_descriptor(desc)?,
            uav_subresource,
        };
        if let Some(&token_id) = self.dedup.get(&key) {
            return Some((token_id, self.generation));
        }
        if self.records.len() >= MAX_XBOX_DESC_TOKENS {
            return None;
        }
        let token_id = u32::try_from(self.records.len() + 1).ok()?;
        self.records.push(Some(DescriptorTokenRecord {
            generation: self.generation,
            heap_type,
            desc,
            uav_subresource,
        }));
        self.dedup.insert(key, token_id);
        Some((token_id, self.generation))
    }

    fn resolve(
        &self,
        token_id: u32,
        generation: u32,
        expected_heap_type: u32,
    ) -> Option<DescriptorTokenRecord> {
        if generation != self.generation || token_id == 0 {
            return None;
        }
        let rec = self.records.get((token_id - 1) as usize)?.as_ref()?;
        if rec.generation != generation || rec.heap_type != expected_heap_type {
            return None;
        }
        Some(*rec)
    }

    fn invalidate_texture_views(&mut self, dead_views: &HashSet<TextureViewId>) -> usize {
        if dead_views.is_empty() {
            return 0;
        }
        let mut invalidated = 0usize;
        for slot in &mut self.records {
            let matches_dead = slot.as_ref().is_some_and(|rec| {
                matches!(
                    rec.desc,
                    Descriptor::Texture(view) | Descriptor::StorageTexture(view)
                    if dead_views.contains(&view)
                )
            });
            if matches_dead {
                if let Some(rec) = slot.take()
                    && let Some(desc_key) = DescriptorKey::from_descriptor(rec.desc)
                {
                    self.dedup.remove(&DescriptorTokenKey {
                        heap_type: rec.heap_type,
                        desc: desc_key,
                        uav_subresource: rec.uav_subresource,
                    });
                }
                invalidated += 1;
            }
        }
        invalidated
    }
}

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
    fn write_words(&self, words: [u64; 4]) {
        // Publish payload and checksum before the magic word with Release ordering.
        self.words[3].store(words[3], Ordering::Relaxed);
        self.words[2].store(words[2], Ordering::Relaxed);
        self.words[1].store(words[1], Ordering::Relaxed);
        self.words[0].store(words[0], Ordering::Release);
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
) -> Result<Vec<u64>, HRESULT> {
    let shader_visible = desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    let shader_type = desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    if !allocate || !shader_visible || !shader_type {
        return Ok(Vec::new());
    }
    if desc.num_descriptors > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return Err(E_OUTOFMEMORY);
    }
    let count = desc.num_descriptors as usize;
    let mut last_synced = Vec::new();
    last_synced
        .try_reserve_exact(count)
        .map_err(|_| E_OUTOFMEMORY)?;
    last_synced.resize(count, 0u64);
    Ok(last_synced)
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

/// Encode `(heap_id, slot)` into a `D3D12_GPU_DESCRIPTOR_HANDLE`.
#[inline]
pub const fn encode_gpu_handle(heap_id: u32, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: ((heap_id as u64) << 32) | ((slot as u64) * DESCRIPTOR_HANDLE_INCREMENT as u64),
    }
}

/// Decode `(heap_id, slot)` from a `D3D12_GPU_DESCRIPTOR_HANDLE`.
///
/// Rejects a zero heap id and a low slot offset that is not an exact multiple of the
/// uniform 32-byte descriptor increment.
#[inline]
pub const fn decode_gpu_handle(handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> Option<(u32, u32)> {
    let heap_id = (handle.ptr >> 32) as u32;
    if heap_id == 0 {
        return None;
    }
    let offset = handle.ptr & 0xFFFF_FFFF;
    if offset % (DESCRIPTOR_HANDLE_INCREMENT as u64) != 0 {
        return None;
    }
    let slot = (offset / DESCRIPTOR_HANDLE_INCREMENT as u64) as u32;
    Some((heap_id, slot))
}

/// Descriptor stored in a CPU-managed slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpuDescriptorSlot {
    /// Empty / unwritten slot.
    Empty,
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

/// Per-heap backing entry stored in [`DescriptorRegistry`].
pub struct HeapEntry {
    /// Heap description.
    pub desc: D3D12_DESCRIPTOR_HEAP_DESC,
    /// Optional Gantry `HostGpu` descriptor heap (for `CBV_SRV_UAV` and `SAMPLER`),
    /// wrapped in [`crate::host_handle::OwnedDescriptorHeap`] so retaining `Arc<HeapEntry>`
    /// keeps the host heap alive until the last reference drops and retires to the
    /// device-scoped [`crate::host_handle::DeferredHostHandleReaper`].
    pub host_heap: Option<Arc<crate::host_handle::OwnedDescriptorHeap>>,
    /// CPU-side slot mirror (used for RTV/DSV and descriptor validation).
    pub slots: RwLock<Vec<CpuDescriptorSlot>>,
    /// Sparse per-slot subresource metadata for `TEXTURE2D` / `TEXTURE2DARRAY` UAV views.
    pub(crate) uav_subresources: RwLock<HashMap<u32, UavTextureSubresource>>,
    /// Compact packed `(token_id | (generation << 32))` mirror state for Xbox shader-visible
    /// CBV/SRV/UAV and Sampler heaps; empty (0 bytes) for CPU-only, RTV/DSV, and Windows heaps.
    pub(crate) last_synced: Mutex<Vec<u64>>,
    pub(crate) cpu_backing: HeapCpuBacking,
    pub(crate) com_ptr: AtomicUsize,
}

impl HeapEntry {
    /// Return the underlying host [`DescriptorHeapId`], if this heap has host backing.
    #[inline]
    #[must_use]
    pub fn host_heap_id(&self) -> Option<DescriptorHeapId> {
        self.host_heap.as_ref().map(|h| h.id())
    }

    /// Record or clear subresource metadata for a UAV descriptor slot.
    pub fn set_uav_subresource(&self, slot: u32, sub: Option<UavTextureSubresource>) {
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
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 0,
                flags: 0,
                node_mask: 0,
            },
            host_heap: None,
            slots: RwLock::new(Vec::new()),
            uav_subresources: RwLock::new(HashMap::new()),
            last_synced: Mutex::new(Vec::new()),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(Box::new([]))),
            com_ptr: AtomicUsize::new(0),
        }
    }

    /// Update the cached `last_synced` token word for `slot` when this heap tracks it.
    ///
    /// Lock order: caller may hold `slots`, never reverse (`last_synced` is a leaf lock).
    #[inline]
    pub(crate) fn set_last_synced_word(&self, slot: u32, packed_w1: u64) {
        let mut guard = self.last_synced.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = guard.get_mut(slot as usize) {
            *entry = packed_w1;
        }
    }

    /// Static heap kind label for bounded diagnostic tracing.
    const fn trace_kind(&self) -> &'static str {
        match self.desc.ty {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => "cbv_srv_uav",
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => "sampler",
            _ => "other",
        }
    }
}

/// Authoritative insertion failure for [`DescriptorRegistry::try_insert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegistryInsertError {
    /// Candidate CPU range is invalid or overlaps/duplicates a live heap range.
    RangeConflict,
    /// Numeric heap ID space is exhausted (`0` or `u32::MAX`).
    IdExhausted,
}

fn ranges_overlap(a_base: usize, a_len: usize, b_base: usize, b_len: usize) -> bool {
    let (Some(a_end), Some(b_end)) = (a_base.checked_add(a_len), b_base.checked_add(b_len)) else {
        return true;
    };
    a_base < b_end && b_base < a_end
}

/// A resolved CPU descriptor handle pointing at a live heap slot.
#[derive(Clone)]
pub struct ResolvedCpuDescriptor {
    /// Numeric heap ID in the registry.
    pub heap_id: u32,
    /// Zero-based slot index in the heap.
    pub slot: u32,
    /// Live heap entry kept alive by this resolved handle.
    pub entry: Arc<HeapEntry>,
}

/// Device-owned registry mapping numeric heap IDs to [`HeapEntry`] records and owning the
/// Xbox-origin immutable CPU descriptor token table.
///
/// Lock ordering: `scrub_gate` -> `heaps` -> `all_cbv_srv_uav_heaps` (leaf) / `tokens` ->
/// per-heap `slots` -> `uav_subresources` / `last_synced`.
pub struct DescriptorRegistry {
    next_id: AtomicU32,
    scrub_gate: RwLock<()>,
    heaps: RwLock<HashMap<u32, Arc<HeapEntry>>>,
    all_cbv_srv_uav_heaps: Mutex<Vec<Weak<HeapEntry>>>,
    tokens: RwLock<DescriptorTokenTable>,
    placed_range_query: RwLock<Option<VirtualAllocationQueryCallback>>,
    memory_pinner: RwLock<Option<Arc<dyn GuestMemoryPinner>>>,
}

impl Default for DescriptorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

struct ChangedTokenCandidate {
    slot: u32,
    prev_w1: u64,
    token_id: u32,
    generation: u32,
    packed_w1: u64,
}

struct ResolvedMirrorEntry {
    slot: u32,
    prev_w1: u64,
    packed_w1: u64,
    desc: Descriptor,
    uav_subresource: Option<UavTextureSubresource>,
}

struct ClearedTokenCandidate {
    slot: u32,
    prev_w1: u64,
}

fn null_descriptor_for_heap(heap_type: u32) -> Option<Descriptor> {
    match heap_type {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => Some(Descriptor::Buffer(BufferView::raw(0, 0))),
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => Some(Descriptor::Sampler(SamplerDesc::default())),
        _ => None,
    }
}

impl DescriptorRegistry {
    /// Create an empty descriptor registry (heap IDs start at `1`).
    pub fn new() -> Self {
        Self {
            next_id: AtomicU32::new(1),
            scrub_gate: RwLock::new(()),
            heaps: RwLock::new(HashMap::new()),
            all_cbv_srv_uav_heaps: Mutex::new(Vec::new()),
            tokens: RwLock::new(DescriptorTokenTable::new()),
            placed_range_query: RwLock::new(None),
            memory_pinner: RwLock::new(None),
        }
    }

    /// Acquire the shared read side of the outermost descriptor scrub gate so descriptor writes,
    /// syncs, and copies cannot race with [`Self::scrub_texture_views`].
    ///
    /// Callers must never nest two `scrub_gate` read guards on the same thread (to avoid
    /// write-preferring RWLock starvation on Windows SRWLock).
    pub(crate) fn lock_scrub_read(&self) -> std::sync::RwLockReadGuard<'_, ()> {
        self.scrub_gate.read().unwrap_or_else(|p| p.into_inner())
    }

    /// Install guest virtual-memory query/pin callbacks used to validate `Placed` descriptor
    /// heap backing reads and writes before dereferencing guest addresses.
    pub(crate) fn set_memory_hooks(
        &self,
        placed_range_query: Option<VirtualAllocationQueryCallback>,
        memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) {
        *self
            .placed_range_query
            .write()
            .unwrap_or_else(|p| p.into_inner()) = placed_range_query;
        *self
            .memory_pinner
            .write()
            .unwrap_or_else(|p| p.into_inner()) = memory_pinner;
    }

    /// Intern an immutable Xbox CPU descriptor token for `(heap_type, desc, uav_subresource)`
    /// and return its encoded 32-byte `[u64; 4]` words.
    pub(crate) fn intern_xbox_token(
        &self,
        heap_type: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
    ) -> Option<[u64; 4]> {
        let mut table = self.tokens.write().unwrap_or_else(|p| p.into_inner());
        let (token_id, generation) = table.intern(heap_type, desc, uav_subresource)?;
        Some(encode_xbox_desc_token(token_id, generation))
    }

    /// Write an encoded 32-byte Xbox CPU descriptor token into `entry`'s CPU backing at `slot`
    /// and update `entry.last_synced[slot]` when tracked.
    ///
    /// For `Placed` heaps, verifies committed CPU writability (preferring
    /// `GuestMemoryPinner::pin_writable`, falling back to `is_committed_writable_guest_range`)
    /// before touching guest memory; returns `false` without faulting if unmapped, unwritable,
    /// or when no validation hook is installed.
    pub(crate) fn write_xbox_slot_token(
        &self,
        entry: &HeapEntry,
        slot: u32,
        words: [u64; 4],
    ) -> bool {
        if slot >= entry.desc.num_descriptors {
            return false;
        }
        let wrote = match &entry.cpu_backing {
            HeapCpuBacking::Owned(storage) => {
                let Some(cell) = storage.get(slot as usize) else {
                    return false;
                };
                cell.write_words(words);
                true
            }
            HeapCpuBacking::Placed(backing) => {
                let Some(slot_offset) = (slot as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)
                else {
                    return false;
                };
                let Some(slot_end) = slot_offset.checked_add(DESCRIPTOR_HANDLE_INCREMENT) else {
                    return false;
                };
                if slot_end > backing.byte_len {
                    return false;
                }
                let Some(addr) = backing.address.checked_add(slot_offset) else {
                    return false;
                };
                if addr == 0 || !addr.is_multiple_of(align_of::<AtomicU64>()) {
                    return false;
                }
                let pinner = self
                    .memory_pinner
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let query = self
                    .placed_range_query
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let _pin = if let Some(pinner) = pinner {
                    let Some(pin) = pinner.pin_writable(addr, DESCRIPTOR_HANDLE_INCREMENT) else {
                        return false;
                    };
                    Some(pin)
                } else if let Some(query) = query {
                    if !is_committed_writable_guest_range(
                        &query,
                        addr as u64,
                        DESCRIPTOR_HANDLE_INCREMENT as u64,
                    ) {
                        return false;
                    }
                    None
                } else {
                    return false;
                };
                // SAFETY: `addr` is non-null, 8-byte aligned, inside `backing`, and either held
                // under a live writable `_pin` or verified committed+writable via `query`.
                let atomics = unsafe { &*(addr as *const [AtomicU64; 4]) };
                atomics[3].store(words[3], Ordering::Relaxed);
                atomics[2].store(words[2], Ordering::Relaxed);
                atomics[1].store(words[1], Ordering::Relaxed);
                atomics[0].store(words[0], Ordering::Release);
                true
            }
        };
        if wrote {
            entry.set_last_synced_word(slot, words[1]);
        }
        wrote
    }

    /// Mirror a single descriptor write's opaque 32-byte Xbox token into `entry` slot `slot`.
    ///
    /// If token interning fails (e.g., table cap or unsupported variant), zeroes the CPU slot and
    /// `last_synced` entry wherever the backing is writable so no stale prior token can be copied.
    pub(crate) fn record_xbox_slot_token(
        &self,
        entry: &HeapEntry,
        slot: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
    ) {
        let words = self
            .intern_xbox_token(entry.desc.ty, desc, uav_subresource)
            .unwrap_or([0; 4]);
        let _ = self.write_xbox_slot_token(entry, slot, words);
    }

    /// Return the numeric heap ID of `entry` if registered (pointer-identity check).
    fn find_heap_id(&self, entry: &HeapEntry) -> u32 {
        let target = entry as *const HeapEntry;
        let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
        for (&id, candidate) in heaps.iter() {
            if Arc::as_ptr(candidate) == target {
                return id;
            }
        }
        0
    }

    /// Scan a slice of readable, 32-byte-aligned `[AtomicU64; 4]` slots in `[start_slot..end_slot)`
    /// against `last_synced` (or unconditionally check magic tokens when `last_synced` is empty,
    /// e.g. non-shader-visible staging heaps during `CopyDescriptors*`).
    fn collect_slot_changes(
        slots_ptr: *const [AtomicU64; 4],
        slots_base: u32,
        count: u32,
        last_synced: &[u64],
        clear_untracked_owned: bool,
        changed: &mut Vec<ChangedTokenCandidate>,
        cleared: &mut Vec<ClearedTokenCandidate>,
    ) {
        let use_last_synced = !last_synced.is_empty();
        for i in 0..count {
            let slot = slots_base + i;
            let prev = if use_last_synced {
                let Some(&p) = last_synced.get(slot as usize) else {
                    break;
                };
                p
            } else {
                0
            };
            // SAFETY: Caller guarantees `slots_ptr` covers `count` valid, 8-byte-aligned,
            // committed-readable `[AtomicU64; 4]` elements for the duration of this call.
            let cell = unsafe { &*slots_ptr.add(i as usize) };
            let w0 = cell[0].load(Ordering::Acquire);
            if w0 != XBOX_DESC_TOKEN_MAGIC {
                if (use_last_synced && prev != 0) || (!use_last_synced && clear_untracked_owned) {
                    cleared.push(ClearedTokenCandidate {
                        slot,
                        prev_w1: prev,
                    });
                }
                continue;
            }
            let w1 = cell[1].load(Ordering::Relaxed);
            if use_last_synced && w1 == prev {
                continue;
            }
            let w2 = cell[2].load(Ordering::Relaxed);
            let w3 = cell[3].load(Ordering::Relaxed);
            if let Some((token_id, generation, packed_w1)) =
                decode_xbox_desc_token([w0, w1, w2, w3])
            {
                changed.push(ChangedTokenCandidate {
                    slot,
                    prev_w1: prev,
                    token_id,
                    generation,
                    packed_w1,
                });
            }
        }
    }

    /// Scan `[start_slot .. start_slot + count)` of `entry`'s CPU backing for raw-copied Xbox
    /// descriptor tokens and mirror any changed or cleared slots into `host`.
    ///
    /// Lock ordering: `placed_range_query`/`memory_pinner` (discover and pin all readable
    /// subranges BEFORE locking `last_synced`) -> `last_synced` (pure memory leaf scan) ->
    /// drop pins -> `scrub_gate` (read) -> `tokens` (resolve) -> `slots` ->
    /// `uav_subresources` / `last_synced` (commit).
    /// No `heaps` lock is held across scanning or host calls, and no guest callback runs under
    /// `last_synced` or `scrub_gate`.
    pub(crate) fn sync_heap_range(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        start_slot: u32,
        count: u32,
        source: &'static str,
    ) {
        if count == 0 {
            return;
        }
        let Some(host_heap) = entry.host_heap_id() else {
            return;
        };
        let Some(null_desc) = null_descriptor_for_heap(entry.desc.ty) else {
            return;
        };
        let Some(end_slot) = start_slot.checked_add(count) else {
            return;
        };
        if end_slot > entry.desc.num_descriptors {
            return;
        }
        let is_owned = matches!(entry.cpu_backing, HeapCpuBacking::Owned(_));
        let mut changed: Vec<ChangedTokenCandidate> = Vec::new();
        let mut cleared: Vec<ClearedTokenCandidate> = Vec::new();
        let uses_last_synced = match &entry.cpu_backing {
            HeapCpuBacking::Owned(storage) => {
                let s = start_slot as usize;
                let e = end_slot as usize;
                let last_synced = entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(slice) = storage.get_range(s..e) {
                    // SAFETY: `CpuDescriptorSlotStorage` is `#[repr(C, align(32))]` wrapping
                    // `[AtomicU64; 4]` with identical size and alignment.
                    let ptr = slice.as_ptr().cast::<[AtomicU64; 4]>();
                    Self::collect_slot_changes(
                        ptr,
                        start_slot,
                        count,
                        &last_synced,
                        is_owned,
                        &mut changed,
                        &mut cleared,
                    );
                }
                !last_synced.is_empty()
            }
            HeapCpuBacking::Placed(backing) => {
                let query = self
                    .placed_range_query
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let pinner = self
                    .memory_pinner
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let Some(range_off) =
                    (start_slot as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)
                else {
                    return;
                };
                let Some(range_len) = (count as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)
                else {
                    return;
                };
                let Some(range_end_off) = range_off.checked_add(range_len) else {
                    return;
                };
                if range_end_off > backing.byte_len {
                    return;
                }
                let Some(range_start) = backing.address.checked_add(range_off) else {
                    return;
                };
                let Some(range_end) = range_start.checked_add(range_len) else {
                    return;
                };
                if range_start == 0
                    || !range_start.is_multiple_of(align_of::<AtomicU64>())
                    || !backing.address.is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT)
                {
                    return;
                }
                // Discover and pin all readable subranges BEFORE locking `last_synced` so no
                // guest query or pinner callback ever executes under `last_synced`.
                let mut readable_runs: Vec<(
                    usize,
                    u32,
                    u32,
                    Option<Box<dyn crate::exports::GuestMemoryPin>>,
                )> = Vec::new();
                if let Some(ref query) = query {
                    let mut cursor = range_start;
                    let mut steps = 0usize;
                    while cursor < range_end && steps < MAX_PLACED_SCAN_STEPS {
                        steps += 1;
                        let Some(info) = query(cursor) else {
                            break;
                        };
                        if info.region_size == 0 {
                            break;
                        }
                        let Some(region_end) = info.region_base.checked_add(info.region_size)
                        else {
                            break;
                        };
                        if cursor < info.region_base || region_end <= cursor {
                            break;
                        }
                        let sub_end = region_end.min(range_end);
                        if info.committed && is_readable_page_protection(info.protection) {
                            // Align inward to 32-byte slot boundaries relative to `backing.address`.
                            let rel_start = cursor - backing.address;
                            let rel_end = sub_end - backing.address;
                            let aligned_rel_start = rel_start.div_ceil(DESCRIPTOR_HANDLE_INCREMENT)
                                * DESCRIPTOR_HANDLE_INCREMENT;
                            let aligned_rel_end = (rel_end / DESCRIPTOR_HANDLE_INCREMENT)
                                * DESCRIPTOR_HANDLE_INCREMENT;
                            if aligned_rel_start < aligned_rel_end {
                                let sub_addr = backing.address + aligned_rel_start;
                                let sub_bytes = aligned_rel_end - aligned_rel_start;
                                let sub_slot =
                                    (aligned_rel_start / DESCRIPTOR_HANDLE_INCREMENT) as u32;
                                let sub_count = (sub_bytes / DESCRIPTOR_HANDLE_INCREMENT) as u32;
                                let pin = if let Some(ref pinner) = pinner {
                                    let Some(pin) = pinner.pin_readable(sub_addr, sub_bytes) else {
                                        cursor = sub_end;
                                        continue;
                                    };
                                    Some(pin)
                                } else {
                                    None
                                };
                                readable_runs.push((sub_addr, sub_slot, sub_count, pin));
                            }
                        }
                        cursor = sub_end;
                    }
                } else if let Some(ref pinner) = pinner
                    && let Some(pin) = pinner.pin_readable(range_start, range_len)
                {
                    readable_runs.push((range_start, start_slot, count, Some(pin)));
                }
                let uses_last_synced = {
                    let last_synced = entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
                    for &(sub_addr, sub_slot, sub_count, _) in &readable_runs {
                        Self::collect_slot_changes(
                            sub_addr as *const [AtomicU64; 4],
                            sub_slot,
                            sub_count,
                            &last_synced,
                            false,
                            &mut changed,
                            &mut cleared,
                        );
                    }
                    !last_synced.is_empty()
                };
                drop(readable_runs);
                uses_last_synced
            }
        };
        if changed.is_empty() && cleared.is_empty() {
            return;
        }
        let mut mirrored_count = 0u64;
        let mut cleared_count = 0u64;
        {
            let _scrub_guard = self.lock_scrub_read();
            let resolved: Vec<ResolvedMirrorEntry> = {
                let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
                changed
                    .into_iter()
                    .filter_map(|c| {
                        let rec = table.resolve(c.token_id, c.generation, entry.desc.ty)?;
                        Some(ResolvedMirrorEntry {
                            slot: c.slot,
                            prev_w1: c.prev_w1,
                            packed_w1: c.packed_w1,
                            desc: rec.desc,
                            uav_subresource: rec.uav_subresource,
                        })
                    })
                    .collect()
            };
            if resolved.is_empty() && cleared.is_empty() {
                return;
            }
            let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
            let mut run_descs: Vec<Descriptor> = Vec::new();
            let mut idx = 0usize;
            while idx < resolved.len() {
                // Skip entries whose `last_synced` changed concurrently, or non-shader-visible
                // staging slots that already match both `desc` and `uav_subresource`.
                let first = &resolved[idx];
                let should_write = if uses_last_synced {
                    let cur = entry
                        .last_synced
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .get(first.slot as usize)
                        .copied()
                        .unwrap_or(0);
                    cur == first.prev_w1
                } else {
                    let same_desc = slots
                        .get(first.slot as usize)
                        .is_some_and(|s| *s == CpuDescriptorSlot::Shader(first.desc));
                    let same_uav = entry.get_uav_subresource(first.slot) == first.uav_subresource;
                    !(same_desc && same_uav)
                };
                if !should_write {
                    idx += 1;
                    continue;
                }
                // Group contiguous slots that need writing into one host batch.
                let run_start = idx;
                run_descs.clear();
                run_descs.push(first.desc);
                let mut next_slot = first.slot.saturating_add(1);
                idx += 1;
                while idx < resolved.len() && resolved[idx].slot == next_slot {
                    let cand = &resolved[idx];
                    let cand_write = if uses_last_synced {
                        let cur = entry
                            .last_synced
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .get(cand.slot as usize)
                            .copied()
                            .unwrap_or(0);
                        cur == cand.prev_w1
                    } else {
                        let same_desc = slots
                            .get(cand.slot as usize)
                            .is_some_and(|s| *s == CpuDescriptorSlot::Shader(cand.desc));
                        let same_uav = entry.get_uav_subresource(cand.slot) == cand.uav_subresource;
                        !(same_desc && same_uav)
                    };
                    if !cand_write {
                        break;
                    }
                    run_descs.push(cand.desc);
                    next_slot = next_slot.saturating_add(1);
                    idx += 1;
                }
                let run_len = run_descs.len();
                let start_slot_u32 = resolved[run_start].slot;
                if host
                    .write_descriptors(host_heap, start_slot_u32, &run_descs)
                    .is_ok()
                {
                    host.descriptors_written(DescriptorRange::new(
                        host_heap,
                        start_slot_u32,
                        run_len as u32,
                    ));
                    for item in &resolved[run_start..run_start + run_len] {
                        if let Some(target) = slots.get_mut(item.slot as usize) {
                            *target = CpuDescriptorSlot::Shader(item.desc);
                        }
                        entry.set_uav_subresource(item.slot, item.uav_subresource);
                        if uses_last_synced {
                            entry.set_last_synced_word(item.slot, item.packed_w1);
                        }
                        mirrored_count += 1;
                    }
                } else {
                    // Fallback per-slot so one stale token (e.g. destroyed TextureId) does not
                    // abort valid neighboring descriptors.
                    for item in &resolved[run_start..run_start + run_len] {
                        if host
                            .write_descriptors(host_heap, item.slot, &[item.desc])
                            .is_ok()
                        {
                            host.descriptors_written(DescriptorRange::new(host_heap, item.slot, 1));
                            if let Some(target) = slots.get_mut(item.slot as usize) {
                                *target = CpuDescriptorSlot::Shader(item.desc);
                            }
                            entry.set_uav_subresource(item.slot, item.uav_subresource);
                            if uses_last_synced {
                                entry.set_last_synced_word(item.slot, item.packed_w1);
                            }
                            mirrored_count += 1;
                        }
                    }
                }
            }
            for item in &cleared {
                if uses_last_synced {
                    let cur = entry
                        .last_synced
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .get(item.slot as usize)
                        .copied()
                        .unwrap_or(0);
                    if cur != item.prev_w1 {
                        continue;
                    }
                } else {
                    let already_clear = slots.get(item.slot as usize).is_none_or(|s| {
                        matches!(s, CpuDescriptorSlot::Empty)
                            || (*s == CpuDescriptorSlot::Shader(null_desc)
                                && entry.get_uav_subresource(item.slot).is_none())
                    });
                    if already_clear {
                        continue;
                    }
                }
                if host
                    .write_descriptors(host_heap, item.slot, &[null_desc])
                    .is_ok()
                {
                    host.descriptors_written(DescriptorRange::new(host_heap, item.slot, 1));
                    if let Some(target) = slots.get_mut(item.slot as usize) {
                        *target = CpuDescriptorSlot::Shader(null_desc);
                    }
                    entry.set_uav_subresource(item.slot, None);
                    if uses_last_synced {
                        entry.set_last_synced_word(item.slot, 0);
                    }
                    cleared_count += 1;
                }
            }
        }
        if mirrored_count > 0 || cleared_count > 0 {
            trace_xbox_desc_mirror(
                self.find_heap_id(entry),
                entry.trace_kind(),
                mirrored_count,
                cleared_count,
                source,
            );
        }
    }

    /// Scan all live shader-visible `CBV_SRV_UAV` and `SAMPLER` heaps for raw-copied Xbox CPU
    /// descriptor tokens and mirror changed/cleared slots into `host`.
    ///
    /// For write-watched `Owned` heaps, polls OS dirty pages (reset-before-read) and scans only
    /// modified slot ranges (falling back to a full scan on overflow). `Placed` and unwatched
    /// heaps always perform a full scan.
    ///
    /// Returns the set of watched `HeapEntry` pointers already fully covered by this submit's
    /// dirty-page sync so callers can skip redundant bound-table pre-sync for those heaps only.
    ///
    /// Snapshots heap entries and drops the `heaps` lock before scanning or invoking `host`.
    pub(crate) fn sync_all_shader_visible_heaps(&self, host: &dyn HostGpu) -> HashSet<usize> {
        let snapshot: Vec<Arc<HeapEntry>> = {
            let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
            heaps
                .values()
                .filter(|entry| {
                    let shader_visible =
                        entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
                    let shader_type = entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                        || entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
                    shader_visible && shader_type && entry.host_heap.is_some()
                })
                .cloned()
                .collect()
        };
        let mut covered_watched = HashSet::new();
        for entry in snapshot {
            if let HeapCpuBacking::Owned(ref backing) = entry.cpu_backing
                && backing.is_watched()
            {
                if let Some(ranges) = backing.poll_dirty_slot_ranges(entry.desc.num_descriptors) {
                    for (start_slot, count) in ranges {
                        self.sync_heap_range(host, &entry, start_slot, count, "dirty_page");
                    }
                } else {
                    self.sync_heap_range(host, &entry, 0, entry.desc.num_descriptors, "heap_scan");
                }
                covered_watched.insert(Arc::as_ptr(&entry) as usize);
            } else {
                self.sync_heap_range(host, &entry, 0, entry.desc.num_descriptors, "heap_scan");
            }
        }
        covered_watched
    }

    /// Scrub every live `CBV_SRV_UAV` descriptor slot (including heaps detached from `heaps`
    /// while still referenced by a command list's `BoundTable`) and Xbox descriptor token
    /// referencing any [`TextureViewId`] in `dead_views`, replacing host heap entries with the
    /// null resource descriptor before their parent texture is destroyed during live reclamation.
    ///
    /// Preserves strict lock ordering (`scrub_gate` write -> `heaps` snapshot+drop ->
    /// `all_cbv_srv_uav_heaps` upgrade+prune+drop -> `tokens` write+drop -> per-heap `slots` ->
    /// `uav_subresources` / `last_synced`). Owned CPU backing cells are zeroed under `slots`
    /// atomically; guest-owned `Placed` RAM is never mutated, while `last_synced` is cleared for
    /// both `Owned` and `Placed` heaps and token invalidation prevents [`Self::sync_heap_range`]
    /// from ever re-materializing a dead view.
    pub(crate) fn scrub_texture_views(
        &self,
        host: &dyn HostGpu,
        dead_views: &HashSet<TextureViewId>,
    ) -> usize {
        if dead_views.is_empty() {
            return 0;
        }
        let _scrub_guard = self.scrub_gate.write().unwrap_or_else(|p| p.into_inner());
        let mut seen_ptrs = HashSet::new();
        let mut snapshot: Vec<Arc<HeapEntry>> = {
            let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
            heaps
                .values()
                .filter(|entry| entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                .map(|entry| {
                    seen_ptrs.insert(Arc::as_ptr(entry) as usize);
                    Arc::clone(entry)
                })
                .collect()
        };
        {
            let mut all_heaps = self
                .all_cbv_srv_uav_heaps
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            all_heaps.retain(|weak| {
                let Some(entry) = weak.upgrade() else {
                    return false;
                };
                if seen_ptrs.insert(Arc::as_ptr(&entry) as usize) {
                    snapshot.push(entry);
                }
                true
            });
        }
        {
            let mut table = self.tokens.write().unwrap_or_else(|p| p.into_inner());
            table.invalidate_texture_views(dead_views);
        }
        let Some(null_desc) = null_descriptor_for_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        else {
            return 0;
        };
        let mut scrubbed_total = 0usize;
        for entry in snapshot {
            let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
            let mut matching: Vec<u32> = Vec::new();
            for (idx, slot) in slots.iter().enumerate() {
                let is_dead = matches!(
                    *slot,
                    CpuDescriptorSlot::Shader(
                        Descriptor::Texture(view) | Descriptor::StorageTexture(view)
                    ) if dead_views.contains(&view)
                );
                if is_dead && let Ok(slot_u32) = u32::try_from(idx) {
                    matching.push(slot_u32);
                }
            }
            if matching.is_empty() {
                continue;
            }
            let owned_storage = match &entry.cpu_backing {
                HeapCpuBacking::Owned(storage) => Some(storage),
                HeapCpuBacking::Placed(_) => None,
            };
            if let Some(host_heap) = entry.host_heap_id() {
                let mut i = 0usize;
                while i < matching.len() {
                    let run_start = matching[i];
                    let mut run_len = 1u32;
                    while i + (run_len as usize) < matching.len()
                        && matching[i + (run_len as usize)] == run_start + run_len
                    {
                        run_len += 1;
                    }
                    let nulls = vec![null_desc; run_len as usize];
                    if host.write_descriptors(host_heap, run_start, &nulls).is_ok() {
                        host.descriptors_written(DescriptorRange::new(
                            host_heap, run_start, run_len,
                        ));
                    } else {
                        for offset in 0..run_len {
                            let s = run_start + offset;
                            if host.write_descriptors(host_heap, s, &[null_desc]).is_ok() {
                                host.descriptors_written(DescriptorRange::new(host_heap, s, 1));
                            }
                        }
                    }
                    for offset in 0..run_len {
                        let s = run_start + offset;
                        if let Some(target) = slots.get_mut(s as usize) {
                            *target = CpuDescriptorSlot::Shader(null_desc);
                        }
                        entry.set_uav_subresource(s, None);
                        if let Some(storage) = owned_storage
                            && let Some(cell) = storage.get(s as usize)
                        {
                            cell.write_words([0; 4]);
                        }
                        entry.set_last_synced_word(s, 0);
                        scrubbed_total += 1;
                    }
                    i += run_len as usize;
                }
            } else {
                for s in matching {
                    if let Some(target) = slots.get_mut(s as usize) {
                        *target = CpuDescriptorSlot::Empty;
                    }
                    entry.set_uav_subresource(s, None);
                    if let Some(storage) = owned_storage
                        && let Some(cell) = storage.get(s as usize)
                    {
                        cell.write_words([0; 4]);
                    }
                    entry.set_last_synced_word(s, 0);
                    scrubbed_total += 1;
                }
            }
        }
        scrubbed_total
    }

    /// Return whether `[base, base + byte_len)` is non-empty and disjoint from every live
    /// heap's CPU range (owned or placed).
    ///
    /// This is an advisory preflight for creation; [`Self::try_insert`] rechecks under the
    /// registry write lock so concurrent duplicate/overlapping placements cannot both succeed.
    #[must_use]
    pub(crate) fn cpu_range_available(&self, base: usize, byte_len: usize) -> bool {
        if base == 0 || byte_len == 0 {
            return false;
        }
        if base.checked_add(byte_len).is_none() {
            return false;
        }
        let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
        for entry in heaps.values() {
            let Some((entry_base, entry_len)) = entry.cpu_range() else {
                return false;
            };
            if ranges_overlap(base, byte_len, entry_base, entry_len) {
                return false;
            }
        }
        true
    }

    /// Authoritatively register a new heap and return its numeric ID.
    ///
    /// Validates the candidate CPU range and rejects any overlap/duplicate against live
    /// entries while holding the registry write lock, then allocates a wrap-safe non-zero ID
    /// (`0`/`u32::MAX` exhaustion returns `IdExhausted`). No host call runs under the lock.
    pub(crate) fn try_insert(&self, entry: Arc<HeapEntry>) -> Result<u32, RegistryInsertError> {
        let Some((base, byte_len)) = entry.cpu_range() else {
            return Err(RegistryInsertError::RangeConflict);
        };
        if base.checked_add(byte_len).is_none() {
            return Err(RegistryInsertError::RangeConflict);
        }
        let mut heaps = self.heaps.write().unwrap_or_else(|p| p.into_inner());
        for existing in heaps.values() {
            let Some((existing_base, existing_len)) = existing.cpu_range() else {
                return Err(RegistryInsertError::RangeConflict);
            };
            if ranges_overlap(base, byte_len, existing_base, existing_len) {
                return Err(RegistryInsertError::RangeConflict);
            }
        }
        let mut cur = self.next_id.load(Ordering::Relaxed);
        let id = loop {
            if cur == 0 || cur == u32::MAX {
                return Err(RegistryInsertError::IdExhausted);
            }
            match self.next_id.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break cur,
                Err(next) => cur = next,
            }
        };
        if entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
            let mut all_heaps = self
                .all_cbv_srv_uav_heaps
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            all_heaps.retain(|weak| weak.strong_count() > 0);
            all_heaps.push(Arc::downgrade(&entry));
        }
        heaps.insert(id, entry);
        Ok(id)
    }

    /// Register a new heap and return its numeric ID.
    ///
    /// IDs are allocated without wraparound; a zero id is never issued and exhaustion or a
    /// CPU-range conflict returns `None`. Existing callers keep this compatibility surface;
    /// heap creation uses the internal range-aware insert path to distinguish those errors.
    pub fn insert(&self, entry: Arc<HeapEntry>) -> Option<u32> {
        self.try_insert(entry).ok()
    }

    #[cfg(test)]
    pub(crate) fn set_next_id_for_test(&self, next: u32) {
        self.next_id.store(next, Ordering::Relaxed);
    }

    /// Look up heaps by host descriptor heap ID (frame inspector only; scans the registry).
    pub(crate) fn heaps_by_host_ids(
        &self,
        wanted: &std::collections::HashSet<DescriptorHeapId>,
    ) -> HashMap<DescriptorHeapId, Arc<HeapEntry>> {
        if wanted.is_empty() {
            return HashMap::new();
        }
        self.heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .filter_map(|entry| {
                let id = entry.host_heap_id()?;
                wanted.contains(&id).then(|| (id, Arc::clone(entry)))
            })
            .collect()
    }

    /// Look up a heap by numeric ID.
    pub fn get(&self, id: u32) -> Option<Arc<HeapEntry>> {
        self.heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&id)
            .cloned()
    }

    /// Resolve a `D3D12_CPU_DESCRIPTOR_HANDLE` to a live heap slot.
    ///
    /// Resolution is pointer-value arithmetic only and never dereferences `handle.ptr`.
    /// A null, misaligned, out-of-range, foreign, or destroyed-heap handle resolves to `None`.
    ///
    /// Lifetime limitation: CPU handles are raw addresses of descriptor backing and are not
    /// generational. Public D3D12 docs forbid using a handle after its heap is destroyed. If the
    /// allocator later reuses a freed backing address for a new live heap, an old handle value can
    /// alias that new heap (ABA); this is inherent to address-valued handles and is recorded as a
    /// documented limitation with a synthetic reuse test.
    pub fn resolve_cpu_handle(
        &self,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Option<ResolvedCpuDescriptor> {
        let ptr = handle.ptr;
        if ptr == 0 {
            return None;
        }
        let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
        for (&heap_id, entry) in heaps.iter() {
            let Some((base, byte_len)) = entry.cpu_range() else {
                continue;
            };
            let Some(offset) = ptr.checked_sub(base) else {
                continue;
            };
            if offset >= byte_len || !offset.is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT) {
                continue;
            }
            let slot = offset / DESCRIPTOR_HANDLE_INCREMENT;
            if slot >= entry.desc.num_descriptors as usize {
                continue;
            }
            return Some(ResolvedCpuDescriptor {
                heap_id,
                slot: slot as u32,
                entry: Arc::clone(entry),
            });
        }
        None
    }

    /// Resolve a live `ID3D12DescriptorHeap` COM pointer to its heap entry.
    ///
    /// The pointer is compared against live registry records as an integer value and is
    /// never dereferenced.
    pub fn resolve_heap_object(&self, this: *const c_void) -> Option<Arc<HeapEntry>> {
        let ptr = this as usize;
        if ptr == 0 {
            return None;
        }
        let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
        heaps
            .values()
            .find(|entry| entry.com_ptr.load(Ordering::Acquire) == ptr)
            .cloned()
    }

    /// Remove a heap on drop.
    pub fn remove(&self, id: u32) {
        self.heaps
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&id);
    }
}

#[cfg(test)]
/// Build a shader-visible CBV/SRV/UAV [`HeapEntry`] backed by a detached mock host heap.
pub(crate) fn new_test_heap_entry(host: &Arc<dyn HostGpu>, count: u32) -> Arc<HeapEntry> {
    let (storage, slots) = try_alloc_descriptor_heap_storage(count).expect("storage");
    let host_heap = host
        .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc {
            kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
            count,
            shader_visible: true,
        })
        .expect("host heap");
    Arc::new(HeapEntry {
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(
            crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(host), host_heap),
        )),
        slots: RwLock::new(slots),
        uav_subresources: RwLock::new(HashMap::new()),
        last_synced: Mutex::new(Vec::new()),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
    })
}

#[derive(Debug)]
struct DeferredTextureViewReaperInner {
    retired: Vec<TextureViewId>,
    seen: HashSet<TextureViewId>,
    closed: bool,
    quiesce_failed: bool,
}

/// Device-owned deferral queue for previously-exposed host [`TextureViewId`] handles.
///
/// In D3D12, CPU RTV/DSV descriptor handles passed to `OMSetRenderTargets`,
/// `ClearRenderTargetView`, `ClearDepthStencilView`, and descriptor copies are consumed
/// synchronously at recording time; titles legally overwrite or release CPU descriptor
/// slots while open, closed-unsubmitted, or in-flight command lists still reference the
/// prior host view. Destroying the view immediately on overwrite or heap drop would
/// poison open Gantry command lists with `GpuError::InvalidHandle`.
///
/// Views retired here remain live until `DeviceState::drop` quiesces the host via
/// [`HostGpu::wait_idle`] and destroys every retired handle once (or abandons them
/// fail-closed if `wait_idle` fails). If an `ID3D12DescriptorHeap` outlives its device,
/// its drop path observes the closed reaper and quiesces before destroying its remaining
/// live views once (still failing closed if `wait_idle` fails or previously failed).
#[derive(Debug)]
pub struct DeferredTextureViewReaper {
    inner: Mutex<DeferredTextureViewReaperInner>,
}

impl Default for DeferredTextureViewReaper {
    fn default() -> Self {
        Self::new()
    }
}

impl DeferredTextureViewReaper {
    /// Create a new device-scoped deferred texture-view reaper.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(DeferredTextureViewReaperInner {
                retired: Vec::new(),
                seen: HashSet::new(),
                closed: false,
                quiesce_failed: false,
            }),
        }
    }

    /// Create an already-closed reaper for standalone test descriptor heaps constructed
    /// without a parent `DeviceState`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_detached() -> Self {
        Self {
            inner: Mutex::new(DeferredTextureViewReaperInner {
                retired: Vec::new(),
                seen: HashSet::new(),
                closed: true,
                quiesce_failed: false,
            }),
        }
    }

    /// Number of retired texture views currently awaiting quiescent destruction.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retired
            .len()
    }

    /// Record a previously-exposed [`TextureViewId`] for deferred destruction without
    /// invoking [`HostGpu::destroy_texture_view`] immediately.
    ///
    /// Deduplicates by handle so duplicate retirement never double-destroys a view.
    pub fn retire(&self, view: TextureViewId) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.seen.insert(view) {
            inner.retired.push(view);
        }
    }

    /// Record a batch of previously-exposed [`TextureViewId`] handles under one lock
    /// acquisition without invoking [`HostGpu::destroy_texture_view`] immediately.
    pub fn retire_batch(&self, views: &[TextureViewId]) {
        if views.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        for &view in views {
            if inner.seen.insert(view) {
                inner.retired.push(view);
            }
        }
    }

    /// Take all pending retired views for device teardown and mark this reaper closed.
    ///
    /// The caller must quiesce the host via [`HostGpu::wait_idle`] before destroying the
    /// returned views, and call [`Self::mark_quiesce_failed`] if `wait_idle` fails.
    pub(crate) fn take_for_device_drop(&self) -> Vec<TextureViewId> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.closed = true;
        if inner.quiesce_failed {
            inner.retired.clear();
            return Vec::new();
        }
        std::mem::take(&mut inner.retired)
    }

    /// Record that [`HostGpu::wait_idle`] failed during teardown so any surviving heaps
    /// fail closed rather than destroying potentially in-flight views.
    pub(crate) fn mark_quiesce_failed(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.quiesce_failed = true;
        inner.retired.clear();
    }

    /// Quiesce `host` via [`HostGpu::wait_idle`] and destroy all pending retired views,
    /// marking this reaper closed. Fails closed without destroying views if `wait_idle`
    /// returns an error.
    pub fn drain_after_quiesce(&self, host: &dyn HostGpu) {
        let views = self.take_for_device_drop();
        if views.is_empty() {
            return;
        }
        if host.wait_idle().is_ok() {
            for view in views {
                host.destroy_texture_view(view);
            }
        } else {
            self.mark_quiesce_failed();
        }
    }

    /// Retire live RTV/DSV views from a dropping descriptor heap while its parent device
    /// is still live, or quiesce-and-destroy them if the device has already dropped.
    pub(crate) fn retire_or_drain_on_heap_drop(&self, host: &dyn HostGpu, views: &[TextureViewId]) {
        if views.is_empty() {
            return;
        }
        let to_destroy = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                inner.retired.clear();
                return;
            }
            if !inner.closed {
                for &view in views {
                    if inner.seen.insert(view) {
                        inner.retired.push(view);
                    }
                }
                return;
            }
            let mut out = std::mem::take(&mut inner.retired);
            for &view in views {
                if inner.seen.insert(view) {
                    out.push(view);
                }
            }
            out
        };
        if to_destroy.is_empty() {
            return;
        }
        if host.wait_idle().is_ok() {
            for view in to_destroy {
                host.destroy_texture_view(view);
            }
        } else {
            self.mark_quiesce_failed();
        }
    }
}

/// `ID3D12DescriptorHeap` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12DescriptorHeapVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName`.
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12DescriptorHeap::GetDesc` (dual-convention sret).
    ///
    /// Accepts both `(this, result)` (MSVC member order) and `(result, this)` (guest sret-first
    /// order) on live descriptor heaps, resolving roles by live-heap registry membership.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_DESCRIPTOR_HEAP_DESC
    ),
    /// `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart`.
    pub get_cpu_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE),
    /// `ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart`.
    pub get_gpu_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE),
}

/// Inner state of `ID3D12DescriptorHeap`.
pub struct DescriptorHeapState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Device descriptor registry.
    pub registry: Arc<DescriptorRegistry>,
    /// Device-owned deferred texture-view reaper for exposed RTV/DSV views on drop.
    pub deferred_view_reaper: Arc<DeferredTextureViewReaper>,
    /// Numeric heap ID in `registry`.
    pub heap_id: u32,
    /// Heap entry.
    pub entry: Arc<HeapEntry>,
    /// Exact COM object address of this live heap (zero before registration).
    com_this: AtomicUsize,
}

impl Drop for DescriptorHeapState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_live_heap(this);
        }
        self.registry.remove(self.heap_id);
        let views: Vec<TextureViewId> = {
            let slots = self.entry.slots.read().unwrap_or_else(|p| p.into_inner());
            slots
                .iter()
                .filter_map(|slot| match slot {
                    CpuDescriptorSlot::Rtv { view, .. } | CpuDescriptorSlot::Dsv { view, .. } => {
                        Some(*view)
                    }
                    _ => None,
                })
                .collect()
        };
        if !views.is_empty() {
            self.deferred_view_reaper
                .retire_or_drain_on_heap_drop(&*self.host, &views);
        }
        // `self.entry.host_heap` holds `Option<Arc<OwnedDescriptorHeap>>`; dropping
        // the last reference across this COM object and any command lists retires
        // the host descriptor heap into `DeferredHostHandleReaper` instead of
        // destroying it synchronously here.
    }
}

impl ComImpl for DescriptorHeapState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12DESCRIPTOR_HEAP,
    ];
}

/// Process-wide live `ID3D12DescriptorHeap` object registry used for pointer-value validation
/// before dereferencing a COM `this` pointer in heap vtable methods.
struct LiveHeapObject {
    heap_id: u32,
    entry: Arc<HeapEntry>,
}

static LIVE_HEAP_OBJECTS: OnceLock<RwLock<HashMap<usize, LiveHeapObject>>> = OnceLock::new();

fn live_heap_objects() -> &'static RwLock<HashMap<usize, LiveHeapObject>> {
    LIVE_HEAP_OBJECTS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn register_live_heap(this: usize, heap_id: u32, entry: Arc<HeapEntry>) {
    if this == 0 {
        return;
    }
    live_heap_objects()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(this, LiveHeapObject { heap_id, entry });
}

fn unregister_live_heap(this: usize) {
    if this == 0 {
        return;
    }
    live_heap_objects()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&this);
}

fn lookup_live_heap(this: *const c_void) -> Option<(u32, Arc<HeapEntry>)> {
    let ptr = this as usize;
    if ptr == 0 {
        return None;
    }
    let live = live_heap_objects()
        .read()
        .unwrap_or_else(|p| p.into_inner());
    live.get(&ptr)
        .map(|record| (record.heap_id, Arc::clone(&record.entry)))
}

fn is_live_heap(this: *const c_void) -> bool {
    let ptr = this as usize;
    if ptr == 0 {
        return false;
    }
    live_heap_objects()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains_key(&ptr)
}

/// `ID3D12DescriptorHeap` COM object type.
pub type ID3D12DescriptorHeap = ComObject<ID3D12DescriptorHeapVtbl, DescriptorHeapState>;

static HEAP_VTBL: ID3D12DescriptorHeapVtbl = ID3D12DescriptorHeapVtbl {
    unknown: IUnknownVtbl {
        query_interface: heap_query_interface,
        add_ref: heap_add_ref,
        release: heap_release,
    },
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_desc: heap_get_desc,
    get_cpu_handle: heap_get_cpu_handle,
    get_gpu_handle: heap_get_gpu_handle,
};

nyxia_guest_fn! {
unsafe extern "win64" fn heap_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` was checked non-null.
    unsafe { *ppv = std::ptr::null_mut() };
    if this.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    if !is_live_heap(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `this` was confirmed live in the process-wide heap registry and `riid` is non-null.
    unsafe {
        ComObject::<ID3D12DescriptorHeapVtbl, DescriptorHeapState>::query_interface(this, riid, ppv)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn heap_add_ref(this: *mut c_void) -> u32 {
    if !is_live_heap(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the process-wide heap registry.
    unsafe { ComObject::<ID3D12DescriptorHeapVtbl, DescriptorHeapState>::add_ref(this) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn heap_release(this: *mut c_void) -> u32 {
    if !is_live_heap(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the process-wide heap registry.
    unsafe { ComObject::<ID3D12DescriptorHeapVtbl, DescriptorHeapState>::release(this) }
}
}

/// Create a new `ID3D12DescriptorHeap` COM object from prepared backing storage.
///
/// On authoritative registry insertion failure the created host heap (if any) is destroyed
/// exactly once outside the registry lock and the local entry/backing is dropped; guest
/// placement memory is never touched or freed.
#[cfg(test)]
pub(crate) fn new_descriptor_heap(
    host: Arc<dyn HostGpu>,
    registry: Arc<DescriptorRegistry>,
    desc: D3D12_DESCRIPTOR_HEAP_DESC,
    host_heap: Option<DescriptorHeapId>,
    cpu_backing: HeapCpuBacking,
    slots: Vec<CpuDescriptorSlot>,
) -> Result<ComPtr<ID3D12DescriptorHeap>, RegistryInsertError> {
    new_descriptor_heap_with_last_synced(
        host,
        registry,
        Arc::new(DeferredTextureViewReaper::new_detached()),
        Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached()),
        desc,
        host_heap,
        cpu_backing,
        slots,
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn new_descriptor_heap_with_last_synced(
    host: Arc<dyn HostGpu>,
    registry: Arc<DescriptorRegistry>,
    deferred_view_reaper: Arc<DeferredTextureViewReaper>,
    deferred_host_handle_reaper: Arc<crate::host_handle::DeferredHostHandleReaper>,
    desc: D3D12_DESCRIPTOR_HEAP_DESC,
    host_heap: Option<DescriptorHeapId>,
    cpu_backing: HeapCpuBacking,
    slots: Vec<CpuDescriptorSlot>,
    last_synced: Vec<u64>,
) -> Result<ComPtr<ID3D12DescriptorHeap>, RegistryInsertError> {
    let owned_host_heap = host_heap.map(|id| {
        Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(&host),
            id,
            deferred_host_handle_reaper,
        ))
    });
    let entry = Arc::new(HeapEntry {
        desc,
        host_heap: owned_host_heap.clone(),
        slots: RwLock::new(slots),
        uav_subresources: RwLock::new(HashMap::new()),
        last_synced: Mutex::new(last_synced),
        cpu_backing,
        com_ptr: AtomicUsize::new(0),
    });
    let heap_id = match registry.try_insert(Arc::clone(&entry)) {
        Ok(id) => id,
        Err(error) => {
            if let Some(owned) = owned_host_heap {
                owned.destroy_immediately_on_drop();
            }
            return Err(error);
        }
    };
    let heap = ComObject::new(
        &HEAP_VTBL,
        DescriptorHeapState {
            host,
            registry,
            deferred_view_reaper,
            heap_id,
            entry: Arc::clone(&entry),
            com_this: AtomicUsize::new(0),
        },
    );
    let this = heap.as_void_ptr() as usize;
    entry.com_ptr.store(this, Ordering::Release);
    heap.state.com_this.store(this, Ordering::Release);
    register_live_heap(this, heap_id, entry);
    Ok(heap)
}

#[derive(Clone)]
struct ResolvedDescriptorHeapSret {
    this: *mut c_void,
    result: *mut c_void,
    entry: Option<Arc<HeapEntry>>,
    result_refused_heap: bool,
}

fn resolve_descriptor_heap_sret(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> ResolvedDescriptorHeapSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_entry, a2_entry) = {
        let live = live_heap_objects()
            .read()
            .unwrap_or_else(|p| p.into_inner());
        (
            (a1 != 0)
                .then(|| live.get(&a1).map(|record| Arc::clone(&record.entry)))
                .flatten(),
            (a2 != 0)
                .then(|| live.get(&a2).map(|record| Arc::clone(&record.entry)))
                .flatten(),
        )
    };
    match (a1_entry, a2_entry) {
        (Some(_), Some(_)) => ResolvedDescriptorHeapSret {
            this: arg1,
            result: std::ptr::null_mut(),
            entry: None,
            result_refused_heap: true,
        },
        (Some(entry), None) => ResolvedDescriptorHeapSret {
            this: arg1,
            result: arg2,
            entry: Some(entry),
            result_refused_heap: false,
        },
        (None, Some(entry)) => ResolvedDescriptorHeapSret {
            this: arg2,
            result: arg1,
            entry: Some(entry),
            result_refused_heap: false,
        },
        (None, None) => ResolvedDescriptorHeapSret {
            this: arg1,
            result: std::ptr::null_mut(),
            entry: None,
            result_refused_heap: false,
        },
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn heap_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_DESCRIPTOR_HEAP_DESC {
    let call = resolve_descriptor_heap_sret(arg1, arg2);
    let Some(entry) = call.entry else {
        crate::trace::trace_heap_get_desc(call.this, None);
        return std::ptr::null_mut();
    };
    if call.result_refused_heap
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_DESCRIPTOR_HEAP_DESC>() != 0
    {
        crate::trace::trace_heap_get_desc(call.this, None);
        return std::ptr::null_mut();
    }
    let desc = entry.desc;
    let result = call.result.cast::<D3D12_DESCRIPTOR_HEAP_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live
    // descriptor heap pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, desc) };
    crate::trace::trace_heap_get_desc(call.this, Some(desc));
    result
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn heap_get_cpu_handle(this: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let Some((_heap_id, entry)) = lookup_live_heap(this) else {
        crate::trace::trace_heap_get_cpu_handle(this, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 });
        return D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 };
    };
    let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: entry.cpu_base(),
    };
    crate::trace::trace_heap_get_cpu_handle(this, Some(entry.desc), handle);
    handle
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn heap_get_gpu_handle(this: *mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let Some((heap_id, entry)) = lookup_live_heap(this) else {
        crate::trace::trace_heap_get_gpu_handle(this, None, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 });
        return D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 };
    };
    let desc = entry.desc;
    let shader_visible = desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    let shader_heap = desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    let handle = if shader_visible && shader_heap {
        encode_gpu_handle(heap_id, 0)
    } else {
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }
    };
    crate::trace::trace_heap_get_gpu_handle(this, Some(desc), handle);
    handle
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

/// Process-wide registry of live `ID3D12Heap` COM object pointers.
///
/// Stores only integer addresses; pointers are never dereferenced while the lock is held.
static ACTIVE_MEMORY_HEAPS: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_memory_heaps() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_MEMORY_HEAPS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_memory_heap(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_memory_heaps()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
}

fn unregister_memory_heap(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_memory_heaps()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// Return `true` if `this` currently refers to a live registered `ID3D12Heap`.
#[must_use]
pub fn is_active_memory_heap(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_memory_heaps()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

/// `ID3D12Heap` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12HeapVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName`.
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12Heap::GetDesc` (dual-convention sret).
    ///
    /// Accepts both `(this, result)` (MSVC member order) and `(result, this)` (guest sret-first
    /// order) on live heaps, resolving roles by live-heap registry membership.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_HEAP_DESC
    ),
}

/// Inner state of `ID3D12Heap`.
pub struct MemoryHeapState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Gantry heap ID.
    pub heap_id: HeapId,
    /// D3D12 heap description.
    pub desc: D3D12_HEAP_DESC,
    /// Resolved Gantry memory class.
    pub memory_class: MemoryClass,
    /// Registered COM object pointer cleared from `ACTIVE_MEMORY_HEAPS` on drop.
    com_this: AtomicUsize,
}

impl Drop for MemoryHeapState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_memory_heap(this as *mut c_void);
        }
        self.host.destroy_heap(self.heap_id);
    }
}

impl ComImpl for MemoryHeapState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12HEAP,
    ];
}

/// `ID3D12Heap` COM object type.
pub type ID3D12Heap = ComObject<ID3D12HeapVtbl, MemoryHeapState>;

static MEMORY_HEAP_VTBL: ID3D12HeapVtbl = ID3D12HeapVtbl {
    unknown: unknown_vtbl::<ID3D12HeapVtbl, MemoryHeapState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_desc: memory_heap_get_desc,
};

/// Construct a new `ID3D12Heap` COM object.
pub fn new_memory_heap(
    host: Arc<dyn HostGpu>,
    heap_id: HeapId,
    desc: D3D12_HEAP_DESC,
    memory_class: MemoryClass,
) -> ComPtr<ID3D12Heap> {
    let ptr = ComObject::new(
        &MEMORY_HEAP_VTBL,
        MemoryHeapState {
            host,
            heap_id,
            desc,
            memory_class,
            com_this: AtomicUsize::new(0),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_memory_heap(this);
    ptr
}

#[derive(Clone, Copy, Debug)]
struct ResolvedMemoryHeapSret {
    this: *mut c_void,
    result: *mut c_void,
    this_is_heap: bool,
    result_refused_heap: bool,
}

fn resolve_memory_heap_sret(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedMemoryHeapSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_is_heap, a2_is_heap) = {
        let guard = active_memory_heaps()
            .read()
            .unwrap_or_else(|p| p.into_inner());
        (
            a1 != 0 && guard.contains(&a1),
            a2 != 0 && guard.contains(&a2),
        )
    };
    if a1_is_heap {
        if a2_is_heap {
            ResolvedMemoryHeapSret {
                this: arg1,
                result: std::ptr::null_mut(),
                this_is_heap: true,
                result_refused_heap: true,
            }
        } else {
            ResolvedMemoryHeapSret {
                this: arg1,
                result: arg2,
                this_is_heap: true,
                result_refused_heap: false,
            }
        }
    } else if a2_is_heap {
        ResolvedMemoryHeapSret {
            this: arg2,
            result: arg1,
            this_is_heap: true,
            result_refused_heap: false,
        }
    } else {
        ResolvedMemoryHeapSret {
            this: arg2,
            result: arg1,
            this_is_heap: false,
            result_refused_heap: false,
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn memory_heap_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_HEAP_DESC {
    let call = resolve_memory_heap_sret(arg1, arg2);
    if !call.this_is_heap
        || call.result_refused_heap
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_HEAP_DESC>() != 0
    {
        return std::ptr::null_mut();
    }
    // SAFETY: `this_is_heap` was confirmed by live-heap registry membership above.
    let Some(obj) = (unsafe { ID3D12Heap::from_raw(call.this) }) else {
        return std::ptr::null_mut();
    };
    let result = call.result.cast::<D3D12_HEAP_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live heap
    // pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, obj.state.desc) };
    result
}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_entry(count: u32) -> Arc<HeapEntry> {
        let (storage, slots) = try_alloc_descriptor_heap_storage(count).expect("storage");
        Arc::new(HeapEntry {
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: count,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: None,
            slots: RwLock::new(slots),
            uav_subresources: RwLock::new(HashMap::new()),
            last_synced: Mutex::new(Vec::new()),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            com_ptr: AtomicUsize::new(0),
        })
    }

    fn placed_entry(count: u32, address: usize) -> Arc<HeapEntry> {
        let slots = try_alloc_descriptor_heap_mirror(count).expect("mirror");
        Arc::new(HeapEntry {
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: count,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: None,
            slots: RwLock::new(slots),
            uav_subresources: RwLock::new(HashMap::new()),
            last_synced: Mutex::new(Vec::new()),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                address,
                byte_len: count as usize * DESCRIPTOR_HANDLE_INCREMENT,
            }),
            com_ptr: AtomicUsize::new(0),
        })
    }

    #[test]
    fn registry_insert_rejects_zero_and_exhaustion_and_resolves_pointer_values() {
        let registry = DescriptorRegistry::new();
        let entry = test_entry(2);
        let id = registry.insert(Arc::clone(&entry)).expect("fresh id");
        assert_eq!(id, 1);
        let base = entry.cpu_base();
        assert_eq!(base % DESCRIPTOR_HANDLE_INCREMENT, 0);
        let resolved = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
            .expect("base resolves");
        assert_eq!(resolved.heap_id, id);
        assert_eq!(resolved.slot, 0);
        let last = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base + DESCRIPTOR_HANDLE_INCREMENT,
            })
            .expect("last slot resolves");
        assert_eq!(last.slot, 1);
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: base + 2 * DESCRIPTOR_HANDLE_INCREMENT,
                })
                .is_none()
        );
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + 1 })
                .is_none()
        );

        let exhausted = DescriptorRegistry::new();
        exhausted.next_id.store(u32::MAX, Ordering::Relaxed);
        assert!(exhausted.insert(Arc::clone(&entry)).is_none());
        exhausted.next_id.store(0, Ordering::Relaxed);
        assert!(exhausted.insert(Arc::clone(&entry)).is_none());

        registry.remove(id);
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
                .is_none()
        );
    }

    #[test]
    fn storage_allocation_rejects_over_cap_counts_before_allocating() {
        for count in [MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1, u32::MAX] {
            assert!(matches!(
                try_alloc_descriptor_heap_storage(count),
                Err(hr) if hr == E_OUTOFMEMORY
            ));
        }
    }

    #[test]
    fn storage_cleanup_helper_releases_host_heap_only_on_failure() {
        let host_id = DescriptorHeapId::new(7, 1);
        let mut released = Vec::new();
        let result = try_alloc_descriptor_heap_storage_or_release(
            4,
            Some(host_id),
            |_| Err(E_OUTOFMEMORY),
            |id| released.push(id),
        );
        assert!(matches!(result, Err(hr) if hr == E_OUTOFMEMORY));
        assert_eq!(released, vec![host_id]);

        let mut released = 0usize;
        let result = try_alloc_descriptor_heap_storage_or_release(
            4,
            None,
            |_| Err(E_INVALIDARG),
            |_| released += 1,
        );
        assert!(matches!(result, Err(hr) if hr == E_INVALIDARG));
        assert_eq!(released, 0);

        let mut released = 0usize;
        let (storage, slots) = try_alloc_descriptor_heap_storage_or_release(
            3,
            Some(host_id),
            try_alloc_descriptor_heap_storage,
            |_| released += 1,
        )
        .expect("small allocation succeeds");
        assert_eq!(storage.len(), 3);
        assert_eq!(slots.len(), 3);
        assert_eq!(released, 0);
    }

    #[test]
    fn cap_storage_and_mirror_arithmetic_matches_documentation() {
        let cap = MAX_DESCRIPTOR_HEAP_DESCRIPTORS as usize;
        assert_eq!(
            size_of::<CpuDescriptorSlotStorage>(),
            DESCRIPTOR_HANDLE_INCREMENT
        );
        assert_eq!(
            cap * size_of::<CpuDescriptorSlotStorage>(),
            64 * 1024 * 1024
        );
        let mirror_bytes = cap * size_of::<CpuDescriptorSlot>();
        let combined = cap * (DESCRIPTOR_HANDLE_INCREMENT + size_of::<CpuDescriptorSlot>());
        assert_eq!(combined, 64 * 1024 * 1024 + mirror_bytes);
        assert!(combined > 64 * 1024 * 1024);
        assert!(combined < 1024 * 1024 * 1024);
        // Placed backing allocates only the mirror locally.
        assert_eq!(
            try_alloc_descriptor_heap_mirror(8).expect("mirror").len()
                * size_of::<CpuDescriptorSlot>(),
            8 * size_of::<CpuDescriptorSlot>()
        );
    }

    #[test]
    fn registry_pointer_value_alias_on_reused_address_is_deterministic() {
        let registry = DescriptorRegistry::new();
        let entry = test_entry(2);
        let first_id = registry.insert(Arc::clone(&entry)).expect("first heap id");
        let base = entry.cpu_base();
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base + DESCRIPTOR_HANDLE_INCREMENT,
        };
        let resolved = registry
            .resolve_cpu_handle(handle)
            .expect("live handle resolves");
        assert_eq!((resolved.heap_id, resolved.slot), (first_id, 1));
        registry.remove(first_id);
        assert!(registry.resolve_cpu_handle(handle).is_none());
        let second_id = registry.insert(Arc::clone(&entry)).expect("second heap id");
        assert_ne!(first_id, second_id);
        let aliased = registry
            .resolve_cpu_handle(handle)
            .expect("reused backing address aliases the new live heap");
        assert_eq!(aliased.heap_id, second_id);
        assert_eq!(aliased.slot, 1);
        assert!(Arc::ptr_eq(&aliased.entry, &entry));
        registry.remove(second_id);
        assert!(registry.resolve_cpu_handle(handle).is_none());
    }

    #[test]
    fn registry_recovers_from_poisoned_lock() {
        let registry = DescriptorRegistry::new();
        let entry = test_entry(1);
        let result = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = registry.heaps.write().unwrap();
                    panic!("poison registry lock intentionally");
                })
                .join()
        });
        assert!(result.is_err());
        assert!(registry.heaps.is_poisoned());
        let id = registry
            .insert(Arc::clone(&entry))
            .expect("insert recovers");
        assert_eq!(id, 1);
        let base = entry.cpu_base();
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
                .is_some()
        );
        registry.remove(id);
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
                .is_none()
        );
    }

    #[test]
    fn live_heap_registry_recovers_from_poisoned_lock() {
        let entry = test_entry(1);
        register_live_heap(0x2000, 1, Arc::clone(&entry));
        let result = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = live_heap_objects().write().unwrap();
                    panic!("poison live heap registry lock intentionally");
                })
                .join()
        });
        assert!(result.is_err());
        assert!(live_heap_objects().is_poisoned());
        let (heap_id, got) =
            lookup_live_heap(0x2000usize as *const c_void).expect("lookup recovers");
        assert_eq!(heap_id, 1);
        assert_eq!(got.cpu_base(), entry.cpu_base());
        assert!(is_live_heap(0x2000usize as *const c_void));
        unregister_live_heap(0x2000);
        assert!(!is_live_heap(0x2000usize as *const c_void));
    }

    #[test]
    fn placed_backing_uses_guest_address_and_only_a_local_mirror() {
        let registry = DescriptorRegistry::new();
        let address = 0x2000_0400usize;
        let entry = placed_entry(4, address);
        assert!(entry.is_placed());
        assert_eq!(entry.cpu_base(), address);
        assert_eq!(
            entry.cpu_range(),
            Some((address, 4 * DESCRIPTOR_HANDLE_INCREMENT))
        );
        {
            let slots = entry.slots.read().unwrap();
            assert_eq!(slots.len(), 4);
            assert!(
                slots
                    .iter()
                    .all(|slot| matches!(slot, CpuDescriptorSlot::Empty))
            );
        }
        let id = registry.try_insert(Arc::clone(&entry)).expect("placed id");
        let base = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: address })
            .expect("placed base resolves");
        assert_eq!((base.heap_id, base.slot), (id, 0));
        assert!(Arc::ptr_eq(&base.entry, &entry));
        let last = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: address + 3 * DESCRIPTOR_HANDLE_INCREMENT,
            })
            .expect("placed last resolves");
        assert_eq!((last.heap_id, last.slot), (id, 3));
        for ptr in [
            0,
            address + 1,
            address + 4 * DESCRIPTOR_HANDLE_INCREMENT,
            address + 4 * DESCRIPTOR_HANDLE_INCREMENT + 32,
            address - DESCRIPTOR_HANDLE_INCREMENT,
            0x9999_0000,
        ] {
            assert!(
                registry
                    .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
                    .is_none(),
                "ptr={ptr:#x} must not resolve"
            );
        }
        registry.remove(id);
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: address })
                .is_none()
        );

        let owned = test_entry(4);
        assert!(!owned.is_placed());
        assert_eq!(owned.cpu_base() % DESCRIPTOR_HANDLE_INCREMENT, 0);
        assert_eq!(
            owned.cpu_range(),
            Some((owned.cpu_base(), 4 * DESCRIPTOR_HANDLE_INCREMENT))
        );
    }

    #[test]
    fn mirror_allocation_rejects_over_cap_counts_before_allocating() {
        for count in [MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1, u32::MAX] {
            assert!(matches!(
                try_alloc_descriptor_heap_mirror(count),
                Err(hr) if hr == E_OUTOFMEMORY
            ));
        }
        assert_eq!(
            try_alloc_descriptor_heap_mirror(2)
                .expect("small mirror")
                .len(),
            2
        );
    }

    #[test]
    fn generic_backing_cleanup_helper_releases_host_heap_only_on_failure() {
        let host_id = DescriptorHeapId::new(9, 1);
        let mut released = Vec::new();
        let result: Result<(HeapCpuBacking, Vec<CpuDescriptorSlot>), HRESULT> =
            try_alloc_descriptor_heap_backing_or_release(
                Some(host_id),
                || {
                    let mirror = try_alloc_descriptor_heap_mirror(3)?;
                    Ok((
                        HeapCpuBacking::Placed(PlacementBacking {
                            address: 0x4000_0000,
                            byte_len: 3 * DESCRIPTOR_HANDLE_INCREMENT,
                        }),
                        mirror,
                    ))
                },
                |id| released.push(id),
            );
        let (backing, mirror) = result.expect("placed allocation succeeds");
        assert!(matches!(backing, HeapCpuBacking::Placed(_)));
        assert_eq!(mirror.len(), 3);
        assert!(released.is_empty());

        let mut released = Vec::new();
        let result: Result<Vec<CpuDescriptorSlot>, HRESULT> =
            try_alloc_descriptor_heap_backing_or_release(
                Some(host_id),
                || Err(E_OUTOFMEMORY),
                |id| released.push(id),
            );
        assert!(matches!(result, Err(hr) if hr == E_OUTOFMEMORY));
        assert_eq!(released, vec![host_id]);

        let mut released = 0usize;
        let result: Result<Vec<CpuDescriptorSlot>, HRESULT> =
            try_alloc_descriptor_heap_backing_or_release(
                None,
                || Err(E_INVALIDARG),
                |_| released += 1,
            );
        assert!(matches!(result, Err(hr) if hr == E_INVALIDARG));
        assert_eq!(released, 0);

        // A real placed mirror cap rejection flows through the same single host-heap cleanup.
        let mut released = Vec::new();
        let result: Result<(HeapCpuBacking, Vec<CpuDescriptorSlot>), HRESULT> =
            try_alloc_descriptor_heap_backing_or_release(
                Some(host_id),
                || {
                    let mirror =
                        try_alloc_descriptor_heap_mirror(MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1)?;
                    Ok((
                        HeapCpuBacking::Placed(PlacementBacking {
                            address: 0x4000_0000,
                            byte_len: 32,
                        }),
                        mirror,
                    ))
                },
                |id| released.push(id),
            );
        assert!(matches!(result, Err(hr) if hr == E_OUTOFMEMORY));
        assert_eq!(released, vec![host_id]);
    }

    #[test]
    fn registry_rejects_duplicate_partial_and_owned_overlaps_and_allows_adjacent() {
        let registry = DescriptorRegistry::new();
        let base = 0x2000_0400usize;
        let first = placed_entry(4, base); // [base, base + 128)
        let first_id = registry.try_insert(Arc::clone(&first)).expect("first");
        assert_eq!(first_id, 1);
        assert!(!registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        assert!(!registry.cpu_range_available(base + 32, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        assert!(!registry.cpu_range_available(base - 32, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        assert!(!registry.cpu_range_available(0, 32));
        assert!(!registry.cpu_range_available(base, 0));
        assert!(!registry.cpu_range_available(usize::MAX, 2));

        for overlapping in [
            placed_entry(4, base),
            placed_entry(4, base + 32),
            placed_entry(4, base - 32),
            placed_entry(2, base + 64),
            placed_entry(1, base),
            placed_entry(8, base - 64),
        ] {
            assert_eq!(
                registry.try_insert(overlapping).err(),
                Some(RegistryInsertError::RangeConflict)
            );
        }
        // Conflict rejections did not consume IDs.
        assert!(registry.cpu_range_available(base - 64, 64));
        assert!(registry.cpu_range_available(base + 128, 64));
        let lower = placed_entry(2, base - 64); // adjacent below
        let upper = placed_entry(2, base + 128); // adjacent above
        assert_eq!(registry.try_insert(lower).expect("lower adjacent"), 2);
        assert_eq!(registry.try_insert(upper).expect("upper adjacent"), 3);

        // Overlap with a live host-owned heap's boxed storage is rejected too.
        let owned_registry = DescriptorRegistry::new();
        let owned = test_entry(4);
        let owned_base = owned.cpu_base();
        let owned_id = owned_registry
            .try_insert(Arc::clone(&owned))
            .expect("owned");
        assert!(!owned_registry.cpu_range_available(owned_base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        assert_eq!(
            owned_registry.try_insert(placed_entry(4, owned_base)).err(),
            Some(RegistryInsertError::RangeConflict)
        );
        assert_eq!(
            owned_registry
                .try_insert(placed_entry(2, owned_base + 32))
                .err(),
            Some(RegistryInsertError::RangeConflict)
        );
        owned_registry.remove(owned_id);

        // Removal unregisters the range; reusing it succeeds with a new ID.
        registry.remove(first_id);
        assert!(registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        let reused_id = registry
            .try_insert(placed_entry(4, base))
            .expect("reused range");
        assert_ne!(reused_id, first_id);
        assert_eq!(registry.get(reused_id).unwrap().cpu_base(), base);
    }

    #[test]
    fn malformed_backing_ranges_fail_closed() {
        let make = |address: usize, byte_len: usize| {
            Arc::new(HeapEntry {
                desc: D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 4,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                host_heap: None,
                slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
                uav_subresources: RwLock::new(HashMap::new()),
                last_synced: Mutex::new(Vec::new()),
                cpu_backing: HeapCpuBacking::Placed(PlacementBacking { address, byte_len }),
                com_ptr: AtomicUsize::new(0),
            })
        };
        let registry = DescriptorRegistry::new();
        for (address, byte_len) in [
            (0usize, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (0x2000_0000 + 16, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (0x2000_0000, 0),
            (0x2000_0000, 3 * DESCRIPTOR_HANDLE_INCREMENT),
            (0x2000_0000, 5 * DESCRIPTOR_HANDLE_INCREMENT),
            (usize::MAX - 31, 4 * DESCRIPTOR_HANDLE_INCREMENT),
        ] {
            let entry = make(address, byte_len);
            assert!(entry.cpu_range().is_none(), "{address:#x}/{byte_len}");
            assert_eq!(
                registry.try_insert(Arc::clone(&entry)).err(),
                Some(RegistryInsertError::RangeConflict)
            );
            assert!(
                registry
                    .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: address })
                    .is_none()
            );
            if address == 0 || byte_len == 0 || address.checked_add(byte_len).is_none() {
                assert!(!registry.cpu_range_available(address, byte_len));
            }
            assert!(registry.get(1).is_none());
        }
    }

    #[test]
    fn placed_registry_range_checks_recover_from_poisoned_lock() {
        let registry = DescriptorRegistry::new();
        let result = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = registry.heaps.write().unwrap();
                    panic!("poison registry lock intentionally");
                })
                .join()
        });
        assert!(result.is_err());
        assert!(registry.heaps.is_poisoned());
        let base = 0x2800_0000usize;
        assert!(registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        let id = registry
            .try_insert(placed_entry(4, base))
            .expect("placed insert recovers");
        assert!(!registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        assert_eq!(
            registry.try_insert(placed_entry(4, base)).err(),
            Some(RegistryInsertError::RangeConflict)
        );
        let resolved = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base + 2 * DESCRIPTOR_HANDLE_INCREMENT,
            })
            .expect("resolve recovers");
        assert_eq!((resolved.heap_id, resolved.slot), (id, 2));
        registry.remove(id);
        assert!(registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
                .is_none()
        );
    }

    #[test]
    fn try_insert_reports_id_exhaustion_and_range_conflict_precedence() {
        let registry = DescriptorRegistry::new();
        let entry = placed_entry(2, 0x3000_0000);
        registry.set_next_id_for_test(u32::MAX);
        assert_eq!(
            registry.try_insert(Arc::clone(&entry)).err(),
            Some(RegistryInsertError::IdExhausted)
        );
        registry.set_next_id_for_test(0);
        assert_eq!(
            registry.try_insert(Arc::clone(&entry)).err(),
            Some(RegistryInsertError::IdExhausted)
        );
        registry.set_next_id_for_test(1);
        let first_id = registry.try_insert(Arc::clone(&entry)).expect("first");
        registry.set_next_id_for_test(u32::MAX);
        assert_eq!(
            registry.try_insert(placed_entry(2, 0x3000_0000)).err(),
            Some(RegistryInsertError::RangeConflict)
        );
        registry.remove(first_id);
    }

    #[test]
    fn placed_address_reuse_alias_is_deterministic() {
        let registry = DescriptorRegistry::new();
        let base = 0x7000_0400usize;
        let first = placed_entry(2, base);
        let first_id = registry.try_insert(Arc::clone(&first)).expect("first");
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base + DESCRIPTOR_HANDLE_INCREMENT,
        };
        let resolved = registry.resolve_cpu_handle(handle).expect("live handle");
        assert_eq!((resolved.heap_id, resolved.slot), (first_id, 1));
        assert!(Arc::ptr_eq(&resolved.entry, &first));
        registry.remove(first_id);
        assert!(registry.resolve_cpu_handle(handle).is_none());
        let second = placed_entry(2, base);
        let second_id = registry.try_insert(Arc::clone(&second)).expect("second");
        assert_ne!(first_id, second_id);
        let aliased = registry
            .resolve_cpu_handle(handle)
            .expect("reused placement address aliases the new live heap");
        assert_eq!((aliased.heap_id, aliased.slot), (second_id, 1));
        assert!(Arc::ptr_eq(&aliased.entry, &second));
        registry.remove(second_id);
        assert!(registry.resolve_cpu_handle(handle).is_none());
    }

    #[test]
    fn concurrent_duplicate_placement_inserts_are_atomically_unique() {
        let registry = Arc::new(DescriptorRegistry::new());
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let registry = Arc::clone(&registry);
                    let barrier = Arc::clone(&barrier);
                    scope.spawn(move || {
                        let entry = placed_entry(2, 0x5000_0000);
                        barrier.wait();
                        registry.try_insert(entry)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("thread completed"))
                .collect::<Vec<_>>()
        });
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert!(
            results
                .iter()
                .all(|result| matches!(result, Ok(_) | Err(RegistryInsertError::RangeConflict)))
        );
        let resolved = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: 0x5000_0000 + DESCRIPTOR_HANDLE_INCREMENT,
            })
            .expect("winning placed range resolves");
        assert_eq!(resolved.slot, 1);
        assert!(registry.get(resolved.heap_id).is_some());
    }

    #[test]
    fn xbox_desc_token_roundtrip_dedup_and_corruption_rejected() {
        let valid = encode_xbox_desc_token(7, 3);
        assert_eq!(valid[0], XBOX_DESC_TOKEN_MAGIC);
        assert_eq!(valid[3], 0);
        assert_eq!(
            decode_xbox_desc_token(valid),
            Some((7, 3, 7u64 | (3u64 << 32)))
        );

        // Wrong magic, zero w1/id/gen, non-zero reserved word, and corrupted checksum all reject.
        assert_eq!(decode_xbox_desc_token([0, valid[1], valid[2], 0]), None);
        assert_eq!(
            decode_xbox_desc_token([XBOX_DESC_TOKEN_MAGIC, 0, valid[2], 0]),
            None
        );
        assert_eq!(decode_xbox_desc_token(encode_xbox_desc_token(0, 1)), None);
        assert_eq!(decode_xbox_desc_token(encode_xbox_desc_token(1, 0)), None);
        assert_eq!(
            decode_xbox_desc_token([valid[0], valid[1], valid[2], 1]),
            None
        );
        assert_eq!(
            decode_xbox_desc_token([valid[0], valid[1], valid[2] ^ 1, 0]),
            None
        );

        let reg_a = DescriptorRegistry::new();
        let reg_b = DescriptorRegistry::new();
        let cbv1 = Descriptor::Buffer(BufferView::raw(0x1000, 256));
        let cbv2 = Descriptor::Buffer(BufferView::raw(0x2000, 512));
        let uav_a = Some(UavTextureSubresource {
            base_mip: 1,
            base_layer: 2,
            layer_count: 3,
        });

        let t1 = reg_a
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv1, None)
            .expect("t1");
        let t1_dup = reg_a
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv1, None)
            .expect("t1_dup");
        assert_eq!(t1, t1_dup);

        let t2 = reg_a
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv2, None)
            .expect("t2");
        assert_ne!(t1, t2);

        let t3 = reg_a
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv1, uav_a)
            .expect("t3");
        assert_ne!(t1, t3);

        // Old token stays immutable and wrong heap type / cross-registry generation reject.
        let (id1, gen1, _) = decode_xbox_desc_token(t1).expect("decode t1");
        {
            let tbl_a = reg_a.tokens.read().unwrap();
            assert_eq!(
                tbl_a
                    .resolve(id1, gen1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    .map(|r| r.desc),
                Some(cbv1)
            );
            assert!(
                tbl_a
                    .resolve(id1, gen1, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
                    .is_none()
            );
        }
        {
            let tbl_b = reg_b.tokens.read().unwrap();
            assert!(
                tbl_b
                    .resolve(id1, gen1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    .is_none()
            );
        }
    }

    #[test]
    fn scrub_texture_views_serializes_with_sync_heap_range_owned_and_placed() {
        use gantry_host_api::command::{
            Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
            DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
            RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
        };
        use gantry_host_api::descriptor::{DescriptorCopy, DescriptorHeapDesc};
        use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc,
        };
        use gantry_host_api::resource::{
            BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureUsage, TextureViewDesc,
        };
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };
        use gantry_host_api::{
            BufferId, CommandListId, ComputePipelineId, FenceId, GpuResult, GraphicsPipelineId,
            RootSignatureId, SwapchainId,
        };
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        use std::time::Duration;

        struct GateWriteHost {
            inner: MockHost,
            pause_on_view: Mutex<Option<TextureViewId>>,
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release_rx: Mutex<Option<mpsc::Receiver<()>>>,
            writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
        }

        impl GateWriteHost {
            fn new() -> Self {
                Self {
                    inner: MockHost::new(),
                    pause_on_view: Mutex::new(None),
                    entered_tx: Mutex::new(None),
                    release_rx: Mutex::new(None),
                    writes: Mutex::new(Vec::new()),
                }
            }
        }

        impl HostGpu for GateWriteHost {
            fn adapter_info(&self) -> &AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &Features {
                self.inner.features()
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, buffer: BufferId) {
                self.inner.destroy_buffer(buffer);
            }
            fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(buffer)
            }
            fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
                self.inner.buffer_address(buffer)
            }
            fn map_buffer(
                &self,
                buffer: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<MappedRange<'_>> {
                self.inner.map_buffer(buffer, offset, size)
            }
            fn unmap_buffer(&self, range: MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.inner.destroy_texture(texture);
            }
            fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
                self.inner.texture_desc(texture)
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(heap);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                first_slot: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                let should_pause = self.pause_on_view.lock().unwrap().is_some_and(|v| {
                    descriptors
                        .iter()
                        .any(|d| matches!(*d, Descriptor::Texture(id) if id == v))
                });
                if should_pause {
                    let _ = self.pause_on_view.lock().unwrap().take();
                    if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.release_rx.lock().unwrap().take() {
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                }
                self.writes
                    .lock()
                    .unwrap()
                    .push((heap, first_slot, descriptors.to_vec()));
                self.inner.write_descriptors(heap, first_slot, descriptors)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, signature: RootSignatureId) {
                self.inner.destroy_root_signature(signature);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(pipeline);
            }
            fn create_compute_pipeline(
                &self,
                desc: &ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
                self.inner.destroy_compute_pipeline(pipeline);
            }
            fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, list: CommandListId) {
                self.inner.destroy_command_list(list);
            }
            fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.begin_command_list(list)
            }
            fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.end_command_list(list)
            }
            fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.reset_command_list(list)
            }
            fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(list, barriers)
            }
            fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
                self.inner.copy_buffer(list, copy)
            }
            fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
                self.inner.copy_texture(list, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                list: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer_to_texture(list, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                list: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture_to_buffer(list, copy)
            }
            fn clear_render_target(
                &self,
                list: CommandListId,
                view: TextureViewId,
                color: [f32; 4],
            ) -> GpuResult<()> {
                self.inner.clear_render_target(list, view, color)
            }
            fn clear_depth_stencil(
                &self,
                list: CommandListId,
                view: TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> GpuResult<()> {
                self.inner.clear_depth_stencil(list, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                list: CommandListId,
                desc: &RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(list, desc)
            }
            fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(list)
            }
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissors)
            }
            fn bind_graphics_pipeline(
                &self,
                list: CommandListId,
                pipeline: GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(list, pipeline)
            }
            fn bind_compute_pipeline(
                &self,
                list: CommandListId,
                pipeline: ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(list, pipeline)
            }
            fn set_root_constants(
                &self,
                list: CommandListId,
                rc: RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(list, rc)
            }
            fn set_root_descriptor(
                &self,
                list: CommandListId,
                rd: RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(list, rd)
            }
            fn set_descriptor_table(
                &self,
                list: CommandListId,
                table: DescriptorTable<'_>,
            ) -> GpuResult<()> {
                self.inner.set_descriptor_table(list, table)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
                self.inner.set_index_buffer(list, view)
            }
            fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
                self.inner.draw(list, args)
            }
            fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
                self.inner.draw_indexed(list, args)
            }
            fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
                self.inner.dispatch(list, args)
            }
            fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(initial_value)
            }
            fn destroy_fence(&self, fence: FenceId) {
                self.inner.destroy_fence(fence);
            }
            fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(fence)
            }
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(fence, value, timeout_ns)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.inner.wait_idle()
            }
            fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, swapchain: SwapchainId) {
                self.inner.destroy_swapchain(swapchain);
            }
            fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
                self.inner.swapchain_info(swapchain)
            }
            fn acquire_next_image(
                &self,
                swapchain: SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<AcquiredImage> {
                self.inner.acquire_next_image(swapchain, timeout_ns)
            }
            fn present(
                &self,
                swapchain: SwapchainId,
                image: AcquiredImage,
            ) -> GpuResult<PresentResult> {
                self.inner.present(swapchain, image)
            }
            fn resize_swapchain(
                &self,
                swapchain: SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<SwapchainInfo> {
                self.inner.resize_swapchain(swapchain, width, height)
            }
        }

        let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
        let tex_desc = TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        );

        for is_placed in [false, true] {
            let host = Arc::new(GateWriteHost::new());
            let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
            let registry = Arc::new(DescriptorRegistry::new());
            let tex = host.create_texture(&tex_desc).unwrap();
            let view = host
                .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
                .unwrap();
            let token_words = registry
                .intern_xbox_token(
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    Descriptor::Texture(view),
                    None,
                )
                .expect("token");

            #[repr(C, align(32))]
            struct AlignedTokens([u64; 16]);

            let placed_buf = if is_placed {
                let mut mem = Box::new(AlignedTokens([0u64; 16]));
                mem.0[0] = token_words[0];
                mem.0[1] = token_words[1];
                mem.0[2] = token_words[2];
                mem.0[3] = token_words[3];
                let addr = mem.0.as_ptr() as usize;
                let byte_len = std::mem::size_of::<AlignedTokens>();
                registry.set_memory_hooks(
                    Some(Arc::new(move |query_addr| {
                        (query_addr >= addr && query_addr < addr + byte_len).then_some(
                            crate::exports::GuestVirtualAllocation {
                                allocation_base: addr,
                                allocation_size: byte_len,
                                region_base: addr,
                                region_size: byte_len,
                                committed: true,
                                protection: 0x04,
                                is_physical: false,
                            },
                        )
                    })),
                    None,
                );
                Some((mem, addr, byte_len))
            } else {
                None
            };

            let host_heap = host
                .create_descriptor_heap(&DescriptorHeapDesc {
                    kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                    count: 4,
                    shader_visible: true,
                })
                .unwrap();
            let entry = if let Some((_, addr, byte_len)) = placed_buf.as_ref() {
                Arc::new(HeapEntry {
                    desc: D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        num_descriptors: 4,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        node_mask: 0,
                    },
                    host_heap: Some(Arc::new(
                        crate::host_handle::OwnedDescriptorHeap::new_detached(
                            Arc::clone(&host_dyn),
                            host_heap,
                        ),
                    )),
                    slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
                    uav_subresources: RwLock::new(HashMap::new()),
                    last_synced: Mutex::new(vec![0u64; 4]),
                    cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                        address: *addr,
                        byte_len: *byte_len,
                    }),
                    com_ptr: AtomicUsize::new(0),
                })
            } else {
                let (storage, slots) = try_alloc_descriptor_heap_storage(4).unwrap();
                storage.first().unwrap().write_words(token_words);
                Arc::new(HeapEntry {
                    desc: D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        num_descriptors: 4,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        node_mask: 0,
                    },
                    host_heap: Some(Arc::new(
                        crate::host_handle::OwnedDescriptorHeap::new_detached(
                            Arc::clone(&host_dyn),
                            host_heap,
                        ),
                    )),
                    slots: RwLock::new(slots),
                    uav_subresources: RwLock::new(HashMap::new()),
                    last_synced: Mutex::new(vec![0u64; 4]),
                    cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
                    com_ptr: AtomicUsize::new(0),
                })
            };
            registry.insert(Arc::clone(&entry)).expect("insert");

            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            *host.pause_on_view.lock().unwrap() = Some(view);
            *host.entered_tx.lock().unwrap() = Some(entered_tx);
            *host.release_rx.lock().unwrap() = Some(release_rx);

            let reg_sync = Arc::clone(&registry);
            let host_sync = Arc::clone(&host_dyn);
            let entry_sync = Arc::clone(&entry);
            let sync_thread = std::thread::spawn(move || {
                reg_sync.sync_heap_range(&*host_sync, &entry_sync, 0, 1, "test_sync");
            });

            entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("sync_heap_range entered write_descriptors");

            let scrub_done = Arc::new(AtomicBool::new(false));
            let scrub_done_bg = Arc::clone(&scrub_done);
            let reg_scrub = Arc::clone(&registry);
            let host_scrub = Arc::clone(&host_dyn);
            let dead = HashSet::from([view]);
            let scrub_thread = std::thread::spawn(move || {
                let n = reg_scrub.scrub_texture_views(&*host_scrub, &dead);
                scrub_done_bg.store(true, Ordering::Release);
                n
            });

            std::thread::sleep(Duration::from_millis(50));
            assert!(
                !scrub_done.load(Ordering::Acquire),
                "scrub_texture_views must block while sync_heap_range holds scrub_gate.read (placed={is_placed})"
            );

            release_tx.send(()).unwrap();
            sync_thread.join().unwrap();
            let scrubbed = scrub_thread.join().unwrap();
            assert_eq!(scrubbed, 1, "placed={is_placed}");
            assert_eq!(
                entry.slots.read().unwrap()[0],
                CpuDescriptorSlot::Shader(null_desc),
                "placed={is_placed}"
            );
            assert_eq!(
                entry.last_synced.lock().unwrap()[0],
                0,
                "placed={is_placed}"
            );

            // Last host write for slot 0 must be null_desc, never the dead view.
            let writes_before = host.writes.lock().unwrap().len();
            assert_eq!(
                host.writes.lock().unwrap().last().unwrap().2,
                vec![null_desc],
                "placed={is_placed}"
            );

            // Re-running sync_heap_range (even with the dead token still present in Placed RAM)
            // must never re-write the dead TextureViewId.
            registry.sync_heap_range(&*host_dyn, &entry, 0, 1, "test_resync");
            assert_eq!(host.writes.lock().unwrap().len(), writes_before);
            assert_eq!(
                entry.slots.read().unwrap()[0],
                CpuDescriptorSlot::Shader(null_desc),
                "placed={is_placed}"
            );
            drop(placed_buf);
        }
    }

    #[test]
    fn scrub_texture_views_covers_detached_cbv_srv_uav_heap_and_prunes_dead_weak() {
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc};

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let registry = DescriptorRegistry::new();
        let tex = host
            .create_texture(&TextureDesc::texture_2d(
                2,
                2,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .unwrap();

        let entry = new_test_heap_entry(&host, 4);
        let id = registry.insert(Arc::clone(&entry)).expect("insert");
        entry.slots.write().unwrap()[0] = CpuDescriptorSlot::Shader(Descriptor::Texture(view));
        registry.remove(id);
        assert!(registry.get(id).is_none());

        let dead = HashSet::from([view]);
        assert_eq!(registry.scrub_texture_views(&*host, &dead), 1);
        assert_eq!(
            entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
        );

        drop(entry);
        let replacement = new_test_heap_entry(&host, 4);
        let _ = registry.insert(replacement).expect("insert replacement");
        assert_eq!(registry.all_cbv_srv_uav_heaps.lock().unwrap().len(), 1);
    }
}
