//! `ID3D12DescriptorHeap` COM object and device CPU/GPU descriptor handle tables.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use gantry_host_api::descriptor::Descriptor;
use gantry_host_api::resource::{Format, MemoryClass};
use gantry_host_api::{DescriptorHeapId, HeapId, HostGpu, TextureId, TextureViewId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID, HRESULT,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE_CHILD, IID_ID3D12HEAP, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::placement::PlacementBacking;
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

/// One CPU-addressable 32-byte descriptor slot in a heap's backing storage.
///
/// Host code never reads or interprets these bytes. The storage exists so a public
/// `D3D12_CPU_DESCRIPTOR_HANDLE` value is a real, aligned, CPU-accessible address.
#[repr(C, align(32))]
pub(crate) struct CpuDescriptorSlotStorage {
    bytes: [u8; DESCRIPTOR_HANDLE_INCREMENT],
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
    storage.resize_with(count_usize, || CpuDescriptorSlotStorage {
        bytes: [0u8; DESCRIPTOR_HANDLE_INCREMENT],
    });
    let mirror = try_alloc_descriptor_heap_mirror(count)?;
    Ok((storage.into_boxed_slice(), mirror))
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

/// Mutually exclusive CPU backing for one descriptor heap entry.
pub(crate) enum HeapCpuBacking {
    /// Host-owned, zero-initialized 32-byte descriptor slots allocated by Nyxia.
    Owned(Box<[CpuDescriptorSlotStorage]>),
    /// Guest-owned placement address/range registered by value; never read/written/freed.
    Placed(PlacementBacking),
}

/// Subresource metadata recorded for a `TEXTURE2D` / `TEXTURE2DARRAY` UAV descriptor slot.
///
/// Stored in a sparse side table on [`HeapEntry`] so existing [`CpuDescriptorSlot::Shader`]
/// matches remain unchanged and non-UAV heaps incur zero extra slot allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Optional Gantry `HostGpu` descriptor heap (for `CBV_SRV_UAV` and `SAMPLER`).
    pub host_heap: Option<DescriptorHeapId>,
    /// CPU-side slot mirror (used for RTV/DSV and descriptor validation).
    pub slots: RwLock<Vec<CpuDescriptorSlot>>,
    /// Sparse per-slot subresource metadata for `TEXTURE2D` / `TEXTURE2DARRAY` UAV views.
    uav_subresources: RwLock<HashMap<u32, UavTextureSubresource>>,
    cpu_backing: HeapCpuBacking,
    com_ptr: AtomicUsize,
}

impl HeapEntry {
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
            cpu_backing: HeapCpuBacking::Owned(Box::new([])),
            com_ptr: AtomicUsize::new(0),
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

/// Device-owned registry mapping numeric heap IDs to [`HeapEntry`] records.
pub struct DescriptorRegistry {
    next_id: AtomicU32,
    heaps: RwLock<HashMap<u32, Arc<HeapEntry>>>,
}

impl Default for DescriptorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DescriptorRegistry {
    /// Create an empty descriptor registry (heap IDs start at `1`).
    pub fn new() -> Self {
        Self {
            next_id: AtomicU32::new(1),
            heaps: RwLock::new(HashMap::new()),
        }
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
        for view in views {
            self.host.destroy_texture_view(view);
        }
        if let Some(host_heap) = self.entry.host_heap {
            self.host.destroy_descriptor_heap(host_heap);
        }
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
pub(crate) fn new_descriptor_heap(
    host: Arc<dyn HostGpu>,
    registry: Arc<DescriptorRegistry>,
    desc: D3D12_DESCRIPTOR_HEAP_DESC,
    host_heap: Option<DescriptorHeapId>,
    cpu_backing: HeapCpuBacking,
    slots: Vec<CpuDescriptorSlot>,
) -> Result<ComPtr<ID3D12DescriptorHeap>, RegistryInsertError> {
    let entry = Arc::new(HeapEntry {
        desc,
        host_heap,
        slots: RwLock::new(slots),
        uav_subresources: RwLock::new(HashMap::new()),
        cpu_backing,
        com_ptr: AtomicUsize::new(0),
    });
    let heap_id = match registry.try_insert(Arc::clone(&entry)) {
        Ok(id) => id,
        Err(error) => {
            if let Some(host_heap) = host_heap {
                host.destroy_descriptor_heap(host_heap);
            }
            return Err(error);
        }
    };
    let heap = ComObject::new(
        &HEAP_VTBL,
        DescriptorHeapState {
            host,
            registry,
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
            cpu_backing: HeapCpuBacking::Owned(storage),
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
}
