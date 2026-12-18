//! `ID3D12DescriptorHeap` COM object and device CPU/GPU descriptor handle tables.

use std::collections::HashMap;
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
/// handle encoding limit. CPU slot storage is exactly 32 bytes per slot (64 MiB for the
/// 2,097,152-slot cap), and the CPU mirror adds `count * size_of::<CpuDescriptorSlot>()` bytes,
/// so the combined eager local backing is `count * (32 + size_of::<CpuDescriptorSlot>())` bytes
/// — above 64 MiB at the cap but bounded far below multi-GiB eager allocations for `u32` counts.
/// Counts above this cap fail closed with `E_OUTOFMEMORY` before host creation or storage
/// allocation.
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

/// Fallibly allocate CPU-addressable descriptor backing and its CPU-side mirror.
///
/// Both allocations use `try_reserve_exact`; capacity failure maps to `E_OUTOFMEMORY`.
pub(crate) fn try_alloc_descriptor_heap_storage(
    count: u32,
) -> Result<(Box<[CpuDescriptorSlotStorage]>, Vec<CpuDescriptorSlot>), HRESULT> {
    if count > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return Err(E_OUTOFMEMORY);
    }
    let count = count as usize;
    let mut storage = Vec::new();
    storage
        .try_reserve_exact(count)
        .map_err(|_| E_OUTOFMEMORY)?;
    storage.resize_with(count, || CpuDescriptorSlotStorage {
        bytes: [0u8; DESCRIPTOR_HANDLE_INCREMENT],
    });
    let mut mirror = Vec::new();
    mirror.try_reserve_exact(count).map_err(|_| E_OUTOFMEMORY)?;
    mirror.resize(count, CpuDescriptorSlot::Empty);
    Ok((storage.into_boxed_slice(), mirror))
}

/// Allocate local descriptor heap storage while cleaning up a created host heap on failure.
///
/// `allocate` performs the fallible local storage/mirror allocation. If it returns `Err(hr)`,
/// `release_host_heap` is called exactly once for a `Some(host_heap)` ID and never for `None`,
/// then `Err(hr)` is returned unchanged. On success the host heap is left live and no release
/// callback runs.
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
    match allocate(count) {
        Ok(allocated) => Ok(allocated),
        Err(hr) => {
            if let Some(id) = host_heap {
                release_host_heap(id);
            }
            Err(hr)
        }
    }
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
    },
    /// Shader-visible or staging CBV/SRV/UAV/Sampler descriptor.
    Shader(Descriptor),
}

/// Per-heap backing entry stored in [`DescriptorRegistry`].
pub struct HeapEntry {
    /// Heap description.
    pub desc: D3D12_DESCRIPTOR_HEAP_DESC,
    /// Optional Gantry `HostGpu` descriptor heap (for `CBV_SRV_UAV` and `SAMPLER`).
    pub host_heap: Option<DescriptorHeapId>,
    /// CPU-side slot mirror (used for RTV/DSV and descriptor validation).
    pub slots: RwLock<Vec<CpuDescriptorSlot>>,
    cpu_storage: Box<[CpuDescriptorSlotStorage]>,
    com_ptr: AtomicUsize,
}

impl HeapEntry {
    /// Address of the first CPU descriptor slot in this heap's backing storage.
    #[must_use]
    pub fn cpu_base(&self) -> usize {
        self.cpu_storage.as_ptr() as usize
    }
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

    /// Register a new heap and return its numeric ID.
    ///
    /// IDs are allocated without wraparound; a zero id is never issued and exhaustion
    /// returns `None`.
    pub fn insert(&self, entry: Arc<HeapEntry>) -> Option<u32> {
        let mut cur = self.next_id.load(Ordering::Relaxed);
        let id = loop {
            if cur == 0 || cur == u32::MAX {
                return None;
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
        self.heaps
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, entry);
        Some(id)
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
            let Some(offset) = ptr.checked_sub(entry.cpu_base()) else {
                continue;
            };
            if !offset.is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT) {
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
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName`.
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    /// `ID3D12DescriptorHeap::GetDesc`.
    pub get_desc: unsafe extern "win64" fn(*mut c_void) -> D3D12_DESCRIPTOR_HEAP_DESC,
    /// `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart`.
    pub get_cpu_handle: unsafe extern "win64" fn(*mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE,
    /// `ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart`.
    pub get_gpu_handle: unsafe extern "win64" fn(*mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE,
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

unsafe extern "win64" fn heap_add_ref(this: *mut c_void) -> u32 {
    if !is_live_heap(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the process-wide heap registry.
    unsafe { ComObject::<ID3D12DescriptorHeapVtbl, DescriptorHeapState>::add_ref(this) }
}

unsafe extern "win64" fn heap_release(this: *mut c_void) -> u32 {
    if !is_live_heap(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the process-wide heap registry.
    unsafe { ComObject::<ID3D12DescriptorHeapVtbl, DescriptorHeapState>::release(this) }
}

/// Create a new `ID3D12DescriptorHeap` COM object from prepared backing storage.
pub(crate) fn new_descriptor_heap(
    host: Arc<dyn HostGpu>,
    registry: Arc<DescriptorRegistry>,
    desc: D3D12_DESCRIPTOR_HEAP_DESC,
    host_heap: Option<DescriptorHeapId>,
    cpu_storage: Box<[CpuDescriptorSlotStorage]>,
    slots: Vec<CpuDescriptorSlot>,
) -> Option<ComPtr<ID3D12DescriptorHeap>> {
    let entry = Arc::new(HeapEntry {
        desc,
        host_heap,
        slots: RwLock::new(slots),
        cpu_storage,
        com_ptr: AtomicUsize::new(0),
    });
    let Some(heap_id) = registry.insert(Arc::clone(&entry)) else {
        if let Some(host_heap) = host_heap {
            host.destroy_descriptor_heap(host_heap);
        }
        return None;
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
    Some(heap)
}

unsafe extern "win64" fn heap_get_desc(this: *mut c_void) -> D3D12_DESCRIPTOR_HEAP_DESC {
    let Some((_heap_id, entry)) = lookup_live_heap(this) else {
        crate::trace::trace_heap_get_desc(this, None);
        return D3D12_DESCRIPTOR_HEAP_DESC::default();
    };
    let desc = entry.desc;
    crate::trace::trace_heap_get_desc(this, Some(desc));
    desc
}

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

unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}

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

/// `ID3D12Heap` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12HeapVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName`.
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    /// `ID3D12Heap::GetDesc`.
    pub get_desc: unsafe extern "win64" fn(*mut c_void) -> D3D12_HEAP_DESC,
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
}

impl Drop for MemoryHeapState {
    fn drop(&mut self) {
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
    ComObject::new(
        &MEMORY_HEAP_VTBL,
        MemoryHeapState {
            host,
            heap_id,
            desc,
            memory_class,
        },
    )
}

unsafe extern "win64" fn memory_heap_get_desc(this: *mut c_void) -> D3D12_HEAP_DESC {
    // SAFETY: Caller passes a valid `ID3D12Heap`.
    let Some(obj) = (unsafe { ID3D12Heap::from_raw(this) }) else {
        return D3D12_HEAP_DESC::default();
    };
    obj.state.desc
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
            cpu_storage: storage,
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
        let combined = cap * (DESCRIPTOR_HANDLE_INCREMENT + size_of::<CpuDescriptorSlot>());
        assert!(combined > 64 * 1024 * 1024);
        assert!(combined < 1024 * 1024 * 1024);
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
}
