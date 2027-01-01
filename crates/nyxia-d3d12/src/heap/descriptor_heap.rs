//! `ID3D12DescriptorHeap` COM object, live-heap registry, and vtable.

use crate::device_child::{DeviceChild, DeviceLink};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use gantry_host_api::{DescriptorHeapId, HostGpu, TextureViewId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK,
};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_GPU_DESCRIPTOR_HANDLE,
};

use super::encoding::encode_gpu_handle;
use super::registry::{DeferredTextureViewReaper, DescriptorRegistry, RegistryInsertError};
use super::storage::{CpuDescriptorSlot, HeapCpuBacking, HeapEntry};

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
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for DescriptorHeapState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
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
pub(super) struct LiveHeapObject {
    heap_id: u32,
    entry: Arc<HeapEntry>,
}

static LIVE_HEAP_OBJECTS: OnceLock<RwLock<HashMap<usize, LiveHeapObject>>> = OnceLock::new();

pub(super) fn live_heap_objects() -> &'static RwLock<HashMap<usize, LiveHeapObject>> {
    LIVE_HEAP_OBJECTS.get_or_init(|| RwLock::new(HashMap::new()))
}

pub(super) fn register_live_heap(this: usize, heap_id: u32, entry: Arc<HeapEntry>) {
    if this == 0 {
        return;
    }
    live_heap_objects()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(this, LiveHeapObject { heap_id, entry });
}

pub(super) fn unregister_live_heap(this: usize) {
    if this == 0 {
        return;
    }
    live_heap_objects()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&this);
}

pub(super) fn lookup_live_heap(this: *const c_void) -> Option<(u32, Arc<HeapEntry>)> {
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

pub(super) fn is_live_heap(this: *const c_void) -> bool {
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
    get_device: ID3D12DescriptorHeap::get_device,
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
        Default::default(),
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
    last_synced: super::SyncedWords,
) -> Result<ComPtr<ID3D12DescriptorHeap>, RegistryInsertError> {
    let owned_host_heap = host_heap.map(|id| {
        Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(&host),
            id,
            deferred_host_handle_reaper,
        ))
    });
    let entry = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc,
        host_heap: owned_host_heap.clone(),
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced,
        cpu_backing,
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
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
            device: Default::default(),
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
pub(super) unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}
