//! `ID3D12DescriptorHeap` COM object and device CPU/GPU descriptor handle tables.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use gantry_host_api::descriptor::Descriptor;
use gantry_host_api::resource::{Format, MemoryClass};
use gantry_host_api::{DescriptorHeapId, HeapId, HostGpu, TextureId, TextureViewId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12HEAP, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IUnknownVtbl,
    S_OK, unknown_vtbl,
};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_DESC,
};

/// Fixed descriptor handle increment size (32 bytes per slot).
pub const DESCRIPTOR_HANDLE_INCREMENT: usize = 32;

/// Encode `(heap_id, slot)` into a non-null `D3D12_CPU_DESCRIPTOR_HANDLE`.
#[inline]
pub const fn encode_cpu_handle(heap_id: u32, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: ((heap_id as usize) << 32) | ((slot as usize) * DESCRIPTOR_HANDLE_INCREMENT),
    }
}

/// Encode `(heap_id, slot)` into a `D3D12_GPU_DESCRIPTOR_HANDLE`.
#[inline]
pub const fn encode_gpu_handle(heap_id: u32, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: ((heap_id as u64) << 32) | ((slot as u64) * DESCRIPTOR_HANDLE_INCREMENT as u64),
    }
}

/// Decode `(heap_id, slot)` from a `D3D12_CPU_DESCRIPTOR_HANDLE`.
#[inline]
pub const fn decode_cpu_handle(handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<(u32, u32)> {
    let heap_id = (handle.ptr >> 32) as u32;
    if heap_id == 0 {
        return None;
    }
    let offset = handle.ptr & 0xFFFF_FFFF;
    let slot = (offset / DESCRIPTOR_HANDLE_INCREMENT) as u32;
    Some((heap_id, slot))
}

/// Decode `(heap_id, slot)` from a `D3D12_GPU_DESCRIPTOR_HANDLE`.
#[inline]
pub const fn decode_gpu_handle(handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> Option<(u32, u32)> {
    let heap_id = (handle.ptr >> 32) as u32;
    if heap_id == 0 {
        return None;
    }
    let offset = (handle.ptr & 0xFFFF_FFFF) as usize;
    let slot = (offset / DESCRIPTOR_HANDLE_INCREMENT) as u32;
    Some((heap_id, slot))
}

/// Descriptor stored in a CPU-managed slot.
#[derive(Clone, Copy, Debug)]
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
    },
    /// Depth/stencil view.
    Dsv {
        /// Gantry texture view ID.
        view: TextureViewId,
        /// Underlying texture ID.
        texture: TextureId,
        /// View format.
        format: Format,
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
    pub fn insert(&self, entry: Arc<HeapEntry>) -> u32 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.heaps
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, entry);
        id
    }

    /// Look up a heap by numeric ID.
    pub fn get(&self, id: u32) -> Option<Arc<HeapEntry>> {
        self.heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&id)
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
}

impl Drop for DescriptorHeapState {
    fn drop(&mut self) {
        self.registry.remove(self.heap_id);
        let slots = self.entry.slots.read().unwrap_or_else(|p| p.into_inner());
        for slot in slots.iter() {
            match slot {
                CpuDescriptorSlot::Rtv { view, .. } | CpuDescriptorSlot::Dsv { view, .. } => {
                    self.host.destroy_texture_view(*view);
                }
                _ => {}
            }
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

/// `ID3D12DescriptorHeap` COM object type.
pub type ID3D12DescriptorHeap = ComObject<ID3D12DescriptorHeapVtbl, DescriptorHeapState>;

static HEAP_VTBL: ID3D12DescriptorHeapVtbl = ID3D12DescriptorHeapVtbl {
    unknown: unknown_vtbl::<ID3D12DescriptorHeapVtbl, DescriptorHeapState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_desc: heap_get_desc,
    get_cpu_handle: heap_get_cpu_handle,
    get_gpu_handle: heap_get_gpu_handle,
};

/// Create a new `ID3D12DescriptorHeap` COM object.
pub fn new_descriptor_heap(
    host: Arc<dyn HostGpu>,
    registry: Arc<DescriptorRegistry>,
    desc: D3D12_DESCRIPTOR_HEAP_DESC,
    host_heap: Option<DescriptorHeapId>,
) -> ComPtr<ID3D12DescriptorHeap> {
    let entry = Arc::new(HeapEntry {
        desc,
        host_heap,
        slots: RwLock::new(vec![
            CpuDescriptorSlot::Empty;
            desc.num_descriptors as usize
        ]),
    });
    let heap_id = registry.insert(Arc::clone(&entry));
    ComObject::new(
        &HEAP_VTBL,
        DescriptorHeapState {
            host,
            registry,
            heap_id,
            entry,
        },
    )
}

unsafe extern "win64" fn heap_get_desc(this: *mut c_void) -> D3D12_DESCRIPTOR_HEAP_DESC {
    // SAFETY: Caller passes a valid `ID3D12DescriptorHeap`.
    let Some(obj) = (unsafe { ID3D12DescriptorHeap::from_raw(this) }) else {
        return D3D12_DESCRIPTOR_HEAP_DESC::default();
    };
    obj.state.entry.desc
}

unsafe extern "win64" fn heap_get_cpu_handle(this: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: Caller passes a valid `ID3D12DescriptorHeap`.
    let Some(obj) = (unsafe { ID3D12DescriptorHeap::from_raw(this) }) else {
        return D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 };
    };
    encode_cpu_handle(obj.state.heap_id, 0)
}

unsafe extern "win64" fn heap_get_gpu_handle(this: *mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    // SAFETY: Caller passes a valid `ID3D12DescriptorHeap`.
    let Some(obj) = (unsafe { ID3D12DescriptorHeap::from_raw(this) }) else {
        return D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 };
    };
    if obj.state.entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0 {
        encode_gpu_handle(obj.state.heap_id, 0)
    } else {
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }
    }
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
