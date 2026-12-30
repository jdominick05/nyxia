//! `ID3D12Resource` Win64 COM vtable, constructors, and COM method thunks.

use crate::device_child::{DeviceChild, DeviceLink};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState as GpuResourceState,
    SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, HostGpu};

use super::{
    DeferredTextureReaper, DualDepthUavState, DynamicImportedBacking, EvictableExternalHostImport,
    GuestAllocation, GuestVaSync, HostImportRangeGuard, ResourceHandle, ResourceInner,
    UploadTracker, XboxTextureGuestBacking, active_resources, register_resource,
    unregister_resource,
};
use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12RESOURCE, IUnknownVtbl,
    S_OK, unknown_vtbl,
};
use crate::exports::GuestMemoryPin;
use crate::types::{
    D3D12_BOX, D3D12_GPU_VIRTUAL_ADDRESS, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_RANGE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, DXGI_FORMAT_B4G4R4A4_UNORM, unpack_b4g4r4a4_to_b8g8r8a8,
};

/// `ID3D12Resource` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12ResourceVtbl {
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
    /// `ID3D12Resource::Map`.
    pub map: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RANGE, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12Resource::Unmap`.
    pub unmap: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RANGE)),
    /// `ID3D12Resource::GetDesc` (dual-convention sret).
    ///
    /// Accepts both `(this, result)` (MSVC member order) and `(result, this)` (guest sret-first
    /// order) on live resources, resolving roles by live-resource registry membership.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_RESOURCE_DESC
    ),
    /// `ID3D12Resource::GetGPUVirtualAddress`.
    pub get_gpu_virtual_address:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12Resource::WriteToSubresource`.
    pub write_to_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const c_void,
            *const c_void,
            u32,
            u32,
        ) -> HRESULT
    ),
    /// `ID3D12Resource::ReadFromSubresource`.
    pub read_from_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Resource::GetHeapProperties`.
    pub get_heap_properties: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut D3D12_HEAP_PROPERTIES, *mut u32) -> HRESULT
    ),
}

/// Inner state of `ID3D12Resource`.
pub struct ResourceState {
    /// Shared resource payload.
    pub inner: Arc<ResourceInner>,
    /// Registered COM object pointer cleared from `ACTIVE_RESOURCES` on drop.
    com_this: AtomicUsize,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for ResourceState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

impl Drop for ResourceState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_resource(this as *mut c_void);
        }
    }
}

impl ComImpl for ResourceState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12RESOURCE,
    ];
}

/// `ID3D12Resource` COM object type.
pub type ID3D12Resource = ComObject<ID3D12ResourceVtbl, ResourceState>;

static RESOURCE_VTBL: ID3D12ResourceVtbl = ID3D12ResourceVtbl {
    unknown: unknown_vtbl::<ID3D12ResourceVtbl, ResourceState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: ID3D12Resource::get_device,
    map: resource_map,
    unmap: resource_unmap,
    get_desc: resource_get_desc,
    get_gpu_virtual_address: resource_get_gpu_virtual_address,
    write_to_subresource: resource_write_to_subresource,
    read_from_subresource: stub_read_from_subresource,
    get_heap_properties: resource_get_heap_properties,
};

/// Create an `ID3D12Resource` COM object.
pub fn new_resource(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
) -> ComPtr<ID3D12Resource> {
    new_resource_with_reaper(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `ID3D12Resource` COM object wired to a device-scoped [`DeferredTextureReaper`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_reaper(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        None,
        None,
        deferred_texture_reaper,
    )
}

/// Create an `ID3D12Resource` COM object with a drop hook invoked before host teardown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_drop_hook(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        None,
        Some(on_drop),
        deferred_texture_reaper,
    )
}

/// Create an `ID3D12Resource` COM object for an Xbox UMA placed color texture with guest backing.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_xbox_texture_backing(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    xbox_texture_backing: Arc<XboxTextureGuestBacking>,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_with_xbox_texture_backing_and_reaper(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        xbox_texture_backing,
        on_drop,
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `ID3D12Resource` COM object for an Xbox UMA placed color texture wired to a
/// device-scoped [`DeferredTextureReaper`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_xbox_texture_backing_and_reaper(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    xbox_texture_backing: Arc<XboxTextureGuestBacking>,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        Some(xbox_texture_backing),
        None,
        Some(on_drop),
        deferred_texture_reaper,
    )
}

/// Create an `ID3D12Resource` COM object backed by a dual depth+UAV companion texture pair.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_dual_depth_uav(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    dual_depth_uav: Arc<DualDepthUavState>,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_with_dual_depth_uav_and_reaper(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        dual_depth_uav,
        on_drop,
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `ID3D12Resource` COM object backed by a dual depth+UAV companion texture pair wired
/// to a device-scoped [`DeferredTextureReaper`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_dual_depth_uav_and_reaper(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    dual_depth_uav: Arc<DualDepthUavState>,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        Some(dual_depth_uav),
        Some(on_drop),
        deferred_texture_reaper,
    )
}

/// Create an `ID3D12Resource` COM object marked as a reserved resource.
///
/// Reserved resources report `E_INVALIDARG` from `ID3D12Resource::GetHeapProperties` without
/// writing its output arguments.
pub fn new_reserved_resource(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
) -> ComPtr<ID3D12Resource> {
    new_reserved_resource_with_reaper(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `ID3D12Resource` COM object marked as a reserved resource wired to a device-scoped
/// [`DeferredTextureReaper`] and an optional drop hook invoked before host teardown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_reserved_resource_with_reaper_and_drop_hook(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        true,
        None,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        None,
        on_drop,
        deferred_texture_reaper,
    )
}

/// Create an `ID3D12Resource` COM object marked as a reserved resource wired to a device-scoped
/// [`DeferredTextureReaper`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_reserved_resource_with_reaper(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    new_reserved_resource_with_reaper_and_drop_hook(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        None,
        deferred_texture_reaper,
    )
}

/// Create an `ID3D12Resource` COM object owning an optional guest allocation, optional Xbox
/// UMA texture guest backing, and optional drop hook invoked before host/guest teardown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_guest_allocation_and_xbox_texture_backing(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    reserved: bool,
    guest_allocation: Option<GuestAllocation>,
    xbox_texture_backing: Option<Arc<XboxTextureGuestBacking>>,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    let resource = new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        reserved,
        guest_allocation,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        xbox_texture_backing,
        None,
        on_drop,
        deferred_texture_reaper,
    );
    // Only the committed-resource creation paths come through here (`#1147`).
    resource.state.inner.register_committed_cpu_shadow();
    resource
}

/// Create an `ID3D12Resource` COM object backed by a non-owning external host-memory import
/// guarded by a live [`GuestMemoryPin`] and [`HostImportRangeGuard`], with an optional drop hook.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_external_host_import_and_drop_hook(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    host_import_pin: Box<dyn GuestMemoryPin>,
    host_import_range: HostImportRangeGuard,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        Some(host_import_addr),
        Some(host_import_pin),
        Some(host_import_range),
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        None,
        on_drop,
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `ID3D12Resource` COM object backed by a non-owning external host-memory import
/// guarded by a live [`GuestMemoryPin`] and [`HostImportRangeGuard`].
#[allow(dead_code)]
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_external_host_import(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    host_import_pin: Box<dyn GuestMemoryPin>,
    host_import_range: HostImportRangeGuard,
) -> ComPtr<ID3D12Resource> {
    new_resource_with_external_host_import_and_drop_hook(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        host_import_addr,
        host_import_pin,
        host_import_range,
        None,
    )
}

/// Create an `ID3D12Resource` COM object backed by an evictable external host-memory import
/// registered with `UmaAutoImporter` so physical remaps/unmaps can quiesce, destroy, and unpin it
/// while the resource is still live without double-destroy on `Release()`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_evictable_external_host_import(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    evictable_import: EvictableExternalHostImport,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    let dynamic = evictable_import
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .map(|b| DynamicImportedBacking::new(Arc::clone(&b.evicted), None));
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        Some(host_import_addr),
        None,
        None,
        Some(evictable_import),
        0,
        true,
        None,
        dynamic,
        None,
        None,
        None,
        Some(on_drop),
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `ID3D12Resource` COM object backed by an evictable external host-memory import wired
/// to its owning `UmaAutoImporter` for post-eviction re-acquisition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_evictable_external_host_import_and_importer(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    evictable_import: EvictableExternalHostImport,
    dynamic_import: DynamicImportedBacking,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        Some(host_import_addr),
        None,
        None,
        Some(evictable_import),
        0,
        true,
        None,
        Some(dynamic_import),
        None,
        None,
        None,
        Some(on_drop),
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `ID3D12Resource` COM object aliasing a subrange `(host_buffer_offset ..
/// host_buffer_offset + desc.width)` of a shared host-imported buffer owned by `owner`.
///
/// The resource does not register with `UploadTracker` (coherent zero-copy memory), reports
/// `host_import_addr` directly from `Map`/`Unmap`, and never destroys the shared host `BufferId`
/// on drop. `owner` is retained so the slab owner strictly outlives this resource.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_aliased_host_import(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    host_buffer_offset: u64,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    owner: Arc<dyn std::any::Any + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_with_aliased_host_import_and_drop_hook(
        host,
        handle,
        host_buffer_offset,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        host_import_addr,
        owner,
        None,
    )
}

/// Create an `ID3D12Resource` COM object aliasing a subrange of a shared host-imported buffer
/// with an optional drop hook invoked before dropping the retained slab owner.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_aliased_host_import_and_drop_hook(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    host_buffer_offset: u64,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    owner: Arc<dyn std::any::Any + Send + Sync>,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
) -> ComPtr<ID3D12Resource> {
    new_resource_with_dynamic_aliased_host_import_and_drop_hook(
        host,
        handle,
        host_buffer_offset,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        host_import_addr,
        owner,
        None,
        on_drop,
    )
}

/// Create an `ID3D12Resource` COM object aliasing a subrange of a shared host-imported buffer,
/// optionally carrying a [`DynamicImportedBacking`] for evictable `MEM_PHYSICAL` UMA slabs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_dynamic_aliased_host_import_and_drop_hook(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    host_buffer_offset: u64,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    owner: Arc<dyn std::any::Any + Send + Sync>,
    dynamic_import: Option<DynamicImportedBacking>,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        Some(host_import_addr),
        None,
        None,
        None,
        host_buffer_offset,
        false,
        Some(owner),
        dynamic_import,
        None,
        None,
        None,
        on_drop,
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

/// Create an `Arc<ResourceInner>` backed by a host `Upload` buffer synchronized from a guest
/// virtual-memory range via [`GuestVaSync`] and registered in `upload_tracker` without allocating
/// a COM `ID3D12Resource` wrapper.
///
/// The `GuestVaSync` pin (if any) stays alive strictly until after `ResourceInner::drop` calls
/// `host.destroy_buffer(buf_id)`, including when `UploadTracker::flush_all_mapped` temporarily
/// upgrades the weak reference.
pub(crate) fn new_guest_va_sync_buffer_inner(
    host: Arc<dyn HostGpu>,
    buf_id: BufferId,
    size: u64,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    guest_va_sync: GuestVaSync,
) -> Arc<ResourceInner> {
    new_guest_va_sync_buffer_inner_with_drop_hook(
        host,
        buf_id,
        size,
        gpu_address,
        upload_tracker,
        guest_va_sync,
        None,
    )
}

pub(crate) fn new_guest_va_sync_buffer_inner_with_drop_hook(
    host: Arc<dyn HostGpu>,
    buf_id: BufferId,
    size: u64,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    guest_va_sync: GuestVaSync,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
) -> Arc<ResourceInner> {
    let desc = D3D12_RESOURCE_DESC {
        dimension: crate::types::D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: crate::types::DXGI_FORMAT_UNKNOWN,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let tracked_live_bytes = size;
    let inner = Arc::new(ResourceInner {
        host,
        handle: ResourceHandle::Buffer(buf_id),
        desc,
        heap_props: D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        heap_flags: crate::types::D3D12_HEAP_FLAG_NONE,
        memory_class: MemoryClass::Upload,
        gpu_address,
        reserved: false,
        tracked_live_bytes,
        shadow: Arc::new(Mutex::new(None)),
        shadow_map_count: AtomicU32::new(0),
        tracker_binding: OnceLock::new(),
        cpu_shadow_index: OnceLock::new(),
        imported_map_count: AtomicU32::new(0),
        guest_allocation: None,
        external_host_import_addr: None,
        external_host_import_pin: None,
        external_host_import_range: None,
        evictable_external_host_import: None,
        host_buffer_offset: 0,
        owns_host_buffer: true,
        aliased_host_import_owner: None,
        dynamic_import: None,
        guest_va_sync: Some(guest_va_sync),
        xbox_texture_backing: None,
        _mem_ticket: None,
        dual_depth_uav: None,
        tracked_texture_state: Mutex::new(GpuResourceState::Common),
        dirty_page_tracker: upload_tracker.dirty_page_tracker(),
        force_full_flush: upload_tracker.force_full_flush_flag(),
        on_drop,
        deferred_texture_reaper: Arc::new(DeferredTextureReaper::new_detached()),
        deferred_buffer_reaper: upload_tracker.deferred_buffer_reaper(),
        skip_deferred_reap: AtomicBool::new(false),
        host_sampled: AtomicU8::new(0),
        shadow_arena: upload_tracker.shadow_arena(),
    });
    crate::trace::resource_memory_profile().record_buffer_created(tracked_live_bytes, false);
    crate::frame_inspect::register_buffer_if_enabled(&inner.host, buf_id);
    upload_tracker.register(&inner);
    inner
}

/// Create an `ID3D12Resource` COM object backed by a host `Upload` buffer synchronized from a
/// guest virtual-memory range on submit.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_guest_va_sync(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    guest_va_sync: GuestVaSync,
) -> ComPtr<ID3D12Resource> {
    new_resource_with_guest_va_sync_and_drop_hook(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        guest_va_sync,
        None,
    )
}

/// Create an `ID3D12Resource` COM object backed by a host `Upload` buffer synchronized from a
/// guest virtual-memory range on submit, with an optional drop hook invoked before host teardown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_guest_va_sync_and_drop_hook(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    guest_va_sync: GuestVaSync,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        Some(guest_va_sync),
        None,
        None,
        on_drop,
        Arc::new(DeferredTextureReaper::new_detached()),
    )
}

#[allow(clippy::too_many_arguments)]
fn new_resource_inner(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    reserved: bool,
    guest_allocation: Option<GuestAllocation>,
    external_host_import_addr: Option<usize>,
    external_host_import_pin: Option<Box<dyn GuestMemoryPin>>,
    external_host_import_range: Option<HostImportRangeGuard>,
    evictable_external_host_import: Option<EvictableExternalHostImport>,
    host_buffer_offset: u64,
    owns_host_buffer: bool,
    aliased_host_import_owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
    dynamic_import: Option<DynamicImportedBacking>,
    guest_va_sync: Option<GuestVaSync>,
    xbox_texture_backing: Option<Arc<XboxTextureGuestBacking>>,
    dual_depth_uav: Option<Arc<DualDepthUavState>>,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
) -> ComPtr<ID3D12Resource> {
    let register_upload = aliased_host_import_owner.is_none();
    let tracked_live_bytes = match handle {
        ResourceHandle::Buffer(_) => {
            if owns_host_buffer {
                desc.width
            } else {
                0
            }
        }
        ResourceHandle::Texture { format, .. } => {
            super::estimate_d3d12_texture_bytes(&desc, format)
        }
    };
    let mem_ticket = (reserved || matches!(handle, ResourceHandle::Texture { .. })).then(|| {
        upload_tracker
            .resource_textures
            .track(super::texture_ledger_record(
                &desc,
                reserved,
                gpu_address,
                xbox_texture_backing.as_deref(),
                tracked_live_bytes,
            ))
    });
    let inner = Arc::new(ResourceInner {
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        reserved,
        tracked_live_bytes,
        shadow: Arc::new(Mutex::new(None)),
        shadow_map_count: AtomicU32::new(0),
        tracker_binding: OnceLock::new(),
        cpu_shadow_index: OnceLock::new(),
        imported_map_count: AtomicU32::new(0),
        guest_allocation,
        external_host_import_addr,
        external_host_import_pin,
        external_host_import_range,
        evictable_external_host_import,
        host_buffer_offset,
        owns_host_buffer,
        aliased_host_import_owner,
        dynamic_import,
        guest_va_sync,
        xbox_texture_backing,
        _mem_ticket: mem_ticket,
        dual_depth_uav,
        tracked_texture_state: Mutex::new(GpuResourceState::Common),
        dirty_page_tracker: upload_tracker.dirty_page_tracker(),
        force_full_flush: upload_tracker.force_full_flush_flag(),
        on_drop,
        deferred_texture_reaper,
        deferred_buffer_reaper: upload_tracker.deferred_buffer_reaper(),
        skip_deferred_reap: AtomicBool::new(false),
        host_sampled: AtomicU8::new(0),
        shadow_arena: upload_tracker.shadow_arena(),
    });
    match handle {
        ResourceHandle::Buffer(buf_id) => {
            crate::trace::resource_memory_profile()
                .record_buffer_created(tracked_live_bytes, reserved);
            crate::frame_inspect::register_buffer_if_enabled(&inner.host, buf_id);
        }
        ResourceHandle::Texture { id, .. } => {
            crate::trace::resource_memory_profile()
                .record_texture_created(tracked_live_bytes, reserved);
            crate::frame_inspect::register_texture_if_enabled(&inner.host, id, &inner);
        }
    }
    if register_upload {
        upload_tracker.register(&inner);
    }
    let ptr = ComObject::new(
        &RESOURCE_VTBL,
        ResourceState {
            inner,
            com_this: AtomicUsize::new(0),
            device: Default::default(),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_resource(this);
    ptr
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_map(
    this: *mut c_void,
    subresource: u32,
    _read_range: *const D3D12_RANGE,
    pp_data: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    obj.state.inner.map(subresource, pp_data)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn resource_unmap(
    this: *mut c_void,
    subresource: u32,
    written_range: *const D3D12_RANGE,
) {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return;
    };
    // SAFETY: When non-null, caller guarantees `written_range` points to a readable `D3D12_RANGE`.
    let range = if written_range.is_null() {
        None
    } else {
        Some(unsafe { std::ptr::read(written_range) })
    };
    obj.state.inner.unmap(subresource, range);
}
}

#[derive(Clone, Copy, Debug)]
struct ResolvedResourceSret {
    this: *mut c_void,
    result: *mut c_void,
    this_is_resource: bool,
    result_refused_resource: bool,
}

fn resolve_resource_sret(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedResourceSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_is_resource, a2_is_resource) = {
        let guard = active_resources().read().unwrap_or_else(|p| p.into_inner());
        (
            a1 != 0 && guard.contains(&a1),
            a2 != 0 && guard.contains(&a2),
        )
    };
    if a1_is_resource {
        if a2_is_resource {
            ResolvedResourceSret {
                this: arg1,
                result: std::ptr::null_mut(),
                this_is_resource: true,
                result_refused_resource: true,
            }
        } else {
            ResolvedResourceSret {
                this: arg1,
                result: arg2,
                this_is_resource: true,
                result_refused_resource: false,
            }
        }
    } else if a2_is_resource {
        ResolvedResourceSret {
            this: arg2,
            result: arg1,
            this_is_resource: true,
            result_refused_resource: false,
        }
    } else {
        ResolvedResourceSret {
            this: arg2,
            result: arg1,
            this_is_resource: false,
            result_refused_resource: false,
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_RESOURCE_DESC {
    let call = resolve_resource_sret(arg1, arg2);
    if !call.this_is_resource
        || call.result_refused_resource
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_RESOURCE_DESC>() != 0
    {
        return std::ptr::null_mut();
    }
    // SAFETY: `this_is_resource` was confirmed by live-resource registry membership above.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(call.this) }) else {
        return std::ptr::null_mut();
    };
    let result = call.result.cast::<D3D12_RESOURCE_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live resource
    // pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, obj.state.inner.desc) };
    result
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_get_gpu_virtual_address(
    this: *mut c_void,
) -> D3D12_GPU_VIRTUAL_ADDRESS {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return 0;
    };
    obj.state.inner.gpu_address
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_get_heap_properties(
    this: *mut c_void,
    heap_properties: *mut D3D12_HEAP_PROPERTIES,
    heap_flags: *mut u32,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if obj.state.inner.reserved {
        return E_INVALIDARG;
    }
    if !heap_properties.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *heap_properties = obj.state.inner.heap_props };
    }
    if !heap_flags.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *heap_flags = obj.state.inner.heap_flags };
    }
    S_OK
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
pub(super) unsafe extern "win64" fn resource_write_to_subresource(
    this: *mut c_void,
    dst_subresource: u32,
    dst_box: *const c_void,
    src_data: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let inner = &obj.state.inner;
    let ResourceHandle::Texture { id: tex_id, format } = inner.handle else {
        return E_NOTIMPL;
    };
    if inner.desc.format != DXGI_FORMAT_B4G4R4A4_UNORM || format != Format::B8G8R8A8Unorm {
        return E_NOTIMPL;
    }
    if src_data.is_null() {
        return E_INVALIDARG;
    }
    let rd = &inner.desc;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = (rd.width as u32).max(1);
    let base_h = if is_1d { 1 } else { rd.height.max(1) };
    let base_d = if is_3d {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let mip_levels = u32::from(rd.resolved_mip_levels());
    let array_size = if is_3d {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let mip = dst_subresource % mip_levels;
    let layer = dst_subresource / mip_levels;
    if layer >= array_size {
        return E_INVALIDARG;
    }
    let sub_w = (base_w >> mip).max(1);
    let sub_h = (base_h >> mip).max(1);
    let sub_d = (base_d >> mip).max(1);
    let (offset, extent) = if dst_box.is_null() {
        (Offset3::ZERO, Extent3::new(sub_w, sub_h, sub_d))
    } else {
        // SAFETY: Caller passes a readable `D3D12_BOX` when `dst_box` is non-null.
        let b = unsafe { std::ptr::read_unaligned(dst_box.cast::<D3D12_BOX>()) };
        if b.right < b.left
            || b.bottom < b.top
            || b.back < b.front
            || b.right > sub_w
            || b.bottom > sub_h
            || b.back > sub_d
        {
            return E_INVALIDARG;
        }
        let w = b.right - b.left;
        let h = b.bottom - b.top;
        let d = b.back - b.front;
        if w == 0 || h == 0 || d == 0 {
            return S_OK;
        }
        (Offset3::new(b.left, b.top, b.front), Extent3::new(w, h, d))
    };

    let Some(src_row_bytes) = extent.width.checked_mul(2) else {
        return E_INVALIDARG;
    };
    let eff_src_row_pitch = if src_row_pitch == 0 && extent.height == 1 {
        src_row_bytes
    } else {
        src_row_pitch
    };
    if eff_src_row_pitch < src_row_bytes {
        return E_INVALIDARG;
    }
    let Some(src_slice_min) = u64::from(eff_src_row_pitch).checked_mul(u64::from(extent.height))
    else {
        return E_INVALIDARG;
    };
    let eff_src_depth_pitch = if src_depth_pitch == 0 && extent.depth == 1 {
        src_slice_min
    } else {
        u64::from(src_depth_pitch)
    };
    if eff_src_depth_pitch < src_slice_min {
        return E_INVALIDARG;
    }
    let total_src_len = u64::from(extent.depth - 1)
        .checked_mul(eff_src_depth_pitch)
        .and_then(|v| {
            v.checked_add(
                u64::from(extent.height - 1).checked_mul(u64::from(eff_src_row_pitch))?,
            )
        })
        .and_then(|v| v.checked_add(u64::from(src_row_bytes)));
    let Some(total_src_len) = total_src_len.filter(|&n| n <= isize::MAX as u64) else {
        return E_INVALIDARG;
    };

    let Some(dst_row_bytes) = extent.width.checked_mul(4) else {
        return E_INVALIDARG;
    };
    let Some(dst_row_pitch) =
        dst_row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
    else {
        return E_INVALIDARG;
    };
    let Some(dst_slice_pitch) = dst_row_pitch.checked_mul(extent.height) else {
        return E_INVALIDARG;
    };
    let Some(staging_size) = u64::from(dst_slice_pitch).checked_mul(u64::from(extent.depth))
    else {
        return E_INVALIDARG;
    };

    let host = &inner.host;
    let staging_desc = BufferDesc::new(
        staging_size,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Upload);
    let Ok(staging_id) = host.create_buffer(&staging_desc) else {
        return E_FAIL;
    };

    // SAFETY: Caller supplies a readable buffer covering `total_src_len` bytes, bounded above by
    // `isize::MAX`.
    let src_bytes = unsafe { std::slice::from_raw_parts(src_data.cast::<u8>(), total_src_len as usize) };
    let mut dst_row = vec![0u8; dst_row_bytes as usize];
    let write_res = host
        .map_buffer(staging_id, 0, staging_size)
        .and_then(|mut mapped| {
            let mut r = Ok(());
            'outer: for z in 0..u64::from(extent.depth) {
                for y in 0..u64::from(extent.height) {
                    let src_off =
                        (z * eff_src_depth_pitch + y * u64::from(eff_src_row_pitch)) as usize;
                    let src_end = src_off + src_row_bytes as usize;
                    unpack_b4g4r4a4_to_b8g8r8a8(&src_bytes[src_off..src_end], &mut dst_row);
                    let dst_off = z * u64::from(dst_slice_pitch) + y * u64::from(dst_row_pitch);
                    if let Err(e) = mapped.write(dst_off, &dst_row) {
                        r = Err(e);
                        break 'outer;
                    }
                }
            }
            host.unmap_buffer(mapped);
            r
        });
    if write_res.is_err() {
        host.destroy_buffer(staging_id);
        return E_FAIL;
    }

    let Ok(cmd) = host.create_command_list(CommandListKind::Graphics) else {
        host.destroy_buffer(staging_id);
        return E_FAIL;
    };
    let range = SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: mip,
        mip_count: 1,
        base_layer: layer,
        layer_count: 1,
    };
    let copy = BufferTextureCopy {
        buffer: staging_id,
        buffer_offset: 0,
        row_pitch: dst_row_pitch,
        slice_pitch: dst_slice_pitch,
        texture: TextureSubresource {
            texture: tex_id,
            subresource: range,
            offset,
        },
        extent,
    };
    let current_state = if mip == 0 && layer == 0 {
        inner.current_texture_state()
    } else {
        GpuResourceState::Common
    };
    let rec_res = host
        .begin_command_list(cmd)
        .and_then(|()| {
            if current_state != GpuResourceState::CopyDest {
                host.barriers(
                    cmd,
                    &[Barrier::texture(
                        tex_id,
                        range,
                        current_state,
                        GpuResourceState::CopyDest,
                    )],
                )
            } else {
                Ok(())
            }
        })
        .and_then(|()| host.copy_buffer_to_texture(cmd, &copy))
        .and_then(|()| {
            if current_state != GpuResourceState::CopyDest {
                let restore = if current_state == GpuResourceState::Undefined {
                    GpuResourceState::Common
                } else {
                    current_state
                };
                host.barriers(
                    cmd,
                    &[Barrier::texture(
                        tex_id,
                        range,
                        GpuResourceState::CopyDest,
                        restore,
                    )],
                )
            } else {
                Ok(())
            }
        })
        .and_then(|()| host.end_command_list(cmd));
    if rec_res.is_err() {
        host.destroy_command_list(cmd);
        host.destroy_buffer(staging_id);
        return E_FAIL;
    }
    let submit_res = host.submit(&SubmitDesc {
        command_lists: &[cmd],
        wait: None,
        signal: None,
    });
    if submit_res.is_err() {
        host.destroy_command_list(cmd);
        host.destroy_buffer(staging_id);
        return E_FAIL;
    }
    if mip == 0 && layer == 0 && current_state == GpuResourceState::Undefined {
        inner.set_tracked_texture_state(GpuResourceState::Common);
    }
    let idle_res = host.wait_idle();
    host.destroy_command_list(cmd);
    if idle_res.is_ok() {
        host.destroy_buffer(staging_id);
        S_OK
    } else {
        // Leave `staging_id` alive if GPU quiescence could not be confirmed.
        E_FAIL
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_read_from_subresource(
    _this: *mut c_void,
    _dst_data: *mut c_void,
    _dst_row_pitch: u32,
    _dst_depth_pitch: u32,
    _src_subresource: u32,
    _src_box: *const c_void,
) -> HRESULT {
    E_NOTIMPL
}
}
