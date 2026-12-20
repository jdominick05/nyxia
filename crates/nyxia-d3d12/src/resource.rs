//! `ID3D12Resource` COM object and sound `Map`/`Unmap` shadow-buffer staging.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use gantry_host_api::command::Extent3;
use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState as GpuResourceState, TextureDesc, TextureUsage,
};
use gantry_host_api::{BufferId, GpuError, GpuResult, HostGpu, TextureId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12RESOURCE, IUnknownVtbl,
    S_OK, unknown_vtbl,
};
use crate::exports::{GuestMemoryPin, GuestResourceAllocator, VirtualAllocationQueryCallback};
use crate::types::{
    D3D12_GPU_VIRTUAL_ADDRESS, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_RANGE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
};

/// Coherence dirty state for one subresource of a dual depth+UAV texture pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirtyState {
    /// Both depth and storage companion backings match (or companion is not yet allocated).
    Clean,
    /// Primary depth texture holds newer data than the storage companion.
    DepthDirty,
    /// Storage companion texture holds newer data than the primary depth texture.
    StorageDirty,
}

/// Per-subresource coherence and tracked host resource state for a dual depth+UAV pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubresourceSync {
    /// Which backing currently holds the latest contents.
    pub dirty: DirtyState,
    /// Last tracked host state for this subresource on the primary depth texture.
    pub depth_state: GpuResourceState,
    /// Last tracked host state for this subresource on the storage companion texture.
    pub storage_state: GpuResourceState,
}

/// Shared registry mapping primary depth `TextureId`s to their [`DualDepthUavState`].
pub type DualDepthUavRegistry = RwLock<HashMap<TextureId, Arc<DualDepthUavState>>>;

/// Shared state linking a primary depth texture with its lazy, format-locked storage companion
/// for Xbox-origin slot-133 depth+UAV placed resources.
pub struct DualDepthUavState {
    /// Primary depth texture ID (created without `unordered_access`).
    pub depth_id: TextureId,
    /// Primary depth format (`Format::D16Unorm` or `Format::D32Float`).
    pub depth_format: Format,
    /// Texture dimension (`D3D12_RESOURCE_DIMENSION_TEXTURE1D` or `TEXTURE2D`).
    pub dimension: u32,
    /// Texture width in texels.
    pub width: u32,
    /// Texture height in texels (`1` for 1D).
    pub height: u32,
    /// Array layer count (`>= 1`).
    pub depth_or_array: u32,
    /// Mip level count (`>= 1`).
    pub mip_levels: u32,
    /// Lazily created, format-locked storage companion texture `(id, format)`.
    pub storage: Mutex<Option<(TextureId, Format)>>,
    /// Whether at least one depth-format SRV has been written against `depth_id`.
    pub has_depth_srv: AtomicBool,
    /// Whether at least one color-format SRV has been written against `storage_id`.
    pub has_storage_srv: AtomicBool,
    /// Per-subresource coherence state indexed by `mip + layer * mip_levels`.
    pub coherence: Mutex<Vec<SubresourceSync>>,
}

impl DualDepthUavState {
    /// Construct initial dual depth+UAV state for a freshly created depth texture.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        depth_id: TextureId,
        depth_format: Format,
        dimension: u32,
        width: u32,
        height: u32,
        depth_or_array: u32,
        mip_levels: u32,
        initial_state: GpuResourceState,
    ) -> Self {
        let layers = depth_or_array.max(1);
        let mips = mip_levels.max(1);
        let count = (layers as usize).saturating_mul(mips as usize);
        let coherence = vec![
            SubresourceSync {
                dirty: DirtyState::Clean,
                depth_state: initial_state,
                storage_state: GpuResourceState::Common,
            };
            count
        ];
        Self {
            depth_id,
            depth_format,
            dimension,
            width: width.max(1),
            height: if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
                1
            } else {
                height.max(1)
            },
            depth_or_array: layers,
            mip_levels: mips,
            storage: Mutex::new(None),
            has_depth_srv: AtomicBool::new(false),
            has_storage_srv: AtomicBool::new(false),
            coherence: Mutex::new(coherence),
        }
    }

    /// Return `true` when `requested` is a valid bit-compatible color companion format for
    /// `depth_format`.
    pub const fn compatible_storage_format(depth_format: Format, requested: Format) -> bool {
        match depth_format {
            Format::D16Unorm => matches!(
                requested,
                Format::R16Unorm | Format::R16Uint | Format::R16Float
            ),
            Format::D32Float => matches!(
                requested,
                Format::R32Float | Format::R32Uint | Format::R32Sint
            ),
            _ => false,
        }
    }

    /// Return the currently locked storage companion `(TextureId, Format)`, if allocated.
    pub fn storage_id(&self) -> Option<(TextureId, Format)> {
        *self.storage.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Return the flat coherence table index for `(mip, layer)`.
    pub fn subresource_index(&self, mip: u32, layer: u32) -> Option<usize> {
        if mip >= self.mip_levels || layer >= self.depth_or_array {
            return None;
        }
        Some((mip + layer * self.mip_levels) as usize)
    }

    /// Return the texel extent for one mip level.
    pub fn mip_extent(&self, mip: u32) -> Extent3 {
        Extent3::new(
            (self.width >> mip).max(1),
            if self.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
                1
            } else {
                (self.height >> mip).max(1)
            },
            1,
        )
    }

    /// Lazily create and lock the storage companion texture on first UAV or color-SRV view.
    ///
    /// Returns an explicit error string if `requested_fmt` is incompatible with `depth_format`,
    /// conflicts with the already-locked companion format, or fails host creation.
    pub fn ensure_storage(
        &self,
        host: &dyn HostGpu,
        requested_fmt: Format,
    ) -> Result<(TextureId, Format), &'static str> {
        if !Self::compatible_storage_format(self.depth_format, requested_fmt) {
            return Err("incompatible_storage_format");
        }
        let mut guard = self.storage.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((id, locked_fmt)) = *guard {
            if locked_fmt == requested_fmt {
                return Ok((id, locked_fmt));
            }
            return Err("storage_format_conflict");
        }
        let usage = TextureUsage {
            sampled: true,
            render_target: false,
            depth_stencil: false,
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
        };
        let tex_desc = if self.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            TextureDesc::texture_1d(self.width, requested_fmt, usage)
        } else {
            TextureDesc::texture_2d(self.width, self.height, requested_fmt, usage)
        }
        .with_layers(self.depth_or_array)
        .with_mips(self.mip_levels)
        .in_memory(MemoryClass::Device)
        .starting_in(GpuResourceState::Common);
        let id = host.create_texture(&tex_desc).map_err(|err| match err {
            GpuError::InvalidArgument(_) => "host_invalid_arg",
            GpuError::Unsupported(_) => "host_unsupported",
            GpuError::OutOfMemory => "host_oom",
            GpuError::DeviceLost => "host_device_lost",
            _ => "host_create_storage_failed",
        })?;
        *guard = Some((id, requested_fmt));
        Ok((id, requested_fmt))
    }
}

/// Underlying Gantry resource handle.
#[derive(Clone, Copy, Debug)]
pub enum ResourceHandle {
    /// Buffer resource.
    Buffer(BufferId),
    /// Texture resource.
    Texture {
        /// Gantry texture ID.
        id: TextureId,
        /// Gantry texture format.
        format: Format,
    },
}

struct ShadowBuffer {
    data: Box<[u8]>,
    map_count: u32,
}

/// Owned guest allocation paired with the allocator that produced it.
///
/// Constructed only for a non-zero successful [`GuestResourceAllocator::allocate`] result
/// and freed exactly once when its owning [`ResourceInner`] drops.
pub(crate) struct GuestAllocation {
    allocator: Arc<dyn GuestResourceAllocator>,
    address: usize,
    attributes: u64,
    imported: bool,
}

impl GuestAllocation {
    pub(crate) fn new(
        allocator: Arc<dyn GuestResourceAllocator>,
        address: usize,
        attributes: u64,
        imported: bool,
    ) -> Self {
        Self {
            allocator,
            address,
            attributes,
            imported,
        }
    }

    fn free(self) {
        self.allocator.free(self.address, self.attributes);
    }
}

/// Public WinNT `PAGE_NOACCESS` base protection.
const PAGE_NOACCESS: u32 = 0x01;
/// Public WinNT `PAGE_EXECUTE` base protection (not CPU-readable).
const PAGE_EXECUTE: u32 = 0x10;
/// Public WinNT `PAGE_GUARD` modifier.
const PAGE_GUARD: u32 = 0x100;
/// Mask extracting the base WinNT page protection value.
const PAGE_PROTECTION_MASK: u32 = 0xFF;

/// Return `true` when `protection` denotes a CPU-readable, non-guarded Win32 page protection.
pub(crate) fn is_readable_page_protection(protection: u32) -> bool {
    let base = protection & PAGE_PROTECTION_MASK;
    base != 0 && base != PAGE_NOACCESS && base != PAGE_EXECUTE && (protection & PAGE_GUARD) == 0
}

/// Verify that `[addr .. addr + size)` is completely covered by committed, CPU-readable guest
/// virtual regions reported by `query`.
///
/// Rejects zero addresses, zero sizes, arithmetic overflow, addresses/sizes that do not fit in
/// `usize`, zero-sized or non-progressing regions, uncommitted regions, and non-readable or
/// guarded Win32 page protections.
pub(crate) fn is_committed_readable_guest_range(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
) -> bool {
    if addr == 0 || size == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    if usize::try_from(addr).is_err()
        || usize::try_from(size).is_err()
        || usize::try_from(end).is_err()
    {
        return false;
    }
    let mut cursor = addr;
    while cursor < end {
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            return false;
        };
        let Some(info) = query(cursor_usize) else {
            return false;
        };
        if !info.committed || !is_readable_page_protection(info.protection) || info.region_size == 0
        {
            return false;
        }
        let region_base = info.region_base as u64;
        let Some(region_end) = region_base.checked_add(info.region_size as u64) else {
            return false;
        };
        if cursor < region_base || region_end <= cursor {
            return false;
        }
        cursor = region_end;
    }
    true
}

/// Non-owning guest UMA virtual-memory range synchronized into a host `Upload` buffer on submit.
pub(crate) struct GuestVaSync {
    addr: usize,
    size: usize,
    query: VirtualAllocationQueryCallback,
}

impl GuestVaSync {
    /// Create a new guest-VA sync source covering `[addr .. addr + size)`.
    pub(crate) fn new(addr: usize, size: usize, query: VirtualAllocationQueryCallback) -> Self {
        Self { addr, size, query }
    }
}

/// Shared inner resource state so `ID3D12CommandQueue::ExecuteCommandLists` can
/// flush any persistently-mapped Upload buffers before `HostGpu::submit`.
pub struct ResourceInner {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Underlying Gantry handle.
    pub handle: ResourceHandle,
    /// D3D12 resource description.
    pub desc: D3D12_RESOURCE_DESC,
    /// Heap properties.
    pub heap_props: D3D12_HEAP_PROPERTIES,
    /// Heap flags reported by `ID3D12Resource::GetHeapProperties`.
    pub heap_flags: D3D12_HEAP_FLAGS,
    /// Memory class (`Device`, `Upload`, or `Readback`).
    pub memory_class: MemoryClass,
    /// Cached GPU virtual address (`0` for textures).
    pub gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Whether this resource was created as a reserved resource (`GetHeapProperties` returns
    /// `E_INVALIDARG` for reserved resources).
    pub reserved: bool,
    /// Safe heap-allocated shadow buffer for `Map`/`Unmap` (no lifetime-transmutation UB).
    shadow: Mutex<Option<ShadowBuffer>>,
    /// Active direct-map count for a zero-copy imported buffer.
    imported_map_count: AtomicU32,
    /// Optional guest allocation retained for exact-once release on drop.
    guest_allocation: Option<GuestAllocation>,
    /// Optional non-owning guest VA for externally host-imported placed buffers.
    ///
    /// Kept separate from [`Self::guest_allocation`] so drop never frees guest-owned memory.
    external_host_import_addr: Option<usize>,
    /// Lifetime pin preventing release, decommit, or readability revocation on an externally
    /// host-imported guest range until after `wait_idle()` and `destroy_buffer()`.
    external_host_import_pin: Option<Box<dyn GuestMemoryPin>>,
    /// Optional guest-VA sync source for unaligned console placed upload buffers.
    guest_va_sync: Option<GuestVaSync>,
    /// Optional dual depth+UAV companion state for Xbox-origin slot-133 depth+UAV resources.
    pub dual_depth_uav: Option<Arc<DualDepthUavState>>,
    /// Optional cleanup hook invoked before the host resource handle is destroyed on drop.
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl ResourceInner {
    fn is_imported(&self) -> bool {
        self.external_host_import_addr.is_some()
            || self
                .guest_allocation
                .as_ref()
                .is_some_and(|allocation| allocation.imported)
    }

    /// Flush shadow buffer or guest-VA UMA contents to the host Upload buffer if active.
    pub fn flush_upload_if_mapped(&self) -> GpuResult<()> {
        let ResourceHandle::Buffer(buf_id) = self.handle else {
            return Ok(());
        };
        if self.memory_class != MemoryClass::Upload {
            return Ok(());
        }
        if self.is_imported() {
            // Imported Upload memory is coherent; direct Map writes need no staging copy.
            return Ok(());
        }
        if let Some(sync) = self.guest_va_sync.as_ref() {
            // Console UMA writes directly to `resource_location` without `Map()`.
            // Re-verify before every copy so an unmapped/freed range is skipped cleanly.
            if sync.size > 0
                && is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                )
            {
                let mut mapped = self.host.map_buffer(buf_id, 0, sync.size as u64)?;
                // SAFETY: `is_committed_readable_guest_range` verified that
                // `[sync.addr .. sync.addr + sync.size)` is committed and CPU-readable.
                let src = unsafe { std::slice::from_raw_parts(sync.addr as *const u8, sync.size) };
                let write_res = mapped.write(0, src);
                self.host.unmap_buffer(mapped);
                write_res?;
            }
            return Ok(());
        }
        let guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let Some(shadow) = guard.as_ref() else {
            return Ok(());
        };
        if shadow.map_count == 0 {
            return Ok(());
        }
        let size = shadow.data.len() as u64;
        if size == 0 {
            return Ok(());
        }
        let mut mapped = self.host.map_buffer(buf_id, 0, size)?;
        mapped.write(0, &shadow.data)?;
        self.host.unmap_buffer(mapped);
        Ok(())
    }

    fn map(&self, pp_data: *mut *mut c_void) -> HRESULT {
        let ResourceHandle::Buffer(buf_id) = self.handle else {
            return E_INVALIDARG;
        };
        if !self.memory_class.is_host_visible() {
            return E_INVALIDARG;
        }
        if self.is_imported() {
            let addr = self
                .external_host_import_addr
                .or_else(|| self.guest_allocation.as_ref().map(|a| a.address))
                .unwrap_or(0);
            if addr == 0 {
                return E_FAIL;
            }
            self.imported_map_count.fetch_add(1, Ordering::AcqRel);
            if !pp_data.is_null() {
                // SAFETY: the guest allocation range is pinned/committed and CPU-accessible for
                // its lifetime; caller receives a writable pointer into that imported range.
                unsafe { *pp_data = addr as *mut c_void };
            }
            return S_OK;
        }
        if let Some(sync) = self.guest_va_sync.as_ref() {
            if sync.addr == 0
                || sync.size == 0
                || !is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                )
            {
                return E_FAIL;
            }
            self.imported_map_count.fetch_add(1, Ordering::AcqRel);
            if !pp_data.is_null() {
                // SAFETY: `is_committed_readable_guest_range` verified that
                // `[sync.addr .. sync.addr + sync.size)` is committed and CPU-readable.
                // Mapping directly exposes live guest UMA bytes and syncs writes on Unmap/submit.
                unsafe { *pp_data = sync.addr as *mut c_void };
            }
            return S_OK;
        }
        let size = self.desc.width;
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let shadow = guard.get_or_insert_with(|| ShadowBuffer {
            data: vec![0u8; size as usize].into_boxed_slice(),
            map_count: 0,
        });
        if self.memory_class == MemoryClass::Readback && shadow.map_count == 0 && size > 0 {
            let Ok(mut mapped) = self.host.map_buffer(buf_id, 0, size) else {
                return E_FAIL;
            };
            if mapped.read(0, &mut shadow.data).is_err() {
                self.host.unmap_buffer(mapped);
                return E_FAIL;
            }
            self.host.unmap_buffer(mapped);
        }
        shadow.map_count = shadow.map_count.saturating_add(1);
        if !pp_data.is_null() {
            // SAFETY: Caller passed a valid output pointer; `shadow.data` is heap-allocated
            // (`Box<[u8]>`) and stays at a stable address for the lifetime of `ResourceInner`.
            unsafe { *pp_data = shadow.data.as_mut_ptr() as *mut c_void };
        }
        S_OK
    }

    fn unmap(&self) {
        let ResourceHandle::Buffer(buf_id) = self.handle else {
            return;
        };
        if !self.memory_class.is_host_visible() {
            return;
        }
        if self.is_imported() {
            let _ =
                self.imported_map_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                        count.checked_sub(1)
                    });
            return;
        }
        if self.guest_va_sync.is_some() {
            let _ =
                self.imported_map_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                        count.checked_sub(1)
                    });
            let _ = self.flush_upload_if_mapped();
            return;
        }
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let Some(shadow) = guard.as_mut() else {
            return;
        };
        if shadow.map_count == 0 {
            return;
        }
        shadow.map_count -= 1;
        if self.memory_class == MemoryClass::Upload && !shadow.data.is_empty() {
            let size = shadow.data.len() as u64;
            if let Ok(mut mapped) = self.host.map_buffer(buf_id, 0, size) {
                let _ = mapped.write(0, &shadow.data);
                self.host.unmap_buffer(mapped);
            }
        }
    }
}

impl Drop for ResourceInner {
    fn drop(&mut self) {
        match self.handle {
            ResourceHandle::Buffer(id) => {
                if self.is_imported() {
                    // The imported host range must stay valid through `destroy_buffer` and
                    // every GPU submission that could access it; conservatively quiesce the
                    // device first and skip both teardown steps (and leak the pin rather than
                    // unpinning live GPU memory) on wait failure.
                    if self.host.wait_idle().is_ok() {
                        self.host.destroy_buffer(id);
                        drop(self.external_host_import_pin.take());
                        if let Some(allocation) = self.guest_allocation.take() {
                            allocation.free();
                        }
                    } else if let Some(pin) = self.external_host_import_pin.take() {
                        std::mem::forget(pin);
                    }
                } else {
                    self.host.destroy_buffer(id);
                    if let Some(allocation) = self.guest_allocation.take() {
                        allocation.free();
                    }
                }
            }
            ResourceHandle::Texture { id, .. } => {
                if let Some(on_drop) = self.on_drop.take() {
                    on_drop();
                }
                if let Some(dual) = self.dual_depth_uav.take() {
                    if let Some((storage_id, _)) = dual
                        .storage
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .take()
                    {
                        self.host.destroy_texture(storage_id);
                    }
                }
                self.host.destroy_texture(id);
                if let Some(allocation) = self.guest_allocation.take() {
                    allocation.free();
                }
            }
        }
    }
}

/// Device-wide tracker of live Upload resources for persistent-map flushing on submit.
#[derive(Default)]
pub struct UploadTracker {
    uploads: Mutex<Vec<Weak<ResourceInner>>>,
}

impl UploadTracker {
    /// Register an Upload resource.
    pub fn register(&self, res: &Arc<ResourceInner>) {
        if res.memory_class == MemoryClass::Upload {
            self.uploads
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(Arc::downgrade(res));
        }
    }

    /// Flush all currently-mapped Upload resources to `HostGpu`.
    pub fn flush_all_mapped(&self) -> GpuResult<()> {
        let mut guard = self.uploads.lock().unwrap_or_else(|p| p.into_inner());
        let mut alive = Vec::with_capacity(guard.len());
        for weak in guard.drain(..) {
            if let Some(res) = weak.upgrade() {
                res.flush_upload_if_mapped()?;
                alive.push(weak);
            }
        }
        *guard = alive;
        Ok(())
    }
}

/// Process-wide registry of live `ID3D12Resource` COM object pointers.
///
/// Stores only integer addresses; pointers are never dereferenced while the lock is held.
static ACTIVE_RESOURCES: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_resources() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_RESOURCES.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_resource(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_resources()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
}

fn unregister_resource(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_resources()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// Return `true` if `this` currently refers to a live registered `ID3D12Resource`.
#[must_use]
pub fn is_active_resource(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_resources()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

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
    get_device: stub_get_device,
    map: resource_map,
    unmap: resource_unmap,
    get_desc: resource_get_desc,
    get_gpu_virtual_address: resource_get_gpu_virtual_address,
    write_to_subresource: stub_write_to_subresource,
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
        None,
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
        Some(on_drop),
    )
}

/// Create an `ID3D12Resource` COM object backed by a dual depth+UAV companion texture pair.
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
        Some(dual_depth_uav),
        Some(on_drop),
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
        None,
    )
}

/// Create an `ID3D12Resource` COM object that also owns an optional guest allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_guest_allocation(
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
        reserved,
        guest_allocation,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Create an `ID3D12Resource` COM object backed by a non-owning external host-memory import
/// guarded by a live [`GuestMemoryPin`].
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
        None,
        None,
        None,
    )
}

/// Create an `ID3D12Resource` COM object backed by a host `Upload` buffer synchronized from a
/// guest virtual-memory range on submit.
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
        Some(guest_va_sync),
        None,
        None,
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
    guest_va_sync: Option<GuestVaSync>,
    dual_depth_uav: Option<Arc<DualDepthUavState>>,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
) -> ComPtr<ID3D12Resource> {
    let inner = Arc::new(ResourceInner {
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        reserved,
        shadow: Mutex::new(None),
        imported_map_count: AtomicU32::new(0),
        guest_allocation,
        external_host_import_addr,
        external_host_import_pin,
        guest_va_sync,
        dual_depth_uav,
        on_drop,
    });
    upload_tracker.register(&inner);
    let ptr = ComObject::new(
        &RESOURCE_VTBL,
        ResourceState {
            inner,
            com_this: AtomicUsize::new(0),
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
    _subresource: u32,
    _read_range: *const D3D12_RANGE,
    pp_data: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    obj.state.inner.map(pp_data)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_unmap(
    this: *mut c_void,
    _subresource: u32,
    _written_range: *const D3D12_RANGE,
) {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return;
    };
    obj.state.inner.unmap();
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

nyxia_guest_fn! {
unsafe extern "win64" fn stub_write_to_subresource(
    _this: *mut c_void,
    _dst_subresource: u32,
    _dst_box: *const c_void,
    _src_data: *const c_void,
    _src_row_pitch: u32,
    _src_depth_pitch: u32,
) -> HRESULT {
    E_NOTIMPL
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
