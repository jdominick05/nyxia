//! Committed, placed, and reserved resources, memory heaps, and Xbox inline texture resolution.

use crate::com::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID, HRESULT, S_FALSE, S_OK,
};
use crate::exports::{
    GuestAllocationOutcome, GuestResourceAllocator, GuestVirtualAllocation,
    VirtualAllocationQueryCallback,
};
use crate::heap::{ID3D12Heap, new_memory_heap};
use crate::resource::{
    DeferredTextureReaper, GuestAllocation, ResourceHandle, XboxTextureGuestBacking,
    XboxTextureLayout, XboxTextureStagingReaper, compute_xbox_texture_layout,
    new_reserved_resource_with_reaper_and_drop_hook, new_resource_with_drop_hook,
    new_resource_with_guest_allocation_and_xbox_texture_backing, new_resource_with_reaper,
};
use crate::trace::{
    CreateResourceFailureDiag, ResourceHeapDiag, ResourceInitialSpecDiag,
    trace_create_reserved_resource2, trace_create_resource_failure, trace_device_slot,
    trace_open_existing_heap_from_address,
};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
    D3D12_FORMAT_SUPPORT1_DISPLAY, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_DISPLAY,
    D3D12_HEAP_FLAG_DENY_BUFFERS, D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAG_SHARED,
    D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_HEAP_FLAGS, D3D12_HEAP_FLAGS_DOCUMENTED_MASK,
    D3D12_HEAP_FLAGS_REFUSED_MASK, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_L0, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
    D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC, d3d12_barrier_layout_to_gantry, d3d12_committed_resource_footprint,
    d3d12_guest_committed_resource_attributes, d3d12_state_to_gantry, dxgi_resource_to_format,
    dxgi_to_format, is_linear_texture_layout,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, MemoryHeapDesc, ResourceState, TextureDesc,
    TextureUsage,
};
use gantry_host_api::{BufferId, GpuError, HostGpu, TextureId};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::descriptors::is_valid_node_mask;
use super::{
    DEVICE_NODE_COUNT, DeviceOrigin, DeviceState, ID3D12Device, InlineTextureKey, TextureVaEntry,
    format_support_for_dxgi, is_active_device, return_com_interface, return_com_resource,
};

pub(super) enum GantryResourceDesc {
    Buffer(BufferDesc),
    Texture(TextureDesc, Format),
}

pub(super) fn d3d12_resource_desc_to_gantry(
    rd: &D3D12_RESOURCE_DESC,
    memory_class: MemoryClass,
    initial_resource_state: D3D12_RESOURCE_STATES,
) -> Result<GantryResourceDesc, HRESULT> {
    let initial_state = d3d12_state_to_gantry(initial_resource_state);
    d3d12_resource_desc_to_gantry_with_state(rd, memory_class, initial_state)
}

pub(super) fn d3d12_resource_desc_to_gantry_with_state(
    rd: &D3D12_RESOURCE_DESC,
    memory_class: MemoryClass,
    initial_state: ResourceState,
) -> Result<GantryResourceDesc, HRESULT> {
    match rd.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => {
            if rd.width == 0 {
                return Err(E_INVALIDARG);
            }
            let usage = match memory_class {
                MemoryClass::Upload => BufferUsage {
                    copy_source: true,
                    vertex: true,
                    index: true,
                    constant: true,
                    shader_read: true,
                    ..BufferUsage::NONE
                },
                MemoryClass::Readback => BufferUsage::STAGING,
                MemoryClass::Device => BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    vertex: true,
                    index: true,
                    constant: true,
                    shader_read: true,
                    unordered_access: (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                    indirect: true,
                },
            };
            let buf_desc = BufferDesc::new(rd.width, usage)
                .in_memory(memory_class)
                .starting_in(initial_state);
            Ok(GantryResourceDesc::Buffer(buf_desc))
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            let Some(format) = dxgi_resource_to_format(rd.format, rd.flags) else {
                return Err(E_INVALIDARG);
            };
            let is_ds = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
            let allow_rt = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0;
            let allow_uav = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
            let is_ds_format = matches!(
                format,
                Format::D16Unorm
                    | Format::D24UnormS8Uint
                    | Format::D32Float
                    | Format::D32FloatS8Uint
            );
            if is_ds_format && (allow_rt || allow_uav) {
                return Err(E_INVALIDARG);
            }
            let usage = TextureUsage {
                sampled: (rd.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0,
                render_target: allow_rt,
                depth_stencil: is_ds,
                unordered_access: allow_uav,
                copy_source: true,
                copy_dest: true,
            };
            let mut tex_desc = match rd.dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                    TextureDesc::texture_1d(rd.width as u32, format, usage)
                        .with_layers(u32::from(rd.depth_or_array_size).max(1))
                }
                D3D12_RESOURCE_DIMENSION_TEXTURE3D => TextureDesc::texture_3d(
                    rd.width as u32,
                    rd.height,
                    u32::from(rd.depth_or_array_size).max(1),
                    format,
                    usage,
                ),
                _ => TextureDesc::texture_2d(rd.width as u32, rd.height, format, usage)
                    .with_layers(u32::from(rd.depth_or_array_size).max(1)),
            }
            .with_mips(u32::from(rd.mip_levels).max(1))
            .in_memory(memory_class)
            .starting_in(initial_state);
            tex_desc.sample_count = rd.sample_desc.count.max(1);
            Ok(GantryResourceDesc::Texture(tex_desc, format))
        }
        _ => Err(E_INVALIDARG),
    }
}

struct CreateReservedResource2Trace {
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
}

const PUBLIC_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_NONE
    | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE
    | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
    | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS
    | D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY
    | D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY
    | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;

const UNSUPPORTED_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS =
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS
        | D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;

pub(super) fn map_resource_host_error(error: GpuError) -> HRESULT {
    match error {
        GpuError::OutOfMemory => E_OUTOFMEMORY,
        GpuError::Unsupported(_) => E_NOTIMPL,
        GpuError::InvalidArgument(_) | GpuError::OutOfRange => E_INVALIDARG,
        _ => E_FAIL,
    }
}

#[inline]
pub(super) fn fail_resource_create(
    diag: &mut CreateResourceFailureDiag,
    stage: &'static str,
    hr: HRESULT,
) -> HRESULT {
    diag.stage = stage;
    diag.hr = hr;
    trace_create_resource_failure(diag);
    hr
}

#[inline]
pub(super) fn fail_resource_create_host(
    diag: &mut CreateResourceFailureDiag,
    stage: &'static str,
    error: GpuError,
    hr: HRESULT,
) -> HRESULT {
    diag.host_error = Some(error);
    fail_resource_create(diag, stage, hr)
}

/// Failure of committed-resource host/guest backing before any `ResourceInner` exists.
pub(super) enum CommittedBackingError {
    /// Guest allocator failed or returned an unusable zero address.
    OutOfMemory,
    /// Host resource creation or fallback creation failed with the underlying error.
    Host(GpuError),
}

fn committed_buffer_import_eligible(
    host: &Arc<dyn HostGpu>,
    buf_desc: &BufferDesc,
    address: usize,
    footprint: u64,
) -> bool {
    // Host memory import is backed by host-visible/upload memory in the host backend, not
    // device-local VRAM. Only committed buffers on CPU-visible heaps (UPLOAD/READBACK)
    // semantically expect host memory; DEFAULT/device-local buffers must keep normal
    // device-local host allocations to preserve GPU locality and bandwidth.
    if !buf_desc.memory.is_host_visible() {
        return false;
    }
    let Some(alignment) = host.host_memory_import_alignment() else {
        return false;
    };
    if alignment == 0 || address == 0 || footprint < buf_desc.size {
        return false;
    }
    let Ok(address_u64) = u64::try_from(address) else {
        return false;
    };
    address_u64 % alignment == 0 && footprint % alignment == 0
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_committed_buffer_with_guest(
    host: &Arc<dyn HostGpu>,
    allocator: Option<&Arc<dyn GuestResourceAllocator>>,
    deferred_texture_reaper: &DeferredTextureReaper,
    active_host_imports: &crate::resource::ActiveHostImportRegistry,
    virtual_allocation_query: Option<&VirtualAllocationQueryCallback>,
    buf_desc: &BufferDesc,
    footprint: u64,
    attributes: u64,
) -> Result<(BufferId, Option<GuestAllocation>), CommittedBackingError> {
    let create_host_buf = || match host.create_buffer(buf_desc) {
        Ok(id) => Ok(id),
        Err(GpuError::OutOfMemory) if deferred_texture_reaper.drain_live_for_oom(host.as_ref()) => {
            host.create_buffer(buf_desc)
        }
        Err(err) => Err(err),
    };
    let Some(allocator) = allocator else {
        return create_host_buf()
            .map(|id| (id, None))
            .map_err(CommittedBackingError::Host);
    };
    let size = usize::try_from(footprint).map_err(|_| CommittedBackingError::OutOfMemory)?;
    let outcome = match allocator.allocate(size, attributes) {
        GuestAllocationOutcome::Failed
            if deferred_texture_reaper.drain_live_for_oom(host.as_ref()) =>
        {
            allocator.allocate(size, attributes)
        }
        other => other,
    };
    match outcome {
        GuestAllocationOutcome::Skipped => create_host_buf()
            .map(|id| (id, None))
            .map_err(CommittedBackingError::Host),
        GuestAllocationOutcome::Failed => Err(CommittedBackingError::OutOfMemory),
        GuestAllocationOutcome::Allocated(address) if address != 0 => {
            // Keep `#687`'s `!touches_physical` guard for committed buffers because
            // `GuestAllocation` registers no kernel pin (so a subsequent remap could otherwise
            // succeed while a zero-copy import still aliases the old VA).
            let touches_physical = virtual_allocation_query.is_some_and(|q| {
                crate::resource::range_touches_physical_allocation(q, address as u64, footprint)
            });
            let (host_result, import_range) = if !touches_physical
                && committed_buffer_import_eligible(host, buf_desc, address, footprint)
                && let Some(range_guard) = active_host_imports.try_reserve(address, size)
            {
                let import_desc = BufferDesc {
                    size: footprint,
                    ..*buf_desc
                };
                // SAFETY: `address` was returned by the guest resource allocator for this
                // footprint-sized committed guest allocation and stays valid through the
                // paired free after `destroy_buffer` and device quiescence; `range_guard`
                // reserves `[address .. address + size)` against overlapping live host
                // imports across the device (leaked via `mem::forget` if `wait_idle()` fails),
                // `address` and `footprint` are multiples of the host import alignment,
                // host/device access is externally synchronized through the resource's
                // Map/submit lifecycle, and only CPU-visible Upload/Readback heaps reach this
                // import path (DEFAULT stays on device-local host allocations).
                match unsafe { host.import_host_buffer(&import_desc, address) } {
                    Ok(id) => (Ok(id), Some(range_guard)),
                    Err(_) => {
                        drop(range_guard);
                        (create_host_buf(), None)
                    }
                }
            } else {
                (create_host_buf(), None)
            };
            match host_result {
                Ok(buf_id) => {
                    let allocation = match import_range {
                        Some(range_guard) => GuestAllocation::new_imported(
                            Arc::clone(allocator),
                            address,
                            attributes,
                            range_guard,
                        ),
                        None => {
                            GuestAllocation::new(Arc::clone(allocator), address, attributes, false)
                        }
                    };
                    Ok((buf_id, Some(allocation)))
                }
                Err(error) => {
                    drop(import_range);
                    allocator.free(address, attributes);
                    Err(CommittedBackingError::Host(error))
                }
            }
        }
        GuestAllocationOutcome::Allocated(_) => Err(CommittedBackingError::OutOfMemory),
    }
}

/// Compute optional Xbox texture layout metadata and enlarged committed footprint.
///
/// Only Xbox-origin non-depth/non-MSAA color textures return `Some(layout)` with
/// `effective_footprint >= layout.total_size`; Windows-origin devices and all other resources
/// keep the original footprint unchanged.
pub(super) fn xbox_committed_texture_layout_and_footprint(
    origin: DeviceOrigin,
    rd: &D3D12_RESOURCE_DESC,
    footprint: u64,
) -> (Option<XboxTextureLayout>, u64) {
    if origin != DeviceOrigin::Xbox {
        return (None, footprint);
    }
    let Some(layout) = compute_xbox_texture_layout(rd) else {
        return (None, footprint);
    };
    let effective = footprint.max(layout.total_size as u64);
    (Some(layout), effective)
}

/// Build an owned-range query callback confirming `[base .. base + alloc_size)` is committed and
/// CPU-readable.
///
/// Committed `GuestAllocation`s from `XMemAlloc` can be satisfied by the host heap or standalone
/// OS virtual reservations absent from `KernelContext::allocations`, so bounds checks validate
/// directly against the owned allocation range.
pub(super) fn owned_committed_allocation_query(
    base: usize,
    alloc_size: usize,
) -> VirtualAllocationQueryCallback {
    const PAGE_READWRITE: u32 = 0x04;
    let end = base.checked_add(alloc_size);
    Arc::new(move |addr: usize| {
        let Some(end) = end else {
            return None;
        };
        if base == 0 || alloc_size == 0 || addr < base || addr >= end {
            return None;
        }
        Some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: alloc_size,
            region_base: base,
            region_size: alloc_size,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    })
}

/// Attach an [`XboxTextureGuestBacking`] to a committed Xbox color texture backed by an owned
/// [`GuestAllocation`] covering at least `layout.total_size` bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_committed_xbox_texture_backing(
    guest: Option<&GuestAllocation>,
    layout: Option<XboxTextureLayout>,
    alloc_size: u64,
    rd: &D3D12_RESOURCE_DESC,
    format: Format,
    tex_id: TextureId,
    initial_state: ResourceState,
    reaper: &Arc<XboxTextureStagingReaper>,
) -> Option<Arc<XboxTextureGuestBacking>> {
    let guest = guest?;
    let layout = layout?;
    let alloc_size_usize = usize::try_from(alloc_size).ok()?;
    if alloc_size_usize < layout.total_size {
        return None;
    }
    let query = owned_committed_allocation_query(guest.address, alloc_size_usize);
    Some(Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest.address,
        layout,
        query,
        rd.format,
        format,
        tex_id,
        initial_state,
        Arc::clone(reaper),
    )))
}

/// Register an Xbox-origin committed texture's guest VA in `dev.texture_addrs` and return
/// `(gpu_address, on_drop)` where `on_drop` removes `(gpu_address, tex_id)` before host
/// texture destruction and guest allocation release.
///
/// Returns `(0, None)` on Windows-origin devices or whenever no non-zero guest allocation backs
/// the texture.
pub(super) fn register_committed_xbox_texture_va(
    dev: &DeviceState,
    guest: Option<&GuestAllocation>,
    rd: &D3D12_RESOURCE_DESC,
    tex_desc: &TextureDesc,
    format: Format,
    tex_id: TextureId,
) -> (u64, Option<Box<dyn FnOnce() + Send + Sync>>) {
    if dev.device_origin != DeviceOrigin::Xbox {
        return (0, None);
    }
    let Some(guest_va) = guest.map(|g| g.address as u64).filter(|&addr| addr != 0) else {
        return (0, None);
    };
    let entry = TextureVaEntry {
        texture_id: tex_id,
        format,
        dimension: rd.dimension,
        width: u64::from(tex_desc.width),
        height: tex_desc.height,
        depth_or_array: if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            tex_desc.depth as u16
        } else {
            tex_desc.array_layers as u16
        },
        mip_levels: tex_desc.mip_levels as u16,
    };
    let texture_addrs = Arc::clone(&dev.texture_addrs);
    texture_addrs.insert(guest_va, entry);
    let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
        texture_addrs.remove(guest_va, tex_id);
    });
    (guest_va, Some(on_drop))
}

pub(super) fn create_committed_texture_with_guest(
    host: &Arc<dyn HostGpu>,
    allocator: Option<&Arc<dyn GuestResourceAllocator>>,
    deferred_texture_reaper: &DeferredTextureReaper,
    tex_desc: &TextureDesc,
    footprint: u64,
    attributes: u64,
) -> Result<(TextureId, Option<GuestAllocation>), CommittedBackingError> {
    let tex_id = match host.create_texture(tex_desc) {
        Ok(id) => id,
        Err(GpuError::OutOfMemory) if deferred_texture_reaper.drain_live_for_oom(host.as_ref()) => {
            host.create_texture(tex_desc)
                .map_err(CommittedBackingError::Host)?
        }
        Err(err) => return Err(CommittedBackingError::Host(err)),
    };
    let Some(allocator) = allocator else {
        return Ok((tex_id, None));
    };
    let Ok(size) = usize::try_from(footprint) else {
        host.destroy_texture(tex_id);
        return Err(CommittedBackingError::OutOfMemory);
    };
    let outcome = match allocator.allocate(size, attributes) {
        GuestAllocationOutcome::Failed
            if deferred_texture_reaper.drain_live_for_oom(host.as_ref()) =>
        {
            allocator.allocate(size, attributes)
        }
        other => other,
    };
    match outcome {
        GuestAllocationOutcome::Skipped => Ok((tex_id, None)),
        GuestAllocationOutcome::Failed => {
            host.destroy_texture(tex_id);
            Err(CommittedBackingError::OutOfMemory)
        }
        GuestAllocationOutcome::Allocated(address) if address != 0 => Ok((
            tex_id,
            Some(GuestAllocation::new(
                Arc::clone(allocator),
                address,
                attributes,
                false,
            )),
        )),
        GuestAllocationOutcome::Allocated(_) => {
            host.destroy_texture(tex_id);
            Err(CommittedBackingError::OutOfMemory)
        }
    }
}

pub(super) fn validate_resource_barrier_layout(
    rd: &D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
) -> Result<ResourceState, HRESULT> {
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if layout != D3D12_BARRIER_LAYOUT_UNDEFINED {
            return Err(E_INVALIDARG);
        }
        return Ok(ResourceState::Common);
    }
    match d3d12_barrier_layout_to_gantry(layout) {
        Some(state) => Ok(state),
        // Documented D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE (11) through VIDEO_QUEUE_COMMON (30).
        None if matches!(layout, 11..=30) => Err(E_NOTIMPL),
        None => Err(E_INVALIDARG),
    }
}

/// Read only the common 52-byte prefix of a `D3D12_RESOURCE_DESC` / `D3D12_RESOURCE_DESC1`.
///
/// # Safety
/// `p_desc` must point to readable storage covering byte offsets `0..52` with the public
/// `D3D12_RESOURCE_DESC` common field layout (a 56-byte prefix descriptor or the common
/// prefix of a 64-byte `D3D12_RESOURCE_DESC1`). Each field is loaded with `read_unaligned`;
/// the padding bytes at `4..8` and the trailing bytes at `52..64` (which hold the
/// `D3D12_RESOURCE_DESC1` sampler-feedback tail) are never read.
pub(super) unsafe fn read_resource_desc_prefix(
    p_desc: *const D3D12_RESOURCE_DESC,
) -> D3D12_RESOURCE_DESC {
    let base = p_desc.cast::<u8>();
    // SAFETY: Caller guarantees every common-prefix field range below is readable.
    unsafe {
        D3D12_RESOURCE_DESC {
            dimension: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, dimension))
                    .cast::<u32>(),
            ),
            alignment: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, alignment))
                    .cast::<u64>(),
            ),
            width: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, width))
                    .cast::<u64>(),
            ),
            height: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, height))
                    .cast::<u32>(),
            ),
            depth_or_array_size: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(
                    D3D12_RESOURCE_DESC,
                    depth_or_array_size
                ))
                .cast::<u16>(),
            ),
            mip_levels: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, mip_levels))
                    .cast::<u16>(),
            ),
            format: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, format))
                    .cast::<u32>(),
            ),
            sample_desc: DXGI_SAMPLE_DESC {
                count: std::ptr::read_unaligned(
                    base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, sample_desc))
                        .cast::<u32>(),
                ),
                quality: std::ptr::read_unaligned(
                    base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, sample_desc) + 4)
                        .cast::<u32>(),
                ),
            },
            layout: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, layout))
                    .cast::<u32>(),
            ),
            flags: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, flags))
                    .cast::<u32>(),
            ),
        }
    }
}

pub(super) fn validate_committed_heap_properties(
    hp: &D3D12_HEAP_PROPERTIES,
) -> Result<MemoryClass, HRESULT> {
    let Some(memory_class) = hp.to_memory_class() else {
        return Err(E_INVALIDARG);
    };
    if hp.cpu_page_property != D3D12_CPU_PAGE_PROPERTY_UNKNOWN
        || hp.memory_pool_preference != D3D12_MEMORY_POOL_UNKNOWN
        || !is_valid_node_mask(hp.creation_node_mask, DEVICE_NODE_COUNT)
        || !is_valid_node_mask(hp.visible_node_mask, DEVICE_NODE_COUNT)
    {
        return Err(E_INVALIDARG);
    }
    Ok(memory_class)
}

pub(super) fn classify_committed_heap_flags(heap_flags: D3D12_HEAP_FLAGS) -> Result<(), HRESULT> {
    if heap_flags & !D3D12_HEAP_FLAGS_DOCUMENTED_MASK != 0 {
        return Err(E_INVALIDARG);
    }
    if heap_flags & D3D12_HEAP_FLAGS_REFUSED_MASK != 0 {
        return Err(E_NOTIMPL);
    }
    Ok(())
}

/// Validate the committed-resource descriptor shape for Xbox-origin slot 127.
///
/// `allowed_console_resource_flags` is origin-gated by its sole caller: the Xbox-origin slot-127
/// handler passes [`XBOX_CONSOLE_RESOURCE_FLAGS_MASK`] for opaque observed console bits
/// (accept/store/ignore, never mapped into host usage), while all public flag checks remain
/// strict and unknown bits outside the public-plus-allowed union are rejected with
/// `E_INVALIDARG`.
pub(super) fn validate_committed_resource_shape(
    rd: &D3D12_RESOURCE_DESC,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    allowed_console_resource_flags: D3D12_RESOURCE_FLAGS,
) -> Result<(), HRESULT> {
    let known_resource_flags = PUBLIC_RESOURCE_FLAGS_MASK | allowed_console_resource_flags;
    if rd.flags & !known_resource_flags != 0 {
        return Err(E_INVALIDARG);
    }
    let allow_display = heap_flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY != 0;
    if allow_display
        && rd.flags
            & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)
            != 0
    {
        return Err(E_INVALIDARG);
    }
    if rd.flags & UNSUPPORTED_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_NOTIMPL);
    }
    if rd.alignment != 0 && rd.alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT {
        return Err(E_INVALIDARG);
    }
    match rd.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => {
            if rd.width == 0
                || rd.height != 1
                || rd.depth_or_array_size != 1
                || rd.mip_levels != 1
                || rd.format != DXGI_FORMAT_UNKNOWN
                || rd.sample_desc.count != 1
                || rd.sample_desc.quality != 0
                || rd.layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            {
                return Err(E_INVALIDARG);
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            if rd.width == 0
                || rd.width > u32::MAX as u64
                || rd.height == 0
                || rd.depth_or_array_size == 0
            {
                return Err(E_INVALIDARG);
            }
            if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && rd.height != 1 {
                return Err(E_INVALIDARG);
            }
            if dxgi_resource_to_format(rd.format, rd.flags).is_none() {
                return Err(E_INVALIDARG);
            }
            if rd.layout != D3D12_TEXTURE_LAYOUT_UNKNOWN {
                match rd.layout {
                    D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                    | D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
                    | D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE => {
                        if allow_display {
                            return Err(E_INVALIDARG);
                        }
                        return Err(E_NOTIMPL);
                    }
                    _ => return Err(E_INVALIDARG),
                }
            }
        }
        _ => return Err(E_INVALIDARG),
    }
    let has_rt_or_ds = rd.flags
        & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        != 0;
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && heap_flags & D3D12_HEAP_FLAG_DENY_BUFFERS != 0
    {
        return Err(E_INVALIDARG);
    }
    if rd.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        if heap_flags & D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES != 0 && has_rt_or_ds {
            return Err(E_INVALIDARG);
        }
        if heap_flags & D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES != 0 && !has_rt_or_ds {
            return Err(E_INVALIDARG);
        }
    }
    if allow_display {
        if memory_class != MemoryClass::Device
            || rd.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || rd.alignment != 0
            || !(1..=2).contains(&rd.depth_or_array_size)
            || rd.mip_levels != 1
            || rd.sample_desc.count != 1
            || rd.sample_desc.quality != 0
            || rd.layout != D3D12_TEXTURE_LAYOUT_UNKNOWN
            || format_support_for_dxgi(rd.format).0 & D3D12_FORMAT_SUPPORT1_DISPLAY == 0
        {
            return Err(E_INVALIDARG);
        }
    }
    Ok(())
}

fn validate_reserved_resource_shape(rd: &D3D12_RESOURCE_DESC) -> Result<(), HRESULT> {
    if rd.flags & !PUBLIC_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_INVALIDARG);
    }
    if rd.flags & UNSUPPORTED_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_NOTIMPL);
    }
    if rd.alignment != 0 && rd.alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT {
        return Err(E_INVALIDARG);
    }
    match rd.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => {
            if rd.width == 0
                || rd.height != 1
                || rd.depth_or_array_size != 1
                || rd.mip_levels != 1
                || rd.format != DXGI_FORMAT_UNKNOWN
                || rd.sample_desc.count != 1
                || rd.sample_desc.quality != 0
                || rd.layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            if rd.width == 0
                || rd.width > u32::MAX as u64
                || rd.height == 0
                || rd.depth_or_array_size == 0
            {
                return Err(E_INVALIDARG);
            }
            if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && rd.height != 1 {
                return Err(E_INVALIDARG);
            }
            if dxgi_resource_to_format(rd.format, rd.flags).is_none() {
                return Err(E_INVALIDARG);
            }
            if rd.layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        _ => Err(E_INVALIDARG),
    }
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreateReservedResource2` (slot 78, Windows-origin public ABI).
///
/// ABI-widened wrapper: on Windows-origin devices `rdx = pDesc`, `r8d = InitialLayout`,
/// `r9 = pOptimizedClearValue`, stack `[+0x28] = pProtectedSession`,
/// `[+0x30] = NumCastableFormats`, `[+0x38] = pCastableFormats`, `[+0x40] = riid`,
/// `[+0x48] = ppvResource`. Reinterprets those public register/stack positions, runs the
/// typed validation/backing core, and returns its `HRESULT`.
pub(super) unsafe extern "win64" fn dev_create_reserved_resource2(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
    a7: usize,
    a8: usize,
) -> HRESULT {
    let mut trace = CreateReservedResource2Trace {
        desc: None,
        layout: D3D12_BARRIER_LAYOUT_UNDEFINED,
        clear_present: false,
        protected_present: false,
        num_castable_formats: 0,
        riid: None,
        capability_probe: false,
        backing: "none",
    };
    // SAFETY: Windows-origin slot 78 passes the public nine-argument CreateReservedResource2
    // layout in the registers and stack words reinterpreted here.
    let hr = unsafe {
        create_reserved_resource2_inner(
            this,
            a1 as *const D3D12_RESOURCE_DESC,
            a2 as u32,
            a3 as *const c_void,
            a4 as *mut c_void,
            a5 as u32,
            a6 as *const DXGI_FORMAT,
            a7 as *const GUID,
            a8 as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_create_reserved_resource2(
        this,
        trace.desc,
        trace.layout,
        trace.clear_present,
        trace.protected_present,
        trace.num_castable_formats,
        trace.riid,
        trace.capability_probe,
        trace.backing,
        hr,
    );
    hr
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_reserved_resource2_inner(
    this: *mut c_void,
    p_desc: *const D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
    trace: &mut CreateReservedResource2Trace,
) -> HRESULT {
    trace_device_slot(78, "CreateReservedResource2", this);
    let mut diag = CreateResourceFailureDiag::new("CreateReservedResource2", 78, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::Layout(initial_layout));
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    diag.memory_class = Some(MemoryClass::Device);
    if !ppv_resource.is_null() {
        if (ppv_resource as usize) % align_of::<*mut c_void>() != 0 {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let rd = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(rd);
    trace.layout = initial_layout;
    trace.clear_present = !p_optimized_clear_value.is_null();
    trace.protected_present = !p_protected_session.is_null();
    diag.desc = Some(rd);
    let initial_state = match validate_resource_barrier_layout(&rd, initial_layout) {
        Ok(state) => state,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if !p_protected_session.is_null() {
        return fail_resource_create(&mut diag, "protected_session_notimpl", E_NOTIMPL);
    }
    trace.num_castable_formats = num_castable_formats;
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    if let Err(hr) = validate_reserved_resource_shape(&rd) {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, MemoryClass::Device, initial_state) {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    let sparse = dev.state.host.features().sparse_resources;
    let backing = if sparse { "sparse" } else { "none" };
    if ppv_resource.is_null() {
        trace.capability_probe = true;
        trace.backing = backing;
        return if sparse {
            S_FALSE
        } else {
            fail_resource_create(&mut diag, "sparse_not_supported", E_NOTIMPL)
        };
    }
    // Read `riid` exactly once after all pointer arguments have been validated.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    if !sparse {
        trace.backing = "none";
        return fail_resource_create(&mut diag, "sparse_not_supported", E_NOTIMPL);
    }
    trace.backing = "sparse";
    let (handle, gpu_address, initial_tex_state, on_drop) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_reserved_buffer(&buf_desc) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_reserved_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
            let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                buffer_addrs.remove_by_id(buf_id);
            });
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                gantry_host_api::resource::ResourceState::Common,
                Some(on_drop),
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_reserved_texture(&tex_desc) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_reserved_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                tex_desc.initial_state,
                None,
            )
        }
    };
    let res = new_reserved_resource_with_reaper_and_drop_hook(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        gpu_address,
        &dev.state.upload_tracker,
        on_drop,
        Arc::clone(&dev.state.deferred_texture_reaper),
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let riid_ptr: *const GUID = match trace.riid.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let hr = return_com_resource(res, riid_ptr, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_committed_resource(
    this: *mut c_void,
    heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    optimized_clear_value: *const c_void,
    riid: *const GUID,
    pp_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(27, "CreateCommittedResource", this);
    let mut diag = CreateResourceFailureDiag::new("CreateCommittedResource", 27, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::State(initial_resource_state));
    diag.clear_present = !optimized_clear_value.is_null();
    if pp_resource.is_null() {
        return fail_resource_create(&mut diag, "invalid_out_ptr", E_POINTER);
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if heap_properties.is_null() || desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Checked non-null.
    let hp = unsafe { *heap_properties };
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    diag.desc = Some(rd);
    let Some(memory_class) = hp.to_memory_class() else {
        return fail_resource_create(&mut diag, "invalid_heap_properties", E_INVALIDARG);
    };
    diag.memory_class = Some(memory_class);

    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
    };
    let Some(base_footprint) = d3d12_committed_resource_footprint(&rd) else {
        return fail_resource_create(&mut diag, "footprint_overflow", E_OUTOFMEMORY);
    };
    let (xbox_tex_layout, footprint) =
        xbox_committed_texture_layout_and_footprint(dev.state.device_origin, &rd, base_footprint);
    diag.footprint_bytes = Some(footprint);
    let attributes = d3d12_guest_committed_resource_attributes(footprint);
    let allocator = dev.state.resource_allocator.as_ref();

    let (
        handle,
        gpu_address,
        buffer_registration,
        guest_allocation,
        xbox_backing,
        on_drop,
        initial_tex_state,
    ) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            match create_committed_buffer_with_guest(
                &dev.state.host,
                allocator,
                &dev.state.deferred_texture_reaper,
                &dev.state.active_host_imports,
                dev.state.virtual_allocation_query.as_ref(),
                &buf_desc,
                footprint,
                attributes,
            ) {
                Ok((buf_id, guest)) => {
                    let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
                    let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
                    let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                        buffer_addrs.remove_by_id(buf_id);
                    });
                    (
                        ResourceHandle::Buffer(buf_id),
                        addr,
                        Some((addr, rd.width, buf_id)),
                        guest,
                        None,
                        Some(on_drop),
                        gantry_host_api::resource::ResourceState::Common,
                    )
                }
                Err(CommittedBackingError::OutOfMemory) => {
                    return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                }
                Err(CommittedBackingError::Host(error)) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_buffer_failed",
                        error,
                        E_FAIL,
                    );
                }
            }
        }
        GantryResourceDesc::Texture(mut tex_desc, format) => {
            if let Some(ref layout) = xbox_tex_layout
                && rd.mip_levels == 0
            {
                tex_desc.mip_levels = layout.mip_levels;
            }
            match create_committed_texture_with_guest(
                &dev.state.host,
                allocator,
                &dev.state.deferred_texture_reaper,
                &tex_desc,
                footprint,
                attributes,
            ) {
                Ok((tex_id, guest)) => {
                    let xbox_backing = build_committed_xbox_texture_backing(
                        guest.as_ref(),
                        xbox_tex_layout,
                        footprint,
                        &rd,
                        format,
                        tex_id,
                        tex_desc.initial_state,
                        dev.state.upload_tracker.staging_reaper(),
                    );
                    let (gpu_address, on_drop) = register_committed_xbox_texture_va(
                        &dev.state,
                        guest.as_ref(),
                        &rd,
                        &tex_desc,
                        format,
                        tex_id,
                    );
                    (
                        ResourceHandle::Texture { id: tex_id, format },
                        gpu_address,
                        None,
                        guest,
                        xbox_backing,
                        on_drop,
                        tex_desc.initial_state,
                    )
                }
                Err(CommittedBackingError::OutOfMemory) => {
                    return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                }
                Err(CommittedBackingError::Host(error)) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_texture_failed",
                        error,
                        E_FAIL,
                    );
                }
            }
        }
    };

    let res = new_resource_with_guest_allocation_and_xbox_texture_backing(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        hp,
        D3D12_HEAP_FLAG_NONE,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
        false,
        guest_allocation,
        xbox_backing,
        on_drop,
        Arc::clone(&dev.state.deferred_texture_reaper),
    );
    res.state
        .inner
        .set_tracked_texture_state(initial_tex_state);
    let hr = return_com_resource(res, riid, pp_resource);
    if hr == S_OK
        && let Some((addr, width, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, width, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_heap(
    this: *mut c_void,
    desc: *const D3D12_HEAP_DESC,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(28, "CreateHeap", this);
    if ppv_heap.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if !dev.state.host.features().placed_resources {
        return E_NOTIMPL;
    }
    // SAFETY: Checked non-null.
    let hd = unsafe { *desc };
    let Some(memory_class) = hd.properties.to_memory_class() else {
        return E_INVALIDARG;
    };
    let mut heap_desc = MemoryHeapDesc::new(hd.size_in_bytes, memory_class);
    if hd.alignment != 0 {
        heap_desc = heap_desc.with_alignment(hd.alignment);
    }
    let heap_id = match dev.state.host.create_heap(&heap_desc) {
        Ok(id) => id,
        Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
        Err(_) => return E_FAIL,
    };
    let heap = new_memory_heap(Arc::clone(&dev.state.host), heap_id, hd, memory_class);
    return_com_interface(heap, riid, ppv_heap)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_placed_resource(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(29, "CreatePlacedResource", this);
    let mut diag = CreateResourceFailureDiag::new("CreatePlacedResource", 29, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::State(initial_resource_state));
    diag.clear_present = !optimized_clear_value.is_null();
    if ppv_resource.is_null() {
        return fail_resource_create(&mut diag, "invalid_out_ptr", E_POINTER);
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    // SAFETY: Valid `ID3D12Heap`.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw(p_heap) }) else {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    };
    let memory_class = heap.state.memory_class;
    diag.memory_class = Some(memory_class);
    diag.heap = Some(ResourceHeapDiag::Placed {
        heap_type: heap.state.desc.properties.ty,
        heap_flags: heap.state.desc.flags,
        heap_size: heap.state.desc.size_in_bytes,
        heap_offset,
        memory_class,
    });
    if desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    if !dev.state.host.features().placed_resources {
        return fail_resource_create(&mut diag, "placed_not_supported", E_NOTIMPL);
    }
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    diag.desc = Some(rd);
    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
    };

    let (handle, gpu_address, initial_tex_state, on_drop) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_placed_buffer(
                heap.state.heap_id,
                heap_offset,
                &buf_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    let hr = if matches!(error, GpuError::Unsupported(_)) {
                        E_NOTIMPL
                    } else {
                        E_FAIL
                    };
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_buffer_failed",
                        error,
                        hr,
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            let placed_extent_token = dev.state.buffer_addrs.insert_placed_extent(addr, rd.width);
            let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
            let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                buffer_addrs.remove_by_id(buf_id);
                if let Some(token) = placed_extent_token {
                    buffer_addrs.remove_placed_extent(token);
                }
            });
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                gantry_host_api::resource::ResourceState::Common,
                Some(on_drop),
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_placed_texture(
                heap.state.heap_id,
                heap_offset,
                &tex_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    let hr = if matches!(error, GpuError::Unsupported(_)) {
                        E_NOTIMPL
                    } else {
                        E_FAIL
                    };
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_texture_failed",
                        error,
                        hr,
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                tex_desc.initial_state,
                None,
            )
        }
    };

    let res = match on_drop {
        Some(hook) => new_resource_with_drop_hook(
            Arc::clone(&dev.state.host),
            handle,
            rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            hook,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
        None => new_resource_with_reaper(
            Arc::clone(&dev.state.host),
            handle,
            rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
    };
    res.state
        .inner
        .set_tracked_texture_state(initial_tex_state);
    let hr = return_com_resource(res, riid, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}
}

/// Initial state or enhanced-barrier layout supplied to public `ResourceDesc1` creation methods.
enum InitialResourceSpec {
    State(D3D12_RESOURCE_STATES),
    Layout(D3D12_BARRIER_LAYOUT),
}

/// Read a full 64-byte public `D3D12_RESOURCE_DESC1` and refuse non-zero sampler-feedback regions.
///
/// Only public slots 69, 70, 76, and 77 call this helper. Xbox slot 127 intentionally keeps
/// [`read_resource_desc_prefix`] so console callers passing 56-byte descriptors never read bytes
/// `52..64`.
///
/// # Safety
/// `p_desc` must point to readable storage covering the full 64-byte `D3D12_RESOURCE_DESC1`.
unsafe fn read_and_validate_desc1(
    p_desc: *const D3D12_RESOURCE_DESC1,
    diag: &mut CreateResourceFailureDiag,
) -> Result<D3D12_RESOURCE_DESC, HRESULT> {
    // SAFETY: Caller guarantees `p_desc` is non-null and readable for `size_of::<D3D12_RESOURCE_DESC1>()`.
    let desc1 = unsafe { std::ptr::read_unaligned(p_desc) };
    let prefix = desc1.prefix();
    diag.desc = Some(prefix);
    let region = desc1.sampler_feedback_mip_region;
    if region.width != 0 || region.height != 0 || region.depth != 0 {
        return Err(E_NOTIMPL);
    }
    Ok(prefix)
}

nyxia_guest_fn! {
/// `ID3D12Device4::CreateHeap1` (slot 54).
pub(super) unsafe extern "win64" fn dev_create_heap1(
    this: *mut c_void,
    p_desc: *const D3D12_HEAP_DESC,
    p_protected_session: *mut c_void,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(54, "CreateHeap1", this);
    if !ppv_heap.is_null() {
        if !(ppv_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return E_INVALIDARG;
        }
        // SAFETY: Non-null, aligned out pointer; zeroed before fallible validation.
        unsafe { *ppv_heap = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !p_protected_session.is_null() {
        return E_NOTIMPL;
    }
    if !dev.state.host.features().placed_resources {
        return E_NOTIMPL;
    }
    if ppv_heap.is_null() {
        // SAFETY: `p_desc` is non-null; copied once with an unaligned read.
        let hd = unsafe { std::ptr::read_unaligned(p_desc) };
        if hd.properties.to_memory_class().is_none() {
            return E_INVALIDARG;
        }
        return S_FALSE;
    }
    // SAFETY: Protected session is null and `ppv_heap` is non-null and aligned; delegate to slot 28.
    unsafe { dev_create_heap(this, p_desc, riid, ppv_heap) }
}
}

nyxia_guest_fn! {
/// `ID3D12Device8::CreateCommittedResource2` (slot 69).
pub(super) unsafe extern "win64" fn dev_create_committed_resource2(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_resource_state: D3D12_RESOURCE_STATES,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    riid_resource: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(69, "CreateCommittedResource2", this);
    // SAFETY: Caller passes public Win64 `CreateCommittedResource2` arguments.
    unsafe {
        create_committed_resource_public_inner(
            "CreateCommittedResource2",
            69,
            this,
            p_heap_properties,
            heap_flags,
            p_desc,
            InitialResourceSpec::State(initial_resource_state),
            p_optimized_clear_value,
            p_protected_session,
            0,
            std::ptr::null(),
            riid_resource,
            ppv_resource,
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreateCommittedResource3` (slot 76).
pub(super) unsafe extern "win64" fn dev_create_committed_resource3(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid_resource: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(76, "CreateCommittedResource3", this);
    // SAFETY: Caller passes public Win64 `CreateCommittedResource3` arguments.
    unsafe {
        create_committed_resource_public_inner(
            "CreateCommittedResource3",
            76,
            this,
            p_heap_properties,
            heap_flags,
            p_desc,
            InitialResourceSpec::Layout(initial_layout),
            p_optimized_clear_value,
            p_protected_session,
            num_castable_formats,
            p_castable_formats,
            riid_resource,
            ppv_resource,
        )
    }
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_committed_resource_public_inner(
    method: &'static str,
    slot: u32,
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial: InitialResourceSpec,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new(method, slot, "", S_OK);
    diag.initial = Some(match initial {
        InitialResourceSpec::State(state) => ResourceInitialSpecDiag::State(state),
        InitialResourceSpec::Layout(layout) => ResourceInitialSpecDiag::Layout(layout),
    });
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    if !ppv_resource.is_null() {
        if !(ppv_resource as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any fallible validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_heap_properties.is_null() || p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest heap-properties pointer; copied once with an unaligned read.
    let hp = unsafe { std::ptr::read_unaligned(p_heap_properties) };
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    // SAFETY: Non-null public `D3D12_RESOURCE_DESC1` pointer.
    let rd = match unsafe { read_and_validate_desc1(p_desc, &mut diag) } {
        Ok(desc) => desc,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_desc1", hr),
    };
    let memory_class = match validate_committed_heap_properties(&hp) {
        Ok(class) => class,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_heap_properties", hr),
    };
    diag.memory_class = Some(memory_class);
    if let Err(hr) = classify_committed_heap_flags(heap_flags) {
        return fail_resource_create(&mut diag, "invalid_heap_flags", hr);
    }
    // Public slots 69 and 76 strictly forbid console-only resource flag bits.
    if let Err(hr) =
        validate_committed_resource_shape(&rd, heap_flags, memory_class, D3D12_RESOURCE_FLAG_NONE)
    {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let initial_state = match initial {
        InitialResourceSpec::State(state) => d3d12_state_to_gantry(state),
        InitialResourceSpec::Layout(layout) => {
            match validate_resource_barrier_layout(&rd, layout) {
                Ok(state) => state,
                Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
            }
        }
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if !p_protected_session.is_null() {
        return fail_resource_create(&mut diag, "protected_session_notimpl", E_NOTIMPL);
    }
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, memory_class, initial_state) {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    if ppv_resource.is_null() {
        return S_FALSE;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let Some(base_footprint) = d3d12_committed_resource_footprint(&rd) else {
        return fail_resource_create(&mut diag, "footprint_overflow", E_OUTOFMEMORY);
    };
    let (xbox_tex_layout, footprint) =
        xbox_committed_texture_layout_and_footprint(dev.state.device_origin, &rd, base_footprint);
    diag.footprint_bytes = Some(footprint);
    let attributes = d3d12_guest_committed_resource_attributes(footprint);
    let allocator = dev.state.resource_allocator.as_ref();
    let (
        handle,
        gpu_address,
        buffer_registration,
        guest_allocation,
        xbox_backing,
        on_drop,
        initial_tex_state,
    ) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => match create_committed_buffer_with_guest(
            &dev.state.host,
            allocator,
            &dev.state.deferred_texture_reaper,
            &dev.state.active_host_imports,
            dev.state.virtual_allocation_query.as_ref(),
            &buf_desc,
            footprint,
            attributes,
        ) {
            Ok((buf_id, guest)) => {
                let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
                let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    buffer_addrs.remove_by_id(buf_id);
                });
                (
                    ResourceHandle::Buffer(buf_id),
                    addr,
                    Some((addr, rd.width, buf_id)),
                    guest,
                    None,
                    Some(on_drop),
                    gantry_host_api::resource::ResourceState::Common,
                )
            }
            Err(CommittedBackingError::OutOfMemory) => {
                return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
            }
            Err(CommittedBackingError::Host(error)) => {
                return fail_resource_create_host(
                    &mut diag,
                    "host_create_buffer_failed",
                    error,
                    map_resource_host_error(error),
                );
            }
        },
        GantryResourceDesc::Texture(mut tex_desc, format) => {
            if let Some(ref layout) = xbox_tex_layout
                && rd.mip_levels == 0
            {
                tex_desc.mip_levels = layout.mip_levels;
            }
            match create_committed_texture_with_guest(
                &dev.state.host,
                allocator,
                &dev.state.deferred_texture_reaper,
                &tex_desc,
                footprint,
                attributes,
            ) {
                Ok((tex_id, guest)) => {
                    let xbox_backing = build_committed_xbox_texture_backing(
                        guest.as_ref(),
                        xbox_tex_layout,
                        footprint,
                        &rd,
                        format,
                        tex_id,
                        tex_desc.initial_state,
                        dev.state.upload_tracker.staging_reaper(),
                    );
                    let (gpu_address, on_drop) = register_committed_xbox_texture_va(
                        &dev.state,
                        guest.as_ref(),
                        &rd,
                        &tex_desc,
                        format,
                        tex_id,
                    );
                    (
                        ResourceHandle::Texture { id: tex_id, format },
                        gpu_address,
                        None,
                        guest,
                        xbox_backing,
                        on_drop,
                        tex_desc.initial_state,
                    )
                }
                Err(CommittedBackingError::OutOfMemory) => {
                    return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                }
                Err(CommittedBackingError::Host(error)) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            }
        }
    };
    let res = new_resource_with_guest_allocation_and_xbox_texture_backing(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        hp,
        heap_flags,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
        false,
        guest_allocation,
        xbox_backing,
        on_drop,
        Arc::clone(&dev.state.deferred_texture_reaper),
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let hr = return_com_resource(res, riid_ptr, ppv_resource);
    if hr == S_OK
        && let Some((addr, size, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, size, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

nyxia_guest_fn! {
/// `ID3D12Device8::CreatePlacedResource1` (slot 70).
pub(super) unsafe extern "win64" fn dev_create_placed_resource1(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_state: D3D12_RESOURCE_STATES,
    p_optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(70, "CreatePlacedResource1", this);
    // SAFETY: Caller passes public Win64 `CreatePlacedResource1` arguments.
    unsafe {
        create_placed_resource_public_inner(
            "CreatePlacedResource1",
            70,
            this,
            p_heap,
            heap_offset,
            p_desc,
            InitialResourceSpec::State(initial_state),
            p_optimized_clear_value,
            0,
            std::ptr::null(),
            riid,
            ppv_resource,
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreatePlacedResource2` (slot 77).
pub(super) unsafe extern "win64" fn dev_create_placed_resource2(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(77, "CreatePlacedResource2", this);
    // SAFETY: Caller passes public Win64 `CreatePlacedResource2` arguments.
    unsafe {
        create_placed_resource_public_inner(
            "CreatePlacedResource2",
            77,
            this,
            p_heap,
            heap_offset,
            p_desc,
            InitialResourceSpec::Layout(initial_layout),
            p_optimized_clear_value,
            num_castable_formats,
            p_castable_formats,
            riid,
            ppv_resource,
        )
    }
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_placed_resource_public_inner(
    method: &'static str,
    slot: u32,
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial: InitialResourceSpec,
    p_optimized_clear_value: *const c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new(method, slot, "", S_OK);
    diag.initial = Some(match initial {
        InitialResourceSpec::State(state) => ResourceInitialSpecDiag::State(state),
        InitialResourceSpec::Layout(layout) => ResourceInitialSpecDiag::Layout(layout),
    });
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.castable_formats = num_castable_formats;
    if !ppv_resource.is_null() {
        if !(ppv_resource as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any fallible validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_heap.is_null() || !(p_heap as usize).is_multiple_of(align_of::<ID3D12Heap>()) {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    }
    // SAFETY: `p_heap` is non-null and aligned to `ID3D12Heap`.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw(p_heap) }) else {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    };
    diag.memory_class = Some(heap.state.memory_class);
    diag.heap = Some(ResourceHeapDiag::Placed {
        heap_type: heap.state.desc.properties.ty,
        heap_flags: heap.state.desc.flags,
        heap_size: heap.state.desc.size_in_bytes,
        heap_offset,
        memory_class: heap.state.memory_class,
    });
    if p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    if !dev.state.host.features().placed_resources {
        return fail_resource_create(&mut diag, "placed_not_supported", E_NOTIMPL);
    }
    // SAFETY: Non-null public `D3D12_RESOURCE_DESC1` pointer.
    let rd = match unsafe { read_and_validate_desc1(p_desc, &mut diag) } {
        Ok(desc) => desc,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_desc1", hr),
    };
    // Public slots 70 and 77 strictly forbid console-only resource flag bits.
    if let Err(hr) = validate_committed_resource_shape(
        &rd,
        heap.state.desc.flags,
        heap.state.memory_class,
        D3D12_RESOURCE_FLAG_NONE,
    ) {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let initial_state = match initial {
        InitialResourceSpec::State(state) => d3d12_state_to_gantry(state),
        InitialResourceSpec::Layout(layout) => {
            match validate_resource_barrier_layout(&rd, layout) {
                Ok(state) => state,
                Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
            }
        }
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, heap.state.memory_class, initial_state)
        {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    if ppv_resource.is_null() {
        let req = match &gantry_desc {
            GantryResourceDesc::Buffer(buf_desc) => {
                dev.state.host.buffer_memory_requirements(buf_desc)
            }
            GantryResourceDesc::Texture(tex_desc, _) => {
                dev.state.host.texture_memory_requirements(tex_desc)
            }
        };
        let req = match req {
            Ok(r) => r,
            Err(error) => {
                return fail_resource_create_host(
                    &mut diag,
                    "memory_requirements_failed",
                    error,
                    map_resource_host_error(error),
                );
            }
        };
        diag.footprint_bytes = Some(req.size);
        diag.alloc_align = Some(req.alignment);
        if req.alignment == 0
            || !heap_offset.is_multiple_of(req.alignment)
            || heap_offset
                .checked_add(req.size)
                .is_none_or(|end| end > heap.state.desc.size_in_bytes)
        {
            return fail_resource_create(&mut diag, "heap_offset_invalid", E_INVALIDARG);
        }
        return S_FALSE;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let (handle, gpu_address, buffer_registration, initial_tex_state, on_drop) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_placed_buffer(
                heap.state.heap_id,
                heap_offset,
                &buf_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            let placed_extent_token = dev.state.buffer_addrs.insert_placed_extent(addr, rd.width);
            let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
            let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                buffer_addrs.remove_by_id(buf_id);
                if let Some(token) = placed_extent_token {
                    buffer_addrs.remove_placed_extent(token);
                }
            });
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                Some((addr, rd.width, buf_id)),
                gantry_host_api::resource::ResourceState::Common,
                Some(on_drop),
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_placed_texture(
                heap.state.heap_id,
                heap_offset,
                &tex_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                None,
                tex_desc.initial_state,
                None,
            )
        }
    };
    let res = match on_drop {
        Some(hook) => new_resource_with_drop_hook(
            Arc::clone(&dev.state.host),
            handle,
            rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            heap.state.memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            hook,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
        None => new_resource_with_reaper(
            Arc::clone(&dev.state.host),
            handle,
            rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            heap.state.memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
    };
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let hr = return_com_resource(res, riid_ptr, ppv_resource);
    if hr == S_OK
        && let Some((addr, size, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, size, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

struct OpenExistingHeapTrace {
    allocation: Option<crate::exports::GuestVirtualAllocation>,
    desc: Option<D3D12_HEAP_DESC>,
}

nyxia_guest_fn! {
/// `ID3D12Device3::OpenExistingHeapFromAddress` (slot 48).
///
/// Reads `riid` once into a local copy; `pAddress` is opaque and never dereferenced.
pub(super) unsafe extern "win64" fn dev_open_existing_heap_from_address(
    this: *mut c_void,
    p_address: *const c_void,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    // Read the guest IID exactly once into a local copy; never dereference `riid` again.
    // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        Some(unsafe { *riid })
    };
    let mut trace = OpenExistingHeapTrace {
        allocation: None,
        desc: None,
    };
    // SAFETY: Same pointer contract as this thunk; opaque arguments are forwarded untouched.
    let hr = unsafe {
        open_existing_heap_inner(this, p_address, riid_copy.as_ref(), ppv_heap, &mut trace)
    };
    trace_open_existing_heap_from_address(
        this,
        p_address,
        riid_copy,
        trace.allocation,
        trace.desc,
        hr,
    );
    hr
}
}

unsafe fn open_existing_heap_inner(
    this: *mut c_void,
    p_address: *const c_void,
    riid: Option<&GUID>,
    ppv_heap: *mut *mut c_void,
    trace: &mut OpenExistingHeapTrace,
) -> HRESULT {
    trace_device_slot(48, "OpenExistingHeapFromAddress", this);
    if ppv_heap.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    if p_address.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let Some(query) = dev.state.virtual_allocation_query.as_ref().cloned() else {
        return E_NOTIMPL;
    };
    let Some(geom) = query(p_address as usize) else {
        return E_INVALIDARG;
    };
    trace.allocation = Some(geom);

    let placement_alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as usize;
    if !geom.committed
        || geom.allocation_base != p_address as usize
        || geom.allocation_size == 0
        || geom.allocation_size % placement_alignment != 0
        || geom
            .allocation_base
            .checked_add(geom.allocation_size)
            .is_none()
    {
        return E_INVALIDARG;
    }
    let features = dev.state.host.features();
    let max_buffer_bytes = features.max_buffer_bytes;
    let size = match u64::try_from(geom.allocation_size) {
        Ok(size)
            if size <= i64::MAX as u64 && (max_buffer_bytes == 0 || size <= max_buffer_bytes) =>
        {
            size
        }
        _ => return E_OUTOFMEMORY,
    };
    if !features.placed_resources {
        return E_NOTIMPL;
    }
    let desc = D3D12_HEAP_DESC {
        size_in_bytes: size,
        properties: D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            memory_pool_preference: D3D12_MEMORY_POOL_L0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        },
        alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
        flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
    };
    trace.desc = Some(desc);
    let heap_desc = MemoryHeapDesc::new(size, MemoryClass::Upload)
        .with_alignment(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    let heap_id = match dev.state.host.create_heap(&heap_desc) {
        Ok(id) => id,
        Err(GpuError::OutOfMemory) => return E_OUTOFMEMORY,
        Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
        Err(_) => return E_FAIL,
    };
    let heap = new_memory_heap(
        Arc::clone(&dev.state.host),
        heap_id,
        desc,
        MemoryClass::Upload,
    );
    let riid_ptr: *const GUID = match riid {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_com_interface(heap, riid_ptr, ppv_heap)
}

fn texture_va_entry_matches(entry: &TextureVaEntry, res_desc: &D3D12_RESOURCE_DESC) -> bool {
    let expected_depth_or_array = res_desc.depth_or_array_size.max(1);
    let expected_height = if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        res_desc.height
    };
    let expected_mips = if res_desc.mip_levels == 0 {
        entry.mip_levels
    } else {
        res_desc.mip_levels
    };
    entry.dimension == res_desc.dimension
        && entry.width == res_desc.width
        && entry.height == expected_height
        && entry.depth_or_array == expected_depth_or_array
        && entry.mip_levels >= expected_mips
}

fn expanded_texture_mip_levels(res_desc: &D3D12_RESOURCE_DESC) -> Option<u16> {
    if res_desc.width == 0 || res_desc.width > u64::from(u32::MAX) {
        return None;
    }
    let width = res_desc.width as u32;
    let height = match res_desc.dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => 1,
        _ if res_desc.height == 0 => return None,
        _ => res_desc.height,
    };
    let depth = if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(res_desc.depth_or_array_size.max(1))
    } else {
        1
    };
    let sample_count = res_desc.sample_desc.count.max(1);
    if res_desc.mip_levels == 0 {
        if sample_count > 1 {
            Some(1)
        } else {
            let largest = width.max(height).max(depth);
            let mips = u32::BITS - largest.leading_zeros();
            u16::try_from(mips).ok()
        }
    } else {
        Some(res_desc.mip_levels)
    }
}

pub(super) fn resolve_or_create_xbox_texture(
    state: &DeviceState,
    res_desc: &D3D12_RESOURCE_DESC,
    guest_va: u64,
    desc_format: DXGI_FORMAT,
    require_uav: bool,
) -> Result<(TextureVaEntry, bool, u64), &'static str> {
    if let Some(entry) = state.texture_addrs.resolve(guest_va) {
        if texture_va_entry_matches(&entry, res_desc) {
            let is_dual = state
                .dual_depth_uav_textures
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .contains_key(&entry.texture_id);
            if require_uav && !is_dual {
                if entry.format.is_block_compressed() {
                    return Err("unsupported_format");
                }
                if !state
                    .host
                    .texture_desc(entry.texture_id)
                    .is_ok_and(|d| d.usage.unordered_access)
                {
                    return Err("unsupported_usage");
                }
            }
            return Ok((entry, false, 0));
        }
    }
    let Some(expanded_mips) = expanded_texture_mip_levels(res_desc) else {
        return Err("invalid-subresource");
    };
    let mut gantry_rd = *res_desc;
    gantry_rd.mip_levels = expanded_mips;
    if dxgi_to_format(res_desc.format).is_none()
        && desc_format != DXGI_FORMAT_UNKNOWN
        && dxgi_to_format(desc_format).is_some()
    {
        gantry_rd.format = desc_format;
    }
    let Ok(GantryResourceDesc::Texture(mut tex_desc, format)) =
        d3d12_resource_desc_to_gantry(&gantry_rd, MemoryClass::Device, 0)
    else {
        return Err("unsupported_format");
    };
    if require_uav {
        if tex_desc.format.is_block_compressed() {
            return Err("unsupported_format");
        }
        tex_desc.usage.unordered_access = true;
    } else {
        tex_desc.usage.sampled = true;
    }
    if !tex_desc.format.is_depth() {
        tex_desc.usage.depth_stencil = false;
    }
    if tex_desc.format.is_block_compressed() {
        tex_desc.usage.render_target = false;
        tex_desc.usage.depth_stencil = false;
        tex_desc.usage.unordered_access = false;
    }
    let key = InlineTextureKey {
        guest_va,
        dimension: res_desc.dimension,
        width: res_desc.width,
        height: tex_desc.height,
        depth_or_array: if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            tex_desc.depth as u16
        } else {
            tex_desc.array_layers as u16
        },
        mip_levels: tex_desc.mip_levels as u16,
        format,
        layout: res_desc.layout,
        unordered_access: tex_desc.usage.unordered_access,
    };
    let mut cache = state
        .xbox_inline_textures
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some((cached, backing)) = cache.get(&key).cloned() {
        // Release the inline cache mutex before submitting any GPU upload.
        drop(cache);
        let uploaded = backing
            .as_ref()
            .and_then(|b| b.upload_dirty_subresources(&state.host).ok())
            .unwrap_or(0);
        return Ok((cached, true, uploaded));
    }
    let backing_spec = state.virtual_allocation_query.as_ref().and_then(|query| {
        let base_addr = usize::try_from(guest_va).ok().filter(|&a| a != 0)?;
        let layout = compute_xbox_texture_layout(&gantry_rd)?;
        Some((base_addr, layout, query.clone()))
    });
    if backing_spec.is_some() {
        tex_desc.usage.copy_dest = true;
    }
    let Ok(tex_id) = state.host.create_texture(&tex_desc) else {
        return Err("host-create-failed");
    };
    let entry = TextureVaEntry {
        texture_id: tex_id,
        format,
        dimension: res_desc.dimension,
        width: u64::from(tex_desc.width),
        height: tex_desc.height,
        depth_or_array: key.depth_or_array,
        mip_levels: key.mip_levels,
    };
    let is_non_writable = !tex_desc.usage.render_target
        && !tex_desc.usage.depth_stencil
        && !tex_desc.usage.unordered_access;
    let is_linear_layout = is_linear_texture_layout(gantry_rd.layout);
    let backing = backing_spec.map(|(base_addr, layout, query)| {
        Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base_addr,
            layout,
            query,
            gantry_rd.format,
            format,
            tex_id,
            tex_desc.initial_state,
            Arc::clone(state.upload_tracker.staging_reaper()),
        ))
    });
    cache.insert(key, (entry, backing.clone()));
    // Release the inline cache mutex before submitting any GPU upload.
    drop(cache);
    let uploaded = if let Some(ref b) = backing {
        let up = b.upload_initial_or_mark_pending(&state.host, true, is_non_writable);
        if is_non_writable
            && (is_linear_layout || (b.layout.is_tiled() && b.has_pending_unpopulated()))
        {
            state
                .upload_tracker
                .register_inline_xbox_texture(&state.host, b);
        }
        up
    } else {
        0
    };
    Ok((entry, true, uploaded))
}
