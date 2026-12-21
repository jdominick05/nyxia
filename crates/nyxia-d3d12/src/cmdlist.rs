//! `ID3D12GraphicsCommandList` COM object with lazy Vulkan 1.3 dynamic render pass scoping.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferRange, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs,
    Extent3, IndexBufferView, IndexFormat, LoadOp, Offset3, Rect, RenderPassDesc, RootConstants,
    RootDescriptor, ScissorRect, StoreOp, TextureCopy, TextureResolve, TextureSubresource,
    VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorKind, DescriptorRange, SamplerDesc,
};
use gantry_host_api::pipeline::{PrimitiveTopology, VertexElement, VertexFormat};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    copy_compatible,
};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, TextureId, TextureViewId,
};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12COMMAND_LIST, IID_ID3D12DEVICE_CHILD, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12OBJECT, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE, barrier_access_to_buffer_state,
    barrier_layout_to_resource_state, decode_barrier_subresource_range,
};
use crate::heap::{
    CpuDescriptorSlot, DescriptorRegistry, HeapEntry, UavTextureSubresource, decode_gpu_handle,
};
use crate::pipeline::{GraphicsPipelineTemplate, ID3D12PipelineState, PipelineKind};
use crate::resource::{
    DirtyState, DualDepthUavRegistry, DualDepthUavState, ID3D12Resource, ResourceHandle,
    ResourceInner, XboxTextureGuestBacking, is_committed_readable_guest_range,
    is_readable_page_protection,
};
use crate::root_sig::{ID3D12RootSignature, RootParamMeta};
use crate::trace::{
    DepthUavSyncDiag, classify_depth_uav_sync_dir, d3d12_trace_enabled,
    is_depth_or_typeless_texture, is_depth_uav_sync_target, opaque_buffer_id, opaque_texture_id,
    resource_state_name, should_trace_depth_uav_transition, trace_cmdlist_barrier_tex,
    trace_cmdlist_copy, trace_cmdlist_set_pso_null, trace_cmdlist_topo_fallback,
    trace_depth_uav_sync_op, trace_va_translate_miss_with_span,
};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
    D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST, D3D12_BOX, D3D12_CLEAR_FLAG_DEPTH,
    D3D12_CLEAR_FLAG_STENCIL, D3D12_CLEAR_FLAGS, D3D12_COMMAND_LIST_TYPE,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_GPU_VIRTUAL_ADDRESS,
    D3D12_INDEX_BUFFER_VIEW, D3D12_RECT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, DXGI_FORMAT,
    DXGI_FORMAT_B4G4R4A4_UNORM, DXGI_FORMAT_UNKNOWN, d3d_topology_to_gantry, d3d12_state_to_gantry,
    dxgi_to_format, dxgi_to_index_format, pack_b8g8r8a8_to_b4g4r4a4, unpack_b4g4r4a4_to_b8g8r8a8,
};

/// Registry of live buffer GPU virtual address ranges for `IASetVertexBuffers`,
/// `IASetIndexBuffer`, and `Set*Root*View` resolution.
#[derive(Default)]
pub struct BufferAddressRegistry {
    entries: RwLock<Vec<(u64, u64, BufferId)>>,
}

impl BufferAddressRegistry {
    /// Register a buffer's `(gpu_address, size, id)`.
    pub fn insert(&self, address: u64, size: u64, id: BufferId) {
        if address != 0 && size != 0 {
            self.entries
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .push((address, size, id));
        }
    }

    /// Resolve a GPU virtual address to `(BufferId, offset, remaining_size)`.
    pub fn resolve(&self, address: u64) -> Option<(BufferId, u64, u64)> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        for &(base, size, id) in guard.iter().rev() {
            if address >= base && address < base.saturating_add(size) {
                let offset = address - base;
                return Some((id, offset, size - offset));
            }
        }
        None
    }

    /// Resolve a GPU virtual address to `(BufferId, offset, remaining_size)`, preferring the
    /// newest entry whose `remaining_size >= min_span`.
    pub fn resolve_covering(&self, address: u64, min_span: u64) -> Option<(BufferId, u64, u64)> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        for &(base, size, id) in guard.iter().rev() {
            if address >= base && address < base.saturating_add(size) {
                let offset = address - base;
                let rem = size - offset;
                if rem >= min_span {
                    return Some((id, offset, rem));
                }
            }
        }
        None
    }

    /// Resolve a guest GPU virtual address to its live host buffer device address and remaining
    /// byte count.
    ///
    /// Returns `None` if `gpu_va` is unregistered, the host reports an error or zero device
    /// address for the backing buffer, or `base + offset` overflows.
    pub fn resolve_host_address(&self, host: &dyn HostGpu, gpu_va: u64) -> Option<(u64, u64)> {
        let (buf_id, offset, rem) = self.resolve(gpu_va)?;
        let base = host.buffer_address(buf_id).ok().filter(|&b| b != 0)?;
        base.checked_add(offset).map(|addr| (addr, rem))
    }

    /// Resolve a guest GPU virtual address to its live host buffer device address and remaining
    /// byte count, preferring the newest entry whose `remaining_size >= min_span`.
    pub fn resolve_host_address_covering(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
        min_span: u64,
    ) -> Option<(u64, u64)> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        for &(base, size, id) in guard.iter().rev() {
            if gpu_va >= base && gpu_va < base.saturating_add(size) {
                let offset = gpu_va - base;
                let rem = size - offset;
                if rem >= min_span
                    && let Ok(host_base) = host.buffer_address(id)
                    && host_base != 0
                    && let Some(addr) = host_base.checked_add(offset)
                {
                    return Some((addr, rem));
                }
            }
        }
        None
    }
}

/// Maximum default byte span of an Xbox UMA auto-import slab window (4 GiB).
///
/// Clamped at runtime in [`UmaAutoImporter::new`] by `host.features().max_buffer_bytes` (aligned
/// down to granularity when non-zero) so contiguous committed Xbox UMA arenas import as a single
/// slab instead of fragmenting.
pub(crate) const MAX_UMA_AUTO_IMPORT_WINDOW: u64 = 4 * 1024 * 1024 * 1024;
/// Default alignment granularity for bounded Xbox UMA auto-import subrange windows (64 KiB).
const UMA_AUTO_IMPORT_GRANULARITY: u64 = 64 * 1024;
/// Maximum number of contiguous committed+readable runs coalesced in each direction.
const MAX_UMA_COALESCE_RUNS: usize = 4096;
/// Maximum single buffer size for a UMA `GuestVaSync` fallback buffer (64 MiB).
const MAX_UMA_OVERLAP_FALLBACK_SINGLE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum total bytes across all UMA `GuestVaSync` fallback buffers per device (256 MiB).
const MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum count of `import_overlap` `GuestVaSync` fallback buffers per device.
const MAX_UMA_OVERLAP_FALLBACK_COUNT: usize = 64;
/// Maximum count of `GuestVaSync` fallback buffers per device when host memory import is
/// unavailable (`no_import_align` / `import_unsupported`).
///
/// Still bounded by [`MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES`] and well below Vulkan's minimum
/// `maxMemoryAllocationCount` (4096).
const MAX_UMA_NO_IMPORT_FALLBACK_COUNT: usize = 256;
/// Page alignment attempted for UMA `GuestVaSync` fallback buffers (4 KiB).
const UMA_OVERLAP_FALLBACK_PAGE_ALIGN: u64 = 4096;

#[inline]
fn align_down_u64(val: u64, align: u64) -> u64 {
    (val / align) * align
}

/// Coalesce contiguous committed+readable `VirtualAllocationQueryCallback` runs forward and
/// backward around `guest_va`.
///
/// Walks forward from `query(guest_va)` across contiguous committed+readable `query(cur_end)`
/// runs (stopping when `cur_end - cur_start` would exceed `max_window.max(min_span)` once
/// `[guest_va .. guest_va + min_span)` is covered, or after [`MAX_UMA_COALESCE_RUNS`] runs), then
/// walks backward from `cur_start.saturating_sub(1)` while total span stays
/// `<= max_window.max(min_span)`.
pub(crate) fn contiguous_committed_readable_span(
    query: &crate::exports::VirtualAllocationQueryCallback,
    guest_va: u64,
    min_span: u64,
    max_window: u64,
) -> Result<(u64, u64), &'static str> {
    if guest_va == 0 {
        return Err("zero_va");
    }
    let guest_va_usize = usize::try_from(guest_va).map_err(|_| "unmapped_va")?;
    let info = query(guest_va_usize).ok_or("unmapped_va")?;
    if !info.committed {
        return Err("uncommitted");
    }
    if !is_readable_page_protection(info.protection) {
        return Err("unreadable");
    }
    if info.region_base == 0 || info.region_size == 0 {
        return Err("unmapped_va");
    }
    let mut span_start = info.region_base as u64;
    let mut span_end = span_start
        .checked_add(info.region_size as u64)
        .ok_or("unmapped_va")?;
    if guest_va < span_start || guest_va >= span_end {
        return Err("unmapped_va");
    }

    let req_span = min_span.max(1);
    let req_end = guest_va.saturating_add(req_span);
    let limit = max_window.max(req_span);

    let mut fwd_iters = 0usize;
    while fwd_iters < MAX_UMA_COALESCE_RUNS
        && (span_end < req_end || span_end.saturating_sub(span_start) < limit)
    {
        let Ok(next_usize) = usize::try_from(span_end) else {
            break;
        };
        let Some(next) = query(next_usize) else {
            break;
        };
        if !next.committed
            || !is_readable_page_protection(next.protection)
            || next.region_base == 0
            || next.region_size == 0
        {
            break;
        }
        let next_start = next.region_base as u64;
        let Some(next_end) = next_start.checked_add(next.region_size as u64) else {
            break;
        };
        if next_start != span_end || next_end <= span_end {
            break;
        }
        if span_end >= req_end && next_end.saturating_sub(span_start) > limit {
            break;
        }
        span_end = next_end;
        fwd_iters += 1;
    }

    let mut back_iters = 0usize;
    while back_iters < MAX_UMA_COALESCE_RUNS && span_end.saturating_sub(span_start) < limit {
        let probe = span_start.saturating_sub(1);
        if probe == 0 {
            break;
        }
        let Ok(probe_usize) = usize::try_from(probe) else {
            break;
        };
        let Some(prev) = query(probe_usize) else {
            break;
        };
        if !prev.committed
            || !is_readable_page_protection(prev.protection)
            || prev.region_base == 0
            || prev.region_size == 0
        {
            break;
        }
        let prev_start = prev.region_base as u64;
        let Some(prev_end) = prev_start.checked_add(prev.region_size as u64) else {
            break;
        };
        if prev_end != span_start || prev_start >= span_start {
            break;
        }
        if span_end.saturating_sub(prev_start) > limit {
            break;
        }
        span_start = prev_start;
        back_iters += 1;
    }

    Ok((span_start, span_end - span_start))
}

/// Compute the runtime UMA auto-import window cap clamped by `host_max_buffer_bytes`.
fn effective_uma_max_window(default_cap: u64, host_max_buffer_bytes: u64, align: u64) -> u64 {
    if align == 0 || default_cap == 0 {
        return default_cap;
    }
    if host_max_buffer_bytes == 0 {
        return default_cap;
    }
    let gran = align_up_u64(UMA_AUTO_IMPORT_GRANULARITY.min(default_cap), align).unwrap_or(align);
    let clamped = host_max_buffer_bytes.min(default_cap);
    let aligned_gran = align_down_u64(clamped, gran);
    if aligned_gran >= gran {
        aligned_gran
    } else if clamped >= align {
        align_down_u64(clamped, align)
    } else {
        0
    }
}

/// Compute a bounded, host-import-aligned `(win_start, win_size)` subrange window inside
/// `[region_base .. region_base + region_size)` covering `guest_va` (and up to `min_span` bytes).
///
/// For normal regions `<= MAX_UMA_AUTO_IMPORT_WINDOW` whose base and size are already multiples of
/// `align`, the full region is returned directly. For larger coalesced arenas or unaligned region
/// bounds, a bounded window aligned to at least `max(align, 64 KiB)` (and always an exact multiple
/// of `align`) is returned, expanded up to [`MAX_UMA_AUTO_IMPORT_WINDOW`] within the region so
/// neighboring views reuse the cached import.
#[cfg(test)]
pub(crate) fn compute_uma_auto_import_window(
    guest_va: u64,
    min_span: u64,
    region_base: u64,
    region_size: u64,
    align: u64,
) -> Option<(u64, u64)> {
    compute_uma_auto_import_window_with_cap(
        guest_va,
        min_span,
        region_base,
        region_size,
        align,
        MAX_UMA_AUTO_IMPORT_WINDOW,
    )
}

fn compute_uma_auto_import_window_with_cap(
    guest_va: u64,
    min_span: u64,
    region_base: u64,
    region_size: u64,
    align: u64,
    max_window: u64,
) -> Option<(u64, u64)> {
    if guest_va == 0 || region_base == 0 || region_size == 0 || align == 0 || max_window == 0 {
        return None;
    }
    let region_end = region_base.checked_add(region_size)?;
    if guest_va < region_base || guest_va >= region_end {
        return None;
    }
    if region_size <= max_window && region_base % align == 0 && region_size % align == 0 {
        return Some((region_base, region_size));
    }

    let region_base_up = align_up_u64(region_base, align)?;
    let region_end_down = align_down_u64(region_end, align);
    if region_base_up >= region_end_down || guest_va < region_base_up || guest_va >= region_end_down
    {
        return None;
    }

    // Ensure `gran` is at least 64 KiB (when representable) and always an exact multiple of `align`.
    let gran = align_up_u64(UMA_AUTO_IMPORT_GRANULARITY.min(max_window), align).unwrap_or(align);
    let default_cap = align_down_u64(max_window, align).max(gran);
    let req_span = min_span.max(1);
    let req_end = guest_va.saturating_add(req_span).min(region_end_down);
    let win_start = if region_size > max_window {
        let rel = guest_va - region_base_up;
        let grid_start = region_base_up.saturating_add((rel / default_cap) * default_cap);
        let grid_end = grid_start.saturating_add(default_cap).min(region_end_down);
        if grid_start <= guest_va && req_end <= grid_end && grid_start % align == 0 {
            grid_start
        } else {
            align_down_u64(guest_va, gran).max(region_base_up)
        }
    } else {
        align_down_u64(guest_va, gran).max(region_base_up)
    };
    if win_start > guest_va || win_start % align != 0 {
        return None;
    }

    let req_span_aligned = align_up_u64(req_end.saturating_sub(win_start), align)
        .unwrap_or(region_end_down - win_start);
    let max_span = default_cap.max(req_span_aligned);
    let win_end = align_down_u64(
        win_start.saturating_add(max_span).min(region_end_down),
        align,
    );
    let win_size = win_end.checked_sub(win_start)?;
    if win_size == 0 || win_size % align != 0 || guest_va >= win_end {
        return None;
    }
    Some((win_start, win_size))
}

struct ImportedUmaSlab {
    base: u64,
    size: u64,
    buf_id: BufferId,
    pin: Box<dyn crate::exports::GuestMemoryPin>,
    range_guard: crate::resource::HostImportRangeGuard,
}

struct OverlapFallbackBuffer {
    #[allow(dead_code)]
    base: u64,
    #[allow(dead_code)]
    size: u64,
    #[allow(dead_code)]
    buf_id: BufferId,
    resource_inner: Arc<ResourceInner>,
}

#[derive(Default)]
struct UmaImporterState {
    slabs: Vec<ImportedUmaSlab>,
    fallback_buffers: Vec<OverlapFallbackBuffer>,
    fallback_total_bytes: u64,
}

/// Shared Xbox UMA guest-VA auto-importer owning the lifetime pins of imported host buffers.
///
/// Shared via `Arc` between `DeviceState` and Xbox-origin `CommandListState` instances so every
/// imported `(BufferId, Box<dyn GuestMemoryPin>)` stays pinned until after `wait_idle()` and
/// `destroy_buffer()` complete when the last owner drops (or is leaked via `std::mem::forget` if
/// `wait_idle()` fails).
pub struct UmaAutoImporter {
    host: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    memory_pinner: Option<Arc<dyn crate::exports::GuestMemoryPinner>>,
    is_xbox: bool,
    max_window: u64,
    active_host_imports: Arc<crate::resource::ActiveHostImportRegistry>,
    upload_tracker: Option<Arc<crate::resource::UploadTracker>>,
    /// Host buffers auto-imported from committed guest UMA regions on Xbox VA miss, paired
    /// with their base/size, lifetime pins, and non-overlap range reservations, plus bounded
    /// `GuestVaSync` fallback buffers for `import_overlap`, `no_import_align`, and
    /// `import_unsupported` spans. Also serializes concurrent auto-imports.
    imported_regions: Mutex<UmaImporterState>,
}

impl UmaAutoImporter {
    /// Construct a new shared UMA auto-importer.
    pub fn new(
        host: Arc<dyn HostGpu>,
        buffer_addrs: Arc<BufferAddressRegistry>,
        virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
        memory_pinner: Option<Arc<dyn crate::exports::GuestMemoryPinner>>,
        is_xbox: bool,
    ) -> Self {
        let align = host
            .host_memory_import_alignment()
            .filter(|&a| a != 0 && a.is_power_of_two())
            .unwrap_or(UMA_AUTO_IMPORT_GRANULARITY);
        let max_window = effective_uma_max_window(
            MAX_UMA_AUTO_IMPORT_WINDOW,
            host.features().max_buffer_bytes,
            align,
        );
        Self {
            host,
            buffer_addrs,
            virtual_allocation_query,
            memory_pinner,
            is_xbox,
            max_window,
            active_host_imports: Arc::new(crate::resource::ActiveHostImportRegistry::default()),
            upload_tracker: None,
            imported_regions: Mutex::new(UmaImporterState::default()),
        }
    }

    /// Share a device-level [`crate::resource::ActiveHostImportRegistry`] so auto-imported
    /// windows never overlap committed or placed host buffer imports.
    pub(crate) fn with_active_host_imports(
        mut self,
        active_host_imports: Arc<crate::resource::ActiveHostImportRegistry>,
    ) -> Self {
        self.active_host_imports = active_host_imports;
        self
    }

    /// Share the device-level [`crate::resource::UploadTracker`] so `import_overlap`,
    /// `no_import_align`, and `import_unsupported` spans can fall back to bounded, coherent
    /// `GuestVaSync` upload buffers.
    pub(crate) fn with_upload_tracker(
        mut self,
        upload_tracker: Arc<crate::resource::UploadTracker>,
    ) -> Self {
        self.upload_tracker = Some(upload_tracker);
        self
    }

    pub(crate) fn virtual_allocation_query(
        &self,
    ) -> Option<&crate::exports::VirtualAllocationQueryCallback> {
        self.virtual_allocation_query.as_ref()
    }

    #[cfg(test)]
    fn with_max_window_for_test(mut self, max_window: u64) -> Self {
        self.max_window = max_window;
        self
    }

    fn find_covering_slab(
        slabs: &[ImportedUmaSlab],
        va: u64,
        size: u64,
    ) -> Option<(BufferId, u64)> {
        let req_end = va.checked_add(size)?;
        for slab in slabs.iter().rev() {
            let slab_end = slab.base.saturating_add(slab.size);
            if va >= slab.base && req_end <= slab_end {
                return Some((slab.buf_id, va - slab.base));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_import_clamped_slab_locked(
        &self,
        imported: &mut Vec<ImportedUmaSlab>,
        guest_va_usize: usize,
        clamp_min_len: u64,
        win_start: u64,
        win_end: u64,
        align: u64,
    ) -> Result<(u64, u64, BufferId), &'static str> {
        let (Ok(_win_start_usize), Ok(_win_end_usize), Ok(align_usize), Ok(clamp_min_usize)) = (
            usize::try_from(win_start),
            usize::try_from(win_end),
            usize::try_from(align),
            usize::try_from(clamp_min_len.max(1)),
        ) else {
            return Err("unaligned");
        };
        let Some(pinner) = self.memory_pinner.as_ref() else {
            return Err("no_pinner");
        };
        let guest_va = guest_va_usize as u64;
        let required_start = align_down_u64(guest_va, align);
        let Some(required_end) = guest_va
            .checked_add(clamp_min_len.max(1))
            .and_then(|e| align_up_u64(e, align))
        else {
            return Err("unaligned");
        };
        let min_req_len = required_end.saturating_sub(required_start).max(align);
        let desc_usage = BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access: true,
            indirect: true,
        };
        let mut cur_start = win_start;
        let mut cur_end = win_end;
        loop {
            let (Ok(cur_start_usize), Ok(cur_end_usize)) =
                (usize::try_from(cur_start), usize::try_from(cur_end))
            else {
                return Err("unaligned");
            };
            let Some((clamped_start_usize, clamped_end_usize, range_guard)) =
                self.active_host_imports.try_reserve_clamped(
                    guest_va_usize,
                    clamp_min_usize,
                    cur_start_usize,
                    cur_end_usize,
                    align_usize,
                )
            else {
                return Err("import_overlap");
            };
            let Some(clamped_size_usize) = clamped_end_usize.checked_sub(clamped_start_usize)
            else {
                drop(range_guard);
                return Err("unaligned");
            };
            let clamped_start = clamped_start_usize as u64;
            let clamped_end = clamped_end_usize as u64;
            let clamped_size = clamped_size_usize as u64;
            let Some(pin) = pinner.pin_readable(clamped_start_usize, clamped_size_usize) else {
                drop(range_guard);
                return Err("pin_failed");
            };
            let desc = BufferDesc::new(clamped_size, desc_usage).in_memory(MemoryClass::Upload);
            // SAFETY: `is_committed_readable_guest_range` verified coverage for
            // `[win_start .. win_end)` which contains `[clamped_start .. clamped_end)`,
            // `range_guard` atomically reserved the clamped interval via `try_reserve_clamped`
            // against overlapping live host imports across the device, `pin` guarantees that the
            // clamped range stays committed and CPU-readable until after `wait_idle()` and
            // `destroy_buffer()` in `UmaAutoImporter::drop` (both are leaked via `mem::forget` if
            // `wait_idle()` fails), and both clamped base and size are multiples of
            // `host_memory_import_alignment()`.
            match unsafe { self.host.import_host_buffer(&desc, clamped_start_usize) } {
                Ok(buf_id) => {
                    imported.push(ImportedUmaSlab {
                        base: clamped_start,
                        size: clamped_size,
                        buf_id,
                        pin,
                        range_guard,
                    });
                    self.buffer_addrs
                        .insert(clamped_start, clamped_size, buf_id);
                    return Ok((clamped_start, clamped_size, buf_id));
                }
                Err(GpuError::Unsupported(_)) => {
                    drop(pin);
                    drop(range_guard);
                    return Err("import_unsupported");
                }
                Err(_) => {
                    drop(pin);
                    drop(range_guard);
                    if clamped_size <= min_req_len
                        || clamped_start > required_start
                        || clamped_end < required_end
                    {
                        return Err("import_failed");
                    }
                    let next_len = align_down_u64(clamped_size / 2, align).max(min_req_len);
                    if next_len >= clamped_size {
                        return Err("import_failed");
                    }
                    let max_start = required_start.min(clamped_end.saturating_sub(next_len));
                    let min_start = clamped_start.max(required_end.saturating_sub(next_len));
                    let slack_half =
                        align_down_u64(next_len.saturating_sub(min_req_len) / 2, align);
                    let centered = required_start.saturating_sub(slack_half);
                    let next_start =
                        align_down_u64(centered.clamp(min_start, max_start), align).max(min_start);
                    let Some(next_end) = next_start.checked_add(next_len) else {
                        return Err("import_failed");
                    };
                    if next_start > required_start
                        || next_end < required_end
                        || next_end > clamped_end
                    {
                        return Err("import_failed");
                    }
                    cur_start = next_start;
                    cur_end = next_end;
                }
            }
        }
    }

    fn try_create_guest_va_sync_fallback_locked(
        &self,
        state: &mut UmaImporterState,
        guest_va: u64,
        min_span: u64,
        query: &crate::exports::VirtualAllocationQueryCallback,
        reason: &'static str,
    ) -> Result<(u64, u64, BufferId), &'static str> {
        let Some(upload_tracker) = self.upload_tracker.as_ref() else {
            return Err(reason);
        };
        let Some(pinner) = self.memory_pinner.as_ref() else {
            return Err("no_pinner");
        };
        if !is_committed_readable_guest_range(query, guest_va, min_span) {
            return Err("unreadable");
        }
        let host_max = self.host.features().max_buffer_bytes;
        let single_cap = if host_max != 0 {
            MAX_UMA_OVERLAP_FALLBACK_SINGLE_BYTES.min(host_max)
        } else {
            MAX_UMA_OVERLAP_FALLBACK_SINGLE_BYTES
        };
        if min_span == 0 || min_span > single_cap {
            return Err(reason);
        }
        let max_count = if reason == "import_overlap" {
            MAX_UMA_OVERLAP_FALLBACK_COUNT
        } else {
            MAX_UMA_NO_IMPORT_FALLBACK_COUNT
        };
        let aligned_start = align_down_u64(guest_va, UMA_OVERLAP_FALLBACK_PAGE_ALIGN);
        let aligned_range = guest_va
            .checked_add(min_span)
            .and_then(|end| align_up_u64(end, UMA_OVERLAP_FALLBACK_PAGE_ALIGN))
            .and_then(|aligned_end| {
                aligned_end
                    .checked_sub(aligned_start)
                    .map(|sz| (aligned_start, sz))
            })
            .filter(|&(start, sz)| {
                sz > 0 && sz <= single_cap && is_committed_readable_guest_range(query, start, sz)
            });
        let (fb_start, fb_size) = if let Some(pair) = aligned_range {
            pair
        } else {
            let rounded_4 = align_up_u64(min_span, 4).filter(|&sz| {
                sz <= single_cap && is_committed_readable_guest_range(query, guest_va, sz)
            });
            (guest_va, rounded_4.unwrap_or(min_span))
        };
        let (Ok(fb_start_usize), Ok(fb_size_usize)) =
            (usize::try_from(fb_start), usize::try_from(fb_size))
        else {
            return Err("unaligned");
        };
        let Some(fb_end) = fb_start.checked_add(fb_size) else {
            return Err("unaligned");
        };
        if usize::try_from(fb_end).is_err() {
            return Err("unaligned");
        }
        if state.fallback_buffers.len() >= max_count {
            return Err(reason);
        }
        let Some(new_total) = state.fallback_total_bytes.checked_add(fb_size) else {
            return Err(reason);
        };
        if new_total > MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES {
            return Err(reason);
        }
        // Pin readable BEFORE reading guest RAM or constructing `GuestVaSync`.
        let Some(pin) = pinner.pin_readable(fb_start_usize, fb_size_usize) else {
            return Err("pin_failed");
        };
        if !is_committed_readable_guest_range(query, fb_start, fb_size) {
            drop(pin);
            return Err("unreadable");
        }
        let desc_usage = BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access: true,
            indirect: true,
        };
        let desc = BufferDesc::new(fb_size, desc_usage).in_memory(MemoryClass::Upload);
        let Ok(buf_id) = self.host.create_buffer(&desc) else {
            drop(pin);
            return Err("import_failed");
        };
        let Ok(mut mapped) = self.host.map_buffer(buf_id, 0, fb_size) else {
            self.host.destroy_buffer(buf_id);
            drop(pin);
            return Err("import_failed");
        };
        // SAFETY: `pin` keeps `[fb_start_usize .. fb_start_usize + fb_size_usize)` committed and
        // CPU-readable, and `is_committed_readable_guest_range` verified the entire span.
        let initial =
            unsafe { std::slice::from_raw_parts(fb_start_usize as *const u8, fb_size_usize) }
                .to_vec();
        let write_res = mapped.write(0, &initial);
        self.host.unmap_buffer(mapped);
        if write_res.is_err() {
            self.host.destroy_buffer(buf_id);
            drop(pin);
            return Err("import_failed");
        }
        let guest_va_sync = crate::resource::GuestVaSync::with_initial_and_pin(
            fb_start_usize,
            fb_size_usize,
            Arc::clone(query),
            initial,
            pin,
        );
        let resource_inner = crate::resource::new_guest_va_sync_buffer_inner(
            Arc::clone(&self.host),
            buf_id,
            fb_size,
            fb_start,
            upload_tracker,
            guest_va_sync,
        );
        state.fallback_buffers.push(OverlapFallbackBuffer {
            base: fb_start,
            size: fb_size,
            buf_id,
            resource_inner,
        });
        state.fallback_total_bytes = new_total;
        self.buffer_addrs.insert(fb_start, fb_size, buf_id);
        crate::trace::trace_uma_overlap_fallback(fb_size);
        Ok((fb_start, fb_size, buf_id))
    }

    fn ensure_imported<T: Copy>(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
        require_full_span: bool,
        resolve_covering: impl Fn(&BufferAddressRegistry, &dyn HostGpu, u64, u64) -> Option<(T, u64)>,
        resolve_any: impl Fn(&BufferAddressRegistry, &dyn HostGpu, u64) -> Option<(T, u64)>,
    ) -> Result<(T, u64), &'static str> {
        let min_span = min_span_bytes.max(1);
        if let Some(res) = resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span) {
            return Ok(res);
        }
        let existing = resolve_any(&self.buffer_addrs, &*self.host, guest_va);
        let fallback_existing = |err: &'static str| {
            if require_full_span {
                if existing.is_some() {
                    Err("span_exceeds_buffer")
                } else {
                    Err(err)
                }
            } else if let Some(ex) = existing {
                Ok(ex)
            } else {
                Err(err)
            }
        };
        if guest_va == 0 {
            return Err("zero_va");
        }
        if !self.is_xbox {
            return fallback_existing("unmapped_va");
        }
        let Some(query) = self.virtual_allocation_query.as_ref() else {
            return fallback_existing("no_query");
        };
        let Ok(guest_va_usize) = usize::try_from(guest_va) else {
            return fallback_existing("unmapped_va");
        };
        let (span_base, span_size) =
            match contiguous_committed_readable_span(query, guest_va, min_span, self.max_window) {
                Ok(span) => span,
                Err(err) => return fallback_existing(err),
            };
        if self.memory_pinner.is_none() {
            return fallback_existing("no_pinner");
        }
        let Some(align) = self
            .host
            .host_memory_import_alignment()
            .filter(|&a| a != 0 && a.is_power_of_two())
        else {
            if self.upload_tracker.is_none() {
                return fallback_existing("no_import_align");
            }
            let span_end = span_base.saturating_add(span_size);
            let span_rem = span_end.saturating_sub(guest_va);
            if require_full_span && span_rem < min_span {
                return Err("span_exceeds_buffer");
            }
            if let Some((_, existing_rem)) = existing
                && span_rem <= existing_rem
            {
                return if require_full_span {
                    Err("span_exceeds_buffer")
                } else {
                    Ok(existing.expect("checked Some"))
                };
            }
            let clamp_min_len = if require_full_span {
                min_span
            } else {
                min_span.min(span_rem).max(1)
            };
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(res) = resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span)
            {
                return Ok(res);
            }
            if self
                .try_create_guest_va_sync_fallback_locked(
                    &mut state,
                    guest_va,
                    clamp_min_len,
                    query,
                    "no_import_align",
                )
                .is_err()
            {
                return fallback_existing("no_import_align");
            }
            drop(state);
            return if require_full_span {
                resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span)
                    .ok_or("span_exceeds_buffer")
            } else {
                resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span)
                    .or_else(|| resolve_any(&self.buffer_addrs, &*self.host, guest_va))
                    .ok_or("import_failed")
            };
        };
        let Some((win_start, win_size)) = compute_uma_auto_import_window_with_cap(
            guest_va,
            min_span,
            span_base,
            span_size,
            align,
            self.max_window,
        ) else {
            return fallback_existing("unaligned");
        };
        let Some(win_end) = win_start.checked_add(win_size) else {
            return fallback_existing("unaligned");
        };
        let win_rem = win_end.saturating_sub(guest_va);
        if require_full_span && win_rem < min_span {
            return Err("span_exceeds_buffer");
        }
        if let Some((_, existing_rem)) = existing
            && win_rem <= existing_rem
        {
            // No wider committed window extends past the existing buffer; keep the existing
            // entry (for best-effort callers) or fail closed (for exact-span callers).
            return if require_full_span {
                Err("span_exceeds_buffer")
            } else {
                Ok(existing.expect("checked Some"))
            };
        }
        if !is_committed_readable_guest_range(query, win_start, win_size) {
            return fallback_existing("unreadable");
        }
        let clamp_min_len = if require_full_span {
            min_span
        } else {
            min_span.min(win_rem).max(1)
        };
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // Double-checked locking prevents duplicate concurrent imports of the same region.
        if let Some(res) = resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span) {
            return Ok(res);
        }
        if let Err(err) = self.try_import_clamped_slab_locked(
            &mut state.slabs,
            guest_va_usize,
            clamp_min_len,
            win_start,
            win_end,
            align,
        ) {
            if !matches!(err, "import_overlap" | "import_unsupported")
                || self
                    .try_create_guest_va_sync_fallback_locked(
                        &mut state,
                        guest_va,
                        clamp_min_len,
                        query,
                        err,
                    )
                    .is_err()
            {
                return fallback_existing(err);
            }
        }
        drop(state);
        if require_full_span {
            resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span)
                .ok_or("span_exceeds_buffer")
        } else {
            resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span)
                .or_else(|| resolve_any(&self.buffer_addrs, &*self.host, guest_va))
                .ok_or("import_failed")
        }
    }

    /// Resolve a covering host slab strictly owned by `self` for `[va .. va + size)`, or
    /// auto-import a gap-clamped committed readable Xbox UMA slab covering it.
    ///
    /// Returns `Some((slab_buf_id, va - slab_base))` only when `slab_buf_id` is owned by `self`,
    /// guaranteeing that any resource retaining `Arc<UmaAutoImporter>` strictly outlives the
    /// underlying host buffer. Never aliases unrelated entries in `BufferAddressRegistry`.
    pub(crate) fn resolve_or_import_slab(&self, va: u64, size: u64) -> Option<(BufferId, u64)> {
        if !self.is_xbox || va == 0 || size == 0 || size > self.max_window {
            return None;
        }
        let _ = va.checked_add(size)?;
        let align = self
            .host
            .host_memory_import_alignment()
            .filter(|&a| a != 0 && a.is_power_of_two())?;
        {
            let state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(hit) = Self::find_covering_slab(&state.slabs, va, size) {
                return Some(hit);
            }
        }
        let query = self.virtual_allocation_query.as_ref()?;
        self.memory_pinner.as_ref()?;
        let va_usize = usize::try_from(va).ok()?;
        let (span_base, span_size) =
            contiguous_committed_readable_span(query, va, size, self.max_window).ok()?;
        let (win_start, win_size) = compute_uma_auto_import_window_with_cap(
            va,
            size,
            span_base,
            span_size,
            align,
            self.max_window,
        )?;
        let win_end = win_start.checked_add(win_size)?;
        if win_end.saturating_sub(va) < size {
            return None;
        }
        if !is_committed_readable_guest_range(query, win_start, win_size) {
            return None;
        }
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(hit) = Self::find_covering_slab(&state.slabs, va, size) {
            return Some(hit);
        }
        let (slab_base, _slab_size, buf_id) = self
            .try_import_clamped_slab_locked(
                &mut state.slabs,
                va_usize,
                size,
                win_start,
                win_end,
                align,
            )
            .ok()?;
        Some((buf_id, va - slab_base))
    }

    /// Resolve a guest VA to `(BufferId, offset, remaining_size)` covering at least
    /// `min_span_bytes`, auto-importing a covering committed readable Xbox UMA window on miss.
    pub fn resolve_or_auto_import_buffer(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
    ) -> Result<(BufferId, u64, u64), &'static str> {
        self.ensure_imported(
            guest_va,
            min_span_bytes,
            true,
            |reg, _host, va, span| {
                reg.resolve_covering(va, span)
                    .map(|(id, off, rem)| ((id, off), rem))
            },
            |reg, _host, va| reg.resolve(va).map(|(id, off, rem)| ((id, off), rem)),
        )
        .map(|((id, off), rem)| (id, off, rem))
    }

    /// Resolve a guest VA to `(host_device_address, remaining_size)`, auto-importing a committed
    /// readable Xbox UMA window on miss or when a prior capped window ends before `min_span_bytes`
    /// inside a larger committed guest region.
    pub fn resolve_or_auto_import_host_address(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
    ) -> Result<(u64, u64), &'static str> {
        self.ensure_imported(
            guest_va,
            min_span_bytes,
            false,
            |reg, host, va, span| reg.resolve_host_address_covering(host, va, span),
            |reg, host, va| reg.resolve_host_address(host, va),
        )
    }
}

impl Drop for UmaAutoImporter {
    fn drop(&mut self) {
        let state = self
            .imported_regions
            .get_mut()
            .unwrap_or_else(|p| p.into_inner());
        if !state.slabs.is_empty() || !state.fallback_buffers.is_empty() {
            if self.host.wait_idle().is_ok() {
                // Dropping `OverlapFallbackBuffer` drops `Arc<ResourceInner>`, which destroys the
                // host Upload buffer before dropping `GuestVaSync`'s pin (or defers both until any
                // in-flight `UploadTracker::flush_all_mapped` releases its temporary `Arc`).
                for fb in state.fallback_buffers.drain(..) {
                    drop(fb.resource_inner);
                }
                for slab in state.slabs.drain(..) {
                    self.host.destroy_buffer(slab.buf_id);
                    drop(slab.pin);
                    drop(slab.range_guard);
                }
            } else {
                // Wait failed: leak both fallback `Arc<ResourceInner>` (which owns both the host
                // buffer handle and the `GuestVaSync` pin) and slab pins/guards so no live GPU
                // buffer or pinned guest range is torn down prematurely.
                for fb in state.fallback_buffers.drain(..) {
                    std::mem::forget(fb);
                }
                for slab in state.slabs.drain(..) {
                    std::mem::forget(slab.pin);
                    std::mem::forget(slab.range_guard);
                }
            }
        }
    }
}

/// Process-wide pointer-value-only registry of live `ID3D12GraphicsCommandList` COM objects.
///
/// The registry stores only `usize` pointer values. It is a leaf lock: no pointer is
/// dereferenced, no guest input is allocated from, and no host call or trace formatting happens
/// while the lock is held. Poisoned locks are recovered with `into_inner`.
static ACTIVE_CMDLISTS: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_cmdlists() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_CMDLISTS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_cmdlist(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_cmdlists()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key);
}

fn unregister_cmdlist(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_cmdlists()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&key);
}

fn is_active_cmdlist(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_cmdlists()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&key)
}

/// First vtable slot index of the nyxia-owned Xbox graphics-command-list discovery region.
///
/// Immediately follows the 60-slot (slots `0..=59`) canonical public
/// `ID3D12GraphicsCommandList` prefix from public Windows SDK 10.0.26100.0 `um/d3d12.h`.
pub const XBOX_CMDLIST_EXT_BASE_SLOT: u32 = 60;

/// Number of distinct traced discovery slots (slots `60..=255`) in the nyxia-owned tail.
pub const XBOX_CMDLIST_EXT_SLOT_COUNT: usize = 196;

/// First vtable slot index of the Xbox graphics-command-list discovery gap before
/// `SetDescriptorHeaps` (slots `27..=31`).
pub const XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT: u32 = 27;

/// Number of distinct traced discovery slots in the pre-`SetDescriptorHeaps` gap (`27..=31`).
pub const XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT: usize = 5;

/// First vtable slot index of the Xbox graphics-command-list tail after `ExecuteIndirect`
/// (slots `62..=255`).
pub const XBOX_CMDLIST_TAIL_BASE_SLOT: u32 = 62;

/// Number of slots in the Xbox graphics-command-list tail (`62..=255`, preserving handlers
/// at slots `131`, `132`, and `139`).
pub const XBOX_CMDLIST_TAIL_SLOT_COUNT: usize = 194;

/// Win64 ABI signature shared by every Xbox graphics-command-list tail entry.
///
/// Used by the 193 generic discovery stubs and the observed slot 131/132/139 handlers. The array
/// container passes `this` and three register words; the real handlers decode only the consumed
/// register positions proven by live observation and never dereference raw argument words.
pub type XboxGraphicsCommandListExtensionFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

/// `ID3D12GraphicsCommandList` Win64 COM vtable.
///
/// Slots `0..=59` are the canonical public `ID3D12GraphicsCommandList` prefix from public
/// Windows SDK 10.0.26100.0 `um/d3d12.h`: `IUnknown` (`0..=2`), `ID3D12Object` (`3..=6`),
/// `ID3D12DeviceChild` (`7`), `ID3D12CommandList` (`8`), and
/// `ID3D12GraphicsCommandList` (`9..=59`, `Close` through `ExecuteIndirect`). Slots `60..=255`
/// are a nyxia-owned tail (not a Microsoft/Xbox ABI claim): 193 distinct non-dereferencing
/// `E_NOTIMPL` discovery stubs traced once per slot under `NYXIA_TRACE_D3D12`, plus three observed
/// console-origin handlers for slots `131`, `132`, and `139` (`ResetX`) that validate live `this`
/// and bounded scalar/pointer-presence arguments without dereferencing raw argument words.
#[repr(C)]
pub struct ID3D12GraphicsCommandListVtbl {
    /// `IUnknown` base (slots `0..=2`).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (public slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (public slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (public slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (public slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (public slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12CommandList::GetType` (public slot 8).
    pub get_type:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE),
    /// `ID3D12GraphicsCommandList::Close` (public slot 9).
    pub close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT),
    /// `ID3D12GraphicsCommandList::Reset` (public slot 10).
    pub reset: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT
    ),
    /// `ID3D12GraphicsCommandList::ClearState` (public slot 11).
    pub clear_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::DrawInstanced` (public slot 12).
    pub draw_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::DrawIndexedInstanced` (public slot 13).
    pub draw_indexed_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, i32, u32)),
    /// `ID3D12GraphicsCommandList::Dispatch` (public slot 14).
    pub dispatch: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::CopyBufferRegion` (public slot 15).
    pub copy_buffer_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64)
    ),
    /// `ID3D12GraphicsCommandList::CopyTextureRegion` (public slot 16).
    pub copy_texture_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_TEXTURE_COPY_LOCATION,
            u32,
            u32,
            u32,
            *const D3D12_TEXTURE_COPY_LOCATION,
            *const D3D12_BOX,
        )
    ),
    /// `ID3D12GraphicsCommandList::CopyResource` (public slot 17).
    pub copy_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::CopyTiles` (public slot 18).
    ///
    /// Exact C signature: `void (ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*,
    /// const D3D12_TILE_REGION_SIZE*, ID3D12Resource*, UINT64, D3D12_TILE_COPY_FLAGS)`.
    pub copy_tiles: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *const c_void,
            *mut c_void,
            u64,
            u32,
        )
    ),
    /// `ID3D12GraphicsCommandList::ResolveSubresource` (public slot 19).
    ///
    /// Exact C signature: `void (ID3D12Resource*, UINT, ID3D12Resource*, UINT, DXGI_FORMAT)`.
    pub resolve_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, DXGI_FORMAT)
    ),
    /// `ID3D12GraphicsCommandList::IASetPrimitiveTopology` (public slot 20).
    pub ia_set_primitive_topology:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, D3D_PRIMITIVE_TOPOLOGY)),
    /// `ID3D12GraphicsCommandList::RSSetViewports` (public slot 21).
    pub rs_set_viewports:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_VIEWPORT)),
    /// `ID3D12GraphicsCommandList::RSSetScissorRects` (public slot 22).
    pub rs_set_scissor_rects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RECT)),
    /// `ID3D12GraphicsCommandList::OMSetBlendFactor` (public slot 23).
    pub om_set_blend_factor:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const [f32; 4])),
    /// `ID3D12GraphicsCommandList::OMSetStencilRef` (public slot 24).
    pub om_set_stencil_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetPipelineState` (public slot 25).
    pub set_pipeline_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::ResourceBarrier` (public slot 26).
    pub resource_barrier: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)
    ),
    /// `ID3D12GraphicsCommandList::ExecuteBundle` (public slot 27).
    ///
    /// Exact C signature: `void (ID3D12GraphicsCommandList*)`.
    pub execute_bundle: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetDescriptorHeaps` (public slot 28).
    pub set_descriptor_heaps:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootSignature` (public slot 29).
    pub set_compute_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootSignature` (public slot 30).
    pub set_graphics_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootDescriptorTable` (public slot 31).
    pub set_compute_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable` (public slot 32).
    pub set_graphics_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstant` (public slot 33).
    pub set_compute_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstant` (public slot 34).
    pub set_graphics_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstants` (public slot 35).
    pub set_compute_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants` (public slot 36).
    pub set_graphics_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRootConstantBufferView` (public slot 37).
    pub set_compute_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootConstantBufferView` (public slot 38).
    pub set_graphics_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootShaderResourceView` (public slot 39).
    pub set_compute_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView` (public slot 40).
    pub set_graphics_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView` (public slot 41).
    pub set_compute_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView` (public slot 42).
    pub set_graphics_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::IASetIndexBuffer` (public slot 43).
    pub ia_set_index_buffer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW)),
    /// `ID3D12GraphicsCommandList::IASetVertexBuffers` (public slot 44).
    pub ia_set_vertex_buffers: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)
    ),
    /// `ID3D12GraphicsCommandList::SOSetTargets` (public slot 45).
    ///
    /// Exact C signature: `void (UINT, UINT, const D3D12_STREAM_OUTPUT_BUFFER_VIEW*)`.
    pub so_set_targets:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void)),
    /// `ID3D12GraphicsCommandList::OMSetRenderTargets` (public slot 46).
    pub om_set_render_targets: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
            i32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearDepthStencilView` (public slot 47).
    pub clear_depth_stencil_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            D3D12_CLEAR_FLAGS,
            f32,
            u8,
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearRenderTargetView` (public slot 48).
    pub clear_render_target_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint` (public slot 49).
    ///
    /// Exact C signature: `void (D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
    /// ID3D12Resource*, const UINT[4], UINT, const D3D12_RECT*)`.
    pub clear_unordered_access_view_uint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [u32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat` (public slot 50).
    ///
    /// Exact C signature: `void (D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
    /// ID3D12Resource*, const FLOAT[4], UINT, const D3D12_RECT*)`.
    pub clear_unordered_access_view_float: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::DiscardResource` (public slot 51).
    ///
    /// Exact C signature: `void (ID3D12Resource*, const D3D12_DISCARD_REGION*)`.
    pub discard_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void)),
    /// `ID3D12GraphicsCommandList::BeginQuery` (public slot 52).
    ///
    /// Exact C signature: `void (ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)`.
    pub begin_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::EndQuery` (public slot 53).
    ///
    /// Exact C signature: `void (ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)`.
    pub end_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::ResolveQueryData` (public slot 54).
    ///
    /// Exact C signature: `void (ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT, UINT,
    /// ID3D12Resource*, UINT64)`.
    pub resolve_query_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64)
    ),
    /// `ID3D12GraphicsCommandList::SetPredication` (public slot 55).
    ///
    /// Exact C signature: `void (ID3D12Resource*, UINT64, D3D12_PREDICATION_OP)`.
    pub set_predication:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, u32)),
    /// `ID3D12GraphicsCommandList::SetMarker` (public slot 56).
    ///
    /// Exact C signature: `void (UINT, const void*, UINT)`.
    pub set_marker:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::BeginEvent` (public slot 57).
    ///
    /// Exact C signature: `void (UINT, const void*, UINT)`.
    pub begin_event:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::EndEvent` (public slot 58).
    pub end_event: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
    /// `ID3D12GraphicsCommandList::ExecuteIndirect` (public slot 59).
    ///
    /// Exact C signature: `void (ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64,
    /// ID3D12Resource*, UINT64)`.
    pub execute_indirect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64)
    ),
    /// Nyxia-owned tail for slots `60..=255` (offset 480, 1568 bytes).
    ///
    /// 193 distinct traced `E_NOTIMPL` discovery stubs plus the observed console-origin handlers
    /// at slots `131` (index 71), `132` (index 72), and `139` (index 79, `ResetX`); slots
    /// `60..=255` outside `131`/`132`/`139` are not attributed to an official Xbox method name or
    /// IID.
    pub xbox_discovery: [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT],
}

/// Xbox-origin `ID3D12GraphicsCommandList` Win64 COM vtable (256 slots, 2048 bytes).
///
/// Retains the standard slots `0..=26` (`IUnknown` through `ResourceBarrier`), inserts 5 distinct
/// traced non-dereferencing discovery stubs at slots `27..=31`, shifts `SetDescriptorHeaps`
/// through `SetPredication` by `+4` slots (`32..=59`), places a distinct traced discovery stub
/// at slot `60`, places `ExecuteIndirect` at slot `61`, and keeps the tail slots `62..=255`
/// (preserving observed console-origin handlers at slots `131`, `132`, and `139` `ResetX`).
#[repr(C)]
pub struct ID3D12XboxGraphicsCommandListVtbl {
    /// `IUnknown` base (slots `0..=2`).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12CommandList::GetType` (slot 8).
    pub get_type:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE),
    /// `ID3D12GraphicsCommandList::Close` (slot 9).
    pub close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT),
    /// `ID3D12GraphicsCommandList::Reset` (slot 10).
    pub reset: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT
    ),
    /// `ID3D12GraphicsCommandList::ClearState` (slot 11).
    pub clear_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::DrawInstanced` (slot 12).
    pub draw_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::DrawIndexedInstanced` (slot 13).
    pub draw_indexed_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, i32, u32)),
    /// `ID3D12GraphicsCommandList::Dispatch` (slot 14).
    pub dispatch: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::CopyBufferRegion` (slot 15).
    pub copy_buffer_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64)
    ),
    /// `ID3D12GraphicsCommandList::CopyTextureRegion` (slot 16).
    pub copy_texture_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_TEXTURE_COPY_LOCATION,
            u32,
            u32,
            u32,
            *const D3D12_TEXTURE_COPY_LOCATION,
            *const D3D12_BOX,
        )
    ),
    /// `ID3D12GraphicsCommandList::CopyResource` (slot 17).
    pub copy_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::CopyTiles` (slot 18).
    pub copy_tiles: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *const c_void,
            *mut c_void,
            u64,
            u32,
        )
    ),
    /// `ID3D12GraphicsCommandList::ResolveSubresource` (slot 19).
    pub resolve_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, DXGI_FORMAT)
    ),
    /// `ID3D12GraphicsCommandList::IASetPrimitiveTopology` (slot 20).
    pub ia_set_primitive_topology:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, D3D_PRIMITIVE_TOPOLOGY)),
    /// `ID3D12GraphicsCommandList::RSSetViewports` (slot 21).
    pub rs_set_viewports:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_VIEWPORT)),
    /// `ID3D12GraphicsCommandList::RSSetScissorRects` (slot 22).
    pub rs_set_scissor_rects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RECT)),
    /// `ID3D12GraphicsCommandList::OMSetBlendFactor` (slot 23).
    pub om_set_blend_factor:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const [f32; 4])),
    /// `ID3D12GraphicsCommandList::OMSetStencilRef` (slot 24).
    pub om_set_stencil_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetPipelineState` (slot 25).
    pub set_pipeline_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::ResourceBarrier` (slot 26).
    pub resource_barrier: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)
    ),
    /// Traced non-dereferencing Xbox discovery stubs (slots `27..=31`).
    pub xbox_pre_heaps_discovery:
        [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT],
    /// `ID3D12GraphicsCommandList::SetDescriptorHeaps` (Xbox slot 32).
    pub set_descriptor_heaps:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootSignature` (Xbox slot 33).
    pub set_compute_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootSignature` (Xbox slot 34).
    pub set_graphics_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootDescriptorTable` (Xbox slot 35).
    pub set_compute_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable` (Xbox slot 36).
    pub set_graphics_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstant` (Xbox slot 37).
    pub set_compute_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstant` (Xbox slot 38).
    pub set_graphics_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstants` (Xbox slot 39).
    pub set_compute_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants` (Xbox slot 40).
    pub set_graphics_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRootConstantBufferView` (Xbox slot 41).
    pub set_compute_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootConstantBufferView` (Xbox slot 42).
    pub set_graphics_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootShaderResourceView` (Xbox slot 43).
    pub set_compute_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView` (Xbox slot 44).
    pub set_graphics_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView` (Xbox slot 45).
    pub set_compute_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView` (Xbox slot 46).
    pub set_graphics_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::IASetIndexBuffer` (Xbox slot 47).
    pub ia_set_index_buffer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW)),
    /// `ID3D12GraphicsCommandList::IASetVertexBuffers` (Xbox slot 48).
    pub ia_set_vertex_buffers: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)
    ),
    /// `ID3D12GraphicsCommandList::SOSetTargets` (Xbox slot 49).
    pub so_set_targets:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void)),
    /// `ID3D12GraphicsCommandList::OMSetRenderTargets` (Xbox slot 50).
    pub om_set_render_targets: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
            i32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearDepthStencilView` (Xbox slot 51).
    pub clear_depth_stencil_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            D3D12_CLEAR_FLAGS,
            f32,
            u8,
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearRenderTargetView` (Xbox slot 52).
    pub clear_render_target_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint` (Xbox slot 53).
    pub clear_unordered_access_view_uint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [u32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat` (Xbox slot 54).
    pub clear_unordered_access_view_float: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::DiscardResource` (Xbox slot 55).
    pub discard_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void)),
    /// `ID3D12GraphicsCommandList::BeginQuery` (Xbox slot 56).
    pub begin_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::EndQuery` (Xbox slot 57).
    pub end_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::ResolveQueryData` (Xbox slot 58).
    pub resolve_query_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64)
    ),
    /// `ID3D12GraphicsCommandList::SetPredication` (Xbox slot 59).
    pub set_predication:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, u32)),
    /// Traced non-dereferencing Xbox discovery stub (slot 60).
    pub xbox_slot_60_discovery: XboxGraphicsCommandListExtensionFn,
    /// `ID3D12GraphicsCommandList::ExecuteIndirect` (Xbox slot 61).
    pub execute_indirect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64)
    ),
    /// Nyxia-owned tail for slots `62..=255` (offset 496, 1552 bytes), preserving observed
    /// console-origin handlers at slots `131` (index 69), `132` (index 70), and `139`
    /// (index 77, `ResetX`).
    pub xbox_discovery: [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_TAIL_SLOT_COUNT],
}

/// Owned replay record for one `HostGpu` command-list recording call.
///
/// Replayed onto a fresh one-shot [`CommandListId`] only when a closed D3D12 command list is
/// resubmitted (or appears more than once in the same `ExecuteCommandLists` batch), keeping the
/// first submit zero-overhead.
#[derive(Clone, Debug)]
enum ReplayOp {
    Barriers(Vec<Barrier>),
    CopyBuffer(BufferCopy),
    CopyTexture(TextureCopy),
    CopyBufferToTexture(BufferTextureCopy),
    CopyTextureToBuffer(BufferTextureCopy),
    FillBuffer(BufferFill),
    ClearColorTexture {
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    },
    ClearRenderTarget {
        view: TextureViewId,
        color: [f32; 4],
    },
    ClearDepthStencil {
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    },
    ClearDepthStencilPlanes {
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    },
    ResolveTexture(TextureResolve),
    BeginRenderPass {
        colors: Vec<ColorAttachment>,
        depth: Option<DepthAttachment>,
        area: Option<Rect>,
    },
    EndRenderPass,
    SetDescriptorHeaps(Vec<DescriptorHeapId>),
    BindGraphicsPipeline(GraphicsPipelineId),
    BindComputePipeline(ComputePipelineId),
    SetRootConstants {
        parameter: u32,
        data: Vec<u32>,
    },
    SetRootDescriptor(RootDescriptor),
    SetDescriptorTable {
        parameter: u32,
        ranges: Vec<DescriptorRange>,
    },
    SetViewports(Vec<Viewport>),
    SetScissors(Vec<ScissorRect>),
    SetBlendFactor([f32; 4]),
    SetStencilReference(u32),
    SetVertexBuffers {
        first_slot: u32,
        views: Vec<VertexBufferView>,
    },
    SetIndexBuffer(IndexBufferView),
    Draw(DrawArgs),
    DrawIndexed(DrawIndexedArgs),
    Dispatch(DispatchArgs),
}

impl ReplayOp {
    fn replay(&self, host: &dyn HostGpu, cmd: CommandListId) -> GpuResult<()> {
        match self {
            ReplayOp::Barriers(barriers) => host.barriers(cmd, barriers),
            ReplayOp::CopyBuffer(copy) => host.copy_buffer(cmd, copy),
            ReplayOp::CopyTexture(copy) => host.copy_texture(cmd, copy),
            ReplayOp::CopyBufferToTexture(copy) => host.copy_buffer_to_texture(cmd, copy),
            ReplayOp::CopyTextureToBuffer(copy) => host.copy_texture_to_buffer(cmd, copy),
            ReplayOp::FillBuffer(fill) => host.fill_buffer(cmd, fill),
            ReplayOp::ClearColorTexture {
                texture,
                subresource,
                color,
            } => host.clear_color_texture(cmd, *texture, *subresource, *color),
            ReplayOp::ClearRenderTarget { view, color } => {
                host.clear_render_target(cmd, *view, *color)
            }
            ReplayOp::ClearDepthStencil {
                view,
                depth,
                stencil,
            } => host.clear_depth_stencil(cmd, *view, *depth, *stencil),
            ReplayOp::ClearDepthStencilPlanes {
                view,
                depth,
                stencil,
            } => host.clear_depth_stencil_planes(cmd, *view, *depth, *stencil),
            ReplayOp::ResolveTexture(resolve) => host.resolve_texture(cmd, resolve),
            ReplayOp::BeginRenderPass {
                colors,
                depth,
                area,
            } => {
                let mut desc = RenderPassDesc::color(colors);
                if let Some(d) = *depth {
                    desc = desc.with_depth(d);
                }
                if let Some(r) = *area {
                    desc = desc.in_area(r);
                }
                host.begin_render_pass(cmd, &desc)
            }
            ReplayOp::EndRenderPass => host.end_render_pass(cmd),
            ReplayOp::SetDescriptorHeaps(heaps) => host.set_descriptor_heaps(cmd, heaps),
            ReplayOp::BindGraphicsPipeline(pipe) => host.bind_graphics_pipeline(cmd, *pipe),
            ReplayOp::BindComputePipeline(pipe) => host.bind_compute_pipeline(cmd, *pipe),
            ReplayOp::SetRootConstants { parameter, data } => {
                host.set_root_constants(cmd, RootConstants::new(*parameter, data))
            }
            ReplayOp::SetRootDescriptor(desc) => host.set_root_descriptor(cmd, *desc),
            ReplayOp::SetDescriptorTable { parameter, ranges } => {
                host.set_descriptor_table(cmd, DescriptorTable::new(*parameter, ranges))
            }
            ReplayOp::SetViewports(viewports) => host.set_viewports(cmd, viewports),
            ReplayOp::SetScissors(scissors) => host.set_scissors(cmd, scissors),
            ReplayOp::SetBlendFactor(factor) => host.set_blend_factor(cmd, *factor),
            ReplayOp::SetStencilReference(reference) => host.set_stencil_reference(cmd, *reference),
            ReplayOp::SetVertexBuffers { first_slot, views } => {
                host.set_vertex_buffers(cmd, *first_slot, views)
            }
            ReplayOp::SetIndexBuffer(view) => host.set_index_buffer(cmd, *view),
            ReplayOp::Draw(args) => host.draw(cmd, *args),
            ReplayOp::DrawIndexed(args) => host.draw_indexed(cmd, *args),
            ReplayOp::Dispatch(args) => host.dispatch(cmd, *args),
        }
    }
}

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `cmdlist_resubmit` trace lines.
const CMDLIST_RESUBMIT_TRACE_CAP: usize = 64;

/// Process-wide counter for `cmdlist_resubmit` trace lines; touched only when trace is enabled.
static CMDLIST_RESUBMIT_TRACE_COUNT: AtomicUsize = AtomicUsize::new(0);

fn trace_cmdlist_resubmit(ops: usize, empty: bool, status: &str) {
    if !d3d12_trace_enabled() {
        return;
    }
    if CMDLIST_RESUBMIT_TRACE_COUNT.load(Ordering::Relaxed) >= CMDLIST_RESUBMIT_TRACE_CAP {
        return;
    }
    if CMDLIST_RESUBMIT_TRACE_COUNT.fetch_add(1, Ordering::Relaxed) >= CMDLIST_RESUBMIT_TRACE_CAP {
        return;
    }
    eprintln!("[nyxia-d3d12] cmdlist_resubmit ops={ops} empty={empty} status={status}");
}

struct Segment {
    id: CommandListId,
    kind: CommandListKind,
    ended: bool,
    replay_ops: Vec<ReplayOp>,
}

const SPARSE_NULL_WRITE_CHUNK: usize = 4096;

struct BoundTable {
    heap: Arc<HeapEntry>,
    ranges: Vec<DescriptorRange>,
}

/// Lazily populate any still-`Empty` slots in `ranges` with a heap-type-appropriate null
/// descriptor before passing the ranges to `host.set_descriptor_table`.
///
/// The read-locked fast path allocates nothing and issues no host calls when every slot in
/// `ranges` is already populated. On the slow path the write lock is acquired and each slot is
/// re-checked so concurrently populated descriptors are never overwritten.
fn ensure_table_ranges_written(
    host: &dyn HostGpu,
    heap: &HeapEntry,
    ranges: &[DescriptorRange],
) -> GpuResult<()> {
    let Some(host_heap) = heap.host_heap else {
        return Ok(());
    };
    let null_desc = match heap.desc.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => Descriptor::Buffer(BufferView::raw(0, 0)),
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => Descriptor::Sampler(SamplerDesc::default()),
        _ => return Ok(()),
    };
    let has_empty = {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        let cap = (heap.desc.num_descriptors as usize).min(slots.len());
        let mut found = false;
        'scan: for range in ranges {
            let start = range.first as usize;
            let Some(end) = start.checked_add(range.count as usize) else {
                continue;
            };
            if end > cap {
                continue;
            }
            if slots[start..end]
                .iter()
                .any(|slot| matches!(slot, CpuDescriptorSlot::Empty))
            {
                found = true;
                break 'scan;
            }
        }
        found
    };
    if !has_empty {
        return Ok(());
    }

    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    let cap = (heap.desc.num_descriptors as usize).min(slots.len());
    let mut nulls: Vec<Descriptor> = Vec::new();
    for range in ranges {
        let start = range.first as usize;
        let Some(end) = start.checked_add(range.count as usize) else {
            continue;
        };
        if end > cap {
            continue;
        }
        let mut idx = start;
        while idx < end {
            if !matches!(slots[idx], CpuDescriptorSlot::Empty) {
                idx += 1;
                continue;
            }
            let run_start = idx;
            while idx < end && matches!(slots[idx], CpuDescriptorSlot::Empty) {
                idx += 1;
            }
            let mut cursor = run_start;
            while cursor < idx {
                let chunk_len = (idx - cursor).min(SPARSE_NULL_WRITE_CHUNK);
                if nulls.len() < chunk_len {
                    nulls.resize(chunk_len, null_desc);
                }
                let chunk_start_u32 = cursor as u32;
                let chunk_len_u32 = chunk_len as u32;
                host.write_descriptors(host_heap, chunk_start_u32, &nulls[..chunk_len])?;
                host.descriptors_written(DescriptorRange::new(
                    host_heap,
                    chunk_start_u32,
                    chunk_len_u32,
                ));
                for slot in &mut slots[cursor..cursor + chunk_len] {
                    *slot = CpuDescriptorSlot::Shader(null_desc);
                }
                cursor += chunk_len;
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct PhaseRootState {
    bound: bool,
    params: Vec<RootParamMeta>,
    constants: HashMap<u32, Vec<u32>>,
    descriptors: HashMap<u32, (u64, u64)>,
    tables: HashMap<u32, BoundTable>,
    dirty: bool,
}

impl PhaseRootState {
    fn clear(&mut self) {
        self.bound = false;
        self.params.clear();
        self.constants.clear();
        self.descriptors.clear();
        self.tables.clear();
        self.dirty = false;
    }

    fn replay(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        phase_name: &'static str,
        replay_ops: &mut Vec<ReplayOp>,
    ) -> GpuResult<()> {
        let mut first_err: Option<gantry_host_api::GpuError> = None;
        for (&param, words) in &self.constants {
            match host.set_root_constants(cmd, RootConstants::new(param, words)) {
                Ok(()) => replay_ops.push(ReplayOp::SetRootConstants {
                    parameter: param,
                    data: words.clone(),
                }),
                Err(e) => {
                    crate::trace::trace_cmdlist_root_flush_err(
                        phase_name,
                        "constants",
                        param,
                        crate::trace::classify_host_pipeline_error(&e),
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        for (&param, &(address, size)) in &self.descriptors {
            let desc = RootDescriptor {
                parameter: param,
                address,
                size,
            };
            match host.set_root_descriptor(cmd, desc) {
                Ok(()) => replay_ops.push(ReplayOp::SetRootDescriptor(desc)),
                Err(e) => {
                    crate::trace::trace_cmdlist_root_flush_err(
                        phase_name,
                        "descriptor",
                        param,
                        crate::trace::classify_host_pipeline_error(&e),
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        for (&param, bound) in &self.tables {
            if let Err(e) = ensure_table_ranges_written(host, &bound.heap, &bound.ranges) {
                crate::trace::trace_cmdlist_root_flush_err(
                    phase_name,
                    "table",
                    param,
                    crate::trace::classify_host_pipeline_error(&e),
                );
                if first_err.is_none() {
                    first_err = Some(e);
                }
                continue;
            }
            match host.set_descriptor_table(cmd, DescriptorTable::new(param, &bound.ranges)) {
                Ok(()) => replay_ops.push(ReplayOp::SetDescriptorTable {
                    parameter: param,
                    ranges: bound.ranges.clone(),
                }),
                Err(e) => {
                    crate::trace::trace_cmdlist_root_flush_err(
                        phase_name,
                        "table",
                        param,
                        crate::trace::classify_host_pipeline_error(&e),
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => {
                self.dirty = false;
                Ok(())
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct PendingB4g4r4a4Readback {
    staging_id: BufferId,
    staging_row_pitch: u32,
    staging_slice_pitch: u32,
    dst_res: Arc<ResourceInner>,
    dst_buf_id: BufferId,
    dst_base_off: u64,
    dst_row_pitch: u32,
    dst_slice_pitch: u64,
    extent: Extent3,
}

/// Deferred bottom-of-pipe guest-memory store recorded on Xbox command-list slots 71 and 72.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendingBottomOfPipeWrite {
    /// Atomic 32-bit `Release` store (`Write32BitValueBottomOfPipeX`, slot 71).
    U32 { address: u64, value: u32 },
    /// Atomic 64-bit `Release` store (`Write64BitValueBottomOfPipeX`, slot 72).
    U64 { address: u64, value: u64 },
}

struct PendingB4g4r4a4Submission {
    host: Arc<dyn HostGpu>,
    fence: FenceId,
    value: u64,
    readbacks: Vec<PendingB4g4r4a4Readback>,
}

static PENDING_B4G4R4A4_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING_B4G4R4A4_SUBMISSIONS: OnceLock<Mutex<Vec<PendingB4g4r4a4Submission>>> =
    OnceLock::new();
/// Serializes draining+repacking `B4G4R4A4` readbacks against destroying retired staging buffers
/// so a concurrent `Map()` repack can never read a destroyed staging buffer.
///
/// Lock order: `B4G4R4A4_REPACK_LOCK` -> `PENDING_B4G4R4A4_SUBMISSIONS`. Never hold either lock
/// while calling `HostGpu::wait_fence`.
static B4G4R4A4_REPACK_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn pending_b4g4r4a4_submissions() -> &'static Mutex<Vec<PendingB4g4r4a4Submission>> {
    PENDING_B4G4R4A4_SUBMISSIONS.get_or_init(|| Mutex::new(Vec::new()))
}

fn b4g4r4a4_repack_lock() -> &'static Mutex<()> {
    B4G4R4A4_REPACK_LOCK.get_or_init(|| Mutex::new(()))
}

fn repack_b4g4r4a4_readbacks(
    host: &dyn HostGpu,
    readbacks: &[PendingB4g4r4a4Readback],
) -> GpuResult<()> {
    for rb in readbacks {
        let src_row_bytes = rb.extent.width.checked_mul(4).ok_or(GpuError::OutOfRange)?;
        let dst_row_bytes = rb.extent.width.checked_mul(2).ok_or(GpuError::OutOfRange)?;
        let staging_span = u64::from(rb.extent.depth - 1)
            .checked_mul(u64::from(rb.staging_slice_pitch))
            .and_then(|v| {
                v.checked_add(
                    u64::from(rb.extent.height - 1).checked_mul(u64::from(rb.staging_row_pitch))?,
                )
            })
            .and_then(|v| v.checked_add(u64::from(src_row_bytes)))
            .filter(|&n| usize::try_from(n).is_ok())
            .ok_or(GpuError::OutOfRange)?;
        let mut src_bytes = vec![0u8; staging_span as usize];
        let mut mapped = host.map_buffer(rb.staging_id, 0, staging_span)?;
        let read_res = mapped.read(0, &mut src_bytes);
        host.unmap_buffer(mapped);
        read_res?;
        let mut packed_row = vec![0u8; dst_row_bytes as usize];
        for z in 0..u64::from(rb.extent.depth) {
            for y in 0..u64::from(rb.extent.height) {
                let src_off = (z * u64::from(rb.staging_slice_pitch)
                    + y * u64::from(rb.staging_row_pitch)) as usize;
                let src_end = src_off + src_row_bytes as usize;
                pack_b8g8r8a8_to_b4g4r4a4(&src_bytes[src_off..src_end], &mut packed_row);
                let dst_off = rb
                    .dst_base_off
                    .checked_add(
                        z.checked_mul(rb.dst_slice_pitch)
                            .ok_or(GpuError::OutOfRange)?,
                    )
                    .and_then(|v| v.checked_add(y.checked_mul(u64::from(rb.dst_row_pitch))?))
                    .ok_or(GpuError::OutOfRange)?;
                rb.dst_res
                    .write_readback_bytes(rb.dst_buf_id, dst_off, &packed_row)?;
            }
        }
    }
    Ok(())
}

/// Return whether any deferred `DXGI_FORMAT_B4G4R4A4_UNORM` readback repacks are currently
/// pending or actively repacking.
pub(crate) fn has_pending_b4g4r4a4_readbacks() -> bool {
    PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) != 0
}

/// Register a submitted batch of `DXGI_FORMAT_B4G4R4A4_UNORM` readbacks bound to a queue-owned
/// shared timeline fence that must not be destroyed when the readback entry drains.
pub(crate) fn enqueue_b4g4r4a4_readbacks_shared(
    host: Arc<dyn HostGpu>,
    fence: FenceId,
    value: u64,
    readbacks: Vec<PendingB4g4r4a4Readback>,
) {
    if readbacks.is_empty() {
        return;
    }
    let mut guard = pending_b4g4r4a4_submissions()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    guard.push(PendingB4g4r4a4Submission {
        host,
        fence,
        value,
        readbacks,
    });
    PENDING_B4G4R4A4_COUNT.fetch_add(1, Ordering::Release);
}

fn flush_b4g4r4a4_readbacks_for_fence_locked(
    host: &Arc<dyn HostGpu>,
    fence: FenceId,
    completed_value: u64,
) {
    let ready: Vec<PendingB4g4r4a4Submission> = {
        let mut guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut i = 0;
        let mut drained = Vec::new();
        while i < guard.len() {
            let hits = Arc::ptr_eq(&guard[i].host, host)
                && guard[i].fence == fence
                && guard[i].value <= completed_value;
            if hits {
                drained.push(guard.remove(i));
            } else {
                i += 1;
            }
        }
        drained
    };
    if ready.is_empty() {
        return;
    }
    for sub in &ready {
        let _ = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks);
    }
    PENDING_B4G4R4A4_COUNT.fetch_sub(ready.len(), Ordering::Release);
}

/// Drain and repack any pending `B4G4R4A4` readbacks bound to `(host, fence)` with
/// `sub.value <= completed_value` after the caller has already confirmed fence completion.
pub(crate) fn flush_b4g4r4a4_readbacks_for_fence(
    host: &Arc<dyn HostGpu>,
    fence: FenceId,
    completed_value: u64,
) {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    flush_b4g4r4a4_readbacks_for_fence_locked(host, fence, completed_value);
}

/// Ensure any pending `B4G4R4A4` readbacks bound to `(host, fence)` with
/// `sub.value <= completed_value` finish repacking before destroying retired scratch/staging
/// buffers.
pub(crate) fn destroy_retired_buffers_after_b4g4r4a4(
    host: &Arc<dyn HostGpu>,
    fence: FenceId,
    completed_value: u64,
    buffers: &[BufferId],
) {
    if buffers.is_empty() {
        return;
    }
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        for &buf_id in buffers {
            host.destroy_buffer(buf_id);
        }
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    flush_b4g4r4a4_readbacks_for_fence_locked(host, fence, completed_value);
    for &buf_id in buffers {
        host.destroy_buffer(buf_id);
    }
}

/// Discard any pending `B4G4R4A4` readbacks bound to `(host, fence)` when a queue completion
/// worker aborts due to device loss or shutdown before fence completion is confirmed.
pub(crate) fn drop_b4g4r4a4_readbacks_for_fence(host: &Arc<dyn HostGpu>, fence: FenceId) {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = pending_b4g4r4a4_submissions()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let before = guard.len();
    guard.retain(|sub| !(Arc::ptr_eq(&sub.host, host) && sub.fence == fence));
    let removed = before - guard.len();
    if removed > 0 {
        PENDING_B4G4R4A4_COUNT.fetch_sub(removed, Ordering::Release);
    }
}

/// Non-blockingly repack and retire any pending `B4G4R4A4` readbacks on `host` whose submission
/// fence has reached completion.
pub(crate) fn flush_ready_b4g4r4a4_readbacks(host: &Arc<dyn HostGpu>) {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let ready: Vec<PendingB4g4r4a4Submission> = {
        let mut guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut i = 0;
        let mut drained = Vec::new();
        while i < guard.len() {
            let is_ready = Arc::ptr_eq(&guard[i].host, host)
                && guard[i]
                    .host
                    .fence_value(guard[i].fence)
                    .is_ok_and(|v| v >= guard[i].value);
            if is_ready {
                drained.push(guard.remove(i));
            } else {
                i += 1;
            }
        }
        drained
    };
    if ready.is_empty() {
        return;
    }
    for sub in &ready {
        let _ = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks);
    }
    PENDING_B4G4R4A4_COUNT.fetch_sub(ready.len(), Ordering::Release);
}

/// Wait only on the submission fences of pending `B4G4R4A4` readbacks targeting `buf_id` and
/// repack them before the caller reads the mapped buffer.
pub(crate) fn flush_b4g4r4a4_readbacks_for_buffer(
    host: &Arc<dyn HostGpu>,
    buf_id: BufferId,
) -> GpuResult<()> {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return Ok(());
    }
    let targets: Vec<(FenceId, u64)> = {
        let guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut out: Vec<(FenceId, u64)> = Vec::new();
        for sub in guard.iter() {
            if Arc::ptr_eq(&sub.host, host)
                && sub.readbacks.iter().any(|rb| rb.dst_buf_id == buf_id)
            {
                if let Some((_, val)) = out.iter_mut().find(|(f, _)| *f == sub.fence) {
                    *val = (*val).max(sub.value);
                } else {
                    out.push((sub.fence, sub.value));
                }
            }
        }
        out
    };
    if targets.is_empty() {
        // Wait for any in-flight repack that already drained a matching entry to finish writing.
        if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) != 0 {
            let _repack_guard = b4g4r4a4_repack_lock()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
        }
        return Ok(());
    }
    let mut first_err = None;
    let mut confirmed: Vec<(FenceId, u64)> = Vec::new();
    for (fence, value) in targets {
        match host.wait_fence(fence, value, None) {
            Ok(()) => confirmed.push((fence, value)),
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if !confirmed.is_empty() {
        let _repack_guard = b4g4r4a4_repack_lock()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let matching: Vec<PendingB4g4r4a4Submission> = {
            let mut guard = pending_b4g4r4a4_submissions()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut i = 0;
            let mut drained = Vec::new();
            while i < guard.len() {
                let hits = Arc::ptr_eq(&guard[i].host, host)
                    && guard[i].readbacks.iter().any(|rb| rb.dst_buf_id == buf_id)
                    && confirmed
                        .iter()
                        .any(|&(f, v)| guard[i].fence == f && guard[i].value <= v);
                if hits {
                    drained.push(guard.remove(i));
                } else {
                    i += 1;
                }
            }
            drained
        };
        if !matching.is_empty() {
            for sub in &matching {
                if let Err(e) = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks)
                    && first_err.is_none()
                {
                    first_err = Some(e);
                }
            }
            PENDING_B4G4R4A4_COUNT.fetch_sub(matching.len(), Ordering::Release);
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Drain and repack any pending `B4G4R4A4` readbacks referencing `staging_ids` after GPU
/// quiescence (`wait_idle`) has been confirmed, prior to destroying those staging buffers.
fn flush_b4g4r4a4_readbacks_for_staging(host: &Arc<dyn HostGpu>, staging_ids: &[BufferId]) {
    if staging_ids.is_empty() || PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let matching: Vec<PendingB4g4r4a4Submission> = {
        let mut guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut i = 0;
        let mut drained = Vec::new();
        while i < guard.len() {
            let hits = Arc::ptr_eq(&guard[i].host, host)
                && guard[i]
                    .readbacks
                    .iter()
                    .any(|rb| staging_ids.contains(&rb.staging_id));
            if hits {
                drained.push(guard.remove(i));
            } else {
                i += 1;
            }
        }
        drained
    };
    if matching.is_empty() {
        return;
    }
    for sub in &matching {
        let _ = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks);
    }
    PENDING_B4G4R4A4_COUNT.fetch_sub(matching.len(), Ordering::Release);
}

struct Recording {
    list_type: D3D12_COMMAND_LIST_TYPE,
    segments: Vec<Segment>,
    /// Temporary upload staging buffers referenced by recorded commands (e.g. `ClearUAV`,
    /// `RECTLIST`/`QUADLIST` draw lowering, and `CopyTextureRegion`).
    ///
    /// Kept alive until `Reset` or `Drop`, then retired non-blockingly on the submitting queue's
    /// monotonic timeline fence (or destroyed immediately if never submitted).
    scratch_buffers: Vec<BufferId>,
    /// Per-queue `(reaper, latest_ticket)` pairs for submissions that executed this recording
    /// while `scratch_buffers` was non-empty.
    scratch_retire_tickets: Vec<(Arc<crate::queue::ScratchBufferReaper>, u64)>,
    /// Deferred `B8G8R8A8_UNORM` -> `DXGI_FORMAT_B4G4R4A4_UNORM` texture-to-buffer repacks.
    ///
    /// Retained until `Reset` or `Drop` (matching `scratch_buffers`) so closed command-list
    /// resubmission repacks consistently after each execution.
    pending_b4g4r4a4_readbacks: Vec<PendingB4g4r4a4Readback>,
    /// Xbox placed texture state transitions recorded on this command list, applied only after
    /// `HostGpu::submit` succeeds so unsubmitted or reset barriers never corrupt tracked state.
    pending_xbox_texture_transitions:
        Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
    /// Per-resource subresource-0 texture layout/state transitions recorded on this command list,
    /// committed only after `HostGpu::submit` succeeds so unsubmitted or reset lists never
    /// mutate live `ResourceInner` state. Stored as `Weak` so unsubmitted or un-reset command
    /// lists never keep destroyed resources alive.
    pending_texture_state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
    /// Bottom-of-pipe guest-memory writes recorded via Xbox slots 71 and 72.
    ///
    /// Snapshotted on submit (so resubmission re-triggers them) and cleared on `Reset`,
    /// `ClearState`, and `Drop`.
    pending_bop_writes: Vec<PendingBottomOfPipeWrite>,
    /// Shader-visible descriptor table ranges bound on Xbox-origin command lists.
    ///
    /// Cleared on `Reset` and `ClearState`; mirrored immediately in `record_root_table` and
    /// again (alongside full shader-visible heap scans) before `HostGpu::submit`.
    bound_table_ranges: Vec<(Arc<HeapEntry>, u32, u32)>,
    closed: bool,
    submitted_since_reset: bool,
    in_pass: bool,
    bound_rtvs: Vec<TextureViewId>,
    bound_rtv0_dims: Option<(u32, u32)>,
    bound_rtv0_tex_id: Option<TextureId>,
    last_drawn_rtv0: Option<Weak<ResourceInner>>,
    bound_dsv: Option<TextureViewId>,
    compute_root: PhaseRootState,
    graphics_root: PhaseRootState,
    compute_pso: Option<ComputePipelineId>,
    graphics_pso: Option<Arc<GraphicsPipelineTemplate>>,
    bound_graphics_variant: Option<GraphicsPipelineId>,
    topology: Option<PrimitiveTopology>,
    raw_topology: D3D_PRIMITIVE_TOPOLOGY,
    descriptor_heaps: Vec<DescriptorHeapId>,
    viewports: Vec<Viewport>,
    scissors: Vec<ScissorRect>,
    stencil_ref: Option<u32>,
    blend_factor: Option<[f32; 4]>,
    vertex_buffers: Vec<(u32, Vec<VertexBufferView>)>,
    guest_vertex_buffers: BTreeMap<u32, (VertexBufferView, D3D12_VERTEX_BUFFER_VIEW)>,
    index_buffer: Option<IndexBufferView>,
    guest_index_buffer: Option<(IndexBufferView, D3D12_INDEX_BUFFER_VIEW)>,
    last_error: Option<gantry_host_api::GpuError>,
    /// Last validated slot-131 scalar flag pair, or `None` after creation/reset/clear.
    ext_slot_131: Option<(u32, u32)>,
    /// Last validated slot-132 scalar flag word, or `None` after creation/reset/clear.
    ext_slot_132: Option<u32>,
    /// Accepted slot-131 call count since creation/reset/clear.
    ext_slot_131_accepted: u64,
    /// Accepted slot-132 call count since creation/reset/clear.
    ext_slot_132_accepted: u64,
}

impl Recording {
    fn active_segment(&self) -> Option<&Segment> {
        self.segments.last()
    }

    fn record_err(&mut self, res: GpuResult<()>) {
        if let Err(e) = res {
            if self.last_error.is_none() {
                self.last_error = Some(e);
            }
        }
    }

    fn push_replay_op(&mut self, op: ReplayOp) {
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.push(op);
        }
    }

    fn record_op(&mut self, res: GpuResult<()>, op: ReplayOp) {
        if res.is_ok() {
            self.push_replay_op(op);
        } else {
            self.record_err(res);
        }
    }

    fn flush_graphics_root(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
    ) -> Result<(), &'static str> {
        if self.graphics_pso.is_none() {
            return Err("no_graphics_pipeline");
        }
        if !self.graphics_root.dirty {
            return Ok(());
        }
        let mut ops = Vec::new();
        let res = self.graphics_root.replay(host, cmd, "graphics", &mut ops);
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.extend(ops);
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err(Err(e));
                Err(reason)
            }
        }
    }

    fn flush_compute_root(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
    ) -> Result<(), &'static str> {
        if self.compute_pso.is_none() {
            return Err("no_compute_pipeline");
        }
        if !self.compute_root.dirty {
            return Ok(());
        }
        let mut ops = Vec::new();
        let res = self.compute_root.replay(host, cmd, "compute", &mut ops);
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.extend(ops);
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err(Err(e));
                Err(reason)
            }
        }
    }

    fn ensure_graphics_variant(&mut self, host: &dyn HostGpu, cmd: CommandListId) {
        let Some(tmpl) = &self.graphics_pso else {
            return;
        };
        let wanted_topo = self.topology.unwrap_or(tmpl.base_topology);
        match tmpl.get_or_create(host, wanted_topo) {
            Ok(pipe_id) => {
                if self.bound_graphics_variant != Some(pipe_id) {
                    let r = host.bind_graphics_pipeline(cmd, pipe_id);
                    self.record_op(r, ReplayOp::BindGraphicsPipeline(pipe_id));
                    self.bound_graphics_variant = Some(pipe_id);
                    self.graphics_root.dirty = true;
                }
            }
            Err(e) => self.record_err(Err(e)),
        }
    }

    fn replay_dynamic_om_state(&mut self, host: &dyn HostGpu, cmd: CommandListId) {
        let features = host.features();
        if let Some(f) = self.blend_factor
            && features.blend_factor
        {
            let r = host.set_blend_factor(cmd, f);
            self.record_op(r, ReplayOp::SetBlendFactor(f));
        }
        if let Some(s) = self.stencil_ref
            && features.stencil_reference
        {
            let r = host.set_stencil_reference(cmd, s);
            self.record_op(r, ReplayOp::SetStencilReference(s));
        }
    }

    fn ensure_segment_kind(
        &mut self,
        host: &dyn HostGpu,
        wanted: CommandListKind,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        if let Some(seg) = self.segments.last() {
            if seg.kind == wanted && !seg.ended {
                return Some(seg.id);
            }
        }
        // End current pass and current segment if switching kind on a DIRECT list.
        if self.in_pass {
            if let Some(seg) = self.segments.last() {
                let r = host.end_render_pass(seg.id);
                self.record_op(r, ReplayOp::EndRenderPass);
            }
            self.in_pass = false;
        }
        if let Some(seg) = self.segments.last_mut() {
            if !seg.ended {
                let seg_id = seg.id;
                seg.ended = true;
                let r = host.end_command_list(seg_id);
                self.record_err(r);
            }
        }
        match host.create_command_list(wanted) {
            Ok(id) => {
                if let Err(e) = host.begin_command_list(id) {
                    self.record_err(Err(e));
                    host.destroy_command_list(id);
                    return None;
                }
                self.segments.push(Segment {
                    id,
                    kind: wanted,
                    ended: false,
                    replay_ops: Vec::new(),
                });
                // Replay retained state onto the newly created segment.
                if !self.descriptor_heaps.is_empty() && host.features().descriptor_heap_roots {
                    let r = host.set_descriptor_heaps(id, &self.descriptor_heaps);
                    if r.is_ok() {
                        let heaps = self.descriptor_heaps.clone();
                        self.push_replay_op(ReplayOp::SetDescriptorHeaps(heaps));
                    } else {
                        self.record_err(r);
                    }
                }
                match wanted {
                    CommandListKind::Compute => {
                        if let Some(pso) = self.compute_pso {
                            let r = host.bind_compute_pipeline(id, pso);
                            self.record_op(r, ReplayOp::BindComputePipeline(pso));
                        }
                        self.compute_root.dirty = true;
                    }
                    CommandListKind::Graphics => {
                        self.bound_graphics_variant = None;
                        self.ensure_graphics_variant(host, id);
                        self.graphics_root.dirty = true;
                        if !self.viewports.is_empty() {
                            let r = host.set_viewports(id, &self.viewports);
                            if r.is_ok() {
                                let vps = self.viewports.clone();
                                self.push_replay_op(ReplayOp::SetViewports(vps));
                            } else {
                                self.record_err(r);
                            }
                        }
                        if !self.scissors.is_empty() {
                            let r = host.set_scissors(id, &self.scissors);
                            if r.is_ok() {
                                let scs = self.scissors.clone();
                                self.push_replay_op(ReplayOp::SetScissors(scs));
                            } else {
                                self.record_err(r);
                            }
                        }
                        self.replay_dynamic_om_state(host, id);
                        let mut vb_err = None;
                        let mut ok_vbs = Vec::new();
                        for (slot, views) in &self.vertex_buffers {
                            match host.set_vertex_buffers(id, *slot, views) {
                                Ok(()) => ok_vbs.push(ReplayOp::SetVertexBuffers {
                                    first_slot: *slot,
                                    views: views.clone(),
                                }),
                                Err(e) => {
                                    vb_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if let Some(seg) = self.segments.last_mut() {
                            seg.replay_ops.extend(ok_vbs);
                        }
                        if let Some(e) = vb_err {
                            self.record_err(Err(e));
                        }
                        if let Some(ib) = self.index_buffer {
                            let r = host.set_index_buffer(id, ib);
                            self.record_op(r, ReplayOp::SetIndexBuffer(ib));
                        }
                    }
                    CommandListKind::Copy => {}
                }
                Some(id)
            }
            Err(e) => {
                self.record_err(Err(e));
                None
            }
        }
    }

    fn end_pass_if_active(&mut self, host: &dyn HostGpu) {
        if self.in_pass {
            if let Some(seg) = self.active_segment() {
                let r = host.end_render_pass(seg.id);
                self.record_op(r, ReplayOp::EndRenderPass);
            }
            self.in_pass = false;
        }
    }

    fn ensure_pass_open(&mut self, host: &dyn HostGpu) -> Option<CommandListId> {
        let cmd = self.ensure_segment_kind(host, CommandListKind::Graphics)?;
        self.ensure_graphics_variant(host, cmd);
        if !self.in_pass {
            if self.bound_rtvs.is_empty() && self.bound_dsv.is_none() {
                return Some(cmd);
            }
            let colors: Vec<ColorAttachment> = self
                .bound_rtvs
                .iter()
                .map(|&v| ColorAttachment::load(v))
                .collect();
            let depth = self.bound_dsv.map(|v| DepthAttachment {
                view: v,
                depth_load: LoadOp::Load,
                depth_store: StoreOp::Store,
                stencil_load: LoadOp::Load,
                stencil_store: StoreOp::Store,
                clear_depth: 0.0,
                clear_stencil: 0,
                read_only: false,
                stencil_read_only: None,
            });
            let mut desc = RenderPassDesc::color(&colors);
            if let Some(d) = depth {
                desc = desc.with_depth(d);
            }
            if let Err(e) = host.begin_render_pass(cmd, &desc) {
                self.record_err(Err(e));
                return None;
            }
            self.push_replay_op(ReplayOp::BeginRenderPass {
                colors,
                depth,
                area: None,
            });
            self.in_pass = true;
            // Re-apply dynamic viewport/scissor state inside the newly opened render pass.
            if !self.viewports.is_empty() {
                let r = host.set_viewports(cmd, &self.viewports);
                if r.is_ok() {
                    let vps = self.viewports.clone();
                    self.push_replay_op(ReplayOp::SetViewports(vps));
                } else {
                    self.record_err(r);
                }
            }
            if !self.scissors.is_empty() {
                let r = host.set_scissors(cmd, &self.scissors);
                if r.is_ok() {
                    let scs = self.scissors.clone();
                    self.push_replay_op(ReplayOp::SetScissors(scs));
                } else {
                    self.record_err(r);
                }
            }
            self.replay_dynamic_om_state(host, cmd);
        }
        Some(cmd)
    }

    fn vb_slot_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (start_slot, views) in &self.vertex_buffers {
            for i in 0..views.len() {
                if let Some(slot) = start_slot.checked_add(i as u32) {
                    if slot < 32 {
                        mask |= 1u32 << slot;
                    }
                }
            }
        }
        mask
    }

    fn draw_diag_info(
        &self,
        kind: &'static str,
        ordinal: u64,
        count: u32,
        instance_count: u32,
        first: u32,
        base_vertex: i32,
    ) -> crate::trace::DrawDiagInfo {
        let (cull, front_ccw, depth_test, stencil_test, blend0, wmask0, int_vfmt) =
            if let Some(pso) = self.graphics_pso.as_ref() {
                let cull = match pso.raster.cull {
                    gantry_host_api::pipeline::CullMode::None => "none",
                    gantry_host_api::pipeline::CullMode::Front => "front",
                    gantry_host_api::pipeline::CullMode::Back => "back",
                };
                let front_ccw =
                    pso.raster.front_face == gantry_host_api::pipeline::FrontFace::CounterClockwise;
                let (blend0, wmask0) = pso
                    .render_targets
                    .first()
                    .map_or((false, 0), |rt| (rt.blend.enabled, rt.write_mask.bits()));
                let int_vfmt = pso.vertices.iter().any(|v| {
                    use gantry_host_api::pipeline::VertexFormat as Vf;
                    matches!(
                        v.format,
                        Vf::Uint8x2
                            | Vf::Sint8x2
                            | Vf::Uint8x4
                            | Vf::Sint8x4
                            | Vf::Uint16
                            | Vf::Sint16
                            | Vf::Uint16x2
                            | Vf::Sint16x2
                            | Vf::Uint16x4
                            | Vf::Sint16x4
                            | Vf::Uint32
                            | Vf::Uint32x2
                            | Vf::Uint32x3
                            | Vf::Uint32x4
                            | Vf::Sint32
                            | Vf::Sint32x2
                            | Vf::Sint32x3
                            | Vf::Sint32x4
                    )
                });
                (
                    cull,
                    front_ccw,
                    pso.depth.test,
                    pso.depth.stencil.is_some(),
                    blend0,
                    wmask0,
                    int_vfmt,
                )
            } else {
                ("none", false, false, false, false, 0, false)
            };
        let vp0 = self.viewports.first().map(|vp| {
            (
                vp.x as i32,
                vp.y as i32,
                vp.width.max(0.0) as u32,
                vp.height.max(0.0) as u32,
            )
        });
        let sc0 = self
            .scissors
            .first()
            .map(|sc| (sc.x, sc.y, sc.width, sc.height));
        crate::trace::DrawDiagInfo {
            kind,
            ordinal,
            count,
            instance_count,
            first,
            base_vertex,
            has_pipeline: self.graphics_pso.is_some(),
            has_root_sig: self.graphics_root.bound,
            rtv_count: u8::try_from(self.bound_rtvs.len()).unwrap_or(u8::MAX),
            has_dsv: self.bound_dsv.is_some(),
            vb_slot_mask: self.vb_slot_mask(),
            has_ib: self.index_buffer.is_some(),
            viewport_count: u8::try_from(self.viewports.len()).unwrap_or(u8::MAX),
            scissor_count: u8::try_from(self.scissors.len()).unwrap_or(u8::MAX),
            root_constants_count: u8::try_from(self.graphics_root.constants.len())
                .unwrap_or(u8::MAX),
            root_descriptors_count: u8::try_from(self.graphics_root.descriptors.len())
                .unwrap_or(u8::MAX),
            root_tables_count: u8::try_from(self.graphics_root.tables.len()).unwrap_or(u8::MAX),
            first_rtv_dims: self.bound_rtv0_dims,
            cull,
            front_ccw,
            depth_test,
            stencil_test,
            stencil_ref: self.stencil_ref.unwrap_or(0),
            blend0,
            wmask0,
            int_vfmt,
            raw_topo: self.raw_topology,
            vp0,
            sc0,
            rtv0_tex_id: self.bound_rtv0_tex_id.map(opaque_texture_id),
        }
    }

    fn dispatch_diag_info(
        &self,
        ordinal: u64,
        x: u32,
        y: u32,
        z: u32,
    ) -> crate::trace::DispatchDiagInfo {
        crate::trace::DispatchDiagInfo {
            ordinal,
            x,
            y,
            z,
            has_pipeline: self.compute_pso.is_some(),
            has_root_sig: self.compute_root.bound,
            root_constants_count: u8::try_from(self.compute_root.constants.len())
                .unwrap_or(u8::MAX),
            root_descriptors_count: u8::try_from(self.compute_root.descriptors.len())
                .unwrap_or(u8::MAX),
            root_tables_count: u8::try_from(self.compute_root.tables.len()).unwrap_or(u8::MAX),
        }
    }

    fn collect_rectlist_vb_slots(&self) -> (Vec<u32>, Vec<VertexElement>) {
        let Some(pso) = self.graphics_pso.as_ref() else {
            return (Vec::new(), Vec::new());
        };
        let mut slots = Vec::new();
        // Always include slot 0 when bound so callers with empty or slot-0 input layouts lower.
        if self.guest_vertex_buffers.contains_key(&0) && !pso.per_instance_slots.contains(&0) {
            slots.push(0);
        }
        for elem in &pso.vertices {
            if !pso.per_instance_slots.contains(&elem.buffer_slot)
                && !slots.contains(&elem.buffer_slot)
                && self.guest_vertex_buffers.contains_key(&elem.buffer_slot)
            {
                slots.push(elem.buffer_slot);
            }
        }
        (slots, pso.vertices.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_and_draw_expanded_rectlist(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        expanded_slots: Vec<(u32, VertexBufferView, Vec<u8>)>,
        expanded_vertex_count: u32,
        instance_count: u32,
        first_instance: u32,
    ) -> TopoLowerOutcome {
        let mut staged: Vec<(u32, VertexBufferView, BufferId, u64)> =
            Vec::with_capacity(expanded_slots.len());
        for (slot, orig_vb, data) in expanded_slots {
            let Ok(byte_len) = u64::try_from(data.len()) else {
                for (_, _, buf_id, _) in staged {
                    host.destroy_buffer(buf_id);
                }
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            match upload_temp_buffer(
                host,
                BufferUsage {
                    vertex: true,
                    ..BufferUsage::NONE
                },
                &data,
            ) {
                Ok(buf_id) => staged.push((slot, orig_vb, buf_id, byte_len)),
                Err(_) => {
                    for (_, _, buf_id, _) in staged {
                        host.destroy_buffer(buf_id);
                    }
                    return TopoLowerOutcome::Fallback("temp_buffer_alloc_failed");
                }
            }
        }
        // Retain all temporary vertex buffers until `Reset`/`Drop` (guarded by `wait_idle`)
        // so closed command-list resubmission remains valid and `VkHost` never destroys in-flight
        // buffers prematurely.
        for &(_, _, buf_id, _) in &staged {
            self.scratch_buffers.push(buf_id);
        }

        let mut bound_for_restore: Vec<(u32, VertexBufferView)> = Vec::with_capacity(staged.len());
        let mut bind_err: Option<GpuError> = None;
        for (slot, orig_vb, buf_id, byte_len) in staged {
            let temp_vb = VertexBufferView {
                buffer: buf_id,
                offset: 0,
                stride: orig_vb.stride,
                size: byte_len,
            };
            let res = host.set_vertex_buffers(cmd, slot, &[temp_vb]);
            match res {
                Ok(()) => {
                    self.push_replay_op(ReplayOp::SetVertexBuffers {
                        first_slot: slot,
                        views: vec![temp_vb],
                    });
                    bound_for_restore.push((slot, orig_vb));
                }
                Err(e) => {
                    bind_err = Some(e);
                    break;
                }
            }
        }

        let draw_res = if let Some(e) = bind_err {
            Err(e)
        } else {
            let args = DrawArgs {
                vertex_count: expanded_vertex_count,
                instance_count,
                first_vertex: 0,
                first_instance,
            };
            let res = host.draw(cmd, args);
            if res.is_ok() {
                self.push_replay_op(ReplayOp::Draw(args));
            }
            res
        };

        // Immediately restore every overwritten VB slot on both live host and replay ops.
        for (slot, orig_vb) in bound_for_restore {
            let restore_res = host.set_vertex_buffers(cmd, slot, &[orig_vb]);
            if restore_res.is_ok() {
                self.push_replay_op(ReplayOp::SetVertexBuffers {
                    first_slot: slot,
                    views: vec![orig_vb],
                });
            } else {
                self.record_err(restore_res);
            }
        }

        TopoLowerOutcome::Handled(draw_res)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_draw_xbox_rectlist_instanced(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        query: Option<&crate::exports::VirtualAllocationQueryCallback>,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if vertex_count < 3 || !vertex_count.is_multiple_of(3) {
            return TopoLowerOutcome::Fallback("invalid_vertex_count");
        }
        let Some(expanded_vertex_count) = vertex_count.checked_mul(2) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(query) = query else {
            return TopoLowerOutcome::Fallback("no_virtual_query");
        };
        let (slots, elements) = self.collect_rectlist_vb_slots();
        if !slots.contains(&0) {
            return TopoLowerOutcome::Fallback("no_readable_vb");
        }
        let rect_count = (vertex_count / 3) as usize;
        let max_buf = host.features().max_buffer_bytes;
        let mut expanded_slots = Vec::with_capacity(slots.len());
        for slot in slots {
            let Some(&(orig_vb, guest_vb)) = self.guest_vertex_buffers.get(&slot) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let stride = guest_vb.stride_in_bytes;
            if stride == 0 {
                return TopoLowerOutcome::Fallback("zero_stride");
            }
            let Some(start_off) = u64::from(start_vertex).checked_mul(u64::from(stride)) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            let Some(src_len) = u64::from(vertex_count).checked_mul(u64::from(stride)) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            let Some(src_end) = start_off.checked_add(src_len) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if src_end > u64::from(guest_vb.size_in_bytes) {
                return TopoLowerOutcome::Fallback("vb_out_of_bounds");
            }
            let Some(expanded_len) =
                u64::from(expanded_vertex_count).checked_mul(u64::from(stride))
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if expanded_len > max_buf {
                return TopoLowerOutcome::Fallback("temp_buffer_too_large");
            }
            let Some(base_va) = guest_vb.buffer_location.checked_add(start_off) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if !is_committed_readable_guest_range(query, base_va, src_len) {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            }
            let Ok(base_addr) = usize::try_from(base_va) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let Ok(src_len_usize) = usize::try_from(src_len) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[base_addr .. base_addr + src_len_usize)` is committed, CPU-readable, and bounded
            // by `isize::MAX`.
            let src = unsafe { std::slice::from_raw_parts(base_addr as *const u8, src_len_usize) };
            let slot_elems: Vec<VertexElement> = elements
                .iter()
                .copied()
                .filter(|e| e.buffer_slot == slot)
                .collect();
            let Some(expanded) =
                expand_rectlist_vertex_data(src, stride as usize, rect_count, &slot_elems)
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            expanded_slots.push((slot, orig_vb, expanded));
        }
        self.bind_and_draw_expanded_rectlist(
            host,
            cmd,
            expanded_slots,
            expanded_vertex_count,
            instance_count,
            start_instance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_draw_xbox_rectlist_indexed(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        query: Option<&crate::exports::VirtualAllocationQueryCallback>,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if index_count < 3 || !index_count.is_multiple_of(3) {
            return TopoLowerOutcome::Fallback("invalid_index_count");
        }
        let Some(expanded_vertex_count) = index_count.checked_mul(2) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(query) = query else {
            return TopoLowerOutcome::Fallback("no_virtual_query");
        };
        let Some((_, guest_ib)) = self.guest_index_buffer else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Some(idx_fmt) = dxgi_to_index_format(guest_ib.format) else {
            return TopoLowerOutcome::Fallback("unsupported_index_format");
        };
        let idx_size = match idx_fmt {
            IndexFormat::Uint16 => 2u64,
            IndexFormat::Uint32 => 4u64,
        };
        let Some(ib_start_off) = u64::from(start_index).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_len) = u64::from(index_count).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_end) = ib_start_off.checked_add(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if ib_end > u64::from(guest_ib.size_in_bytes) {
            return TopoLowerOutcome::Fallback("ib_out_of_bounds");
        }
        let Some(ib_va) = guest_ib.buffer_location.checked_add(ib_start_off) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if !is_committed_readable_guest_range(query, ib_va, ib_len) {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        }
        let Ok(ib_addr) = usize::try_from(ib_va) else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Ok(ib_len_usize) = usize::try_from(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        // SAFETY: `is_committed_readable_guest_range` verified that
        // `[ib_addr .. ib_addr + ib_len_usize)` is committed, CPU-readable, and bounded by
        // `isize::MAX`.
        let ib_bytes = unsafe { std::slice::from_raw_parts(ib_addr as *const u8, ib_len_usize) };
        let mut indices = Vec::with_capacity(index_count as usize);
        let mut max_vidx = 0u32;
        match idx_fmt {
            IndexFormat::Uint16 => {
                for chunk in ib_bytes.chunks_exact(2) {
                    let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let vidx_i64 = i64::from(raw) + i64::from(base_vertex);
                    let Ok(vidx) = u32::try_from(vidx_i64) else {
                        return TopoLowerOutcome::Fallback("index_out_of_bounds");
                    };
                    max_vidx = max_vidx.max(vidx);
                    indices.push(vidx);
                }
            }
            IndexFormat::Uint32 => {
                for chunk in ib_bytes.chunks_exact(4) {
                    let raw = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let vidx_i64 = i64::from(raw) + i64::from(base_vertex);
                    let Ok(vidx) = u32::try_from(vidx_i64) else {
                        return TopoLowerOutcome::Fallback("index_out_of_bounds");
                    };
                    max_vidx = max_vidx.max(vidx);
                    indices.push(vidx);
                }
            }
        }

        let (slots, elements) = self.collect_rectlist_vb_slots();
        if !slots.contains(&0) {
            return TopoLowerOutcome::Fallback("no_readable_vb");
        }
        let Some(needed_verts) = u64::from(max_vidx).checked_add(1) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let rect_count = (index_count / 3) as usize;
        let max_buf = host.features().max_buffer_bytes;
        let mut expanded_slots = Vec::with_capacity(slots.len());
        for slot in slots {
            let Some(&(orig_vb, guest_vb)) = self.guest_vertex_buffers.get(&slot) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let stride = guest_vb.stride_in_bytes;
            if stride == 0 {
                return TopoLowerOutcome::Fallback("zero_stride");
            }
            let Some(src_len) = needed_verts.checked_mul(u64::from(stride)) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if src_len > u64::from(guest_vb.size_in_bytes) {
                return TopoLowerOutcome::Fallback("vb_out_of_bounds");
            }
            let Some(expanded_len) =
                u64::from(expanded_vertex_count).checked_mul(u64::from(stride))
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if expanded_len > max_buf {
                return TopoLowerOutcome::Fallback("temp_buffer_too_large");
            }
            if !is_committed_readable_guest_range(query, guest_vb.buffer_location, src_len) {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            }
            let Ok(base_addr) = usize::try_from(guest_vb.buffer_location) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let Ok(src_len_usize) = usize::try_from(src_len) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[base_addr .. base_addr + src_len_usize)` is committed, CPU-readable, and bounded
            // by `isize::MAX`.
            let src = unsafe { std::slice::from_raw_parts(base_addr as *const u8, src_len_usize) };
            let stride_usize = stride as usize;
            let Some(gathered_len) = (index_count as usize).checked_mul(stride_usize) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            let mut gathered = Vec::with_capacity(gathered_len);
            for &vidx in &indices {
                let off = (vidx as usize) * stride_usize;
                gathered.extend_from_slice(&src[off..off + stride_usize]);
            }
            let slot_elems: Vec<VertexElement> = elements
                .iter()
                .copied()
                .filter(|e| e.buffer_slot == slot)
                .collect();
            let Some(expanded) =
                expand_rectlist_vertex_data(&gathered, stride_usize, rect_count, &slot_elems)
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            expanded_slots.push((slot, orig_vb, expanded));
        }
        self.bind_and_draw_expanded_rectlist(
            host,
            cmd,
            expanded_slots,
            expanded_vertex_count,
            instance_count,
            start_instance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_and_draw_temp_ib(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        idx_bytes: &[u8],
        format: IndexFormat,
        index_count: u32,
        instance_count: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        let Ok(byte_len) = u64::try_from(idx_bytes.len()) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if byte_len > host.features().max_buffer_bytes {
            return TopoLowerOutcome::Fallback("temp_buffer_too_large");
        }
        let Ok(ib_buf_id) = upload_temp_buffer(
            host,
            BufferUsage {
                index: true,
                ..BufferUsage::NONE
            },
            idx_bytes,
        ) else {
            return TopoLowerOutcome::Fallback("temp_buffer_alloc_failed");
        };
        // Retain the temporary index buffer until `Reset`/`Drop` (guarded by `wait_idle`).
        self.scratch_buffers.push(ib_buf_id);
        let temp_ib = IndexBufferView {
            buffer: ib_buf_id,
            offset: 0,
            size: byte_len,
            format,
        };
        let bind_res = host.set_index_buffer(cmd, temp_ib);
        let draw_res = match bind_res {
            Ok(()) => {
                self.push_replay_op(ReplayOp::SetIndexBuffer(temp_ib));
                let args = DrawIndexedArgs {
                    index_count,
                    instance_count,
                    first_index: 0,
                    base_vertex,
                    first_instance: start_instance,
                };
                let res = host.draw_indexed(cmd, args);
                if res.is_ok() {
                    self.push_replay_op(ReplayOp::DrawIndexed(args));
                }
                if let Some(orig_ib) = self.index_buffer {
                    let restore_res = host.set_index_buffer(cmd, orig_ib);
                    if restore_res.is_ok() {
                        self.push_replay_op(ReplayOp::SetIndexBuffer(orig_ib));
                    } else {
                        self.record_err(restore_res);
                    }
                }
                res
            }
            Err(e) => Err(e),
        };
        TopoLowerOutcome::Handled(draw_res)
    }

    fn try_draw_xbox_quadlist_instanced(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if vertex_count < 4 || !vertex_count.is_multiple_of(4) {
            return TopoLowerOutcome::Fallback("invalid_vertex_count");
        }
        let Ok(base_vertex) = i32::try_from(start_vertex) else {
            return TopoLowerOutcome::Fallback("start_vertex_overflow");
        };
        let quads = vertex_count / 4;
        let Some(index_count) = quads.checked_mul(6) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(idx_bytes) = build_quadlist_u32_indices(quads) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        self.bind_and_draw_temp_ib(
            host,
            cmd,
            &idx_bytes,
            IndexFormat::Uint32,
            index_count,
            instance_count,
            base_vertex,
            start_instance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_draw_xbox_quadlist_indexed(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        query: Option<&crate::exports::VirtualAllocationQueryCallback>,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if index_count < 4 || !index_count.is_multiple_of(4) {
            return TopoLowerOutcome::Fallback("invalid_index_count");
        }
        let quads = index_count / 4;
        let Some(expanded_index_count) = quads.checked_mul(6) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(query) = query else {
            return TopoLowerOutcome::Fallback("no_virtual_query");
        };
        let Some((_, guest_ib)) = self.guest_index_buffer else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Some(idx_fmt) = dxgi_to_index_format(guest_ib.format) else {
            return TopoLowerOutcome::Fallback("unsupported_index_format");
        };
        let idx_size = match idx_fmt {
            IndexFormat::Uint16 => 2u64,
            IndexFormat::Uint32 => 4u64,
        };
        let Some(ib_start_off) = u64::from(start_index).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_len) = u64::from(index_count).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_end) = ib_start_off.checked_add(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if ib_end > u64::from(guest_ib.size_in_bytes) {
            return TopoLowerOutcome::Fallback("ib_out_of_bounds");
        }
        let Some(ib_va) = guest_ib.buffer_location.checked_add(ib_start_off) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if !is_committed_readable_guest_range(query, ib_va, ib_len) {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        }
        let Ok(ib_addr) = usize::try_from(ib_va) else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Ok(ib_len_usize) = usize::try_from(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        // SAFETY: `is_committed_readable_guest_range` verified that
        // `[ib_addr .. ib_addr + ib_len_usize)` is committed, CPU-readable, and bounded by
        // `isize::MAX`.
        let ib_bytes = unsafe { std::slice::from_raw_parts(ib_addr as *const u8, ib_len_usize) };
        let Some(expanded_bytes) = expand_quadlist_indices(ib_bytes, idx_fmt, quads) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        self.bind_and_draw_temp_ib(
            host,
            cmd,
            &expanded_bytes,
            idx_fmt,
            expanded_index_count,
            instance_count,
            base_vertex,
            start_instance,
        )
    }
}

enum TopoLowerOutcome {
    Handled(GpuResult<()>),
    Fallback(&'static str),
}

fn upload_temp_buffer(host: &dyn HostGpu, usage: BufferUsage, data: &[u8]) -> GpuResult<BufferId> {
    let size = u64::try_from(data.len()).map_err(|_| GpuError::OutOfMemory)?;
    if size == 0 || size > host.features().max_buffer_bytes {
        return Err(GpuError::OutOfMemory);
    }
    let desc = BufferDesc::new(size, usage).in_memory(MemoryClass::Upload);
    let buf_id = host.create_buffer(&desc)?;
    let write_res = host.map_buffer(buf_id, 0, size).and_then(|mut mapped| {
        let r = mapped.write(0, data);
        host.unmap_buffer(mapped);
        r
    });
    if let Err(e) = write_res {
        host.destroy_buffer(buf_id);
        return Err(e);
    }
    Ok(buf_id)
}

/// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, ±0, ±Inf, NaN).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = u32::from(mant);
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (u32::from(mant) << 13))
    } else {
        let f_exp = ((i32::from(exp) - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (u32::from(mant) << 13))
    }
}

/// Exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even.
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let raw_exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    let exp = raw_exp as i32 - 127 + 15;
    if raw_exp == 0xFF {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut h_mant = m >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }
    let half = 0x1000u32;
    let rem = mant & 0x1FFFu32;
    let mut h_mant = mant >> 13;
    let mut h_exp = exp as u16;
    if rem > half || (rem == half && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | (h_exp << 10) | (h_mant as u16)
}

fn compute_rectlist_v3_attr(
    v0: &[u8],
    v1: &[u8],
    v2: &[u8],
    v3: &mut [u8],
    offset: usize,
    format: VertexFormat,
) {
    let elem_size = format.size() as usize;
    let Some(end) = offset.checked_add(elem_size) else {
        return;
    };
    if end > v0.len() || end > v1.len() || end > v2.len() || end > v3.len() {
        return;
    }
    match format {
        VertexFormat::Float32
        | VertexFormat::Float32x2
        | VertexFormat::Float32x3
        | VertexFormat::Float32x4 => {
            let comps = elem_size / 4;
            for c in 0..comps {
                let off = offset + c * 4;
                let a = f32::from_le_bytes(v0[off..off + 4].try_into().unwrap());
                let b = f32::from_le_bytes(v1[off..off + 4].try_into().unwrap());
                let d = f32::from_le_bytes(v2[off..off + 4].try_into().unwrap());
                v3[off..off + 4].copy_from_slice(&(a + d - b).to_le_bytes());
            }
        }
        VertexFormat::Float16 | VertexFormat::Float16x2 | VertexFormat::Float16x4 => {
            let comps = elem_size / 2;
            for c in 0..comps {
                let off = offset + c * 2;
                let a = f16_to_f32(u16::from_le_bytes([v0[off], v0[off + 1]]));
                let b = f16_to_f32(u16::from_le_bytes([v1[off], v1[off + 1]]));
                let d = f16_to_f32(u16::from_le_bytes([v2[off], v2[off + 1]]));
                v3[off..off + 2].copy_from_slice(&f32_to_f16(a + d - b).to_le_bytes());
            }
        }
        VertexFormat::Unorm8x2 | VertexFormat::Unorm8x4 => {
            for c in 0..elem_size {
                let off = offset + c;
                let val = i32::from(v0[off]) + i32::from(v2[off]) - i32::from(v1[off]);
                v3[off] = val.clamp(0, 255) as u8;
            }
        }
        VertexFormat::Snorm8x2 | VertexFormat::Snorm8x4 => {
            for c in 0..elem_size {
                let off = offset + c;
                let a = i32::from((v0[off] as i8).max(-127));
                let b = i32::from((v1[off] as i8).max(-127));
                let d = i32::from((v2[off] as i8).max(-127));
                v3[off] = (a + d - b).clamp(-127, 127) as i8 as u8;
            }
        }
        VertexFormat::Unorm16 | VertexFormat::Unorm16x2 | VertexFormat::Unorm16x4 => {
            let comps = elem_size / 2;
            for c in 0..comps {
                let off = offset + c * 2;
                let a = i32::from(u16::from_le_bytes([v0[off], v0[off + 1]]));
                let b = i32::from(u16::from_le_bytes([v1[off], v1[off + 1]]));
                let d = i32::from(u16::from_le_bytes([v2[off], v2[off + 1]]));
                let val = (a + d - b).clamp(0, 65535) as u16;
                v3[off..off + 2].copy_from_slice(&val.to_le_bytes());
            }
        }
        VertexFormat::Snorm16 | VertexFormat::Snorm16x2 | VertexFormat::Snorm16x4 => {
            let comps = elem_size / 2;
            for c in 0..comps {
                let off = offset + c * 2;
                let a = i32::from((i16::from_le_bytes([v0[off], v0[off + 1]])).max(-32767));
                let b = i32::from((i16::from_le_bytes([v1[off], v1[off + 1]])).max(-32767));
                let d = i32::from((i16::from_le_bytes([v2[off], v2[off + 1]])).max(-32767));
                let val = (a + d - b).clamp(-32767, 32767) as i16;
                v3[off..off + 2].copy_from_slice(&val.to_le_bytes());
            }
        }
        // Integer and packed formats preserve the v0 copy unchanged.
        _ => {}
    }
}

/// Expand `rect_count` console `RECTLIST` triples `(v0, v1, v2)` into `rect_count * 6`
/// triangle-list vertices `(v0, v1, v2, v0, v2, v3)` with `v3 = v0 + v2 - v1`.
fn expand_rectlist_vertex_data(
    src: &[u8],
    stride: usize,
    rect_count: usize,
    elements: &[VertexElement],
) -> Option<Vec<u8>> {
    if stride == 0 {
        return None;
    }
    let rect_src_bytes = stride.checked_mul(3)?;
    let total_src_bytes = rect_count.checked_mul(rect_src_bytes)?;
    if src.len() < total_src_bytes {
        return None;
    }
    let rect_dst_bytes = stride.checked_mul(6)?;
    let total_dst_bytes = rect_count.checked_mul(rect_dst_bytes)?;
    let mut dst = vec![0u8; total_dst_bytes];
    for r in 0..rect_count {
        let s = r * rect_src_bytes;
        let d = r * rect_dst_bytes;
        let v0 = &src[s..s + stride];
        let v1 = &src[s + stride..s + 2 * stride];
        let v2 = &src[s + 2 * stride..s + 3 * stride];
        // Triangle 0: (v0, v1, v2)
        dst[d..d + stride].copy_from_slice(v0);
        dst[d + stride..d + 2 * stride].copy_from_slice(v1);
        dst[d + 2 * stride..d + 3 * stride].copy_from_slice(v2);
        // Triangle 1: (v0, v2, v3)
        dst[d + 3 * stride..d + 4 * stride].copy_from_slice(v0);
        dst[d + 4 * stride..d + 5 * stride].copy_from_slice(v2);
        let v3 = &mut dst[d + 5 * stride..d + 6 * stride];
        v3.copy_from_slice(v0);
        for elem in elements {
            compute_rectlist_v3_attr(v0, v1, v2, v3, elem.offset as usize, elem.format);
        }
    }
    Some(dst)
}

/// Generate little-endian `Uint32` triangle-list indices for `quads` console `QUADLIST` quads:
/// each quad `(b, b+1, b+2, b+3)` becomes `(b, b+1, b+2, b, b+2, b+3)`.
fn build_quadlist_u32_indices(quads: u32) -> Option<Vec<u8>> {
    let index_count = quads.checked_mul(6)?;
    let byte_len = (index_count as usize).checked_mul(4)?;
    let mut out = Vec::with_capacity(byte_len);
    for q in 0..quads {
        let base = q * 4;
        for idx in [base, base + 1, base + 2, base, base + 2, base + 3] {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }
    Some(out)
}

/// Expand `quads` groups of 4 guest indices `(a, b, c, d)` into `quads * 6` triangle-list indices
/// `(a, b, c, a, c, d)` preserving the index element width (`Uint16` or `Uint32`).
fn expand_quadlist_indices(src: &[u8], format: IndexFormat, quads: u32) -> Option<Vec<u8>> {
    let elem_size = match format {
        IndexFormat::Uint16 => 2usize,
        IndexFormat::Uint32 => 4usize,
    };
    let in_quad_bytes = elem_size.checked_mul(4)?;
    let total_in_bytes = (quads as usize).checked_mul(in_quad_bytes)?;
    if src.len() < total_in_bytes {
        return None;
    }
    let out_quad_bytes = elem_size.checked_mul(6)?;
    let total_out_bytes = (quads as usize).checked_mul(out_quad_bytes)?;
    let mut out = Vec::with_capacity(total_out_bytes);
    for q in 0..(quads as usize) {
        let base = q * in_quad_bytes;
        let a = &src[base..base + elem_size];
        let b = &src[base + elem_size..base + 2 * elem_size];
        let c = &src[base + 2 * elem_size..base + 3 * elem_size];
        let d = &src[base + 3 * elem_size..base + 4 * elem_size];
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        out.extend_from_slice(c);
        out.extend_from_slice(a);
        out.extend_from_slice(c);
        out.extend_from_slice(d);
    }
    Some(out)
}

/// Read-only diagnostic snapshot of tracked Xbox command-list extension slot 131/132 state.
///
/// Mirrors only decoded, bounded scalar state observed on live console command-list calls. It
/// contains no guest pointers or raw addresses and has no setter; tracked values and counters
/// are cleared on list creation, `Reset`, and `ClearState`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XboxCmdlistExtStateSnapshot {
    /// Last accepted slot-131 first consumed scalar word (`rdx` low 32 bits), if any.
    pub slot_131_a1: Option<u32>,
    /// Last accepted slot-131 second consumed scalar word (`r8` low 32 bits), if any.
    pub slot_131_a2: Option<u32>,
    /// Last accepted slot-132 consumed scalar flag word (`rdx` low 32 bits), if any.
    pub slot_132_a1: Option<u32>,
    /// Accepted slot-131 call count since creation, reset, or clear-state.
    pub slot_131_accepted: u64,
    /// Accepted slot-132 call count since creation, reset, or clear-state.
    pub slot_132_accepted: u64,
}

/// Inner state of `ID3D12GraphicsCommandList`.
#[repr(C)]
pub struct CommandListState {
    /// Zeroed inline-header scratchpad mapped to COM object offsets `+0x10..+0x810`.
    ///
    /// Inline fast paths compare the `u64` at `[this + 0x18]` against the `u64` at `[this + 0x30]`
    /// and fall back to virtual dispatch when `0 >= 0`, while higher offsets (including `+0x140`
    /// and `+0x544..+0x564`) absorb inline state writes without corrupting Rust fields.
    inline_header_scratch: [AtomicU64; 256],
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Descriptor registry.
    pub descriptors: Arc<DescriptorRegistry>,
    /// Buffer VA registry.
    pub buffer_addrs: Arc<BufferAddressRegistry>,
    /// Live Xbox slot-133 dual depth+UAV texture registry.
    pub dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    /// Shared Xbox UMA guest-VA auto-importer retaining pins past `DeviceState` drop.
    pub uma_importer: Option<Arc<UmaAutoImporter>>,
    /// True for Xbox-origin command lists (fail-closed guest-VA translation).
    is_xbox: bool,
    recording: Mutex<Recording>,
    /// Exact COM object address of this instance (zero before registration).
    com_this: AtomicUsize,
}

impl CommandListState {
    /// Re-zero the inline-header scratchpad so `[this + 0x18]` and `[this + 0x30]` stay `0`
    /// across command-list reuse.
    fn zero_inline_header_scratch(&self) {
        for word in &self.inline_header_scratch {
            word.store(0, Ordering::Relaxed);
        }
    }

    /// Collect closed [`CommandListId`] segments for `ExecuteCommandLists`.
    pub fn collect_closed_segments(&self) -> Option<Vec<CommandListId>> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed {
            return None;
        }
        Some(guard.segments.iter().map(|s| s.id).collect())
    }

    /// Collect closed [`CommandListId`] segments for `ExecuteCommandLists` together with
    /// whether this command list had already been handed to `HostGpu::submit` since creation or
    /// its last `Reset`.
    ///
    /// Does not mutate `submitted_since_reset`; callers must invoke [`Self::mark_submitted`]
    /// only after the entire submission batch has been validated and is being submitted.
    pub fn collect_closed_segments_with_resubmit(&self) -> Option<(Vec<CommandListId>, bool)> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed {
            return None;
        }
        Some((
            guard.segments.iter().map(|s| s.id).collect(),
            guard.submitted_since_reset,
        ))
    }

    /// Record that this command list has been handed to `HostGpu::submit` since creation or
    /// its last `Reset`.
    pub fn mark_submitted(&self) {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.submitted_since_reset = true;
    }

    /// Return whether this command list holds temporary scratch buffers requiring timeline-fence
    /// retirement after queue submission.
    pub(crate) fn has_scratch_buffers(&self) -> bool {
        !self
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .scratch_buffers
            .is_empty()
    }

    /// Record that this command list's current scratch buffers were submitted on `reaper`'s queue
    /// at monotonic timeline `ticket`. Repeated submissions on the same queue advance `ticket`
    /// in place to the latest submission.
    pub(crate) fn record_scratch_retire(
        &self,
        reaper: Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if guard.scratch_buffers.is_empty() {
            return;
        }
        if let Some((_, existing)) = guard
            .scratch_retire_tickets
            .iter_mut()
            .find(|(r, _)| Arc::ptr_eq(r, &reaper))
        {
            *existing = (*existing).max(ticket);
        } else {
            guard.scratch_retire_tickets.push((reaper, ticket));
        }
    }

    #[cfg(test)]
    pub(crate) fn push_scratch_buffer_for_test(&self, buf_id: BufferId) {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .scratch_buffers
            .push(buf_id);
    }

    #[cfg(test)]
    pub(crate) fn push_b4g4r4a4_readback_for_test(
        &self,
        staging_id: BufferId,
        dst_res: Arc<ResourceInner>,
        dst_buf_id: BufferId,
        width: u32,
        height: u32,
    ) {
        let staging_row_pitch = width * 4;
        let staging_slice_pitch = staging_row_pitch * height;
        let dst_row_pitch = width * 2;
        let dst_slice_pitch = u64::from(dst_row_pitch) * u64::from(height);
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_b4g4r4a4_readbacks
            .push(PendingB4g4r4a4Readback {
                staging_id,
                staging_row_pitch,
                staging_slice_pitch,
                dst_res,
                dst_buf_id,
                dst_base_off: 0,
                dst_row_pitch,
                dst_slice_pitch,
                extent: Extent3 {
                    width,
                    height,
                    depth: 1,
                },
            });
    }

    /// Snapshot any pending texture-to-buffer `DXGI_FORMAT_B4G4R4A4_UNORM` readback repacks
    /// recorded on this command list so resubmission enqueues them per submission without
    /// blocking `ExecuteCommandLists`.
    pub(crate) fn snapshot_pending_b4g4r4a4_readbacks(&self) -> Vec<PendingB4g4r4a4Readback> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.pending_b4g4r4a4_readbacks.clone()
    }

    /// Apply recorded Xbox placed texture state transitions after `HostGpu::submit` succeeds.
    pub(crate) fn apply_xbox_texture_state_transitions(&self) {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        for (backing, sub_opt, after) in &guard.pending_xbox_texture_transitions {
            backing.update_tracked_state_range(*sub_opt, *after);
        }
    }

    /// Apply recorded per-resource subresource-0 texture layout/state transitions after
    /// `HostGpu::submit` succeeds.
    pub(crate) fn apply_texture_state_transitions(&self) {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        for (inner_weak, after) in &guard.pending_texture_state_transitions {
            if let Some(inner) = inner_weak.upgrade() {
                inner.set_tracked_texture_state(*after);
            }
        }
    }

    /// Return a weak reference to the last RTV0 resource drawn on this command list (trace-only).
    pub(crate) fn last_drawn_rtv0(&self) -> Option<Weak<ResourceInner>> {
        if !crate::trace::d3d12_trace_enabled() {
            return None;
        }
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_drawn_rtv0
            .clone()
    }

    /// Snapshot shader-visible descriptor table ranges bound on this Xbox command list so
    /// `queue_execute_command_lists` can mirror post-bind CPU copies with `source=table` before
    /// the full shader-visible heap scan.
    pub(crate) fn snapshot_bound_table_ranges(&self) -> Vec<(Arc<HeapEntry>, u32, u32)> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.bound_table_ranges.clone()
    }

    /// Snapshot pending bottom-of-pipe guest-memory writes so closed command-list resubmission
    /// re-triggers them after each execution completes on the GPU.
    pub(crate) fn snapshot_pending_bop_writes(&self) -> Vec<PendingBottomOfPipeWrite> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.pending_bop_writes.clone()
    }

    /// Resolve the active `GuestMemoryPinner` from the command list's Xbox UMA importer or the
    /// current `D3D12RuntimeContext` so deferred bottom-of-pipe writes hold a live writable pin.
    pub(crate) fn memory_pinner(&self) -> Option<Arc<dyn crate::exports::GuestMemoryPinner>> {
        self.uma_importer
            .as_ref()
            .and_then(|u| u.memory_pinner.clone())
            .or_else(|| {
                crate::exports::D3D12RuntimeContext::current()
                    .and_then(|ctx| ctx.memory_pinner.clone())
            })
    }

    /// Materialize fresh one-shot [`CommandListId`] segments by replaying the recorded host
    /// command stream onto newly created command lists.
    ///
    /// For closed empty command lists (no recorded host operations), materializes a single fresh
    /// empty one-shot command list (`create` + `begin` + `end`) so D3D12 submission and
    /// device-lost/failure semantics are preserved without double-submitting a spent handle.
    /// On error, any command lists created during this call are destroyed before returning.
    ///
    /// Returned handles are not retained on this command list; callers must destroy every
    /// returned handle via [`HostGpu::destroy_command_list`] immediately after submitting them
    /// (or if the batch is aborted prior to submission).
    pub fn materialize_replay_segments(&self) -> GpuResult<Vec<CommandListId>> {
        let (snapshot, total_ops, empty): (Vec<(CommandListKind, Vec<ReplayOp>)>, usize, bool) = {
            let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            if !guard.closed {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
            let non_empty: Vec<(CommandListKind, Vec<ReplayOp>)> = guard
                .segments
                .iter()
                .filter(|s| !s.replay_ops.is_empty())
                .map(|s| (s.kind, s.replay_ops.clone()))
                .collect();
            let total_ops: usize = non_empty.iter().map(|(_, ops)| ops.len()).sum();
            if non_empty.is_empty() {
                let kind = guard
                    .segments
                    .first()
                    .map(|s| s.kind)
                    .unwrap_or_else(|| default_kind_for_type(guard.list_type));
                (vec![(kind, Vec::new())], 0, true)
            } else {
                (non_empty, total_ops, false)
            }
        };
        let host = &*self.host;
        let mut created: Vec<CommandListId> = Vec::with_capacity(snapshot.len());
        for (kind, ops) in snapshot {
            let id = match host.create_command_list(kind) {
                Ok(id) => id,
                Err(e) => {
                    for prev in created {
                        host.destroy_command_list(prev);
                    }
                    trace_cmdlist_resubmit(
                        total_ops,
                        empty,
                        crate::trace::classify_host_pipeline_error(&e),
                    );
                    return Err(e);
                }
            };
            let replay_res = (|| -> GpuResult<()> {
                host.begin_command_list(id)?;
                for op in &ops {
                    op.replay(host, id)?;
                }
                host.end_command_list(id)?;
                Ok(())
            })();
            if let Err(e) = replay_res {
                host.destroy_command_list(id);
                for prev in created {
                    host.destroy_command_list(prev);
                }
                trace_cmdlist_resubmit(
                    total_ops,
                    empty,
                    crate::trace::classify_host_pipeline_error(&e),
                );
                return Err(e);
            }
            created.push(id);
        }
        trace_cmdlist_resubmit(total_ops, empty, "ok");
        Ok(created)
    }

    /// Return a read-only snapshot of tracked Xbox extension slot 131/132 state.
    #[must_use]
    pub fn xbox_ext_state_snapshot(&self) -> XboxCmdlistExtStateSnapshot {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        XboxCmdlistExtStateSnapshot {
            slot_131_a1: guard.ext_slot_131.map(|(a1, _)| a1),
            slot_131_a2: guard.ext_slot_131.map(|(_, a2)| a2),
            slot_132_a1: guard.ext_slot_132,
            slot_131_accepted: guard.ext_slot_131_accepted,
            slot_132_accepted: guard.ext_slot_132_accepted,
        }
    }
}

impl Drop for CommandListState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_cmdlist(this as *mut c_void);
        }
        let (segs, pending, was_submitted, mut retire_tickets) = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            let segs: Vec<Segment> = guard.segments.drain(..).collect();
            let pending: Vec<BufferId> = guard.scratch_buffers.drain(..).collect();
            let retire_tickets = std::mem::take(&mut guard.scratch_retire_tickets);
            guard.pending_b4g4r4a4_readbacks.clear();
            guard.pending_xbox_texture_transitions.clear();
            guard.pending_texture_state_transitions.clear();
            guard.pending_bop_writes.clear();
            guard.bound_table_ranges.clear();
            (segs, pending, guard.submitted_since_reset, retire_tickets)
        };
        for seg in segs {
            self.host.destroy_command_list(seg.id);
        }
        if !pending.is_empty() {
            if let Some((last_reaper, last_ticket)) = retire_tickets.pop() {
                let mut earlier_ok = true;
                for (reaper, ticket) in retire_tickets {
                    if reaper.wait_and_reap_ticket(ticket).is_err() {
                        earlier_ok = false;
                        break;
                    }
                }
                if earlier_ok {
                    last_reaper.retire(last_ticket, pending);
                }
            } else if was_submitted {
                // Fallback for command lists submitted directly via raw `HostGpu::submit` outside
                // `CommandQueue`: confirm GPU quiescence before destroying scratch buffers. On
                // failure (e.g. device loss) skip destroying potentially in-flight handles.
                if self.host.wait_idle().is_ok() {
                    flush_b4g4r4a4_readbacks_for_staging(&self.host, &pending);
                    for buf_id in pending {
                        self.host.destroy_buffer(buf_id);
                    }
                }
            } else {
                // Never submitted: destroy scratch buffers immediately with zero `wait_idle()`.
                for buf_id in pending {
                    self.host.destroy_buffer(buf_id);
                }
            }
        }
    }
}

impl ComImpl for CommandListState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12COMMAND_LIST,
        IID_ID3D12GRAPHICS_COMMAND_LIST,
    ];
}

/// `ID3D12GraphicsCommandList` COM object type.
pub type ID3D12GraphicsCommandList = ComObject<ID3D12GraphicsCommandListVtbl, CommandListState>;

const _: () = {
    assert!(std::mem::offset_of!(ID3D12GraphicsCommandList, vtbl) == 0x00);
    assert!(std::mem::offset_of!(ID3D12GraphicsCommandList, state) == 0x10);
    assert!(std::mem::offset_of!(CommandListState, inline_header_scratch) == 0x00);
    assert!(std::mem::offset_of!(CommandListState, host) >= 0x800);
    assert!(
        size_of::<ID3D12XboxGraphicsCommandListVtbl>()
            == size_of::<ID3D12GraphicsCommandListVtbl>()
    );
    assert!(size_of::<ID3D12XboxGraphicsCommandListVtbl>() == 256 * size_of::<usize>());
    assert!(
        align_of::<ID3D12XboxGraphicsCommandListVtbl>()
            == align_of::<ID3D12GraphicsCommandListVtbl>()
    );
    assert!(std::mem::offset_of!(ID3D12XboxGraphicsCommandListVtbl, unknown) == 0);
};

static CMDLIST_VTBL: ID3D12GraphicsCommandListVtbl = ID3D12GraphicsCommandListVtbl {
    unknown: unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_type: cmd_get_type,
    close: cmd_close,
    reset: cmd_reset,
    clear_state: cmd_clear_state,
    draw_instanced: cmd_draw_instanced,
    draw_indexed_instanced: cmd_draw_indexed_instanced,
    dispatch: cmd_dispatch,
    copy_buffer_region: cmd_copy_buffer_region,
    copy_texture_region: cmd_copy_texture_region,
    copy_resource: cmd_copy_resource,
    copy_tiles: stub_copy_tiles,
    resolve_subresource: cmd_resolve_subresource,
    ia_set_primitive_topology: cmd_ia_set_primitive_topology,
    rs_set_viewports: cmd_rs_set_viewports,
    rs_set_scissor_rects: cmd_rs_set_scissor_rects,
    om_set_blend_factor: cmd_om_set_blend_factor,
    om_set_stencil_ref: cmd_om_set_stencil_ref,
    set_pipeline_state: cmd_set_pipeline_state,
    resource_barrier: cmd_resource_barrier,
    execute_bundle: stub_execute_bundle,
    set_descriptor_heaps: cmd_set_descriptor_heaps,
    set_compute_root_signature: cmd_set_compute_root_signature,
    set_graphics_root_signature: cmd_set_graphics_root_signature,
    set_compute_root_descriptor_table: cmd_set_compute_root_descriptor_table,
    set_graphics_root_descriptor_table: cmd_set_graphics_root_descriptor_table,
    set_compute_root_32bit_constant: cmd_set_compute_root_32bit_constant,
    set_graphics_root_32bit_constant: cmd_set_graphics_root_32bit_constant,
    set_compute_root_32bit_constants: cmd_set_compute_root_32bit_constants,
    set_graphics_root_32bit_constants: cmd_set_graphics_root_32bit_constants,
    set_compute_root_constant_buffer_view: cmd_set_compute_root_constant_buffer_view,
    set_graphics_root_constant_buffer_view: cmd_set_graphics_root_constant_buffer_view,
    set_compute_root_shader_resource_view: cmd_set_compute_root_shader_resource_view,
    set_graphics_root_shader_resource_view: cmd_set_graphics_root_shader_resource_view,
    set_compute_root_unordered_access_view: cmd_set_compute_root_unordered_access_view,
    set_graphics_root_unordered_access_view: cmd_set_graphics_root_unordered_access_view,
    ia_set_index_buffer: cmd_ia_set_index_buffer,
    ia_set_vertex_buffers: cmd_ia_set_vertex_buffers,
    so_set_targets: stub_so_set_targets,
    om_set_render_targets: cmd_om_set_render_targets,
    clear_depth_stencil_view: cmd_clear_depth_stencil_view,
    clear_render_target_view: cmd_clear_render_target_view,
    clear_unordered_access_view_uint: cmd_clear_unordered_access_view_uint,
    clear_unordered_access_view_float: cmd_clear_unordered_access_view_float,
    discard_resource: stub_discard_resource,
    begin_query: stub_begin_query,
    end_query: stub_end_query,
    resolve_query_data: stub_resolve_query_data,
    set_predication: stub_set_predication,
    set_marker: stub_set_marker,
    begin_event: stub_begin_event,
    end_event: stub_end_event,
    execute_indirect: stub_execute_indirect,
    xbox_discovery: xbox_discovery_slots(),
};

static XBOX_CMDLIST_VTBL: ID3D12XboxGraphicsCommandListVtbl = ID3D12XboxGraphicsCommandListVtbl {
    unknown: unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_type: cmd_get_type,
    close: cmd_close,
    reset: cmd_reset,
    clear_state: cmd_clear_state,
    draw_instanced: cmd_draw_instanced,
    draw_indexed_instanced: cmd_draw_indexed_instanced,
    dispatch: cmd_dispatch,
    copy_buffer_region: cmd_copy_buffer_region,
    copy_texture_region: cmd_copy_texture_region,
    copy_resource: cmd_copy_resource,
    copy_tiles: stub_copy_tiles,
    resolve_subresource: cmd_resolve_subresource,
    ia_set_primitive_topology: cmd_ia_set_primitive_topology,
    rs_set_viewports: cmd_rs_set_viewports,
    rs_set_scissor_rects: cmd_rs_set_scissor_rects,
    om_set_blend_factor: cmd_om_set_blend_factor,
    om_set_stencil_ref: cmd_om_set_stencil_ref,
    set_pipeline_state: cmd_set_pipeline_state,
    resource_barrier: cmd_resource_barrier,
    xbox_pre_heaps_discovery: [
        xbox_pre_heaps_slot_27,
        xbox_pre_heaps_slot_28,
        xbox_pre_heaps_slot_29,
        xbox_pre_heaps_slot_30,
        xbox_pre_heaps_slot_31,
    ],
    set_descriptor_heaps: cmd_set_descriptor_heaps,
    set_compute_root_signature: cmd_set_compute_root_signature,
    set_graphics_root_signature: cmd_set_graphics_root_signature,
    set_compute_root_descriptor_table: cmd_set_compute_root_descriptor_table,
    set_graphics_root_descriptor_table: cmd_set_graphics_root_descriptor_table,
    set_compute_root_32bit_constant: cmd_set_compute_root_32bit_constant,
    set_graphics_root_32bit_constant: cmd_set_graphics_root_32bit_constant,
    set_compute_root_32bit_constants: cmd_set_compute_root_32bit_constants,
    set_graphics_root_32bit_constants: cmd_set_graphics_root_32bit_constants,
    set_compute_root_constant_buffer_view: cmd_set_compute_root_constant_buffer_view,
    set_graphics_root_constant_buffer_view: cmd_set_graphics_root_constant_buffer_view,
    set_compute_root_shader_resource_view: cmd_set_compute_root_shader_resource_view,
    set_graphics_root_shader_resource_view: cmd_set_graphics_root_shader_resource_view,
    set_compute_root_unordered_access_view: cmd_set_compute_root_unordered_access_view,
    set_graphics_root_unordered_access_view: cmd_set_graphics_root_unordered_access_view,
    ia_set_index_buffer: cmd_ia_set_index_buffer,
    ia_set_vertex_buffers: cmd_ia_set_vertex_buffers,
    so_set_targets: stub_so_set_targets,
    om_set_render_targets: cmd_om_set_render_targets,
    clear_depth_stencil_view: cmd_clear_depth_stencil_view,
    clear_render_target_view: cmd_clear_render_target_view,
    clear_unordered_access_view_uint: cmd_clear_unordered_access_view_uint,
    clear_unordered_access_view_float: cmd_clear_unordered_access_view_float,
    discard_resource: stub_discard_resource,
    begin_query: stub_begin_query,
    end_query: stub_end_query,
    resolve_query_data: stub_resolve_query_data,
    set_predication: stub_set_predication,
    xbox_slot_60_discovery: xbox_ext_slot_00,
    execute_indirect: stub_execute_indirect,
    xbox_discovery: xbox_cmdlist_tail_slots(),
};

fn default_kind_for_type(ty: D3D12_COMMAND_LIST_TYPE) -> CommandListKind {
    match ty {
        D3D12_COMMAND_LIST_TYPE_COMPUTE => CommandListKind::Compute,
        D3D12_COMMAND_LIST_TYPE_COPY => CommandListKind::Copy,
        _ => CommandListKind::Graphics,
    }
}

/// Create a new desktop `ID3D12GraphicsCommandList` COM object in the recording state.
pub fn new_command_list(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_vtbl(
        &CMDLIST_VTBL,
        host,
        descriptors,
        buffer_addrs,
        Arc::new(RwLock::new(HashMap::new())),
        None,
        list_type,
        initial_pso,
        false,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object using
/// [`ID3D12XboxGraphicsCommandListVtbl`] (`XBOX_CMDLIST_VTBL`) in the recording state.
pub fn new_xbox_command_list(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object with an optional shared
/// [`UmaAutoImporter`] for zero-copy UMA guest-VA buffer resolution.
pub fn new_xbox_command_list_with_uma(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    // SAFETY: `ID3D12XboxGraphicsCommandListVtbl` and `ID3D12GraphicsCommandListVtbl` are both
    // `#[repr(C)]` structs of exactly 256 non-null `extern "win64"` function pointers (verified by
    // compile-time assertions above). `ComObject::new` stores the pointer (or copies 256 `usize`
    // words when wrapping), and `IUnknown` slots `0..=2` use
    // `unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>()` so `Release` drops the
    // exact same `ComObject<ID3D12GraphicsCommandListVtbl, CommandListState>` allocation. No Rust
    // code dereferences shifted desktop fields through `obj.vtbl` on an Xbox command list.
    let vtbl: &'static ID3D12GraphicsCommandListVtbl = unsafe {
        &*(&XBOX_CMDLIST_VTBL as *const ID3D12XboxGraphicsCommandListVtbl
            as *const ID3D12GraphicsCommandListVtbl)
    };
    new_command_list_with_vtbl(
        vtbl,
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        list_type,
        initial_pso,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn new_command_list_with_vtbl(
    vtbl: &'static ID3D12GraphicsCommandListVtbl,
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
    is_xbox: bool,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    let kind = default_kind_for_type(list_type);
    let id = host.create_command_list(kind)?;
    if let Err(e) = host.begin_command_list(id) {
        host.destroy_command_list(id);
        return Err(e);
    }
    let rec = Recording {
        list_type,
        segments: vec![Segment {
            id,
            kind,
            ended: false,
            replay_ops: Vec::new(),
        }],
        scratch_buffers: Vec::new(),
        scratch_retire_tickets: Vec::new(),
        pending_b4g4r4a4_readbacks: Vec::new(),
        pending_xbox_texture_transitions: Vec::new(),
        pending_texture_state_transitions: Vec::new(),
        pending_bop_writes: Vec::new(),
        bound_table_ranges: Vec::new(),
        closed: false,
        submitted_since_reset: false,
        in_pass: false,
        bound_rtvs: Vec::new(),
        bound_rtv0_dims: None,
        bound_rtv0_tex_id: None,
        last_drawn_rtv0: None,
        bound_dsv: None,
        compute_root: PhaseRootState::default(),
        graphics_root: PhaseRootState::default(),
        compute_pso: None,
        graphics_pso: None,
        bound_graphics_variant: None,
        topology: None,
        raw_topology: 0,
        descriptor_heaps: Vec::new(),
        viewports: Vec::new(),
        scissors: Vec::new(),
        stencil_ref: None,
        blend_factor: None,
        vertex_buffers: Vec::new(),
        guest_vertex_buffers: BTreeMap::new(),
        index_buffer: None,
        guest_index_buffer: None,
        last_error: None,
        ext_slot_131: None,
        ext_slot_132: None,
        ext_slot_131_accepted: 0,
        ext_slot_132_accepted: 0,
    };
    let ptr = ComObject::new(
        vtbl,
        CommandListState {
            inline_header_scratch: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            descriptors,
            buffer_addrs,
            dual_depth_uav_textures,
            uma_importer,
            is_xbox,
            recording: Mutex::new(rec),
            com_this: AtomicUsize::new(0),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_cmdlist(this);
    if !initial_pso.is_null() {
        // SAFETY: Caller passed a valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(ptr.as_void_ptr(), initial_pso) };
    }
    Ok(ptr)
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return 0;
    };
    obj.state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .list_type
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_close(this: *mut c_void) -> HRESULT {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error("Close", "null_this");
        return E_INVALIDARG;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error("Close", "already_closed");
        return E_INVALIDARG;
    }
    rec.end_pass_if_active(&*obj.state.host);
    if let Some(seg) = rec.segments.last_mut() {
        if !seg.ended {
            let r = obj.state.host.end_command_list(seg.id);
            seg.ended = true;
            rec.record_err(r);
        }
    }
    rec.closed = true;
    if let Some(err) = rec.last_error.as_ref() {
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error(
            "Close",
            crate::trace::classify_host_pipeline_error(err),
        );
        E_FAIL
    } else {
        S_OK
    }
}
}

/// Shared reset implementation for standard `ID3D12GraphicsCommandList::Reset` (slot 10) and
/// Xbox `ResetX` (slot 139).
unsafe fn cmd_reset_inner(
    this: *mut c_void,
    _allocator: *mut c_void,
    initial_pso: *mut c_void,
) -> HRESULT {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_cmdlist_reset_error();
        crate::trace::trace_cmdlist_lifecycle_error("Reset", "null_this");
        return E_INVALIDARG;
    };
    let (has_scratch, was_submitted, earlier_tickets) = {
        let rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let has_scratch = !rec.scratch_buffers.is_empty();
        let earlier = if has_scratch && rec.scratch_retire_tickets.len() > 1 {
            rec.scratch_retire_tickets[..rec.scratch_retire_tickets.len() - 1].to_vec()
        } else {
            Vec::new()
        };
        (
            has_scratch,
            rec.submitted_since_reset && rec.scratch_retire_tickets.is_empty(),
            earlier,
        )
    };
    if has_scratch {
        if !earlier_tickets.is_empty() {
            // Multi-queue resubmission: wait only on earlier queues' fences before retiring
            // scratch buffers onto the last queue's reaper. On failure, leave the list intact.
            for (reaper, ticket) in earlier_tickets {
                if reaper.wait_and_reap_ticket(ticket).is_err() {
                    crate::trace::record_cmdlist_reset_error();
                    crate::trace::trace_cmdlist_lifecycle_error(
                        "Reset",
                        "scratch_fence_wait_failed",
                    );
                    return E_FAIL;
                }
            }
        } else if was_submitted {
            // Fallback for command lists submitted directly via raw `HostGpu::submit` outside
            // `CommandQueue`: wait for GPU quiescence before resetting/destroying scratch buffers.
            if obj.state.host.wait_idle().is_err() {
                crate::trace::record_cmdlist_reset_error();
                crate::trace::trace_cmdlist_lifecycle_error("Reset", "wait_idle_failed");
                return E_FAIL;
            }
        }
    }
    let (drained, retire_tickets, submitted_without_tickets, begin_err) = {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for seg in rec.segments.drain(1..) {
            obj.state.host.destroy_command_list(seg.id);
        }
        let wanted = default_kind_for_type(rec.list_type);
        let seg_id = if let Some(seg) = rec.segments.first_mut() {
            let _ = obj.state.host.reset_command_list(seg.id);
            seg.ended = false;
            seg.replay_ops.clear();
            seg.id
        } else {
            let Ok(id) = obj.state.host.create_command_list(wanted) else {
                crate::trace::record_cmdlist_reset_error();
                crate::trace::trace_cmdlist_lifecycle_error("Reset", "create_segment_failed");
                return E_FAIL;
            };
            rec.segments.push(Segment {
                id,
                kind: wanted,
                ended: false,
                replay_ops: Vec::new(),
            });
            id
        };
        let drained: Vec<BufferId> = rec.scratch_buffers.drain(..).collect();
        let retire_tickets = std::mem::take(&mut rec.scratch_retire_tickets);
        let submitted_without_tickets = rec.submitted_since_reset && retire_tickets.is_empty();
        rec.pending_b4g4r4a4_readbacks.clear();
        rec.pending_xbox_texture_transitions.clear();
        rec.pending_texture_state_transitions.clear();
        rec.pending_bop_writes.clear();
        rec.bound_table_ranges.clear();
        let begin_err = obj.state.host.begin_command_list(seg_id).is_err();
        if !begin_err {
            rec.closed = false;
            rec.submitted_since_reset = false;
            rec.in_pass = false;
            rec.bound_rtvs.clear();
            rec.bound_rtv0_dims = None;
            rec.bound_rtv0_tex_id = None;
            rec.last_drawn_rtv0 = None;
            rec.bound_dsv = None;
            rec.compute_root.clear();
            rec.graphics_root.clear();
            rec.compute_pso = None;
            rec.graphics_pso = None;
            rec.bound_graphics_variant = None;
            rec.topology = None;
            rec.raw_topology = 0;
            rec.descriptor_heaps.clear();
            rec.viewports.clear();
            rec.scissors.clear();
            rec.stencil_ref = None;
            rec.blend_factor = None;
            rec.vertex_buffers.clear();
            rec.guest_vertex_buffers.clear();
            rec.index_buffer = None;
            rec.guest_index_buffer = None;
            rec.last_error = None;
            rec.ext_slot_131 = None;
            rec.ext_slot_132 = None;
            rec.ext_slot_131_accepted = 0;
            rec.ext_slot_132_accepted = 0;
            obj.state.zero_inline_header_scratch();
        }
        (
            drained,
            retire_tickets,
            submitted_without_tickets,
            begin_err,
        )
    };
    if !drained.is_empty() {
        let mut retire_tickets = retire_tickets;
        if let Some((last_reaper, last_ticket)) = retire_tickets.pop() {
            last_reaper.retire(last_ticket, drained);
        } else if submitted_without_tickets {
            flush_b4g4r4a4_readbacks_for_staging(&obj.state.host, &drained);
            for buf_id in drained {
                obj.state.host.destroy_buffer(buf_id);
            }
        } else {
            for buf_id in drained {
                obj.state.host.destroy_buffer(buf_id);
            }
        }
    }
    if begin_err {
        crate::trace::record_cmdlist_reset_error();
        crate::trace::trace_cmdlist_lifecycle_error("Reset", "begin_failed");
        return E_FAIL;
    }
    if !initial_pso.is_null() {
        // SAFETY: Valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(this, initial_pso) };
    }
    S_OK
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_reset(
    this: *mut c_void,
    allocator: *mut c_void,
    initial_pso: *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes a valid command list pointer and optional PSO pointer.
    unsafe { cmd_reset_inner(this, allocator, initial_pso) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_clear_state(this: *mut c_void, pso: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.end_pass_if_active(&*obj.state.host);
        rec.bound_rtvs.clear();
        rec.bound_rtv0_dims = None;
        rec.bound_rtv0_tex_id = None;
        rec.last_drawn_rtv0 = None;
        rec.bound_dsv = None;
        rec.compute_root.clear();
        rec.graphics_root.clear();
        rec.compute_pso = None;
        rec.graphics_pso = None;
        rec.bound_graphics_variant = None;
        rec.topology = None;
        rec.raw_topology = 0;
        rec.descriptor_heaps.clear();
        rec.stencil_ref = None;
        rec.blend_factor = None;
        rec.vertex_buffers.clear();
        rec.guest_vertex_buffers.clear();
        rec.index_buffer = None;
        rec.guest_index_buffer = None;
        rec.ext_slot_131 = None;
        rec.ext_slot_132 = None;
        rec.ext_slot_131_accepted = 0;
        rec.ext_slot_132_accepted = 0;
        rec.pending_texture_state_transitions.clear();
        rec.pending_bop_writes.clear();
        rec.bound_table_ranges.clear();
        obj.state.zero_inline_header_scratch();
    }
    if !pso.is_null() {
        // SAFETY: Valid PSO pointer.
        unsafe { cmd_set_pipeline_state(this, pso) };
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_draw_instanced(
    this: *mut c_void,
    vertex_count_per_instance: u32,
    instance_count: u32,
    start_vertex_location: u32,
    start_instance_location: u32,
) {
    crate::trace::record_draw_call_attempted();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "null_this");
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "closed");
        return;
    }
    if rec.graphics_pso.is_none() {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "no_graphics_pipeline");
        return;
    }
    let Some(cmd) = rec.ensure_pass_open(&*obj.state.host) else {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "ensure_pass_open_failed");
        return;
    };
    if let Err(reason) = rec.flush_graphics_root(&*obj.state.host, cmd) {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", reason);
        return;
    }
    let lowered = if obj.state.is_xbox {
        match rec.raw_topology {
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST => {
                let query = obj
                    .state
                    .uma_importer
                    .as_ref()
                    .and_then(|u| u.virtual_allocation_query());
                Some(rec.try_draw_xbox_rectlist_instanced(
                    &*obj.state.host,
                    cmd,
                    query,
                    vertex_count_per_instance,
                    instance_count,
                    start_vertex_location,
                    start_instance_location,
                ))
            }
            D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST => Some(rec.try_draw_xbox_quadlist_instanced(
                &*obj.state.host,
                cmd,
                vertex_count_per_instance,
                instance_count,
                start_vertex_location,
                start_instance_location,
            )),
            _ => None,
        }
    } else {
        None
    };
    let r = match lowered {
        Some(TopoLowerOutcome::Handled(res)) => res,
        other => {
            if let Some(TopoLowerOutcome::Fallback(reason)) = other {
                trace_cmdlist_topo_fallback(rec.raw_topology, reason);
            }
            let args = DrawArgs {
                vertex_count: vertex_count_per_instance,
                instance_count,
                first_vertex: start_vertex_location,
                first_instance: start_instance_location,
            };
            let res = obj.state.host.draw(cmd, args);
            if res.is_ok() {
                rec.push_replay_op(ReplayOp::Draw(args));
            }
            res
        }
    };
    match &r {
        Ok(()) => {
            let ordinal = crate::trace::record_draw_call_with_ordinal();
            if crate::trace::d3d12_trace_enabled() {
                if let Some(tex_id) = rec.bound_rtv0_tex_id {
                    rec.last_drawn_rtv0 =
                        crate::resource::lookup_trace_rtv_resource(&obj.state.host, tex_id);
                }
                let info = rec.draw_diag_info(
                    "instanced",
                    ordinal,
                    vertex_count_per_instance,
                    instance_count,
                    start_vertex_location,
                    0,
                );
                crate::trace::trace_cmdlist_draw_diag(&info);
            }
        }
        Err(e) => {
            crate::trace::record_draw_call_rejected();
            crate::trace::trace_cmdlist_draw_rejected(
                "DrawInstanced",
                crate::trace::classify_host_pipeline_error(e),
            );
        }
    }
    rec.record_err(r);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_draw_indexed_instanced(
    this: *mut c_void,
    index_count_per_instance: u32,
    instance_count: u32,
    start_index_location: u32,
    base_vertex_location: i32,
    start_instance_location: u32,
) {
    crate::trace::record_draw_call_attempted();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", "null_this");
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", "closed");
        return;
    }
    if rec.graphics_pso.is_none() {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", "no_graphics_pipeline");
        return;
    }
    let Some(cmd) = rec.ensure_pass_open(&*obj.state.host) else {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected(
            "DrawIndexedInstanced",
            "ensure_pass_open_failed",
        );
        return;
    };
    if let Err(reason) = rec.flush_graphics_root(&*obj.state.host, cmd) {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", reason);
        return;
    }
    let lowered = if obj.state.is_xbox {
        match rec.raw_topology {
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST => {
                let query = obj
                    .state
                    .uma_importer
                    .as_ref()
                    .and_then(|u| u.virtual_allocation_query());
                Some(rec.try_draw_xbox_rectlist_indexed(
                    &*obj.state.host,
                    cmd,
                    query,
                    index_count_per_instance,
                    instance_count,
                    start_index_location,
                    base_vertex_location,
                    start_instance_location,
                ))
            }
            D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST => {
                let query = obj
                    .state
                    .uma_importer
                    .as_ref()
                    .and_then(|u| u.virtual_allocation_query());
                Some(rec.try_draw_xbox_quadlist_indexed(
                    &*obj.state.host,
                    cmd,
                    query,
                    index_count_per_instance,
                    instance_count,
                    start_index_location,
                    base_vertex_location,
                    start_instance_location,
                ))
            }
            _ => None,
        }
    } else {
        None
    };
    let r = match lowered {
        Some(TopoLowerOutcome::Handled(res)) => res,
        other => {
            if let Some(TopoLowerOutcome::Fallback(reason)) = other {
                trace_cmdlist_topo_fallback(rec.raw_topology, reason);
            }
            let args = DrawIndexedArgs {
                index_count: index_count_per_instance,
                instance_count,
                first_index: start_index_location,
                base_vertex: base_vertex_location,
                first_instance: start_instance_location,
            };
            let res = obj.state.host.draw_indexed(cmd, args);
            if res.is_ok() {
                rec.push_replay_op(ReplayOp::DrawIndexed(args));
            }
            res
        }
    };
    match &r {
        Ok(()) => {
            let ordinal = crate::trace::record_draw_call_with_ordinal();
            if crate::trace::d3d12_trace_enabled() {
                if let Some(tex_id) = rec.bound_rtv0_tex_id {
                    rec.last_drawn_rtv0 =
                        crate::resource::lookup_trace_rtv_resource(&obj.state.host, tex_id);
                }
                let info = rec.draw_diag_info(
                    "indexed",
                    ordinal,
                    index_count_per_instance,
                    instance_count,
                    start_index_location,
                    base_vertex_location,
                );
                crate::trace::trace_cmdlist_draw_diag(&info);
            }
        }
        Err(e) => {
            crate::trace::record_draw_call_rejected();
            crate::trace::trace_cmdlist_draw_rejected(
                "DrawIndexedInstanced",
                crate::trace::classify_host_pipeline_error(e),
            );
        }
    }
    rec.record_err(r);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    crate::trace::record_compute_dispatch_attempted();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("null_this");
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("closed");
        return;
    }
    if rec.compute_pso.is_none() {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("no_compute_pipeline");
        return;
    }
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Compute) else {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("ensure_segment_failed");
        return;
    };
    if let Err(reason) = rec.flush_compute_root(&*obj.state.host, cmd) {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected(reason);
        return;
    }
    let args = DispatchArgs::new(x, y, z);
    let r = obj.state.host.dispatch(cmd, args);
    match &r {
        Ok(()) => {
            rec.push_replay_op(ReplayOp::Dispatch(args));
            let ordinal = crate::trace::record_compute_dispatch_with_ordinal();
            if crate::trace::d3d12_trace_enabled() {
                let info = rec.dispatch_diag_info(ordinal, x, y, z);
                crate::trace::trace_cmdlist_dispatch_diag(&info);
            }
        }
        Err(e) => {
            crate::trace::record_compute_dispatch_rejected();
            crate::trace::trace_cmdlist_dispatch_rejected(
                crate::trace::classify_host_pipeline_error(e),
            );
        }
    }
    rec.record_err(r);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_copy_buffer_region(
    this: *mut c_void,
    dst_resource: *mut c_void,
    dst_offset: u64,
    src_resource: *mut c_void,
    src_offset: u64,
    num_bytes: u64,
) {
    // SAFETY: Valid command list and resource pointers.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst), Some(src)) = (unsafe { ID3D12Resource::from_raw(dst_resource) }, unsafe {
        ID3D12Resource::from_raw(src_resource)
    }) else {
        return;
    };
    let (ResourceHandle::Buffer(dst_buf), ResourceHandle::Buffer(src_buf)) =
        (dst.state.inner.handle, src.state.inner.handle)
    else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;
    let (Some(dst_off), Some(src_off)) = (
        dst_offset.checked_add(dst.state.inner.host_buffer_offset()),
        src_offset.checked_add(src.state.inner.host_buffer_offset()),
    ) else {
        rec.record_err(Err(GpuError::OutOfRange));
        return;
    };
    let copy = BufferCopy::new(
        BufferRange::new(src_buf, src_off, num_bytes),
        dst_buf,
        dst_off,
    );
    let r = obj.state.host.copy_buffer(cmd, &copy);
    rec.record_op(r, ReplayOp::CopyBuffer(copy));
}
}

fn decode_d3d12_subresource(subresource: u32, mip_levels: u32, array_layers: u32) -> (u32, u32) {
    let mips = mip_levels.max(1);
    let layers = array_layers.max(1);
    let mip = subresource % mips;
    let layer = (subresource / mips) % layers;
    (mip, layer)
}

fn decode_d3d12_plane(subresource: u32, mip_levels: u32, array_layers: u32) -> u32 {
    let plane_size = u64::from(mip_levels.max(1)).saturating_mul(u64::from(array_layers.max(1)));
    (u64::from(subresource) / plane_size) as u32
}

fn single_texture_subresource(
    texture: TextureId,
    format: Format,
    rd: &D3D12_RESOURCE_DESC,
    subresource_index: u32,
    buffer_copy: bool,
) -> TextureSubresource {
    let mips = u32::from(rd.mip_levels).max(1);
    let layers = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let (mip, layer) = decode_d3d12_subresource(subresource_index, mips, layers);
    let aspect = if buffer_copy && format.has_stencil() {
        if decode_d3d12_plane(subresource_index, mips, layers) == 0 {
            TextureAspect::Depth
        } else {
            TextureAspect::Stencil
        }
    } else {
        format.aspect()
    };
    TextureSubresource {
        texture,
        subresource: SubresourceRange {
            aspect,
            base_mip: mip,
            mip_count: 1,
            base_layer: layer,
            layer_count: 1,
        },
        offset: Offset3::ZERO,
    }
}

fn default_subresource_extent(rd: &D3D12_RESOURCE_DESC, mip: u32) -> Extent3 {
    let width = (rd.width.min(u64::from(u32::MAX)) as u32 >> mip).max(1);
    let height = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        (rd.height >> mip).max(1)
    };
    let depth = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (u32::from(rd.depth_or_array_size).max(1) >> mip).max(1)
    } else {
        1
    };
    Extent3::new(width, height, depth)
}

fn emit_barriers_op(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    barriers: Vec<Barrier>,
) {
    if barriers.is_empty() {
        return;
    }
    let r = host.barriers(cmd, &barriers);
    rec.record_op(r, ReplayOp::Barriers(barriers));
}

fn emit_barriers_with_tex_transitions(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    barriers: Vec<Barrier>,
    tex_transitions: Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
    state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
) {
    if barriers.is_empty() {
        return;
    }
    let r = host.barriers(cmd, &barriers);
    let ok = r.is_ok();
    rec.record_op(r, ReplayOp::Barriers(barriers));
    if ok {
        rec.pending_xbox_texture_transitions.extend(tex_transitions);
        rec.pending_texture_state_transitions
            .extend(state_transitions);
    }
}

struct StagedSubresourceCopy {
    to_buf: BufferTextureCopy,
    to_tex: BufferTextureCopy,
}

fn emit_staged_dual_copies(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    staging_id: BufferId,
    copies: Vec<StagedSubresourceCopy>,
) {
    for copy in copies {
        emit_barriers_op(
            host,
            rec,
            cmd,
            vec![Barrier::buffer(
                staging_id,
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        );
        let r = host.copy_texture_to_buffer(cmd, &copy.to_buf);
        rec.record_op(r, ReplayOp::CopyTextureToBuffer(copy.to_buf));
        emit_barriers_op(
            host,
            rec,
            cmd,
            vec![Barrier::buffer(
                staging_id,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )],
        );
        let r = host.copy_buffer_to_texture(cmd, &copy.to_tex);
        rec.record_op(r, ReplayOp::CopyBufferToTexture(copy.to_tex));
        emit_barriers_op(
            host,
            rec,
            cmd,
            vec![Barrier::buffer(
                staging_id,
                ResourceState::CopySource,
                ResourceState::Common,
            )],
        );
    }
}

fn has_dirty_dual_subresource(
    dual: &DualDepthUavState,
    aspect: TextureAspect,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    expected: DirtyState,
) -> bool {
    let coherence = dual.coherence.lock().unwrap_or_else(|p| p.into_inner());
    for layer in base_layer..base_layer.saturating_add(layer_count) {
        for mip in base_mip..base_mip.saturating_add(mip_count) {
            if let Some(idx) = dual.subresource_index(mip, layer)
                && coherence[idx].plane(aspect).dirty == expected
            {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn sync_dual_plane_depth_to_storage(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    dual: &DualDepthUavState,
    aspect: TextureAspect,
    storage_id: TextureId,
    storage_fmt: Format,
    op_name: &'static str,
    rd: &D3D12_RESOURCE_DESC,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    after_depth_state: Option<ResourceState>,
    after_storage_state: Option<ResourceState>,
) -> bool {
    let staged = if dual.depth_format.has_stencil() {
        let Some(unit) = dual.depth_format.texel_size(aspect) else {
            return false;
        };
        if !has_dirty_dual_subresource(
            dual,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            DirtyState::DepthDirty,
        ) {
            return false;
        }
        let Ok(staging_id) = dual.ensure_staging_buffer(host, aspect) else {
            return false;
        };
        Some((staging_id, aspect, unit))
    } else {
        None
    };
    let mut pre = Vec::new();
    let mut copies = Vec::new();
    let mut staged_copies = Vec::new();
    let mut post = Vec::new();
    let mut traces = Vec::new();
    {
        let mut coherence = dual.coherence.lock().unwrap_or_else(|p| p.into_inner());
        for layer in base_layer..base_layer.saturating_add(layer_count) {
            for mip in base_mip..base_mip.saturating_add(mip_count) {
                let Some(idx) = dual.subresource_index(mip, layer) else {
                    continue;
                };
                let entry = &mut coherence[idx];
                if entry.plane(aspect).dirty != DirtyState::DepthDirty {
                    continue;
                }
                let d_before = entry.depth_state;
                let s_before = entry.plane(aspect).storage_state;
                let d_range = SubresourceRange {
                    aspect: dual.depth_format.aspect(),
                    base_mip: mip,
                    mip_count: 1,
                    base_layer: layer,
                    layer_count: 1,
                };
                let s_range = SubresourceRange {
                    aspect: storage_fmt.aspect(),
                    base_mip: mip,
                    mip_count: 1,
                    base_layer: layer,
                    layer_count: 1,
                };
                if d_before != ResourceState::CopySource {
                    pre.push(Barrier::texture(
                        dual.depth_id,
                        d_range,
                        d_before,
                        ResourceState::CopySource,
                    ));
                }
                if s_before != ResourceState::CopyDest {
                    pre.push(Barrier::texture(
                        storage_id,
                        s_range,
                        s_before,
                        ResourceState::CopyDest,
                    ));
                }
                let extent = dual.mip_extent(mip);
                if let Some((staging_id, copy_aspect, unit)) = staged {
                    let row_pitch = extent.width.saturating_mul(unit);
                    let slice_pitch = row_pitch.saturating_mul(extent.height);
                    let d_copy_range = SubresourceRange {
                        aspect: copy_aspect,
                        ..d_range
                    };
                    staged_copies.push(StagedSubresourceCopy {
                        to_buf: BufferTextureCopy {
                            buffer: staging_id,
                            buffer_offset: 0,
                            row_pitch,
                            slice_pitch,
                            texture: TextureSubresource {
                                texture: dual.depth_id,
                                subresource: d_copy_range,
                                offset: Offset3::ZERO,
                            },
                            extent,
                        },
                        to_tex: BufferTextureCopy {
                            buffer: staging_id,
                            buffer_offset: 0,
                            row_pitch,
                            slice_pitch,
                            texture: TextureSubresource {
                                texture: storage_id,
                                subresource: s_range,
                                offset: Offset3::ZERO,
                            },
                            extent,
                        },
                    });
                } else {
                    copies.push(TextureCopy {
                        src: TextureSubresource {
                            texture: dual.depth_id,
                            subresource: d_range,
                            offset: Offset3::ZERO,
                        },
                        dst: TextureSubresource {
                            texture: storage_id,
                            subresource: s_range,
                            offset: Offset3::ZERO,
                        },
                        extent,
                    });
                }
                let d_after = after_depth_state.unwrap_or(d_before);
                let s_after = after_storage_state.unwrap_or(s_before);
                if d_after != ResourceState::CopySource {
                    post.push(Barrier::texture(
                        dual.depth_id,
                        d_range,
                        ResourceState::CopySource,
                        d_after,
                    ));
                }
                if s_after != ResourceState::CopyDest {
                    post.push(Barrier::texture(
                        storage_id,
                        s_range,
                        ResourceState::CopyDest,
                        s_after,
                    ));
                }
                let plane = entry.plane_mut(aspect);
                plane.dirty = DirtyState::Clean;
                plane.storage_state = s_after;
                entry.depth_state = d_after;
                traces.push(DepthUavSyncDiag {
                    op: op_name,
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    subresource: mip + layer * dual.mip_levels,
                    before: resource_state_name(d_before),
                    after: resource_state_name(s_after),
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "depth_to_storage",
                });
            }
        }
    }
    if copies.is_empty() && staged_copies.is_empty() {
        return false;
    }
    emit_barriers_op(host, rec, cmd, pre);
    if let Some((staging_id, _, _)) = staged {
        emit_staged_dual_copies(host, rec, cmd, staging_id, staged_copies);
    } else {
        for copy in copies {
            let r = host.copy_texture(cmd, &copy);
            rec.record_op(r, ReplayOp::CopyTexture(copy));
        }
    }
    emit_barriers_op(host, rec, cmd, post);
    for diag in traces {
        trace_depth_uav_sync_op(&diag);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn sync_dual_plane_storage_to_depth(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    dual: &DualDepthUavState,
    aspect: TextureAspect,
    storage_id: TextureId,
    storage_fmt: Format,
    op_name: &'static str,
    rd: &D3D12_RESOURCE_DESC,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    after_depth_state: Option<ResourceState>,
    after_storage_state: Option<ResourceState>,
) -> bool {
    let staged = if dual.depth_format.has_stencil() {
        let Some(unit) = dual.depth_format.texel_size(aspect) else {
            return false;
        };
        if !has_dirty_dual_subresource(
            dual,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            DirtyState::StorageDirty,
        ) {
            return false;
        }
        let Ok(staging_id) = dual.ensure_staging_buffer(host, aspect) else {
            return false;
        };
        Some((staging_id, aspect, unit))
    } else {
        None
    };
    let mut pre = Vec::new();
    let mut copies = Vec::new();
    let mut staged_copies = Vec::new();
    let mut post = Vec::new();
    let mut traces = Vec::new();
    {
        let mut coherence = dual.coherence.lock().unwrap_or_else(|p| p.into_inner());
        for layer in base_layer..base_layer.saturating_add(layer_count) {
            for mip in base_mip..base_mip.saturating_add(mip_count) {
                let Some(idx) = dual.subresource_index(mip, layer) else {
                    continue;
                };
                let entry = &mut coherence[idx];
                if entry.plane(aspect).dirty != DirtyState::StorageDirty {
                    continue;
                }
                let d_before = entry.depth_state;
                let s_before = entry.plane(aspect).storage_state;
                let d_range = SubresourceRange {
                    aspect: dual.depth_format.aspect(),
                    base_mip: mip,
                    mip_count: 1,
                    base_layer: layer,
                    layer_count: 1,
                };
                let s_range = SubresourceRange {
                    aspect: storage_fmt.aspect(),
                    base_mip: mip,
                    mip_count: 1,
                    base_layer: layer,
                    layer_count: 1,
                };
                if s_before != ResourceState::CopySource {
                    pre.push(Barrier::texture(
                        storage_id,
                        s_range,
                        s_before,
                        ResourceState::CopySource,
                    ));
                }
                if d_before != ResourceState::CopyDest {
                    pre.push(Barrier::texture(
                        dual.depth_id,
                        d_range,
                        d_before,
                        ResourceState::CopyDest,
                    ));
                }
                let extent = dual.mip_extent(mip);
                if let Some((staging_id, copy_aspect, unit)) = staged {
                    let row_pitch = extent.width.saturating_mul(unit);
                    let slice_pitch = row_pitch.saturating_mul(extent.height);
                    let d_copy_range = SubresourceRange {
                        aspect: copy_aspect,
                        ..d_range
                    };
                    staged_copies.push(StagedSubresourceCopy {
                        to_buf: BufferTextureCopy {
                            buffer: staging_id,
                            buffer_offset: 0,
                            row_pitch,
                            slice_pitch,
                            texture: TextureSubresource {
                                texture: storage_id,
                                subresource: s_range,
                                offset: Offset3::ZERO,
                            },
                            extent,
                        },
                        to_tex: BufferTextureCopy {
                            buffer: staging_id,
                            buffer_offset: 0,
                            row_pitch,
                            slice_pitch,
                            texture: TextureSubresource {
                                texture: dual.depth_id,
                                subresource: d_copy_range,
                                offset: Offset3::ZERO,
                            },
                            extent,
                        },
                    });
                } else {
                    copies.push(TextureCopy {
                        src: TextureSubresource {
                            texture: storage_id,
                            subresource: s_range,
                            offset: Offset3::ZERO,
                        },
                        dst: TextureSubresource {
                            texture: dual.depth_id,
                            subresource: d_range,
                            offset: Offset3::ZERO,
                        },
                        extent,
                    });
                }
                let d_after = after_depth_state.unwrap_or(d_before);
                let s_after = after_storage_state.unwrap_or(s_before);
                if s_after != ResourceState::CopySource {
                    post.push(Barrier::texture(
                        storage_id,
                        s_range,
                        ResourceState::CopySource,
                        s_after,
                    ));
                }
                if d_after != ResourceState::CopyDest {
                    post.push(Barrier::texture(
                        dual.depth_id,
                        d_range,
                        ResourceState::CopyDest,
                        d_after,
                    ));
                }
                let plane = entry.plane_mut(aspect);
                plane.dirty = DirtyState::Clean;
                plane.storage_state = s_after;
                entry.depth_state = d_after;
                traces.push(DepthUavSyncDiag {
                    op: op_name,
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    subresource: mip + layer * dual.mip_levels,
                    before: resource_state_name(s_before),
                    after: resource_state_name(d_after),
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "storage_to_depth",
                });
            }
        }
    }
    if copies.is_empty() && staged_copies.is_empty() {
        return false;
    }
    emit_barriers_op(host, rec, cmd, pre);
    if let Some((staging_id, _, _)) = staged {
        emit_staged_dual_copies(host, rec, cmd, staging_id, staged_copies);
    } else {
        for copy in copies {
            let r = host.copy_texture(cmd, &copy);
            rec.record_op(r, ReplayOp::CopyTexture(copy));
        }
    }
    emit_barriers_op(host, rec, cmd, post);
    for diag in traces {
        trace_depth_uav_sync_op(&diag);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn sync_dual_range_storage_to_depth(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    dual: &DualDepthUavState,
    op_name: &'static str,
    rd: &D3D12_RESOURCE_DESC,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    after_depth_state: Option<ResourceState>,
    after_storage_state: Option<ResourceState>,
) -> bool {
    let mut synced = false;
    for (aspect, storage_id, storage_fmt) in dual.storage_companions().into_iter().flatten() {
        synced |= sync_dual_plane_storage_to_depth(
            host,
            rec,
            cmd,
            dual,
            aspect,
            storage_id,
            storage_fmt,
            op_name,
            rd,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            after_depth_state,
            after_storage_state,
        );
    }
    synced
}

#[allow(clippy::too_many_arguments)]
fn mark_dual_plane_dirty(
    dual: &DualDepthUavState,
    aspect: TextureAspect,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    dirty: DirtyState,
    new_depth_state: Option<ResourceState>,
    new_storage_state: Option<ResourceState>,
) {
    let mut coherence = dual.coherence.lock().unwrap_or_else(|p| p.into_inner());
    for layer in base_layer..base_layer.saturating_add(layer_count) {
        for mip in base_mip..base_mip.saturating_add(mip_count) {
            let Some(idx) = dual.subresource_index(mip, layer) else {
                continue;
            };
            let plane = coherence[idx].plane_mut(aspect);
            plane.dirty = dirty;
            if let Some(ss) = new_storage_state {
                plane.storage_state = ss;
            }
            if let Some(ds) = new_depth_state {
                coherence[idx].depth_state = ds;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mark_dual_range_dirty(
    dual: &DualDepthUavState,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    dirty: DirtyState,
    new_depth_state: Option<ResourceState>,
    new_storage_state: Option<ResourceState>,
) {
    let has_stencil = dual.depth_format.has_stencil();
    let companions = dual.storage_companions();
    let mut coherence = dual.coherence.lock().unwrap_or_else(|p| p.into_inner());
    for layer in base_layer..base_layer.saturating_add(layer_count) {
        for mip in base_mip..base_mip.saturating_add(mip_count) {
            let Some(idx) = dual.subresource_index(mip, layer) else {
                continue;
            };
            coherence[idx].depth_plane.dirty = dirty;
            if has_stencil {
                coherence[idx].stencil_plane.dirty = dirty;
            }
            if let Some(ds) = new_depth_state {
                coherence[idx].depth_state = ds;
            }
            if let Some(ss) = new_storage_state {
                if companions[0].is_some() {
                    coherence[idx].depth_plane.storage_state = ss;
                }
                if companions[1].is_some() {
                    coherence[idx].stencil_plane.storage_state = ss;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn transition_dual_backing_range(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    dual: &DualDepthUavState,
    target_plane: Option<TextureAspect>,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    after: ResourceState,
) {
    let (tex_id, aspect) = if let Some(plane_aspect) = target_plane {
        let Some((id, fmt)) = dual.storage_for_aspect(plane_aspect) else {
            return;
        };
        (id, fmt.aspect())
    } else {
        (dual.depth_id, dual.depth_format.aspect())
    };
    let mut barriers = Vec::new();
    {
        let mut coherence = dual.coherence.lock().unwrap_or_else(|p| p.into_inner());
        for layer in base_layer..base_layer.saturating_add(layer_count) {
            for mip in base_mip..base_mip.saturating_add(mip_count) {
                let Some(idx) = dual.subresource_index(mip, layer) else {
                    continue;
                };
                let state_slot = if let Some(plane_aspect) = target_plane {
                    &mut coherence[idx].plane_mut(plane_aspect).storage_state
                } else {
                    &mut coherence[idx].depth_state
                };
                let before = *state_slot;
                if before == after {
                    continue;
                }
                let range = SubresourceRange {
                    aspect,
                    base_mip: mip,
                    mip_count: 1,
                    base_layer: layer,
                    layer_count: 1,
                };
                barriers.push(Barrier::texture(tex_id, range, before, after));
                *state_slot = after;
            }
        }
    }
    emit_barriers_op(host, rec, cmd, barriers);
}

#[allow(clippy::too_many_arguments)]
fn apply_dual_transition(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    dual: &DualDepthUavState,
    rd: &D3D12_RESOURCE_DESC,
    subresource: u32,
    before: ResourceState,
    after: ResourceState,
    before_raw: u32,
    after_raw: u32,
) {
    let (base_mip, mip_count, base_layer, layer_count) =
        if subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            (0, dual.mip_levels, 0, dual.depth_or_array)
        } else {
            let (mip, layer) =
                decode_d3d12_subresource(subresource, dual.mip_levels, dual.depth_or_array);
            (mip, 1, layer, 1)
        };
    apply_dual_transition_range(
        host,
        rec,
        cmd,
        dual,
        rd,
        subresource,
        base_mip,
        mip_count,
        base_layer,
        layer_count,
        before,
        after,
        before_raw,
        after_raw,
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_dual_transition_range(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    dual: &DualDepthUavState,
    rd: &D3D12_RESOURCE_DESC,
    subresource: u32,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    before: ResourceState,
    after: ResourceState,
    before_raw: u32,
    after_raw: u32,
) {
    let mut synced = false;
    match after {
        ResourceState::DepthStencilWrite | ResourceState::DepthStencilRead => {
            synced = sync_dual_range_storage_to_depth(
                host,
                rec,
                cmd,
                dual,
                "ResourceBarrierTransition",
                rd,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                Some(after),
                None,
            );
            transition_dual_backing_range(
                host,
                rec,
                cmd,
                dual,
                None,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                after,
            );
            if after == ResourceState::DepthStencilWrite {
                mark_dual_range_dirty(
                    dual,
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    DirtyState::DepthDirty,
                    Some(after),
                    None,
                );
            }
        }
        ResourceState::UnorderedAccess => {
            let companions = dual.storage_companions();
            if companions.iter().any(Option::is_some) {
                for (aspect, storage_id, storage_fmt) in companions.into_iter().flatten() {
                    synced |= sync_dual_plane_depth_to_storage(
                        host,
                        rec,
                        cmd,
                        dual,
                        aspect,
                        storage_id,
                        storage_fmt,
                        "ResourceBarrierTransition",
                        rd,
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        None,
                        Some(ResourceState::UnorderedAccess),
                    );
                    transition_dual_backing_range(
                        host,
                        rec,
                        cmd,
                        dual,
                        Some(aspect),
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        ResourceState::UnorderedAccess,
                    );
                    mark_dual_plane_dirty(
                        dual,
                        aspect,
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        DirtyState::StorageDirty,
                        None,
                        Some(ResourceState::UnorderedAccess),
                    );
                }
            } else {
                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                    op: "ResourceBarrierTransition",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    subresource,
                    before: resource_state_name(before),
                    after: resource_state_name(after),
                    before_raw,
                    after_raw,
                    sync_dir: "none",
                });
                return;
            }
        }
        ResourceState::ShaderResource => {
            let depth_srv = dual.has_depth_srv.load(Ordering::Acquire);
            let companions = dual.storage_companions();
            let depth_companion = companions[0];
            let stencil_companion = companions[1];
            let depth_storage_srv =
                depth_companion.is_some() && dual.has_storage_srv_for_aspect(TextureAspect::Depth);
            let stencil_storage_srv = stencil_companion.is_some()
                && dual.has_storage_srv_for_aspect(TextureAspect::Stencil);
            let any_storage_srv = depth_storage_srv || stencil_storage_srv;
            let sync_depth = depth_srv || !any_storage_srv;
            let sync_depth_plane = depth_companion.is_some() && (depth_storage_srv || !depth_srv);
            let sync_stencil_plane =
                stencil_companion.is_some() && (stencil_storage_srv || !depth_srv);
            let plane_flags = [
                (depth_companion, sync_depth_plane),
                (stencil_companion, sync_stencil_plane),
            ];
            for (companion, should_sync) in plane_flags {
                if should_sync && let Some((aspect, storage_id, storage_fmt)) = companion {
                    synced |= sync_dual_plane_depth_to_storage(
                        host,
                        rec,
                        cmd,
                        dual,
                        aspect,
                        storage_id,
                        storage_fmt,
                        "ResourceBarrierTransition",
                        rd,
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        sync_depth.then_some(ResourceState::ShaderResource),
                        Some(ResourceState::ShaderResource),
                    );
                }
            }
            if sync_depth {
                for (companion, should_sync) in plane_flags {
                    if let Some((aspect, storage_id, storage_fmt)) = companion {
                        synced |= sync_dual_plane_storage_to_depth(
                            host,
                            rec,
                            cmd,
                            dual,
                            aspect,
                            storage_id,
                            storage_fmt,
                            "ResourceBarrierTransition",
                            rd,
                            base_mip,
                            mip_count,
                            base_layer,
                            layer_count,
                            Some(ResourceState::ShaderResource),
                            should_sync.then_some(ResourceState::ShaderResource),
                        );
                    }
                }
                transition_dual_backing_range(
                    host,
                    rec,
                    cmd,
                    dual,
                    None,
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    ResourceState::ShaderResource,
                );
            }
            for (companion, should_sync) in plane_flags {
                if should_sync && let Some((aspect, _, _)) = companion {
                    transition_dual_backing_range(
                        host,
                        rec,
                        cmd,
                        dual,
                        Some(aspect),
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        ResourceState::ShaderResource,
                    );
                }
            }
        }
        ResourceState::CopySource => {
            synced = sync_dual_range_storage_to_depth(
                host,
                rec,
                cmd,
                dual,
                "ResourceBarrierTransition",
                rd,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                Some(ResourceState::CopySource),
                None,
            );
            transition_dual_backing_range(
                host,
                rec,
                cmd,
                dual,
                None,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                ResourceState::CopySource,
            );
        }
        ResourceState::CopyDest => {
            synced = sync_dual_range_storage_to_depth(
                host,
                rec,
                cmd,
                dual,
                "ResourceBarrierTransition",
                rd,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                Some(ResourceState::CopyDest),
                None,
            );
            transition_dual_backing_range(
                host,
                rec,
                cmd,
                dual,
                None,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                ResourceState::CopyDest,
            );
            mark_dual_range_dirty(
                dual,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                DirtyState::DepthDirty,
                Some(ResourceState::CopyDest),
                None,
            );
        }
        _ => {
            transition_dual_backing_range(
                host,
                rec,
                cmd,
                dual,
                None,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                after,
            );
            for (aspect, _, _) in dual.storage_companions().into_iter().flatten() {
                transition_dual_backing_range(
                    host,
                    rec,
                    cmd,
                    dual,
                    Some(aspect),
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    after,
                );
            }
        }
    }
    if !synced && should_trace_depth_uav_transition(rd.format, rd.flags, before, after) {
        trace_depth_uav_sync_op(&DepthUavSyncDiag {
            op: "ResourceBarrierTransition",
            res_dxgi_fmt: rd.format,
            res_flags: rd.flags,
            subresource,
            before: resource_state_name(before),
            after: resource_state_name(after),
            before_raw,
            after_raw,
            sync_dir: classify_depth_uav_sync_dir(before, after),
        });
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_copy_texture_region(
    this: *mut c_void,
    dst_loc: *const D3D12_TEXTURE_COPY_LOCATION,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src_loc: *const D3D12_TEXTURE_COPY_LOCATION,
    src_box: *const D3D12_BOX,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if dst_loc.is_null() || src_loc.is_null() {
        return;
    }
    // SAFETY: Checked non-null.
    let dst = unsafe { &*dst_loc };
    // SAFETY: Checked non-null.
    let src = unsafe { &*src_loc };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst_res), Some(src_res)) =
        (unsafe { ID3D12Resource::from_raw(dst.resource) }, unsafe {
            ID3D12Resource::from_raw(src.resource)
        })
    else {
        return;
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;

    let box_extent = if src_box.is_null() {
        None
    } else {
        // SAFETY: Checked non-null.
        let b = unsafe { &*src_box };
        Some(Extent3::new(
            b.right.saturating_sub(b.left),
            b.bottom.saturating_sub(b.top),
            b.back.saturating_sub(b.front).max(1),
        ))
    };
    let src_offset = if src_box.is_null() {
        Offset3::ZERO
    } else {
        // SAFETY: Checked non-null.
        let b = unsafe { &*src_box };
        Offset3::new(b.left, b.top, b.front)
    };

    let emit_copy_trace = |rd: &crate::types::D3D12_RESOURCE_DESC,
                           loc: &D3D12_TEXTURE_COPY_LOCATION,
                           state: &'static str,
                           sync_dir: &'static str| {
        if is_depth_or_typeless_texture(rd.format, rd.flags) {
            let subresource = if loc.ty == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
                // SAFETY: `loc.ty == SUBRESOURCE_INDEX`.
                unsafe { loc.u.subresource_index }
            } else {
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
            };
            trace_depth_uav_sync_op(&DepthUavSyncDiag {
                op: "CopyTextureRegion",
                res_dxgi_fmt: rd.format,
                res_flags: rd.flags,
                subresource,
                before: state,
                after: state,
                before_raw: 0,
                after_raw: 0,
                sync_dir,
            });
        }
    };

    match (
        dst.ty,
        dst_res.state.inner.handle,
        src.ty,
        src_res.state.inner.handle,
    ) {
        // Texture -> Buffer
        (
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            ResourceHandle::Buffer(buf_id),
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture { id: tex_id, format },
        ) => {
            // SAFETY: `src.ty == SUBRESOURCE_INDEX`.
            let src_sub_index = unsafe { src.u.subresource_index };
            let src_sub = single_texture_subresource(
                tex_id,
                format,
                &src_res.state.inner.desc,
                src_sub_index,
                true,
            );
            if let Some(dual) = src_res.state.inner.dual_depth_uav.as_ref() {
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    "CopyTextureRegion",
                    &src_res.state.inner.desc,
                    src_sub.subresource.base_mip,
                    1,
                    src_sub.subresource.base_layer,
                    1,
                    Some(ResourceState::CopySource),
                    None,
                );
            }
            emit_copy_trace(&dst_res.state.inner.desc, dst, "CopyDest", "copy_dst");
            emit_copy_trace(&src_res.state.inner.desc, src, "CopySource", "copy_src");
            // SAFETY: `dst.ty == PLACED_FOOTPRINT`.
            let fp = unsafe { dst.u.placed_footprint };
            let extent = box_extent.unwrap_or_else(|| {
                Extent3::new(fp.width.max(1), fp.height.max(1), fp.depth.max(1))
            });
            let copy = if src_res.state.inner.desc.format == DXGI_FORMAT_B4G4R4A4_UNORM
                && format == Format::B8G8R8A8Unorm
            {
                if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                    return;
                }
                let Some(dst_row_bytes) = extent.width.checked_mul(2) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                if fp.row_pitch < dst_row_bytes {
                    rec.record_err(Err(GpuError::InvalidArgument("row pitch is too small")));
                    return;
                }
                let fp_h = fp.height.max(extent.height);
                let Some(dst_slice_pitch) = u64::from(fp.row_pitch).checked_mul(u64::from(fp_h))
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let dst_origin_off = u64::from(dst_z)
                    .checked_mul(dst_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(u64::from(dst_y).checked_mul(u64::from(fp.row_pitch))?)
                    })
                    .and_then(|v| v.checked_add(u64::from(dst_x).checked_mul(2)?));
                let Some(dst_base_off) = dst_origin_off.and_then(|v| fp.offset.checked_add(v))
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let dst_span = u64::from(extent.depth - 1)
                    .checked_mul(dst_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(extent.height - 1).checked_mul(u64::from(fp.row_pitch))?,
                        )
                    })
                    .and_then(|v| v.checked_add(u64::from(dst_row_bytes)));
                let Some(dst_end) = dst_span.and_then(|n| dst_base_off.checked_add(n)) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                if dst_end > dst_res.state.inner.desc.width {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                }
                let Some(host_dst_base_off) =
                    dst_base_off.checked_add(dst_res.state.inner.host_buffer_offset())
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_row_bytes) = extent.width.checked_mul(4) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_row_pitch) =
                    staging_row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_slice_pitch) = staging_row_pitch.checked_mul(extent.height) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_size) =
                    u64::from(staging_slice_pitch).checked_mul(u64::from(extent.depth))
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let staging_desc = BufferDesc::new(
                    staging_size,
                    BufferUsage {
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Readback);
                let staging_id = match obj.state.host.create_buffer(&staging_desc) {
                    Ok(id) => id,
                    Err(e) => {
                        rec.record_err(Err(e));
                        return;
                    }
                };
                rec.scratch_buffers.push(staging_id);
                rec.pending_b4g4r4a4_readbacks.push(PendingB4g4r4a4Readback {
                    staging_id,
                    staging_row_pitch,
                    staging_slice_pitch,
                    dst_res: Arc::clone(&dst_res.state.inner),
                    dst_buf_id: buf_id,
                    dst_base_off: host_dst_base_off,
                    dst_row_pitch: fp.row_pitch,
                    dst_slice_pitch,
                    extent,
                });
                BufferTextureCopy {
                    buffer: staging_id,
                    buffer_offset: 0,
                    row_pitch: staging_row_pitch,
                    slice_pitch: staging_slice_pitch,
                    texture: src_sub.at(src_offset),
                    extent,
                }
            } else {
                let Some(buffer_offset) =
                    fp.offset.checked_add(dst_res.state.inner.host_buffer_offset())
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let slice_pitch = fp.row_pitch.saturating_mul(extent.height);
                BufferTextureCopy {
                    buffer: buf_id,
                    buffer_offset,
                    row_pitch: fp.row_pitch,
                    slice_pitch,
                    texture: src_sub.at(src_offset),
                    extent,
                }
            };
            let r = obj.state.host.copy_texture_to_buffer(cmd, &copy);
            rec.record_op(r, ReplayOp::CopyTextureToBuffer(copy));
            trace_cmdlist_copy(
                "CopyTextureRegion",
                "tex_to_buf",
                opaque_texture_id(tex_id),
                opaque_buffer_id(buf_id),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
        }
        // Buffer -> Texture
        (
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture { id: tex_id, format },
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            ResourceHandle::Buffer(buf_id),
        ) => {
            // SAFETY: `dst.ty == SUBRESOURCE_INDEX`.
            let dst_sub_index = unsafe { dst.u.subresource_index };
            let dst_sub = single_texture_subresource(
                tex_id,
                format,
                &dst_res.state.inner.desc,
                dst_sub_index,
                true,
            );
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                let dst_aspect = dst_sub.subresource.aspect;
                if matches!(dst_aspect, TextureAspect::Depth | TextureAspect::Stencil) {
                    if let Some((storage_id, storage_fmt)) = dual.storage_for_aspect(dst_aspect) {
                        sync_dual_plane_storage_to_depth(
                            &*obj.state.host,
                            &mut rec,
                            cmd,
                            dual,
                            dst_aspect,
                            storage_id,
                            storage_fmt,
                            "CopyTextureRegion",
                            &dst_res.state.inner.desc,
                            dst_sub.subresource.base_mip,
                            1,
                            dst_sub.subresource.base_layer,
                            1,
                            Some(ResourceState::CopyDest),
                            None,
                        );
                    }
                } else {
                    sync_dual_range_storage_to_depth(
                        &*obj.state.host,
                        &mut rec,
                        cmd,
                        dual,
                        "CopyTextureRegion",
                        &dst_res.state.inner.desc,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                }
            }
            emit_copy_trace(&dst_res.state.inner.desc, dst, "CopyDest", "copy_dst");
            emit_copy_trace(&src_res.state.inner.desc, src, "CopySource", "copy_src");
            // SAFETY: `src.ty == PLACED_FOOTPRINT`.
            let fp = unsafe { src.u.placed_footprint };
            let extent = box_extent.unwrap_or_else(|| {
                Extent3::new(fp.width.max(1), fp.height.max(1), fp.depth.max(1))
            });
            let copy = if dst_res.state.inner.desc.format == DXGI_FORMAT_B4G4R4A4_UNORM
                && format == Format::B8G8R8A8Unorm
            {
                if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                    return;
                }
                let Some(src_row_bytes) = extent.width.checked_mul(2) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                if fp.row_pitch < src_row_bytes {
                    rec.record_err(Err(GpuError::InvalidArgument("row pitch is too small")));
                    return;
                }
                let Some(dst_row_bytes) = extent.width.checked_mul(4) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let Some(dst_row_pitch) =
                    dst_row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let Some(dst_slice_pitch) = dst_row_pitch.checked_mul(extent.height) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_size) =
                    u64::from(dst_slice_pitch).checked_mul(u64::from(extent.depth))
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let fp_h = fp.height.max(extent.height);
                let Some(src_slice_pitch) = u64::from(fp.row_pitch).checked_mul(u64::from(fp_h))
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let src_origin_off = u64::from(src_offset.z)
                    .checked_mul(src_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(u64::from(src_offset.y).checked_mul(u64::from(fp.row_pitch))?)
                    })
                    .and_then(|v| v.checked_add(u64::from(src_offset.x).checked_mul(2)?));
                let Some(src_base_off) = src_origin_off
                    .and_then(|v| fp.offset.checked_add(v))
                    .and_then(|v| v.checked_add(src_res.state.inner.host_buffer_offset()))
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let src_span = u64::from(extent.depth - 1)
                    .checked_mul(src_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(extent.height - 1).checked_mul(u64::from(fp.row_pitch))?,
                        )
                    })
                    .and_then(|v| v.checked_add(u64::from(src_row_bytes)));
                let Some(src_span) = src_span.filter(|&n| usize::try_from(n).is_ok()) else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                // Flush any persistently mapped CPU shadow writes into the host buffer first.
                let _ = src_res.state.inner.flush_upload_if_mapped();
                let mut src_bytes = vec![0u8; src_span as usize];
                let read_res = obj
                    .state
                    .host
                    .map_buffer(buf_id, src_base_off, src_span)
                    .and_then(|mut mapped| {
                        let r = mapped.read(0, &mut src_bytes);
                        obj.state.host.unmap_buffer(mapped);
                        r
                    });
                if let Err(e) = read_res {
                    rec.record_err(Err(e));
                    return;
                }
                let staging_desc = BufferDesc::new(
                    staging_size,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload);
                let staging_id = match obj.state.host.create_buffer(&staging_desc) {
                    Ok(id) => id,
                    Err(e) => {
                        rec.record_err(Err(e));
                        return;
                    }
                };
                let mut dst_row = vec![0u8; dst_row_bytes as usize];
                let write_res = obj
                    .state
                    .host
                    .map_buffer(staging_id, 0, staging_size)
                    .and_then(|mut mapped| {
                        let mut r = Ok(());
                        'outer: for z in 0..u64::from(extent.depth) {
                            for y in 0..u64::from(extent.height) {
                                let src_off = (z * src_slice_pitch + y * u64::from(fp.row_pitch))
                                    as usize;
                                let src_end = src_off + src_row_bytes as usize;
                                unpack_b4g4r4a4_to_b8g8r8a8(
                                    &src_bytes[src_off..src_end],
                                    &mut dst_row,
                                );
                                let dst_off =
                                    z * u64::from(dst_slice_pitch) + y * u64::from(dst_row_pitch);
                                if let Err(e) = mapped.write(dst_off, &dst_row) {
                                    r = Err(e);
                                    break 'outer;
                                }
                            }
                        }
                        obj.state.host.unmap_buffer(mapped);
                        r
                    });
                if let Err(e) = write_res {
                    obj.state.host.destroy_buffer(staging_id);
                    rec.record_err(Err(e));
                    return;
                }
                rec.scratch_buffers.push(staging_id);
                BufferTextureCopy {
                    buffer: staging_id,
                    buffer_offset: 0,
                    row_pitch: dst_row_pitch,
                    slice_pitch: dst_slice_pitch,
                    texture: dst_sub.at(Offset3::new(dst_x, dst_y, dst_z)),
                    extent,
                }
            } else {
                let Some(buffer_offset) =
                    fp.offset.checked_add(src_res.state.inner.host_buffer_offset())
                else {
                    rec.record_err(Err(GpuError::OutOfRange));
                    return;
                };
                let slice_pitch = fp.row_pitch.saturating_mul(extent.height);
                BufferTextureCopy {
                    buffer: buf_id,
                    buffer_offset,
                    row_pitch: fp.row_pitch,
                    slice_pitch,
                    texture: dst_sub.at(Offset3::new(dst_x, dst_y, dst_z)),
                    extent,
                }
            };
            let r = obj.state.host.copy_buffer_to_texture(cmd, &copy);
            rec.record_op(r, ReplayOp::CopyBufferToTexture(copy));
            trace_cmdlist_copy(
                "CopyTextureRegion",
                "buf_to_tex",
                opaque_buffer_id(buf_id),
                opaque_texture_id(tex_id),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                let dst_aspect = dst_sub.subresource.aspect;
                if matches!(dst_aspect, TextureAspect::Depth | TextureAspect::Stencil) {
                    mark_dual_plane_dirty(
                        dual,
                        dst_aspect,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                } else {
                    mark_dual_range_dirty(
                        dual,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                }
            }
        }
        // Texture -> Texture
        (
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture {
                id: dst_tex,
                format: dst_fmt,
            },
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture {
                id: src_tex,
                format: src_fmt,
            },
        ) => {
            // SAFETY: both `dst.ty` and `src.ty` are `SUBRESOURCE_INDEX`.
            let dst_sub_index = unsafe { dst.u.subresource_index };
            let src_sub_index = unsafe { src.u.subresource_index };
            let dst_sub = single_texture_subresource(
                dst_tex,
                dst_fmt,
                &dst_res.state.inner.desc,
                dst_sub_index,
                false,
            );
            let src_sub = single_texture_subresource(
                src_tex,
                src_fmt,
                &src_res.state.inner.desc,
                src_sub_index,
                false,
            );
            if let Some(dual) = src_res.state.inner.dual_depth_uav.as_ref() {
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    "CopyTextureRegion",
                    &src_res.state.inner.desc,
                    src_sub.subresource.base_mip,
                    1,
                    src_sub.subresource.base_layer,
                    1,
                    Some(ResourceState::CopySource),
                    None,
                );
            }
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                let dst_aspect = dst_sub.subresource.aspect;
                if matches!(dst_aspect, TextureAspect::Depth | TextureAspect::Stencil) {
                    if let Some((storage_id, storage_fmt)) = dual.storage_for_aspect(dst_aspect) {
                        sync_dual_plane_storage_to_depth(
                            &*obj.state.host,
                            &mut rec,
                            cmd,
                            dual,
                            dst_aspect,
                            storage_id,
                            storage_fmt,
                            "CopyTextureRegion",
                            &dst_res.state.inner.desc,
                            dst_sub.subresource.base_mip,
                            1,
                            dst_sub.subresource.base_layer,
                            1,
                            Some(ResourceState::CopyDest),
                            None,
                        );
                    }
                } else {
                    sync_dual_range_storage_to_depth(
                        &*obj.state.host,
                        &mut rec,
                        cmd,
                        dual,
                        "CopyTextureRegion",
                        &dst_res.state.inner.desc,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                }
            }
            emit_copy_trace(&dst_res.state.inner.desc, dst, "CopyDest", "copy_dst");
            emit_copy_trace(&src_res.state.inner.desc, src, "CopySource", "copy_src");
            let extent = box_extent.unwrap_or_else(|| {
                default_subresource_extent(&src_res.state.inner.desc, src_sub.subresource.base_mip)
            });
            let copy = TextureCopy {
                src: src_sub.at(src_offset),
                dst: dst_sub.at(Offset3::new(dst_x, dst_y, dst_z)),
                extent,
            };
            let r = obj.state.host.copy_texture(cmd, &copy);
            rec.record_op(r, ReplayOp::CopyTexture(copy));
            trace_cmdlist_copy(
                "CopyTextureRegion",
                "tex_to_tex",
                opaque_texture_id(src_tex),
                opaque_texture_id(dst_tex),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                let dst_aspect = dst_sub.subresource.aspect;
                if matches!(dst_aspect, TextureAspect::Depth | TextureAspect::Stencil) {
                    mark_dual_plane_dirty(
                        dual,
                        dst_aspect,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                } else {
                    mark_dual_range_dirty(
                        dual,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                }
            }
        }
        _ => {}
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_copy_resource(
    this: *mut c_void,
    dst_resource: *mut c_void,
    src_resource: *mut c_void,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst), Some(src)) = (unsafe { ID3D12Resource::from_raw(dst_resource) }, unsafe {
        ID3D12Resource::from_raw(src_resource)
    }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;
    match (dst.state.inner.handle, src.state.inner.handle) {
        (ResourceHandle::Buffer(dst_buf), ResourceHandle::Buffer(src_buf)) => {
            let size = dst.state.inner.desc.width.min(src.state.inner.desc.width);
            let dst_off = dst.state.inner.host_buffer_offset();
            let src_off = src.state.inner.host_buffer_offset();
            if dst_off.checked_add(size).is_none() || src_off.checked_add(size).is_none() {
                rec.record_err(Err(GpuError::OutOfRange));
                return;
            }
            let copy = BufferCopy::new(BufferRange::new(src_buf, src_off, size), dst_buf, dst_off);
            let r = obj.state.host.copy_buffer(cmd, &copy);
            rec.record_op(r, ReplayOp::CopyBuffer(copy));
            trace_cmdlist_copy(
                "CopyResource",
                "buf_to_buf",
                opaque_buffer_id(src_buf),
                opaque_buffer_id(dst_buf),
                size,
                1,
                1,
            );
        }
        (
            ResourceHandle::Texture {
                id: dst_tex,
                format: dst_fmt,
            },
            ResourceHandle::Texture {
                id: src_tex,
                format: src_fmt,
            },
        ) => {
            if let Some(dual) = src.state.inner.dual_depth_uav.as_ref() {
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    "CopyResource",
                    &src.state.inner.desc,
                    0,
                    dual.mip_levels,
                    0,
                    dual.depth_or_array,
                    Some(ResourceState::CopySource),
                    None,
                );
            }
            if let Some(dual) = dst.state.inner.dual_depth_uav.as_ref() {
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    "CopyResource",
                    &dst.state.inner.desc,
                    0,
                    dual.mip_levels,
                    0,
                    dual.depth_or_array,
                    Some(ResourceState::CopyDest),
                    None,
                );
            }
            if is_depth_or_typeless_texture(dst.state.inner.desc.format, dst.state.inner.desc.flags)
            {
                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                    op: "CopyResource",
                    res_dxgi_fmt: dst.state.inner.desc.format,
                    res_flags: dst.state.inner.desc.flags,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    before: "CopyDest",
                    after: "CopyDest",
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "copy_dst",
                });
            }
            if is_depth_or_typeless_texture(src.state.inner.desc.format, src.state.inner.desc.flags)
            {
                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                    op: "CopyResource",
                    res_dxgi_fmt: src.state.inner.desc.format,
                    res_flags: src.state.inner.desc.flags,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    before: "CopySource",
                    after: "CopySource",
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "copy_src",
                });
            }
            let extent = Extent3::new(
                src.state.inner.desc.width as u32,
                src.state.inner.desc.height,
                u32::from(src.state.inner.desc.depth_or_array_size).max(1),
            );
            let copy = TextureCopy {
                src: TextureSubresource::whole(src_tex, src_fmt.aspect()),
                dst: TextureSubresource::whole(dst_tex, dst_fmt.aspect()),
                extent,
            };
            let r = obj.state.host.copy_texture(cmd, &copy);
            rec.record_op(r, ReplayOp::CopyTexture(copy));
            trace_cmdlist_copy(
                "CopyResource",
                "tex_to_tex",
                opaque_texture_id(src_tex),
                opaque_texture_id(dst_tex),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
            if let Some(dual) = dst.state.inner.dual_depth_uav.as_ref() {
                mark_dual_range_dirty(
                    dual,
                    0,
                    dual.mip_levels,
                    0,
                    dual.depth_or_array,
                    DirtyState::DepthDirty,
                    Some(ResourceState::CopyDest),
                    None,
                );
            }
        }
        _ => {}
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_ia_set_primitive_topology(
    this: *mut c_void,
    topology: D3D_PRIMITIVE_TOPOLOGY,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.raw_topology = topology;
    rec.topology = Some(d3d_topology_to_gantry(topology));
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_rs_set_viewports(
    this: *mut c_void,
    num_viewports: u32,
    viewports: *const D3D12_VIEWPORT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Zero counts are no-ops that ignore the pointer. Positive counts require a non-null,
    // aligned pointer within the public per-pipeline viewport bound and a slice-safe layout;
    // any violation is a whole-call no-op before any typed read, mutation, or host call.
    // SAFETY: Caller passes `num_viewports` valid `D3D12_VIEWPORT` structs when accepted.
    let Some(slice) = (unsafe { ffi_array(viewports, num_viewports, MAX_VIEWPORTS_PER_PIPELINE) })
    else {
        return;
    };
    let mapped: Vec<Viewport> = slice
        .iter()
        .map(|v| Viewport {
            x: v.top_left_x,
            y: v.top_left_y,
            width: v.width,
            height: v.height,
            min_depth: v.min_depth,
            max_depth: v.max_depth,
        })
        .collect();
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.viewports = mapped;
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_viewports(cmd, &rec.viewports);
            if r.is_ok() {
                let vps = rec.viewports.clone();
                rec.push_replay_op(ReplayOp::SetViewports(vps));
            } else {
                rec.record_err(r);
            }
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_rs_set_scissor_rects(
    this: *mut c_void,
    num_rects: u32,
    rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Zero counts are no-ops that ignore the pointer. Positive counts require a non-null,
    // aligned pointer within the public per-pipeline scissor bound and a slice-safe layout;
    // any violation is a whole-call no-op before any typed read, mutation, or host call.
    // SAFETY: Caller passes `num_rects` valid `D3D12_RECT` structs when accepted.
    let Some(slice) = (unsafe { ffi_array(rects, num_rects, MAX_VIEWPORTS_PER_PIPELINE) }) else {
        return;
    };
    let mapped: Vec<ScissorRect> = slice
        .iter()
        .map(|r| ScissorRect {
            x: r.left,
            y: r.top,
            width: r.right.saturating_sub(r.left).max(0) as u32,
            height: r.bottom.saturating_sub(r.top).max(0) as u32,
        })
        .collect();
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.scissors = mapped;
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_scissors(cmd, &rec.scissors);
            if r.is_ok() {
                let scs = rec.scissors.clone();
                rec.push_replay_op(ReplayOp::SetScissors(scs));
            } else {
                rec.record_err(r);
            }
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_om_set_blend_factor(this: *mut c_void, factor: *const [f32; 4]) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if factor.is_null() {
        return;
    }
    // SAFETY: Checked non-null.
    let f = unsafe { *factor };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.blend_factor = Some(f);
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics && obj.state.host.features().blend_factor {
            if obj.state.host.set_blend_factor(seg.id, f).is_ok() {
                rec.push_replay_op(ReplayOp::SetBlendFactor(f));
            }
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_om_set_stencil_ref(this: *mut c_void, stencil_ref: u32) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.stencil_ref = Some(stencil_ref);
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics && obj.state.host.features().stencil_reference {
            if obj
                .state
                .host
                .set_stencil_reference(seg.id, stencil_ref)
                .is_ok()
            {
                rec.push_replay_op(ReplayOp::SetStencilReference(stencil_ref));
            }
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_pipeline_state(this: *mut c_void, pso_ptr: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12PipelineState` pointer.
    let Some(pso) = (unsafe { ID3D12PipelineState::from_raw(pso_ptr) }) else {
        trace_cmdlist_set_pso_null(pso_ptr.is_null());
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    match &pso.state.kind {
        PipelineKind::Compute(id) => {
            let id = *id;
            if rec.compute_pso != Some(id) {
                rec.compute_pso = Some(id);
                rec.compute_root.dirty = true;
            }
            if let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Compute) {
                let r = obj.state.host.bind_compute_pipeline(cmd, id);
                rec.record_op(r, ReplayOp::BindComputePipeline(id));
            }
        }
        PipelineKind::Graphics(tmpl) => {
            let changed = !rec
                .graphics_pso
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, tmpl));
            if changed {
                rec.graphics_pso = Some(Arc::clone(tmpl));
                rec.bound_graphics_variant = None;
            }
            if let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)
            {
                rec.ensure_graphics_variant(&*obj.state.host, cmd);
            }
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_resource_barrier(
    this: *mut c_void,
    num_barriers: u32,
    barriers: *const D3D12_RESOURCE_BARRIER,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Zero counts are no-ops that ignore the pointer. Positive counts require a non-null,
    // aligned pointer and a slice-safe layout. D3D12 publishes no smaller barrier-count maximum,
    // so the validated slice layout plus the readable-array caller contract is the boundary.
    // SAFETY: Caller passes `num_barriers` valid `D3D12_RESOURCE_BARRIER` structs when accepted.
    let Some(slice) = (unsafe { ffi_array(barriers, num_barriers, u32::MAX) }) else {
        return;
    };
    // Grow only as barriers translate; never pre-size from an unvalidated guest count.
    let mut translated = Vec::new();
    let mut pending_tex_transitions: Vec<(
        Arc<XboxTextureGuestBacking>,
        Option<u32>,
        ResourceState,
    )> = Vec::new();
    let mut pending_state_transitions: Vec<(Weak<ResourceInner>, ResourceState)> = Vec::new();
    let has_dual = slice.iter().any(|b| match b.ty {
        D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
            // SAFETY: `b.ty == TRANSITION`.
            let t = unsafe { b.u.transition };
            unsafe { ID3D12Resource::from_raw(t.resource) }
                .is_some_and(|r| r.state.inner.dual_depth_uav.is_some())
        }
        D3D12_RESOURCE_BARRIER_TYPE_UAV => {
            // SAFETY: `b.ty == UAV`.
            let u = unsafe { b.u.uav };
            unsafe { ID3D12Resource::from_raw(u.resource) }
                .is_some_and(|r| r.state.inner.dual_depth_uav.is_some())
        }
        _ => false,
    });

    if !has_dual {
        for b in slice {
            match b.ty {
                D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                    // SAFETY: `b.ty == TRANSITION`.
                    let t = unsafe { b.u.transition };
                    // SAFETY: Valid `ID3D12Resource` pointer.
                    let Some(res) = (unsafe { ID3D12Resource::from_raw(t.resource) }) else {
                        continue;
                    };
                    let before = d3d12_state_to_gantry(t.state_before);
                    let after = d3d12_state_to_gantry(t.state_after);
                    if should_trace_depth_uav_transition(
                        res.state.inner.desc.format,
                        res.state.inner.desc.flags,
                        before,
                        after,
                    ) {
                        trace_depth_uav_sync_op(&DepthUavSyncDiag {
                            op: "ResourceBarrierTransition",
                            res_dxgi_fmt: res.state.inner.desc.format,
                            res_flags: res.state.inner.desc.flags,
                            subresource: t.subresource,
                            before: resource_state_name(before),
                            after: resource_state_name(after),
                            before_raw: t.state_before,
                            after_raw: t.state_after,
                            sync_dir: classify_depth_uav_sync_dir(before, after),
                        });
                    }
                    if before == after {
                        continue;
                    }
                    match res.state.inner.handle {
                        ResourceHandle::Buffer(buf_id) => {
                            translated.push(Barrier::buffer(buf_id, before, after));
                        }
                        ResourceHandle::Texture { id: tex_id, format } => {
                            let mip_levels = u32::from(res.state.inner.desc.mip_levels).max(1);
                            let array_layers =
                                u32::from(res.state.inner.desc.depth_or_array_size).max(1);
                            let range = if t.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                                SubresourceRange::whole(format.aspect(), mip_levels, array_layers)
                            } else {
                                let (base_mip, base_layer) = decode_d3d12_subresource(
                                    t.subresource,
                                    mip_levels,
                                    array_layers,
                                );
                                SubresourceRange {
                                    aspect: format.aspect(),
                                    base_mip,
                                    mip_count: 1,
                                    base_layer,
                                    layer_count: 1,
                                }
                            };
                            if let Some(backing) = res.state.inner.xbox_texture_backing.as_ref() {
                                let sub_opt = (t.subresource
                                    != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)
                                    .then_some(t.subresource);
                                pending_tex_transitions.push((
                                    Arc::clone(backing),
                                    sub_opt,
                                    after,
                                ));
                            }
                            if t.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                                || t.subresource == 0
                            {
                                pending_state_transitions.push((Arc::downgrade(&res.state.inner), after));
                            }
                            trace_cmdlist_barrier_tex("ResourceBarrier", tex_id, before, after);
                            translated.push(Barrier::texture(tex_id, range, before, after));
                        }
                    }
                }
                D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                    // SAFETY: `b.ty == UAV`.
                    let u = unsafe { b.u.uav };
                    if let Some(res) = unsafe { ID3D12Resource::from_raw(u.resource) } {
                        if is_depth_uav_sync_target(
                            res.state.inner.desc.format,
                            res.state.inner.desc.flags,
                        ) {
                            trace_depth_uav_sync_op(&DepthUavSyncDiag {
                                op: "ResourceBarrierUav",
                                res_dxgi_fmt: res.state.inner.desc.format,
                                res_flags: res.state.inner.desc.flags,
                                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                before: "UnorderedAccess",
                                after: "UnorderedAccess",
                                before_raw: 0,
                                after_raw: 0,
                                sync_dir: "uav_barrier",
                            });
                        }
                        match res.state.inner.handle {
                            ResourceHandle::Buffer(buf_id) => {
                                translated.push(Barrier::buffer(
                                    buf_id,
                                    ResourceState::UnorderedAccess,
                                    ResourceState::UnorderedAccess,
                                ));
                            }
                            ResourceHandle::Texture { id: tex_id, format } => {
                                let range = SubresourceRange::whole(
                                    format.aspect(),
                                    u32::from(res.state.inner.desc.mip_levels).max(1),
                                    u32::from(res.state.inner.desc.depth_or_array_size).max(1),
                                );
                                translated.push(Barrier::texture(
                                    tex_id,
                                    range,
                                    ResourceState::UnorderedAccess,
                                    ResourceState::UnorderedAccess,
                                ));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if translated.is_empty() {
            return;
        }

        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.end_pass_if_active(&*obj.state.host);
        if let Some(seg) = rec.active_segment() {
            let cmd = seg.id;
            emit_barriers_with_tex_transitions(
                &*obj.state.host,
                &mut rec,
                cmd,
                translated,
                pending_tex_transitions,
                pending_state_transitions,
            );
        }
        return;
    }

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;

    for b in slice {
        match b.ty {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                // SAFETY: `b.ty == TRANSITION`.
                let t = unsafe { b.u.transition };
                // SAFETY: Valid `ID3D12Resource` pointer.
                let Some(res) = (unsafe { ID3D12Resource::from_raw(t.resource) }) else {
                    continue;
                };
                let before = d3d12_state_to_gantry(t.state_before);
                let after = d3d12_state_to_gantry(t.state_after);
                if let Some(dual) = res.state.inner.dual_depth_uav.as_ref() {
                    let pending = std::mem::take(&mut translated);
                    let pending_tx = std::mem::take(&mut pending_tex_transitions);
                    let pending_st = std::mem::take(&mut pending_state_transitions);
                    emit_barriers_with_tex_transitions(
                        &*obj.state.host,
                        &mut rec,
                        cmd,
                        pending,
                        pending_tx,
                        pending_st,
                    );
                    apply_dual_transition(
                        &*obj.state.host,
                        &mut rec,
                        cmd,
                        dual,
                        &res.state.inner.desc,
                        t.subresource,
                        before,
                        after,
                        t.state_before,
                        t.state_after,
                    );
                    if before != after
                        && after != ResourceState::Undefined
                        && (t.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                            || t.subresource == 0)
                    {
                        rec.pending_texture_state_transitions
                            .push((Arc::downgrade(&res.state.inner), after));
                    }
                    if before != after
                        && let ResourceHandle::Texture { id: tex_id, .. } = res.state.inner.handle
                    {
                        trace_cmdlist_barrier_tex("ResourceBarrier", tex_id, before, after);
                    }
                    continue;
                }
                if should_trace_depth_uav_transition(
                    res.state.inner.desc.format,
                    res.state.inner.desc.flags,
                    before,
                    after,
                ) {
                    trace_depth_uav_sync_op(&DepthUavSyncDiag {
                        op: "ResourceBarrierTransition",
                        res_dxgi_fmt: res.state.inner.desc.format,
                        res_flags: res.state.inner.desc.flags,
                        subresource: t.subresource,
                        before: resource_state_name(before),
                        after: resource_state_name(after),
                        before_raw: t.state_before,
                        after_raw: t.state_after,
                        sync_dir: classify_depth_uav_sync_dir(before, after),
                    });
                }
                if before == after {
                    continue;
                }
                match res.state.inner.handle {
                    ResourceHandle::Buffer(buf_id) => {
                        translated.push(Barrier::buffer(buf_id, before, after));
                    }
                    ResourceHandle::Texture { id: tex_id, format } => {
                        let mip_levels = u32::from(res.state.inner.desc.mip_levels).max(1);
                        let array_layers =
                            u32::from(res.state.inner.desc.depth_or_array_size).max(1);
                        let range = if t.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                            SubresourceRange::whole(format.aspect(), mip_levels, array_layers)
                        } else {
                            let (base_mip, base_layer) =
                                decode_d3d12_subresource(t.subresource, mip_levels, array_layers);
                            SubresourceRange {
                                aspect: format.aspect(),
                                base_mip,
                                mip_count: 1,
                                base_layer,
                                layer_count: 1,
                            }
                        };
                        if let Some(backing) = res.state.inner.xbox_texture_backing.as_ref() {
                            let sub_opt = (t.subresource
                                != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)
                                .then_some(t.subresource);
                            pending_tex_transitions.push((
                                Arc::clone(backing),
                                sub_opt,
                                after,
                            ));
                        }
                        if t.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                            || t.subresource == 0
                        {
                            pending_state_transitions.push((Arc::downgrade(&res.state.inner), after));
                        }
                        trace_cmdlist_barrier_tex("ResourceBarrier", tex_id, before, after);
                        translated.push(Barrier::texture(tex_id, range, before, after));
                    }
                }
            }
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                // SAFETY: `b.ty == UAV`.
                let u = unsafe { b.u.uav };
                if let Some(res) = unsafe { ID3D12Resource::from_raw(u.resource) } {
                    if let Some(dual) = res.state.inner.dual_depth_uav.as_ref() {
                        let pending = std::mem::take(&mut translated);
                        let pending_tx = std::mem::take(&mut pending_tex_transitions);
                        let pending_st = std::mem::take(&mut pending_state_transitions);
                        emit_barriers_with_tex_transitions(
                            &*obj.state.host,
                            &mut rec,
                            cmd,
                            pending,
                            pending_tx,
                            pending_st,
                        );
                        let companions = dual.storage_companions();
                        let mut any_companion = false;
                        for (aspect, storage_id, storage_fmt) in companions.into_iter().flatten() {
                            any_companion = true;
                            sync_dual_plane_depth_to_storage(
                                &*obj.state.host,
                                &mut rec,
                                cmd,
                                dual,
                                aspect,
                                storage_id,
                                storage_fmt,
                                "ResourceBarrierUav",
                                &res.state.inner.desc,
                                0,
                                dual.mip_levels,
                                0,
                                dual.depth_or_array,
                                None,
                                Some(ResourceState::UnorderedAccess),
                            );
                            let s_range = SubresourceRange::whole(
                                storage_fmt.aspect(),
                                dual.mip_levels,
                                dual.depth_or_array,
                            );
                            emit_barriers_op(
                                &*obj.state.host,
                                &mut rec,
                                cmd,
                                vec![Barrier::texture(
                                    storage_id,
                                    s_range,
                                    ResourceState::UnorderedAccess,
                                    ResourceState::UnorderedAccess,
                                )],
                            );
                        }
                        if any_companion {
                            trace_depth_uav_sync_op(&DepthUavSyncDiag {
                                op: "ResourceBarrierUav",
                                res_dxgi_fmt: res.state.inner.desc.format,
                                res_flags: res.state.inner.desc.flags,
                                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                before: "UnorderedAccess",
                                after: "UnorderedAccess",
                                before_raw: 0,
                                after_raw: 0,
                                sync_dir: "uav_barrier",
                            });
                        }
                        continue;
                    }
                    if is_depth_uav_sync_target(
                        res.state.inner.desc.format,
                        res.state.inner.desc.flags,
                    ) {
                        trace_depth_uav_sync_op(&DepthUavSyncDiag {
                            op: "ResourceBarrierUav",
                            res_dxgi_fmt: res.state.inner.desc.format,
                            res_flags: res.state.inner.desc.flags,
                            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            before: "UnorderedAccess",
                            after: "UnorderedAccess",
                            before_raw: 0,
                            after_raw: 0,
                            sync_dir: "uav_barrier",
                        });
                    }
                    match res.state.inner.handle {
                        ResourceHandle::Buffer(buf_id) => {
                            translated.push(Barrier::buffer(
                                buf_id,
                                ResourceState::UnorderedAccess,
                                ResourceState::UnorderedAccess,
                            ));
                        }
                        ResourceHandle::Texture { id: tex_id, format } => {
                            let range = SubresourceRange::whole(
                                format.aspect(),
                                u32::from(res.state.inner.desc.mip_levels).max(1),
                                u32::from(res.state.inner.desc.depth_or_array_size).max(1),
                            );
                            translated.push(Barrier::texture(
                                tex_id,
                                range,
                                ResourceState::UnorderedAccess,
                                ResourceState::UnorderedAccess,
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    emit_barriers_with_tex_transitions(
        &*obj.state.host,
        &mut rec,
        cmd,
        translated,
        pending_tex_transitions,
        pending_state_transitions,
    );
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_descriptor_heaps(
    this: *mut c_void,
    num_heaps: u32,
    heaps: *const *mut c_void,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if !obj.state.host.features().descriptor_heap_roots {
        crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, 0);
        return;
    }
    if num_heaps == 0 {
        // A zero count is the only clear form; the pointer argument is ignored and never
        // dereferenced.
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.descriptor_heaps.clear();
        if let Some(seg) = rec.active_segment() {
            if obj.state.host.set_descriptor_heaps(seg.id, &[]).is_ok() {
                rec.push_replay_op(ReplayOp::SetDescriptorHeaps(Vec::new()));
            }
        }
        crate::trace::trace_cmdlist_set_descriptor_heaps(0, 0);
        return;
    }
    // Positive counts require a non-null, aligned pointer array of at most one CBV/SRV/UAV
    // heap and one sampler heap. Any violation is a whole-call no-op preserving prior bindings.
    if num_heaps > 2 || heaps.is_null() {
        crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, 0);
        return;
    }
    if !(heaps as usize).is_multiple_of(align_of::<*mut c_void>()) {
        crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, 0);
        return;
    }
    let mut ids = Vec::with_capacity(num_heaps as usize);
    let mut saw_cbv_srv_uav = false;
    let mut saw_sampler = false;
    for index in 0..num_heaps as usize {
        // SAFETY: `heaps` was checked non-null, pointer-aligned, and `num_heaps` is 1 or 2,
        // so `num_heaps` live `*mut c_void` words are readable by the caller contract.
        let ptr = unsafe { *heaps.add(index) };
        let Some(entry) = obj.state.descriptors.resolve_heap_object(ptr) else {
            crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
            return;
        };
        if entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE == 0 {
            crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
            return;
        }
        let Some(host_heap) = entry.host_heap else {
            crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
            return;
        };
        match entry.desc.ty {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => {
                if saw_cbv_srv_uav {
                    crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
                    return;
                }
                saw_cbv_srv_uav = true;
                ids.push(host_heap);
            }
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
                if saw_sampler {
                    crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
                    return;
                }
                saw_sampler = true;
                ids.push(host_heap);
            }
            _ => {
                crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
                return;
            }
        }
    }
    let resolved_count = ids.len() as u32;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.descriptor_heaps = ids.clone();
    if let Some(seg) = rec.active_segment() {
        if obj.state.host.set_descriptor_heaps(seg.id, &ids).is_ok() {
            rec.push_replay_op(ReplayOp::SetDescriptorHeaps(ids));
        }
    }
    crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, resolved_count);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_compute_root_signature(this: *mut c_void, root_sig: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(root_sig) }) else {
        crate::trace::trace_cmdlist_set_root_signature("SetComputeRootSignature", 0);
        return;
    };
    let param_count = rs.state.parameters.len() as u32;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.compute_root.clear();
    rec.compute_root.bound = true;
    rec.compute_root.params = rs.state.parameters.clone();
    crate::trace::trace_cmdlist_set_root_signature("SetComputeRootSignature", param_count);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_graphics_root_signature(this: *mut c_void, root_sig: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(root_sig) }) else {
        crate::trace::trace_cmdlist_set_root_signature("SetGraphicsRootSignature", 0);
        return;
    };
    let param_count = rs.state.parameters.len() as u32;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.graphics_root.clear();
    rec.graphics_root.bound = true;
    rec.graphics_root.params = rs.state.parameters.clone();
    crate::trace::trace_cmdlist_set_root_signature("SetGraphicsRootSignature", param_count);
}
}

/// Whether a public descriptor range kind is compatible with a D3D12 descriptor heap type.
///
/// A CBV/SRV/UAV heap serves view ranges only and a sampler heap serves sampler ranges only;
/// mixed ranges, RTV/DSV/unknown heap types, and future unknown descriptor kinds are rejected.
fn table_range_compatible(heap_ty: u32, kind: DescriptorKind) -> bool {
    match heap_ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => matches!(
            kind,
            DescriptorKind::ConstantBufferView
                | DescriptorKind::ShaderResourceView
                | DescriptorKind::UnorderedAccessView
        ),
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => matches!(kind, DescriptorKind::Sampler),
        _ => false,
    }
}

/// Validate and record a descriptor table binding.
///
/// Invalid handles, heaps, parameter metadata, range kinds, or bounds return before any
/// recording-state mutation or host call (whole-call no-op).
fn record_root_table(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    let Some((heap_id, start_slot)) = decode_gpu_handle(base_descriptor) else {
        return;
    };
    let Some(heap) = obj.state.descriptors.get(heap_id) else {
        return;
    };
    let Some(host_heap) = heap.host_heap else {
        return;
    };
    let shader_visible = heap.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    let shader_heap_type = heap.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || heap.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    if !shader_visible || !shader_heap_type {
        return;
    }
    if start_slot >= heap.desc.num_descriptors {
        return;
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let phase = if is_compute {
        &mut rec.compute_root
    } else {
        &mut rec.graphics_root
    };
    let Some(RootParamMeta::Table { ranges, .. }) = phase.params.get(param_index as usize) else {
        return;
    };
    if ranges.is_empty() {
        return;
    }
    let mut total = 0u32;
    for r in ranges {
        if r.count == 0 || !table_range_compatible(heap.desc.ty, r.kind) {
            return;
        }
        let Some(next) = total.checked_add(r.count) else {
            return;
        };
        total = next;
    }
    let Some(end_slot) = start_slot.checked_add(total) else {
        return;
    };
    if end_slot > heap.desc.num_descriptors {
        return;
    }
    let desc_ranges = vec![DescriptorRange::new(host_heap, start_slot, total)];
    phase.tables.insert(
        param_index,
        BoundTable {
            heap: Arc::clone(&heap),
            ranges: desc_ranges,
        },
    );
    phase.dirty = true;
    if obj.state.is_xbox {
        if !rec
            .bound_table_ranges
            .iter()
            .any(|(h, s, c)| Arc::ptr_eq(h, &heap) && *s == start_slot && *c == total)
        {
            rec.bound_table_ranges
                .push((Arc::clone(&heap), start_slot, total));
        }
        drop(rec);
        obj.state
            .descriptors
            .sync_heap_range(&*obj.state.host, &heap, start_slot, total, "table");
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_compute_root_descriptor_table(
    this: *mut c_void,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_table(obj, true, param_index, base_descriptor);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_graphics_root_descriptor_table(
    this: *mut c_void,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_table(obj, false, param_index, base_descriptor);
}
}

/// Public D3D12 per-parameter maximum for inline 32-bit root constants.
const MAX_ROOT_CONSTANTS_DWORDS: u32 = 64;

/// Public D3D12 maximum viewport/scissor entry count per pipeline
/// (`D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`).
const MAX_VIEWPORTS_PER_PIPELINE: u32 = 16;

/// Public D3D12 maximum input-assembler vertex-buffer slot count
/// (`D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT`).
const MAX_VERTEX_BUFFER_SLOTS: u32 = 32;

/// Validate the byte layout of a counted FFI array of `T`.
///
/// Returns `None` for a zero count, a `count * size_of::<T>()` overflow, or a total byte
/// length above `isize::MAX`. Performs no memory access.
fn checked_ffi_slice_len<T>(count: usize) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let bytes = count.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    Some(count)
}

/// Validate a counted guest pointer array without dereferencing it.
///
/// Returns `None` when `count` is zero or exceeds `max_count`, `ptr` is null or not aligned
/// for `T`, or the array byte layout overflows or exceeds `isize::MAX`.
///
/// # Safety
///
/// When this returns `Some`, the caller must guarantee that `ptr` points to `count`
/// initialized, readable `T` values for the lifetime of the returned slice.
unsafe fn ffi_array<'a, T>(ptr: *const T, count: u32, max_count: u32) -> Option<&'a [T]> {
    if count == 0 || count > max_count {
        return None;
    }
    if ptr.is_null() {
        return None;
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return None;
    }
    let len = checked_ffi_slice_len::<T>(count as usize)?;
    // SAFETY: Caller guarantees `ptr` is readable for `count` initialized `T` values; the
    // count bound, non-null check, alignment check, and layout check all passed above.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Source of validated 32-bit root-constant words passed to [`record_root_constants`].
enum RootConstantSource<'a> {
    /// One or more owned words (singular setters).
    Words(&'a [u32]),
    /// Guest pointer to `count` readable 32-bit words (plural setters).
    ///
    /// The pointer is never dereferenced until the root parameter metadata and the
    /// destination range have been validated.
    GuestArray { ptr: *const u32, count: u32 },
}

impl RootConstantSource<'_> {
    fn word_count(&self) -> usize {
        match self {
            RootConstantSource::Words(words) => words.len(),
            RootConstantSource::GuestArray { count, .. } => *count as usize,
        }
    }

    /// Copy the source words only after the caller has validated the root parameter and bounds.
    fn read_words(&self) -> Option<Vec<u32>> {
        match self {
            RootConstantSource::Words(words) => Some(words.to_vec()),
            RootConstantSource::GuestArray { ptr, count } => {
                if ptr.is_null() || !(*ptr as usize).is_multiple_of(align_of::<u32>()) {
                    return None;
                }
                let count = *count as usize;
                let mut words = Vec::with_capacity(count);
                for index in 0..count {
                    // SAFETY: Wrappers reject null/misaligned pointers/counts, and the caller
                    // bounds `count` by the validated root-parameter dword count before reading.
                    words.push(unsafe { ptr.add(index).read_unaligned() });
                }
                Some(words)
            }
        }
    }
}

/// Validate and record inline 32-bit root constants.
///
/// Missing/wrong-type/out-of-range parameters, overflows, out-of-bounds offsets/counts, and
/// invalid guest source arrays return before any shadow allocation/mutation or host call
/// (whole-call no-op). The shadow is sized only from validated root-parameter metadata.
fn record_root_constants(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    source: RootConstantSource<'_>,
    dest_offset: u32,
) {
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let phase = if is_compute {
        &mut rec.compute_root
    } else {
        &mut rec.graphics_root
    };
    let Some(RootParamMeta::Constants { dword_count, .. }) = phase.params.get(param_index as usize)
    else {
        return;
    };
    let expected = *dword_count as usize;
    let max_dwords = obj.state.host.features().max_root_constants_dwords as usize;
    if expected == 0 || expected > max_dwords || expected > MAX_ROOT_CONSTANTS_DWORDS as usize {
        return;
    }
    let count = source.word_count();
    if count == 0 {
        return;
    }
    let Some(needed) = (dest_offset as usize).checked_add(count) else {
        return;
    };
    if needed > expected {
        return;
    }
    let Some(words) = source.read_words() else {
        return;
    };
    let shadow = phase
        .constants
        .entry(param_index)
        .or_insert_with(|| vec![0u32; expected]);
    // The shadow is always sized from validated metadata, never from the guest offset/count.
    if shadow.len() != expected {
        shadow.resize(expected, 0);
    }
    let Some(target) = shadow.get_mut(dest_offset as usize..needed) else {
        return;
    };
    target.copy_from_slice(&words);
    phase.dirty = true;
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_compute_root_32bit_constant(
    this: *mut c_void,
    param_index: u32,
    src_data: u32,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(
        obj,
        true,
        param_index,
        RootConstantSource::Words(&[src_data]),
        dest_offset,
    );
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_graphics_root_32bit_constant(
    this: *mut c_void,
    param_index: u32,
    src_data: u32,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(
        obj,
        false,
        param_index,
        RootConstantSource::Words(&[src_data]),
        dest_offset,
    );
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_compute_root_32bit_constants(
    this: *mut c_void,
    param_index: u32,
    num_32bit_values: u32,
    src_data: *const c_void,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_32bit_values == 0 || src_data.is_null() {
        return;
    }
    if !(src_data as usize).is_multiple_of(align_of::<u32>()) {
        return;
    }
    record_root_constants(
        obj,
        true,
        param_index,
        RootConstantSource::GuestArray {
            ptr: src_data as *const u32,
            count: num_32bit_values,
        },
        dest_offset,
    );
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_graphics_root_32bit_constants(
    this: *mut c_void,
    param_index: u32,
    num_32bit_values: u32,
    src_data: *const c_void,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_32bit_values == 0 || src_data.is_null() {
        return;
    }
    if !(src_data as usize).is_multiple_of(align_of::<u32>()) {
        return;
    }
    record_root_constants(
        obj,
        false,
        param_index,
        RootConstantSource::GuestArray {
            ptr: src_data as *const u32,
            count: num_32bit_values,
        },
        dest_offset,
    );
}
}

/// Root-descriptor setter family, matched against the active root parameter metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootDescriptorKind {
    /// `Set*RootConstantBufferView`.
    Cbv,
    /// `Set*RootShaderResourceView`.
    Srv,
    /// `Set*RootUnorderedAccessView`.
    Uav,
}

impl RootDescriptorKind {
    /// Whether `meta` declares the exact root parameter type required by this setter family.
    fn matches(self, meta: &RootParamMeta) -> bool {
        matches!(
            (self, meta),
            (RootDescriptorKind::Cbv, RootParamMeta::Cbv { .. })
                | (RootDescriptorKind::Srv, RootParamMeta::Srv { .. })
                | (RootDescriptorKind::Uav, RootParamMeta::Uav { .. })
        )
    }
}

/// Validate and record a root-descriptor GPU virtual address binding.
///
/// Missing/out-of-range parameters, non-descriptor roots (`Constants`/`Table`/heap roots), and
/// cross-kind descriptor setters return before any recording-state mutation or host call
/// (whole-call no-op). Matching calls keep the existing size mapping and replay semantics.
fn record_root_descriptor(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
    kind: RootDescriptorKind,
) {
    const ROOT_DESC_MIN_SPAN: u64 = 256;
    let translated_covering = obj.state.buffer_addrs.resolve_host_address_covering(
        &*obj.state.host,
        gpu_va,
        ROOT_DESC_MIN_SPAN,
    );
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let phase = if is_compute {
        &mut rec.compute_root
    } else {
        &mut rec.graphics_root
    };
    let Some(meta) = phase.params.get(param_index as usize) else {
        return;
    };
    if !kind.matches(meta) {
        return;
    }
    let (addr, size) = if let Some((host_addr, rem)) = translated_covering {
        (host_addr, rem)
    } else if obj.state.is_xbox {
        drop(rec);
        let fallback = match obj.state.uma_importer.as_ref() {
            Some(importer) => {
                importer.resolve_or_auto_import_host_address(gpu_va, ROOT_DESC_MIN_SPAN)
            }
            None => obj
                .state
                .buffer_addrs
                .resolve_host_address(&*obj.state.host, gpu_va)
                .ok_or(if gpu_va == 0 {
                    "zero_va"
                } else {
                    "unmapped_va"
                }),
        };
        let (host_addr, rem) = match fallback {
            Ok(res) => res,
            Err(reason) => {
                trace_va_translate_miss_with_span("SetRootDescriptor", reason, ROOT_DESC_MIN_SPAN);
                return;
            }
        };
        rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let phase = if is_compute {
            &mut rec.compute_root
        } else {
            &mut rec.graphics_root
        };
        // Re-validate after releasing and reacquiring `rec` in case roots changed concurrently.
        let Some(meta) = phase.params.get(param_index as usize) else {
            return;
        };
        if !kind.matches(meta) {
            return;
        }
        phase.descriptors.insert(param_index, (host_addr, rem));
        phase.dirty = true;
        return;
    } else {
        obj.state
            .buffer_addrs
            .resolve_host_address(&*obj.state.host, gpu_va)
            .unwrap_or((gpu_va, ROOT_DESC_MIN_SPAN))
    };
    phase.descriptors.insert(param_index, (addr, size));
    phase.dirty = true;
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_compute_root_constant_buffer_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, true, param_index, gpu_va, RootDescriptorKind::Cbv);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_graphics_root_constant_buffer_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, false, param_index, gpu_va, RootDescriptorKind::Cbv);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_compute_root_shader_resource_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, true, param_index, gpu_va, RootDescriptorKind::Srv);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_graphics_root_shader_resource_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, false, param_index, gpu_va, RootDescriptorKind::Srv);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_compute_root_unordered_access_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, true, param_index, gpu_va, RootDescriptorKind::Uav);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_set_graphics_root_unordered_access_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, false, param_index, gpu_va, RootDescriptorKind::Uav);
}
}

fn resolve_cmdlist_buffer(
    state: &CommandListState,
    op: &'static str,
    buffer_location: u64,
    size_in_bytes: u32,
) -> Option<(BufferId, u64)> {
    let required = u64::from(size_in_bytes);
    let min_span = required.max(1);
    if let Some((buf, off, rem)) = state
        .buffer_addrs
        .resolve_covering(buffer_location, min_span)
        && rem >= required
    {
        return Some((buf, off));
    }
    if state.is_xbox {
        let res = match state.uma_importer.as_ref() {
            Some(importer) => importer.resolve_or_auto_import_buffer(buffer_location, min_span),
            None => Err(if state.buffer_addrs.resolve(buffer_location).is_some() {
                "span_exceeds_buffer"
            } else if buffer_location == 0 {
                "zero_va"
            } else {
                "unmapped_va"
            }),
        };
        match res {
            Ok((buf, off, rem)) if rem >= required => return Some((buf, off)),
            Ok(_) => {
                trace_va_translate_miss_with_span(op, "span_exceeds_buffer", min_span);
            }
            Err(reason) => {
                trace_va_translate_miss_with_span(op, reason, min_span);
            }
        }
    } else if state.buffer_addrs.resolve(buffer_location).is_some() {
        trace_va_translate_miss_with_span(op, "span_exceeds_buffer", min_span);
    }
    None
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_ia_set_index_buffer(
    this: *mut c_void,
    view: *const D3D12_INDEX_BUFFER_VIEW,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if view.is_null() {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.index_buffer = None;
        rec.guest_index_buffer = None;
        crate::trace::trace_cmdlist_ia_set_index_buffer(false, 0, false);
        return;
    }
    // SAFETY: Checked non-null.
    let v = unsafe { *view };
    let Some(format) = dxgi_to_index_format(v.format) else {
        trace_va_translate_miss_with_span(
            "IASetIndexBuffer",
            "unsupported_index_format",
            u64::from(v.size_in_bytes),
        );
        crate::trace::trace_cmdlist_ia_set_index_buffer(true, v.format, false);
        return;
    };
    let Some((buffer, offset)) = resolve_cmdlist_buffer(
        &obj.state,
        "IASetIndexBuffer",
        v.buffer_location,
        v.size_in_bytes,
    ) else {
        crate::trace::trace_cmdlist_ia_set_index_buffer(true, v.format, false);
        return;
    };
    let ib_view = IndexBufferView {
        buffer,
        offset,
        size: u64::from(v.size_in_bytes),
        format,
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.index_buffer = Some(ib_view);
    rec.guest_index_buffer = Some((ib_view, v));
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_index_buffer(cmd, ib_view);
            rec.record_op(r, ReplayOp::SetIndexBuffer(ib_view));
        }
    }
    crate::trace::trace_cmdlist_ia_set_index_buffer(true, v.format, true);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_ia_set_vertex_buffers(
    this: *mut c_void,
    start_slot: u32,
    num_views: u32,
    views: *const D3D12_VERTEX_BUFFER_VIEW,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_views == 0 {
        // Zero views is a no-op that does not clear bindings and ignores the pointer.
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, 0, 0);
        return;
    }
    let Some(end_slot) = start_slot.checked_add(num_views) else {
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, 0);
        return;
    };
    if end_slot > MAX_VERTEX_BUFFER_SLOTS {
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, 0);
        return;
    }
    // Local validity uses the public D3D12 bound (32 slots): positive counts require a non-null,
    // aligned pointer, checked slot-end arithmetic within the public bound, and a slice-safe
    // layout; otherwise the call is a whole-call no-op before any typed read, address resolution,
    // mutation, or host call. A D3D12-valid-shaped request above the host's smaller
    // `features().max_vertex_buffers` is still forwarded so the host's existing OutOfRange error
    // is recorded exactly as before.
    // SAFETY: Caller passes `num_views` valid `D3D12_VERTEX_BUFFER_VIEW` structs when accepted.
    let Some(slice) = (unsafe { ffi_array(views, num_views, MAX_VERTEX_BUFFER_SLOTS) }) else {
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, 0);
        return;
    };
    let mut mapped = Vec::with_capacity(slice.len());
    for v in slice {
        let Some((buffer, offset)) = resolve_cmdlist_buffer(
            &obj.state,
            "IASetVertexBuffers",
            v.buffer_location,
            v.size_in_bytes,
        ) else {
            crate::trace::trace_cmdlist_ia_set_vertex_buffers(
                start_slot,
                num_views,
                mapped.len() as u32,
            );
            return;
        };
        mapped.push(VertexBufferView {
            buffer,
            offset,
            stride: v.stride_in_bytes,
            size: u64::from(v.size_in_bytes),
        });
    }
    let resolved_count = mapped.len() as u32;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.vertex_buffers.retain(|(s, _)| *s != start_slot);
    rec.vertex_buffers.push((start_slot, mapped.clone()));
    for (idx, (host_vb, guest_vb)) in mapped.iter().zip(slice.iter()).enumerate() {
        rec.guest_vertex_buffers
            .insert(start_slot + idx as u32, (*host_vb, *guest_vb));
    }
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_vertex_buffers(cmd, start_slot, &mapped);
            rec.record_op(
                r,
                ReplayOp::SetVertexBuffers {
                    first_slot: start_slot,
                    views: mapped,
                },
            );
        }
    }
    crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, resolved_count);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_om_set_render_targets(
    this: *mut c_void,
    num_rtvs: u32,
    rtv_descriptors: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    rts_single_handle_to_descriptor_range: i32,
    dsv_descriptor: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let single_range = rts_single_handle_to_descriptor_range != 0;
    let has_dsv_ptr = !dsv_descriptor.is_null();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "OMSetRenderTargets",
            "null_this",
            num_rtvs,
            single_range,
            has_dsv_ptr,
        );
        return;
    };
    // Validate every RTV/DSV handle and the aggregate RTV array pointer before taking the
    // recording lock, so invalid calls are whole-call no-ops preserving prior bindings.
    if num_rtvs > 8 {
        crate::trace::trace_cmdlist_rt_rejected(
            "OMSetRenderTargets",
            "num_rtvs_oob",
            num_rtvs,
            single_range,
            has_dsv_ptr,
        );
        return;
    }
    let mut rtvs = Vec::with_capacity(num_rtvs as usize);
    let mut rtv0_dims: Option<(u32, u32)> = None;
    let mut rtv0_tex_id: Option<TextureId> = None;
    if num_rtvs > 0 {
        if rtv_descriptors.is_null() {
            crate::trace::trace_cmdlist_rt_rejected(
                "OMSetRenderTargets",
                "null_rtv_ptr",
                num_rtvs,
                single_range,
                has_dsv_ptr,
            );
            return;
        }
        if single_range {
            // SAFETY: Single contiguous descriptor handle.
            let base = unsafe { std::ptr::read_unaligned(rtv_descriptors) };
            let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(base) else {
                let reason = if base.ptr == 0 {
                    "rtv_zero_handle"
                } else {
                    "rtv_unresolved"
                };
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    reason,
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            };
            if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_RTV {
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    "rtv_wrong_heap",
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            }
            let slots = resolved
                .entry
                .slots
                .read()
                .unwrap_or_else(|p| p.into_inner());
            for i in 0..num_rtvs {
                let Some(slot_index) = resolved.slot.checked_add(i) else {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        "rtv_slot_oob",
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                };
                if slot_index >= resolved.entry.desc.num_descriptors {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        "rtv_slot_oob",
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                }
                match slots.get(slot_index as usize) {
                    Some(CpuDescriptorSlot::Rtv {
                        view,
                        texture,
                        width,
                        height,
                        ..
                    }) => {
                        if rtv0_dims.is_none() {
                            rtv0_dims = Some((*width, *height));
                            rtv0_tex_id = Some(*texture);
                        }
                        rtvs.push(*view);
                    }
                    _ => {
                        crate::trace::trace_cmdlist_rt_rejected(
                            "OMSetRenderTargets",
                            "rtv_slot_empty",
                            num_rtvs,
                            single_range,
                            has_dsv_ptr,
                        );
                        return;
                    }
                }
            }
        } else {
            // Reject a misaligned non-null array pointer before reading any typed handle.
            if !(rtv_descriptors as usize).is_multiple_of(align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>())
            {
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    "unaligned_rtv_ptr",
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            }
            for index in 0..num_rtvs as usize {
                // SAFETY: `rtv_descriptors` was checked non-null and aligned, and
                // `num_rtvs` is bounded by the public maximum of 8 handles.
                let h = unsafe { *rtv_descriptors.add(index) };
                let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(h) else {
                    let reason = if h.ptr == 0 {
                        "rtv_zero_handle"
                    } else {
                        "rtv_unresolved"
                    };
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        reason,
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                };
                if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_RTV {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        "rtv_wrong_heap",
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                }
                let slots = resolved
                    .entry
                    .slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                match slots.get(resolved.slot as usize) {
                    Some(CpuDescriptorSlot::Rtv {
                        view,
                        texture,
                        width,
                        height,
                        ..
                    }) => {
                        if rtv0_dims.is_none() {
                            rtv0_dims = Some((*width, *height));
                            rtv0_tex_id = Some(*texture);
                        }
                        rtvs.push(*view);
                    }
                    _ => {
                        crate::trace::trace_cmdlist_rt_rejected(
                            "OMSetRenderTargets",
                            "rtv_slot_empty",
                            num_rtvs,
                            single_range,
                            has_dsv_ptr,
                        );
                        return;
                    }
                }
            }
        }
    }

    let dsv_info = if dsv_descriptor.is_null() {
        None
    } else {
        // SAFETY: Checked non-null.
        let h = unsafe { std::ptr::read_unaligned(dsv_descriptor) };
        let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(h) else {
            let reason = if h.ptr == 0 {
                "dsv_zero_handle"
            } else {
                "dsv_unresolved"
            };
            crate::trace::trace_cmdlist_rt_rejected(
                "OMSetRenderTargets",
                reason,
                num_rtvs,
                single_range,
                has_dsv_ptr,
            );
            return;
        };
        if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
            crate::trace::trace_cmdlist_rt_rejected(
                "OMSetRenderTargets",
                "dsv_wrong_heap",
                num_rtvs,
                single_range,
                has_dsv_ptr,
            );
            return;
        }
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Dsv {
                view,
                texture,
                mip,
                base_layer,
                layer_count,
                res_dxgi_fmt,
                res_flags,
                ..
            }) => Some((
                *view,
                *texture,
                *mip,
                *base_layer,
                *layer_count,
                *res_dxgi_fmt,
                *res_flags,
            )),
            _ => {
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    "dsv_slot_empty",
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            }
        }
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    if let Some((_, texture, mip, base_layer, layer_count, res_dxgi_fmt, res_flags)) = dsv_info {
        let dual = obj
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&texture)
            .cloned();
        if let Some(dual) = dual {
            if let Some(seg) = rec.active_segment() {
                let cmd = seg.id;
                let dummy_desc = D3D12_RESOURCE_DESC {
                    format: res_dxgi_fmt,
                    flags: res_flags,
                    ..Default::default()
                };
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    &dual,
                    "OMSetRenderTargets",
                    &dummy_desc,
                    mip,
                    1,
                    base_layer,
                    layer_count,
                    Some(ResourceState::DepthStencilWrite),
                    None,
                );
                mark_dual_range_dirty(
                    &dual,
                    mip,
                    1,
                    base_layer,
                    layer_count,
                    DirtyState::DepthDirty,
                    Some(ResourceState::DepthStencilWrite),
                    None,
                );
            }
        }
    }
    rec.bound_rtvs = rtvs;
    rec.bound_rtv0_dims = rtv0_dims;
    rec.bound_rtv0_tex_id = rtv0_tex_id;
    rec.bound_dsv = dsv_info.map(|(view, ..)| view);
    crate::trace::trace_cmdlist_rt_event(
        "OMSetRenderTargets",
        rec.bound_rtvs.len() as u32,
        rec.bound_dsv.is_some(),
        rec.bound_rtv0_tex_id,
    );
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_clear_depth_stencil_view(
    this: *mut c_void,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    clear_flags: D3D12_CLEAR_FLAGS,
    depth: f32,
    stencil: u8,
    _num_rects: u32,
    _rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "null_this",
            1,
            false,
            true,
        );
        return;
    };
    let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(dsv) else {
        let reason = if dsv.ptr == 0 {
            "zero_handle"
        } else {
            "unresolved"
        };
        crate::trace::trace_cmdlist_rt_rejected("ClearDepthStencilView", reason, 1, false, true);
        return;
    };
    if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "wrong_heap",
            1,
            false,
            true,
        );
        return;
    }
    let (view, dsv_tex_id, dsv_mip, dsv_base_layer, dsv_layer_count, dsv_res_dxgi_fmt, dsv_res_flags) = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Dsv {
                view,
                texture,
                mip,
                base_layer,
                layer_count,
                res_dxgi_fmt,
                res_flags,
                ..
            }) => (
                *view,
                *texture,
                *mip,
                *base_layer,
                *layer_count,
                *res_dxgi_fmt,
                *res_flags,
            ),
            _ => {
                crate::trace::trace_cmdlist_rt_rejected(
                    "ClearDepthStencilView",
                    "slot_empty",
                    1,
                    false,
                    true,
                );
                return;
            }
        }
    };
    if is_depth_or_typeless_texture(dsv_res_dxgi_fmt, dsv_res_flags) {
        trace_depth_uav_sync_op(&DepthUavSyncDiag {
            op: "ClearDepthStencilView",
            res_dxgi_fmt: dsv_res_dxgi_fmt,
            res_flags: dsv_res_flags,
            subresource: dsv_mip,
            before: "DepthStencilWrite",
            after: "DepthStencilWrite",
            before_raw: clear_flags,
            after_raw: 0,
            sync_dir: "clear_dsv",
        });
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "no_segment",
            1,
            false,
            true,
        );
        return;
    };
    let cmd = seg.id;
    let dual = obj
        .state
        .dual_depth_uav_textures
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&dsv_tex_id)
        .cloned();
    let clear_d = (clear_flags & D3D12_CLEAR_FLAG_DEPTH) != 0;
    let clear_s = (clear_flags & D3D12_CLEAR_FLAG_STENCIL) != 0;
    let selective = obj.state.host.features().selective_depth_stencil_clears && (clear_d != clear_s);
    if let Some(dual) = dual {
        let dummy_desc = D3D12_RESOURCE_DESC {
            format: dsv_res_dxgi_fmt,
            flags: dsv_res_flags,
            ..Default::default()
        };
        if selective {
            let cleared_aspect = if clear_d {
                TextureAspect::Depth
            } else {
                TextureAspect::Stencil
            };
            if let Some((storage_id, storage_fmt)) = dual.storage_for_aspect(cleared_aspect) {
                sync_dual_plane_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    &dual,
                    cleared_aspect,
                    storage_id,
                    storage_fmt,
                    "ClearDepthStencilView",
                    &dummy_desc,
                    dsv_mip,
                    1,
                    dsv_base_layer,
                    dsv_layer_count,
                    Some(ResourceState::DepthStencilWrite),
                    None,
                );
            }
            mark_dual_plane_dirty(
                &dual,
                cleared_aspect,
                dsv_mip,
                1,
                dsv_base_layer,
                dsv_layer_count,
                DirtyState::DepthDirty,
                Some(ResourceState::DepthStencilWrite),
                None,
            );
        } else {
            sync_dual_range_storage_to_depth(
                &*obj.state.host,
                &mut rec,
                cmd,
                &dual,
                "ClearDepthStencilView",
                &dummy_desc,
                dsv_mip,
                1,
                dsv_base_layer,
                dsv_layer_count,
                Some(ResourceState::DepthStencilWrite),
                None,
            );
            mark_dual_range_dirty(
                &dual,
                dsv_mip,
                1,
                dsv_base_layer,
                dsv_layer_count,
                DirtyState::DepthDirty,
                Some(ResourceState::DepthStencilWrite),
                None,
            );
        }
    }
    let (r, op) = if selective {
            let d = clear_d.then_some(depth);
            let s = clear_s.then_some(stencil);
            (
                obj.state.host.clear_depth_stencil_planes(cmd, view, d, s),
                ReplayOp::ClearDepthStencilPlanes {
                    view,
                    depth: d,
                    stencil: s,
                },
            )
        } else {
            (
                obj.state
                    .host
                    .clear_depth_stencil(cmd, view, depth, stencil),
                ReplayOp::ClearDepthStencil {
                    view,
                    depth,
                    stencil,
                },
            )
        };
    if r.is_ok() {
        rec.push_replay_op(op);
    } else if let Err(e) = &r {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            crate::trace::classify_host_pipeline_error(e),
            1,
            false,
            true,
        );
    }
    rec.record_err(r);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_clear_render_target_view(
    this: *mut c_void,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    color_rgba: *const [f32; 4],
    _num_rects: u32,
    _rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "null_this",
            1,
            false,
            false,
        );
        return;
    };
    if color_rgba.is_null() {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "null_color",
            1,
            false,
            false,
        );
        return;
    }
    let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(rtv) else {
        let reason = if rtv.ptr == 0 {
            "zero_handle"
        } else {
            "unresolved"
        };
        crate::trace::trace_cmdlist_rt_rejected("ClearRenderTargetView", reason, 1, false, false);
        return;
    };
    if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_RTV {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "wrong_heap",
            1,
            false,
            false,
        );
        return;
    }
    let (view, rtv_tex_id) = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Rtv { view, texture, .. }) => (*view, *texture),
            _ => {
                crate::trace::trace_cmdlist_rt_rejected(
                    "ClearRenderTargetView",
                    "slot_empty",
                    1,
                    false,
                    false,
                );
                return;
            }
        }
    };
    // SAFETY: Checked non-null; the fixed four-float scalar color is read once with an unaligned
    // read after the RTV handle/type/slot is validated, so no alignment precondition applies.
    let color = unsafe { std::ptr::read_unaligned(color_rgba) };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "no_segment",
            1,
            false,
            false,
        );
        return;
    };
    let cmd = seg.id;
    let r = obj.state.host.clear_render_target(cmd, view, color);
    match &r {
        Ok(()) => {
            rec.push_replay_op(ReplayOp::ClearRenderTarget { view, color });
            crate::trace::record_render_target_clear();
            crate::trace::trace_cmdlist_rt_event(
                "ClearRenderTargetView",
                1,
                false,
                Some(rtv_tex_id),
            );
            crate::trace::trace_cmdlist_clear_rt_color(
                color[0] != 0.0 || color[1] != 0.0 || color[2] != 0.0,
                color[3] != 0.0,
            );
        }
        Err(e) => {
            crate::trace::trace_cmdlist_rt_rejected(
                "ClearRenderTargetView",
                crate::trace::classify_host_pipeline_error(e),
                1,
                false,
                false,
            );
        }
    }
    rec.record_err(r);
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

/// Hard cap on per-call staging allocation size for texture `ClearUAV` lowering (64 MiB).
const MAX_UAV_CLEAR_STAGING_BYTES: u64 = 64 * 1024 * 1024;

/// Reusable upload staging buffer size for chunked buffer `ClearUAV` lowering (256 KiB).
const UAV_BUFFER_CLEAR_CHUNK_BYTES: u64 = 256 * 1024;

fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Convert an IEEE-754 `f32` to `f16` bits using round-to-nearest-even.
fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_mant = (mant >> 13).max(1) as u16;
        return sign | 0x7C00 | nan_mant;
    }
    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let half_exp = ((unbiased + 15) as u32) << 10;
        let round_bit = 0x0000_1000;
        let sticky = mant & 0x0000_0FFF;
        let half_mant = mant >> 13;
        let mut res = half_exp | half_mant;
        if (mant & round_bit) != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            res += 1;
            if res >= 0x7C00 {
                return sign | 0x7C00;
            }
        }
        return sign | (res as u16);
    }
    if unbiased >= -25 {
        let shift = (-14 - unbiased) as u32;
        let sig = mant | 0x0080_0000;
        let right = shift + 13;
        let half_mant = sig >> right;
        let rem_mask = (1u32 << right) - 1;
        let rem = sig & rem_mask;
        let halfway = 1u32 << (right - 1);
        let mut res = half_mant;
        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            res += 1;
        }
        return sign | (res as u16);
    }
    sign
}

/// Convert a non-negative `f32` to an unsigned float with a 5-bit exponent (bias 15) and
/// `mant_bits` mantissa bits (6 for `R11G11B10Float` R/G, 5 for B).
fn f32_to_ufloat_bits(f: f32, mant_bits: u32) -> u32 {
    if f.is_nan() {
        return (0x1F << mant_bits) | 1;
    }
    if f <= 0.0 {
        return 0;
    }
    let bits = f.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return 0x1F << mant_bits;
    }
    if exp == 0 {
        return 0;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return 0x1F << mant_bits;
    }
    let shift = 23 - mant_bits;
    if unbiased >= -14 {
        let u_exp = ((unbiased + 15) as u32) << mant_bits;
        let u_mant = mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let mut res = u_exp | u_mant;
        if rem > halfway || (rem == halfway && (u_mant & 1) != 0) {
            res += 1;
            if res >= (0x1F << mant_bits) {
                return 0x1F << mant_bits;
            }
        }
        return res;
    }
    let right = (-14 - unbiased) as u32 + shift;
    if right >= 25 {
        return 0;
    }
    let sig = mant | 0x0080_0000;
    let u_mant = sig >> right;
    let rem_mask = (1u32 << right) - 1;
    let rem = sig & rem_mask;
    let halfway = 1u32 << (right - 1);
    let mut res = u_mant;
    if rem > halfway || (rem == halfway && (u_mant & 1) != 0) {
        res += 1;
    }
    res
}

fn float_to_unorm(f: f32, max_val: u32) -> u32 {
    if f.is_nan() || f <= 0.0 {
        0
    } else if f >= 1.0 {
        max_val
    } else {
        (f * max_val as f32 + 0.5).floor() as u32
    }
}

fn linear_to_srgb(f: f32) -> f32 {
    if f.is_nan() || f <= 0.0 {
        0.0
    } else if f >= 1.0 {
        1.0
    } else if f <= 0.003_130_8 {
        f * 12.92
    } else {
        1.055 * f.powf(1.0 / 2.4) - 0.055
    }
}

fn float_to_snorm(f: f32, max_mag: i32) -> i32 {
    if f.is_nan() || f == 0.0 {
        0
    } else if f >= 1.0 {
        max_mag
    } else if f <= -1.0 {
        -max_mag
    } else {
        let scaled = f * max_mag as f32;
        if scaled >= 0.0 {
            (scaled + 0.5).floor() as i32
        } else {
            (scaled - 0.5).ceil() as i32
        }
    }
}

/// Pack a `ClearUnorderedAccessViewUint` color value into one little-endian texel.
///
/// Returns `None` for depth/stencil, block-compressed, shared-exponent, or unmapped formats.
fn pack_uav_clear_texel_uint(format: Format, v: [u32; 4]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let len = match format {
        Format::R32G32B32A32Float | Format::R32G32B32A32Uint | Format::R32G32B32A32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_le_bytes());
            out[12..16].copy_from_slice(&v[3].to_le_bytes());
            16
        }
        Format::R32G32B32Float => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_le_bytes());
            12
        }
        Format::R32G32Float | Format::R32G32Uint | Format::R32G32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            8
        }
        Format::R32Float | Format::R32Uint | Format::R32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            4
        }
        Format::R16G16B16A16Float
        | Format::R16G16B16A16Unorm
        | Format::R16G16B16A16Snorm
        | Format::R16G16B16A16Uint
        | Format::R16G16B16A16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(v[1] as u16).to_le_bytes());
            out[4..6].copy_from_slice(&(v[2] as u16).to_le_bytes());
            out[6..8].copy_from_slice(&(v[3] as u16).to_le_bytes());
            8
        }
        Format::R16G16Float
        | Format::R16G16Unorm
        | Format::R16G16Snorm
        | Format::R16G16Uint
        | Format::R16G16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(v[1] as u16).to_le_bytes());
            4
        }
        Format::R16Float
        | Format::R16Unorm
        | Format::R16Snorm
        | Format::R16Uint
        | Format::R16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            2
        }
        Format::R8G8B8A8Unorm
        | Format::R8G8B8A8UnormSrgb
        | Format::R8G8B8A8Snorm
        | Format::R8G8B8A8Uint
        | Format::R8G8B8A8Sint => {
            out[0] = v[0] as u8;
            out[1] = v[1] as u8;
            out[2] = v[2] as u8;
            out[3] = v[3] as u8;
            4
        }
        Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb => {
            out[0] = v[2] as u8;
            out[1] = v[1] as u8;
            out[2] = v[0] as u8;
            out[3] = v[3] as u8;
            4
        }
        Format::R8G8Unorm | Format::R8G8Snorm | Format::R8G8Uint | Format::R8G8Sint => {
            out[0] = v[0] as u8;
            out[1] = v[1] as u8;
            2
        }
        Format::R8Unorm | Format::R8Snorm | Format::R8Uint | Format::R8Sint => {
            out[0] = v[0] as u8;
            1
        }
        Format::A8Unorm => {
            out[0] = v[3] as u8;
            1
        }
        Format::R10G10B10A2Unorm | Format::R10G10B10A2Uint => {
            let packed = (v[0] & 0x3FF)
                | ((v[1] & 0x3FF) << 10)
                | ((v[2] & 0x3FF) << 20)
                | ((v[3] & 0x3) << 30);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        Format::R11G11B10Float => {
            let packed = (v[0] & 0x7FF) | ((v[1] & 0x7FF) << 11) | ((v[2] & 0x3FF) << 22);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        _ => return None,
    };
    Some((out, len))
}

/// Pack a `ClearUnorderedAccessViewFloat` color value into one little-endian texel.
///
/// Returns `None` for integer, depth/stencil, block-compressed, shared-exponent, or unmapped
/// formats.
fn pack_uav_clear_texel_float(format: Format, v: [f32; 4]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let len = match format {
        Format::R32G32B32A32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
            out[12..16].copy_from_slice(&v[3].to_bits().to_le_bytes());
            16
        }
        Format::R32G32B32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
            12
        }
        Format::R32G32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            8
        }
        Format::R32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            4
        }
        Format::R16G16B16A16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            out[2..4].copy_from_slice(&f32_to_f16_bits(v[1]).to_le_bytes());
            out[4..6].copy_from_slice(&f32_to_f16_bits(v[2]).to_le_bytes());
            out[6..8].copy_from_slice(&f32_to_f16_bits(v[3]).to_le_bytes());
            8
        }
        Format::R16G16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            out[2..4].copy_from_slice(&f32_to_f16_bits(v[1]).to_le_bytes());
            4
        }
        Format::R16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            2
        }
        Format::R16G16B16A16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_unorm(v[1], 65535) as u16).to_le_bytes());
            out[4..6].copy_from_slice(&(float_to_unorm(v[2], 65535) as u16).to_le_bytes());
            out[6..8].copy_from_slice(&(float_to_unorm(v[3], 65535) as u16).to_le_bytes());
            8
        }
        Format::R16G16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_unorm(v[1], 65535) as u16).to_le_bytes());
            4
        }
        Format::R16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            2
        }
        Format::R16G16B16A16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_snorm(v[1], 32767) as i16).to_le_bytes());
            out[4..6].copy_from_slice(&(float_to_snorm(v[2], 32767) as i16).to_le_bytes());
            out[6..8].copy_from_slice(&(float_to_snorm(v[3], 32767) as i16).to_le_bytes());
            8
        }
        Format::R16G16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_snorm(v[1], 32767) as i16).to_le_bytes());
            4
        }
        Format::R16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            2
        }
        Format::R8G8B8A8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            out[2] = float_to_unorm(v[2], 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::R8G8B8A8UnormSrgb => {
            out[0] = float_to_unorm(linear_to_srgb(v[0]), 255) as u8;
            out[1] = float_to_unorm(linear_to_srgb(v[1]), 255) as u8;
            out[2] = float_to_unorm(linear_to_srgb(v[2]), 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::B8G8R8A8Unorm => {
            out[0] = float_to_unorm(v[2], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            out[2] = float_to_unorm(v[0], 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::B8G8R8A8UnormSrgb => {
            out[0] = float_to_unorm(linear_to_srgb(v[2]), 255) as u8;
            out[1] = float_to_unorm(linear_to_srgb(v[1]), 255) as u8;
            out[2] = float_to_unorm(linear_to_srgb(v[0]), 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::R8G8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            2
        }
        Format::R8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            1
        }
        Format::A8Unorm => {
            out[0] = float_to_unorm(v[3], 255) as u8;
            1
        }
        Format::R8G8B8A8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            out[1] = (float_to_snorm(v[1], 127) as i8) as u8;
            out[2] = (float_to_snorm(v[2], 127) as i8) as u8;
            out[3] = (float_to_snorm(v[3], 127) as i8) as u8;
            4
        }
        Format::R8G8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            out[1] = (float_to_snorm(v[1], 127) as i8) as u8;
            2
        }
        Format::R8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            1
        }
        Format::R10G10B10A2Unorm => {
            let packed = float_to_unorm(v[0], 1023)
                | (float_to_unorm(v[1], 1023) << 10)
                | (float_to_unorm(v[2], 1023) << 20)
                | (float_to_unorm(v[3], 3) << 30);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        Format::R11G11B10Float => {
            let packed = f32_to_ufloat_bits(v[0], 6)
                | (f32_to_ufloat_bits(v[1], 6) << 11)
                | (f32_to_ufloat_bits(v[2], 5) << 22);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        _ => return None,
    };
    Some((out, len))
}

#[derive(Clone, Copy)]
enum UavClearValue {
    Uint([u32; 4]),
    Float([f32; 4]),
}

#[derive(Clone, Copy)]
enum UavSlot {
    Buffer(BufferView),
    StorageTexture {
        view_id: TextureViewId,
        subresource: Option<UavTextureSubresource>,
    },
}

/// Shared implementation for `ClearUnorderedAccessViewUint` (slot 49) and
/// `ClearUnorderedAccessViewFloat` (slot 50).
///
/// Validates `this`, CPU/GPU descriptor handles, `p_resource` alignment, `values` non-null, and
/// `p_rects` layout before reading `values`, `p_rects`, or `p_resource`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
unsafe fn record_clear_uav(
    op: &'static str,
    this: *mut c_void,
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    p_resource: *mut c_void,
    values_non_null: bool,
    read_value: impl FnOnce() -> UavClearValue,
    num_rects: u32,
    p_rects: *const D3D12_RECT,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Validate CPU descriptor handle, heap type, and slot kind before reading `p_resource` or `values`.
    let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(view_cpu_handle) else {
        return;
    };
    if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
        return;
    }
    let uav_slot = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Shader(Descriptor::Buffer(bv))) => UavSlot::Buffer(*bv),
            Some(CpuDescriptorSlot::Shader(Descriptor::StorageTexture(view_id))) => {
                UavSlot::StorageTexture {
                    view_id: *view_id,
                    subresource: resolved.entry.get_uav_subresource(resolved.slot),
                }
            }
            _ => return,
        }
    };
    // Validate GPU descriptor handle against a live shader-visible CBV_SRV_UAV heap.
    let Some((gpu_heap_id, gpu_slot)) = decode_gpu_handle(view_gpu_handle) else {
        return;
    };
    let Some(gpu_heap) = obj.state.descriptors.get(gpu_heap_id) else {
        return;
    };
    if gpu_heap.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE == 0
        || gpu_heap.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || gpu_slot >= gpu_heap.desc.num_descriptors
    {
        return;
    }
    if p_resource.is_null() || !(p_resource as usize).is_multiple_of(align_of::<ID3D12Resource>()) {
        return;
    }
    if !values_non_null {
        return;
    }
    let rects: Vec<D3D12_RECT> = if num_rects > 0 {
        // SAFETY: `ffi_array` checks non-null, alignment, and byte-size overflow before reading.
        let Some(slice) = (unsafe { ffi_array(p_rects, num_rects, u32::MAX) }) else {
            return;
        };
        slice.to_vec()
    } else {
        Vec::new()
    };
    let value = read_value();
    // SAFETY: `p_resource` was checked non-null and aligned to `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(p_resource) }) else {
        return;
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed || rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }

    match (uav_slot, res.state.inner.handle) {
        (UavSlot::Buffer(bv), ResourceHandle::Buffer(dst_buf)) => {
            if res.state.inner.memory_class != MemoryClass::Device {
                return;
            }
            let buf_size = res.state.inner.desc.width;
            let (view_off, view_len) = if bv.size > 0 && bv.address >= res.state.inner.gpu_address {
                let off = bv.address - res.state.inner.gpu_address;
                (off, bv.size.min(buf_size.saturating_sub(off)))
            } else {
                (0, buf_size)
            };
            if view_len == 0 {
                return;
            }
            let (fill_bytes, elem_size): ([u8; 16], usize) = if let Some(fmt) = bv.format {
                if fmt.is_block_compressed() {
                    return;
                }
                let Some(packed) = (match value {
                    UavClearValue::Uint(v) => pack_uav_clear_texel_uint(fmt, v),
                    UavClearValue::Float(v) => pack_uav_clear_texel_float(fmt, v),
                }) else {
                    return;
                };
                packed
            } else if bv.stride > 4 && !rects.is_empty() {
                // Public D3D12 leaves structured-buffer ClearUAV rect units ambiguous; fail closed.
                return;
            } else {
                let mut word = [0u8; 16];
                let w = match value {
                    UavClearValue::Uint(v) => v[0].to_le_bytes(),
                    UavClearValue::Float(v) => v[0].to_bits().to_le_bytes(),
                };
                word[0..4].copy_from_slice(&w);
                (word, 4)
            };
            let elem_size_u64 = elem_size as u64;
            let spans: Vec<(u64, u64)> = if rects.is_empty() {
                vec![(view_off, view_len)]
            } else {
                let elem_count = (view_len / elem_size_u64) as i64;
                let mut out = Vec::with_capacity(rects.len());
                for r in &rects {
                    if r.top <= 0 && r.bottom >= 1 {
                        let x0 = i64::from(r.left).max(0);
                        let x1 = i64::from(r.right).min(elem_count);
                        if x0 < x1 {
                            out.push((
                                view_off + (x0 as u64) * elem_size_u64,
                                ((x1 - x0) as u64) * elem_size_u64,
                            ));
                        }
                    }
                }
                out
            };
            let Some(max_span_len) = spans.iter().map(|&(_, len)| len).max() else {
                return;
            };
            if max_span_len == 0 {
                return;
            }
            // Zero-staging fast path via RFC 0025 `fill_buffer` when the host supports it and
            // every span is a non-empty 4-byte-aligned slice of a 4-byte-repeating pattern.
            let can_fill_buffer = obj.state.host.features().transfer_clears_and_resolve
                && elem_size == 4
                && spans.iter().all(|&(off, len)| {
                    off.is_multiple_of(4)
                        && len > 0
                        && len.is_multiple_of(4)
                        && off.checked_add(len).is_some_and(|end| end <= buf_size)
                });
            let host_base_off = res.state.inner.host_buffer_offset();
            if can_fill_buffer {
                let word = u32::from_le_bytes([
                    fill_bytes[0],
                    fill_bytes[1],
                    fill_bytes[2],
                    fill_bytes[3],
                ]);
                rec.end_pass_if_active(&*obj.state.host);
                let Some(seg) = rec.active_segment() else {
                    return;
                };
                let cmd = seg.id;
                let barrier_to_dst = Barrier::buffer(
                    dst_buf,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopyDest,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
                rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_dst]));
                for (off, len) in spans {
                    let Some(dst_off) = off.checked_add(host_base_off) else {
                        rec.record_err(Err(GpuError::OutOfRange));
                        return;
                    };
                    let fill = BufferFill::new(dst_buf, dst_off, len, word);
                    let r = obj.state.host.fill_buffer(cmd, &fill);
                    rec.record_op(r, ReplayOp::FillBuffer(fill));
                }
                let barrier_to_uav = Barrier::buffer(
                    dst_buf,
                    ResourceState::CopyDest,
                    ResourceState::UnorderedAccess,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
                rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_uav]));
                return;
            }
            // Keep the staging chunk size an exact multiple of `elem_size` when splitting large
            // clears so every chunk starts cleanly on an element boundary.
            let chunk_cap =
                UAV_BUFFER_CLEAR_CHUNK_BYTES - (UAV_BUFFER_CLEAR_CHUNK_BYTES % elem_size_u64);
            let chunk_bytes = max_span_len.min(chunk_cap.max(elem_size_u64));
            let staging_desc = BufferDesc::new(
                chunk_bytes,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload);
            let staging_id = match obj.state.host.create_buffer(&staging_desc) {
                Ok(id) => id,
                Err(e) => {
                    rec.record_err(Err(e));
                    return;
                }
            };
            let chunk_len = chunk_bytes as usize;
            let mut pattern = vec![0u8; chunk_len];
            for (i, byte) in pattern.iter_mut().enumerate() {
                *byte = fill_bytes[i % elem_size];
            }
            let fill_res = obj
                .state
                .host
                .map_buffer(staging_id, 0, chunk_bytes)
                .and_then(|mut mapped| {
                    let write_res = mapped.write(0, &pattern);
                    obj.state.host.unmap_buffer(mapped);
                    write_res
                });
            if let Err(e) = fill_res {
                obj.state.host.destroy_buffer(staging_id);
                rec.record_err(Err(e));
                return;
            }
            rec.scratch_buffers.push(staging_id);
            rec.end_pass_if_active(&*obj.state.host);
            let Some(seg) = rec.active_segment() else {
                return;
            };
            let cmd = seg.id;
            let barrier_to_dst = Barrier::buffer(
                dst_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopyDest,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
            rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_dst]));
            for (off, len) in spans {
                let mut cursor = off;
                let mut remaining = len;
                while remaining > 0 {
                    let take = remaining.min(chunk_bytes);
                    let Some(dst_cursor) = cursor.checked_add(host_base_off) else {
                        rec.record_err(Err(GpuError::OutOfRange));
                        return;
                    };
                    let copy =
                        BufferCopy::new(BufferRange::new(staging_id, 0, take), dst_buf, dst_cursor);
                    let r = obj.state.host.copy_buffer(cmd, &copy);
                    rec.record_op(r, ReplayOp::CopyBuffer(copy));
                    cursor += take;
                    remaining -= take;
                }
            }
            let barrier_to_uav = Barrier::buffer(
                dst_buf,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
            rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_uav]));
        }
        (
            UavSlot::StorageTexture {
                view_id,
                subresource,
            },
            ResourceHandle::Texture { id: tex_id, format },
        ) => {
            if res.state.inner.desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || format.is_block_compressed()
            {
                return;
            }
            let Some(sub) = subresource else {
                return;
            };
            if sub.layer_count != 1 {
                return;
            }
            let mip_levels = u32::from(res.state.inner.desc.mip_levels).max(1);
            let array_layers = u32::from(res.state.inner.desc.depth_or_array_size).max(1);
            if sub.base_mip >= mip_levels || sub.base_layer >= array_layers {
                return;
            }
            let dual = res.state.inner.dual_depth_uav.as_ref();
            let (tex_id, format, dual_aspect) = if let Some(dual) = dual {
                let Some((aspect, storage_id, storage_fmt)) = dual.storage_for_view(view_id) else {
                    return;
                };
                (storage_id, storage_fmt, Some(aspect))
            } else {
                (tex_id, format, None)
            };
            let Some(bpp) = format.bytes_per_pixel() else {
                return;
            };
            if is_depth_uav_sync_target(res.state.inner.desc.format, res.state.inner.desc.flags) {
                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                    op,
                    res_dxgi_fmt: res.state.inner.desc.format,
                    res_flags: res.state.inner.desc.flags,
                    subresource: sub.base_mip + sub.base_layer * mip_levels,
                    before: "UnorderedAccess",
                    after: "UnorderedAccess",
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "clear_uav",
                });
            }
            if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                rec.end_pass_if_active(&*obj.state.host);
                let Some(seg) = rec.active_segment() else {
                    return;
                };
                let cmd = seg.id;
                sync_dual_plane_depth_to_storage(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    aspect,
                    tex_id,
                    format,
                    op,
                    &res.state.inner.desc,
                    sub.base_mip,
                    1,
                    sub.base_layer,
                    1,
                    None,
                    Some(ResourceState::UnorderedAccess),
                );
                transition_dual_backing_range(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    Some(aspect),
                    sub.base_mip,
                    1,
                    sub.base_layer,
                    1,
                    ResourceState::UnorderedAccess,
                );
            }
            let range = SubresourceRange {
                aspect: format.aspect(),
                base_mip: sub.base_mip,
                mip_count: 1,
                base_layer: sub.base_layer,
                layer_count: 1,
            };
            // Zero-staging fast path via RFC 0025 `clear_color_texture` (takes precedence over
            // `clear_render_target` so any uncompressed color UAV texture clears without a render
            // pass and with full 32-bit precision for integer formats).
            if rects.is_empty()
                && obj.state.host.features().transfer_clears_and_resolve
                && format.aspect() == TextureAspect::Color
                && !format.is_depth()
                && !format.is_block_compressed()
            {
                let clear_color = match value {
                    UavClearValue::Uint(v) if format.is_unsigned_integer() => {
                        Some(ClearColor::Uint(v))
                    }
                    UavClearValue::Uint(v) if format.is_signed_integer() => {
                        Some(ClearColor::Int([
                            v[0] as i32,
                            v[1] as i32,
                            v[2] as i32,
                            v[3] as i32,
                        ]))
                    }
                    UavClearValue::Float(v) if !format.is_integer() => Some(ClearColor::Float(v)),
                    _ => None,
                };
                if let Some(color) = clear_color {
                    rec.end_pass_if_active(&*obj.state.host);
                    let Some(seg) = rec.active_segment() else {
                        return;
                    };
                    let cmd = seg.id;
                    let barrier_to_dst = Barrier::texture(
                        tex_id,
                        range,
                        ResourceState::UnorderedAccess,
                        ResourceState::CopyDest,
                    );
                    let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
                    rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_dst]));
                    let r = obj
                        .state
                        .host
                        .clear_color_texture(cmd, tex_id, range, color);
                    rec.record_op(
                        r,
                        ReplayOp::ClearColorTexture {
                            texture: tex_id,
                            subresource: range,
                            color,
                        },
                    );
                    let barrier_to_uav = Barrier::texture(
                        tex_id,
                        range,
                        ResourceState::CopyDest,
                        ResourceState::UnorderedAccess,
                    );
                    let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
                    rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_uav]));
                    if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                        mark_dual_plane_dirty(
                            dual,
                            aspect,
                            sub.base_mip,
                            1,
                            sub.base_layer,
                            1,
                            DirtyState::StorageDirty,
                            None,
                            Some(ResourceState::UnorderedAccess),
                        );
                    }
                    return;
                }
            }
            // Fast path: full-view float clear on an RT-capable texture.
            if rects.is_empty()
                && (res.state.inner.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0
                && let UavClearValue::Float(color) = value
            {
                rec.end_pass_if_active(&*obj.state.host);
                let Some(seg) = rec.active_segment() else {
                    return;
                };
                let cmd = seg.id;
                let barrier_to_rt = Barrier::texture(
                    tex_id,
                    range,
                    ResourceState::UnorderedAccess,
                    ResourceState::RenderTarget,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_rt]);
                rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_rt]));
                let r = obj.state.host.clear_render_target(cmd, view_id, color);
                rec.record_op(
                    r,
                    ReplayOp::ClearRenderTarget {
                        view: view_id,
                        color,
                    },
                );
                let barrier_to_uav = Barrier::texture(
                    tex_id,
                    range,
                    ResourceState::RenderTarget,
                    ResourceState::UnorderedAccess,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
                rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_uav]));
                if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                    mark_dual_plane_dirty(
                        dual,
                        aspect,
                        sub.base_mip,
                        1,
                        sub.base_layer,
                        1,
                        DirtyState::StorageDirty,
                        None,
                        Some(ResourceState::UnorderedAccess),
                    );
                }
                return;
            }
            // Exact staging path (all Uint clears, non-RT textures, and rect clears).
            let Some((texel, texel_len)) = (match value {
                UavClearValue::Uint(v) => pack_uav_clear_texel_uint(format, v),
                UavClearValue::Float(v) => pack_uav_clear_texel_float(format, v),
            }) else {
                return;
            };
            let Ok(base_w) = u32::try_from(res.state.inner.desc.width) else {
                return;
            };
            let tex_w = base_w.checked_shr(sub.base_mip).unwrap_or(0).max(1);
            let tex_h = res
                .state
                .inner
                .desc
                .height
                .checked_shr(sub.base_mip)
                .unwrap_or(0)
                .max(1);
            if base_w == 0 || res.state.inner.desc.height == 0 {
                return;
            }
            struct PreparedRect {
                x0: u32,
                y0: u32,
                w: u32,
                h: u32,
                row_pitch: u32,
                slice_pitch: u32,
                buffer: BufferId,
            }
            let raw_rects: Vec<(u32, u32, u32, u32)> = if rects.is_empty() {
                vec![(0, 0, tex_w, tex_h)]
            } else {
                let mut out = Vec::with_capacity(rects.len());
                for r in &rects {
                    let x0 = i64::from(r.left).clamp(0, i64::from(tex_w)) as u32;
                    let y0 = i64::from(r.top).clamp(0, i64::from(tex_h)) as u32;
                    let x1 = i64::from(r.right).clamp(0, i64::from(tex_w)) as u32;
                    let y1 = i64::from(r.bottom).clamp(0, i64::from(tex_h)) as u32;
                    if x0 < x1 && y0 < y1 {
                        out.push((x0, y0, x1 - x0, y1 - y0));
                    }
                }
                out
            };
            let mut prepared: Vec<PreparedRect> = Vec::with_capacity(raw_rects.len());
            for (x0, y0, w, h) in raw_rects {
                let Some(row_bytes_u64) = u64::from(w).checked_mul(u64::from(bpp)) else {
                    continue;
                };
                let Some(row_pitch_u64) = align_up_u64(row_bytes_u64, 256) else {
                    continue;
                };
                let Ok(row_pitch) = u32::try_from(row_pitch_u64) else {
                    continue;
                };
                let Some(staging_size) = row_pitch_u64.checked_mul(u64::from(h)) else {
                    continue;
                };
                if staging_size == 0 || staging_size > MAX_UAV_CLEAR_STAGING_BYTES {
                    continue;
                }
                let Ok(slice_pitch) = u32::try_from(staging_size) else {
                    continue;
                };
                let staging_desc = BufferDesc::new(
                    staging_size,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload);
                let staging_id = match obj.state.host.create_buffer(&staging_desc) {
                    Ok(id) => id,
                    Err(e) => {
                        rec.record_err(Err(e));
                        continue;
                    }
                };
                let mut row = vec![0u8; row_pitch as usize];
                let row_bytes = row_bytes_u64 as usize;
                for px in 0..(w as usize) {
                    let start = px * texel_len;
                    let end = start + texel_len;
                    if end <= row_bytes {
                        row[start..end].copy_from_slice(&texel[..texel_len]);
                    }
                }
                let fill_res = obj
                    .state
                    .host
                    .map_buffer(staging_id, 0, staging_size)
                    .and_then(|mut mapped| {
                        let mut write_res = Ok(());
                        for y in 0..u64::from(h) {
                            if let Err(e) = mapped.write(y * row_pitch_u64, &row) {
                                write_res = Err(e);
                                break;
                            }
                        }
                        obj.state.host.unmap_buffer(mapped);
                        write_res
                    });
                if let Err(e) = fill_res {
                    obj.state.host.destroy_buffer(staging_id);
                    rec.record_err(Err(e));
                    continue;
                }
                rec.scratch_buffers.push(staging_id);
                prepared.push(PreparedRect {
                    x0,
                    y0,
                    w,
                    h,
                    row_pitch,
                    slice_pitch,
                    buffer: staging_id,
                });
            }
            if prepared.is_empty() {
                return;
            }
            rec.end_pass_if_active(&*obj.state.host);
            let Some(seg) = rec.active_segment() else {
                return;
            };
            let cmd = seg.id;
            let barrier_to_dst = Barrier::texture(
                tex_id,
                range,
                ResourceState::UnorderedAccess,
                ResourceState::CopyDest,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
            rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_dst]));
            for rect in prepared {
                let copy = BufferTextureCopy {
                    buffer: rect.buffer,
                    buffer_offset: 0,
                    row_pitch: rect.row_pitch,
                    slice_pitch: rect.slice_pitch,
                    texture: TextureSubresource {
                        texture: tex_id,
                        subresource: range,
                        offset: Offset3::new(rect.x0, rect.y0, 0),
                    },
                    extent: Extent3::texture_2d(rect.w, rect.h),
                };
                let r = obj.state.host.copy_buffer_to_texture(cmd, &copy);
                rec.record_op(r, ReplayOp::CopyBufferToTexture(copy));
            }
            let barrier_to_uav = Barrier::texture(
                tex_id,
                range,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
            rec.record_op(r, ReplayOp::Barriers(vec![barrier_to_uav]));
            if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                mark_dual_plane_dirty(
                    dual,
                    aspect,
                    sub.base_mip,
                    1,
                    sub.base_layer,
                    1,
                    DirtyState::StorageDirty,
                    None,
                    Some(ResourceState::UnorderedAccess),
                );
            }
        }
        _ => {}
    }
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint` (public slot 49).
unsafe extern "win64" fn cmd_clear_unordered_access_view_uint(
    this: *mut c_void,
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    p_resource: *mut c_void,
    values: *const [u32; 4],
    num_rects: u32,
    p_rects: *const D3D12_RECT,
) {
    // SAFETY: `record_clear_uav` validates `this`, handles, resource alignment, `values` non-null,
    // and `p_rects` layout before invoking the closure to read `values`.
    unsafe {
        record_clear_uav(
            "ClearUnorderedAccessViewUint",
            this,
            view_gpu_handle,
            view_cpu_handle,
            p_resource,
            !values.is_null(),
            || UavClearValue::Uint(std::ptr::read_unaligned(values)),
            num_rects,
            p_rects,
        );
    }
}
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat` (public slot 50).
unsafe extern "win64" fn cmd_clear_unordered_access_view_float(
    this: *mut c_void,
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    p_resource: *mut c_void,
    values: *const [f32; 4],
    num_rects: u32,
    p_rects: *const D3D12_RECT,
) {
    // SAFETY: `record_clear_uav` validates `this`, handles, resource alignment, `values` non-null,
    // and `p_rects` layout before invoking the closure to read `values`.
    unsafe {
        record_clear_uav(
            "ClearUnorderedAccessViewFloat",
            this,
            view_gpu_handle,
            view_cpu_handle,
            p_resource,
            !values.is_null(),
            || UavClearValue::Float(std::ptr::read_unaligned(values)),
            num_rects,
            p_rects,
        );
    }
}
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ResolveSubresource` (public slot 19).
///
/// Single-sample (`1 -> 1`) resolves lower directly to `HostGpu::copy_texture`. True MSAA resolves
/// (`src_samples > 1 -> 1`) lower to RFC 0025 `HostGpu::resolve_texture` on `Graphics` lists when
/// `Features::transfer_clears_and_resolve` is enabled and formats match RFC 0025 constraints
/// (exact format match, uncompressed color aspect). When the feature is disabled, MSAA resolves
/// emit a one-shot diagnostic under `NYXIA_TRACE_D3D12` and return without calling `copy_texture`
/// or poisoning `rec.last_error`.
unsafe extern "win64" fn cmd_resolve_subresource(
    this: *mut c_void,
    p_dst_resource: *mut c_void,
    dst_subresource: u32,
    p_src_resource: *mut c_void,
    src_subresource: u32,
    format: DXGI_FORMAT,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if p_dst_resource.is_null()
        || p_src_resource.is_null()
        || !(p_dst_resource as usize).is_multiple_of(align_of::<ID3D12Resource>())
        || !(p_src_resource as usize).is_multiple_of(align_of::<ID3D12Resource>())
    {
        return;
    }
    // SAFETY: Both resource pointers were checked non-null and aligned to `ID3D12Resource`.
    let (Some(dst), Some(src)) = (
        unsafe { ID3D12Resource::from_raw(p_dst_resource) },
        unsafe { ID3D12Resource::from_raw(p_src_resource) },
    ) else {
        return;
    };
    let (
        ResourceHandle::Texture {
            id: dst_tex,
            format: dst_fmt,
        },
        ResourceHandle::Texture {
            id: src_tex,
            format: src_fmt,
        },
    ) = (dst.state.inner.handle, src.state.inner.handle)
    else {
        return;
    };
    if format != DXGI_FORMAT_UNKNOWN {
        let Some(resolve_fmt) = dxgi_to_format(format) else {
            return;
        };
        if resolve_fmt.aspect() != src_fmt.aspect()
            || resolve_fmt.aspect() != dst_fmt.aspect()
            || !copy_compatible(src_fmt, resolve_fmt)
            || !copy_compatible(resolve_fmt, dst_fmt)
        {
            return;
        }
    }
    if !copy_compatible(src_fmt, dst_fmt) {
        return;
    }
    let src_desc = &src.state.inner.desc;
    let dst_desc = &dst.state.inner.desc;
    if src_desc.dimension != dst_desc.dimension {
        return;
    }
    let decode_subresource = |desc: &crate::types::D3D12_RESOURCE_DESC, idx: u32| {
        let mip_levels = u32::from(desc.mip_levels).max(1);
        let array_layers = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let total = mip_levels.checked_mul(array_layers)?;
        if idx >= total {
            return None;
        }
        Some((idx % mip_levels, idx / mip_levels))
    };
    let (Some((src_mip, src_layer)), Some((dst_mip, dst_layer))) = (
        decode_subresource(src_desc, src_subresource),
        decode_subresource(dst_desc, dst_subresource),
    ) else {
        return;
    };
    if dst_tex.is(src_tex) && dst_subresource == src_subresource {
        return;
    }
    let mip_extent = |desc: &crate::types::D3D12_RESOURCE_DESC, mip: u32| {
        let w = u32::try_from(desc.width).unwrap_or(u32::MAX);
        let sw = w.checked_shr(mip).unwrap_or(0).max(1);
        let sh = desc.height.checked_shr(mip).unwrap_or(0).max(1);
        let sd = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            u32::from(desc.depth_or_array_size)
                .checked_shr(mip)
                .unwrap_or(0)
                .max(1)
        } else {
            1
        };
        Extent3::new(sw, sh, sd)
    };
    let src_ext = mip_extent(src_desc, src_mip);
    let dst_ext = mip_extent(dst_desc, dst_mip);
    if src_ext != dst_ext {
        return;
    }

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed || rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }
    let src_samples = src_desc.sample_desc.count.max(1);
    let dst_samples = dst_desc.sample_desc.count.max(1);
    if src_samples == 1 && dst_samples == 1 {
        rec.end_pass_if_active(&*obj.state.host);
        let Some(seg) = rec.active_segment() else {
            return;
        };
        let cmd = seg.id;
        let copy = TextureCopy {
            src: TextureSubresource {
                texture: src_tex,
                subresource: SubresourceRange {
                    aspect: src_fmt.aspect(),
                    base_mip: src_mip,
                    mip_count: 1,
                    base_layer: src_layer,
                    layer_count: 1,
                },
                offset: Offset3::ZERO,
            },
            dst: TextureSubresource {
                texture: dst_tex,
                subresource: SubresourceRange {
                    aspect: dst_fmt.aspect(),
                    base_mip: dst_mip,
                    mip_count: 1,
                    base_layer: dst_layer,
                    layer_count: 1,
                },
                offset: Offset3::ZERO,
            },
            extent: src_ext,
        };
        let r = obj.state.host.copy_texture(cmd, &copy);
        rec.record_op(r, ReplayOp::CopyTexture(copy));
        trace_cmdlist_copy(
            "ResolveSubresource",
            "copy",
            opaque_texture_id(src_tex),
            opaque_texture_id(dst_tex),
            u64::from(src_ext.width),
            src_ext.height,
            src_ext.depth,
        );
    } else if src_samples > 1 && dst_samples == 1 {
        if obj.state.host.features().transfer_clears_and_resolve {
            if default_kind_for_type(rec.list_type) != CommandListKind::Graphics {
                return;
            }
            if src_fmt != dst_fmt
                || src_fmt.aspect() != TextureAspect::Color
                || src_fmt.is_block_compressed()
                || (format != DXGI_FORMAT_UNKNOWN && dxgi_to_format(format) != Some(src_fmt))
            {
                return;
            }
            rec.end_pass_if_active(&*obj.state.host);
            let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)
            else {
                return;
            };
            let resolve = TextureResolve::new(
                TextureSubresource {
                    texture: src_tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: src_mip,
                        mip_count: 1,
                        base_layer: src_layer,
                        layer_count: 1,
                    },
                    offset: Offset3::ZERO,
                },
                TextureSubresource {
                    texture: dst_tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: dst_mip,
                        mip_count: 1,
                        base_layer: dst_layer,
                        layer_count: 1,
                    },
                    offset: Offset3::ZERO,
                },
                src_ext,
            );
            let r = obj.state.host.resolve_texture(cmd, &resolve);
            rec.record_op(r, ReplayOp::ResolveTexture(resolve));
            trace_cmdlist_copy(
                "ResolveSubresource",
                "resolve",
                opaque_texture_id(src_tex),
                opaque_texture_id(dst_tex),
                u64::from(src_ext.width),
                src_ext.height,
                src_ext.depth,
            );
            return;
        }
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if d3d12_trace_enabled() && !LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[nyxia-d3d12] ResolveSubresource: MSAA resolve ({src_samples}->{dst_samples}) unsupported on pinned HostGpu; skipping"
            );
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_copy_tiles(
    _this: *mut c_void,
    _tiled_resource: *mut c_void,
    _tile_region_start_coordinate: *const c_void,
    _tile_region_size: *const c_void,
    _buffer: *mut c_void,
    _buffer_start_offset_in_bytes: u64,
    _flags: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_execute_bundle(_this: *mut c_void, _command_list: *mut c_void) {
    crate::trace::trace_cmdlist_stub_execute_bundle();
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_so_set_targets(
    _this: *mut c_void,
    _start_slot: u32,
    _num_views: u32,
    _views: *const c_void,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_discard_resource(
    _this: *mut c_void,
    _resource: *mut c_void,
    _region: *const c_void,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_begin_query(
    _this: *mut c_void,
    _query_heap: *mut c_void,
    _ty: u32,
    _index: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_end_query(
    _this: *mut c_void,
    _query_heap: *mut c_void,
    _ty: u32,
    _index: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_resolve_query_data(
    _this: *mut c_void,
    _query_heap: *mut c_void,
    _ty: u32,
    _start_index: u32,
    _num_queries: u32,
    _destination_buffer: *mut c_void,
    _aligned_destination_buffer_offset: u64,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_predication(
    _this: *mut c_void,
    _buffer: *mut c_void,
    _aligned_buffer_offset: u64,
    _operation: u32,
) {
    crate::trace::trace_cmdlist_stub_set_predication();
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_marker(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_begin_event(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_end_event(_this: *mut c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_execute_indirect(
    _this: *mut c_void,
    _command_signature: *mut c_void,
    max_command_count: u32,
    _argument_buffer: *mut c_void,
    _argument_buffer_offset: u64,
    count_buffer: *mut c_void,
    _count_buffer_offset: u64,
) {
    crate::trace::record_execute_indirect_call();
    crate::trace::trace_cmdlist_execute_indirect(max_command_count, !count_buffer.is_null());
}
}

/// Classification of the observed `this` pointer for slot 131/132/139 handler tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XboxCmdlistExtThisClass {
    /// Registered live command-list pointer.
    Live,
    /// Null `this` pointer.
    Null,
    /// Non-null pointer not present in the live-command-list registry (fabricated or stale).
    Unregistered,
}

/// Parsed bounded argument view used only by the slot 131/132/139 trace formatter.
///
/// Out-of-width consumed words are represented as `None` so raw pointer-shaped values are never
/// formatted; pointer parameters are recorded only as presence booleans and unconsumed trailing
/// registers are not represented at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XboxCmdlistExtTraceArgs {
    /// Refusal before any consumed scalar argument was decoded (null/unregistered `this`).
    NotDecoded,
    /// Slot 131 consumed words; `None` means the raw register did not fit in `u32`.
    Slot131 { a1: Option<u32>, a2: Option<u32> },
    /// Slot 132 consumed word; `None` means the raw register did not fit in `u32`.
    Slot132 { a1: Option<u32> },
    /// Slot 139 (`ResetX`) argument presence and low 32-bit `UINT` flags (never logs raw pointers).
    Slot139 {
        allocator_present: bool,
        initial_state_present: bool,
        flags: u32,
    },
}

/// Format one bounded slot 131/132/139 handler trace line from parsed, privacy-safe fields.
///
/// Pure and allocation-bounded to the returned `String`: no environment read, no atomic access,
/// no stderr write, no pointer dereference, and no raw pointer/address formatting. Returns
/// `None` for slots outside `{131, 132, 139}` or when the argument variant does not match the slot.
#[must_use]
fn format_xbox_cmdlist_ext_handler_trace(
    slot: u32,
    this: XboxCmdlistExtThisClass,
    args: XboxCmdlistExtTraceArgs,
    hr: HRESULT,
) -> Option<String> {
    match (slot, args) {
        (131 | 132 | 139, XboxCmdlistExtTraceArgs::NotDecoded)
        | (131, XboxCmdlistExtTraceArgs::Slot131 { .. })
        | (132, XboxCmdlistExtTraceArgs::Slot132 { .. })
        | (139, XboxCmdlistExtTraceArgs::Slot139 { .. }) => {}
        _ => return None,
    }
    let this_label = match this {
        XboxCmdlistExtThisClass::Live => "live",
        XboxCmdlistExtThisClass::Null => "null",
        XboxCmdlistExtThisClass::Unregistered => "unregistered",
    };
    let fields = match args {
        XboxCmdlistExtTraceArgs::NotDecoded => String::new(),
        XboxCmdlistExtTraceArgs::Slot131 { a1, a2 } => {
            let a1_desc = match a1 {
                Some(v) => format!(", a1={v:#010x}"),
                None => ", a1=invalid".to_string(),
            };
            let a2_desc = match a2 {
                Some(v) => format!(", a2={v:#010x}"),
                None => ", a2=invalid".to_string(),
            };
            format!("{a1_desc}{a2_desc}")
        }
        XboxCmdlistExtTraceArgs::Slot132 { a1 } => match a1 {
            Some(v) => format!(", a1={v:#010x}"),
            None => ", a1=invalid".to_string(),
        },
        XboxCmdlistExtTraceArgs::Slot139 {
            allocator_present,
            initial_state_present,
            flags,
        } => {
            let alloc_label = if allocator_present { "present" } else { "null" };
            let state_label = if initial_state_present {
                "present"
            } else {
                "null"
            };
            format!(", allocator={alloc_label}, initial_state={state_label}, flags={flags:#010x}")
        }
    };
    Some(format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[{slot}] (this={this_label}{fields}) -> hr={}",
        crate::trace::format_hr(hr)
    ))
}

/// Dependency-injected capped trace helper used by the slot 131/132/139 handlers and unit tests.
///
/// When `enabled` is `false`, returns `None` before any atomic RMW or formatting. When enabled,
/// the first call per slot always produces a line via the per-slot bit in `first_hit_mask`;
/// repeated successful calls are suppressed. Refusal/error lines (`hr < 0`) use per-slot counters
/// in `refusal_counts` and stop after 16 lines per slot, bounding total output. Out-of-range slots
/// return `None` without touching the mask or counters.
fn trace_xbox_cmdlist_ext_handler_with(
    slot: u32,
    this: XboxCmdlistExtThisClass,
    args: XboxCmdlistExtTraceArgs,
    hr: HRESULT,
    enabled: bool,
    first_hit_mask: &AtomicU64,
    refusal_counts: &[AtomicU64; 3],
) -> Option<String> {
    if !enabled {
        return None;
    }
    let index = match slot {
        131 => 0usize,
        132 => 1usize,
        139 => 2usize,
        _ => return None,
    };
    let bit = 1u64 << index;
    let first = first_hit_mask.fetch_or(bit, Ordering::Relaxed) & bit == 0;
    if !first && hr >= 0 {
        return None;
    }
    if hr < 0 {
        let count = refusal_counts[index].fetch_add(1, Ordering::Relaxed);
        if count >= 16 {
            return None;
        }
    }
    format_xbox_cmdlist_ext_handler_trace(slot, this, args, hr)
}

/// Emit a bounded trace line for observed extension slots 131/132/139.
///
/// The disabled fast path returns after one cached gate check with no formatting, atomic RMW, or
/// stderr write. At most one first-hit line per slot is emitted, and refusal/error lines are
/// capped at 16 per slot (including a refusal first hit).
fn trace_xbox_cmdlist_ext_handler(
    slot: u32,
    this: XboxCmdlistExtThisClass,
    args: XboxCmdlistExtTraceArgs,
    hr: HRESULT,
) {
    static FIRST_HIT_MASK: AtomicU64 = AtomicU64::new(0);
    static REFUSAL_COUNTS: [AtomicU64; 3] =
        [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if let Some(line) = trace_xbox_cmdlist_ext_handler_with(
        slot,
        this,
        args,
        hr,
        true,
        &FIRST_HIT_MASK,
        &REFUSAL_COUNTS,
    ) {
        eprintln!("{line}");
    }
}

nyxia_guest_fn! {
/// Console-origin observed extension handler for command-list vtable slot 131.
///
/// Discovery index 71, byte offset 1048. On Win64 `rcx = this`, and only `rdx` (a1) and `r8`
/// (a2) are proven consumed register arguments: two bounded 32-bit scalar flag-shaped words with
/// zero upper 32 bits observed. `r9` (a3) and every stack word were invariant caller/bridge
/// residue across live hits and are ignored. The words varied with direct vs compute list setup,
/// but the live guest advanced identically (same call counts, next boundary, zero faults) when the
/// call returned `E_NOTIMPL`, `S_OK`, or `E_FAIL`; return-value observation is therefore
/// inconclusive and no public metadata method name or official slot order is claimed.
///
/// Semantic category: opaque/ambiguous scalar flag pair. Accepted live calls store the last
/// validated pair and increment an accepted counter in `Recording` (cleared on creation, `Reset`,
/// and `ClearState`) and return `S_OK`. Null/unregistered `this` or words wider than 32 bits
/// return `E_INVALIDARG` before any state mutation. Gantry has no proven `HostGpu` mapping for
/// these opaque flag words, so no Vulkan command is emitted; this residual limitation is reported
/// honestly rather than fabricating a host effect.
unsafe extern "win64" fn xbox_cmdlist_ext_slot_131(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    _a3: usize,
) -> i32 {
    if !is_active_cmdlist(this) {
        let this_class = if this.is_null() {
            XboxCmdlistExtThisClass::Null
        } else {
            XboxCmdlistExtThisClass::Unregistered
        };
        trace_xbox_cmdlist_ext_handler(
            131,
            this_class,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    let parsed_a1 = u32::try_from(a1).ok();
    let parsed_a2 = u32::try_from(a2).ok();
    let (Some(v1), Some(v2)) = (parsed_a1, parsed_a2) else {
        trace_xbox_cmdlist_ext_handler(
            131,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot131 {
                a1: parsed_a1,
                a2: parsed_a2,
            },
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.ext_slot_131 = Some((v1, v2));
        rec.ext_slot_131_accepted = rec.ext_slot_131_accepted.saturating_add(1);
    }
    trace_xbox_cmdlist_ext_handler(
        131,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot131 {
            a1: Some(v1),
            a2: Some(v2),
        },
        S_OK,
    );
    S_OK
}
}

nyxia_guest_fn! {
/// Console-origin observed extension handler for command-list vtable slot 132.
///
/// Discovery index 72, byte offset 1056. Invoked immediately before slot 131 on live console
/// command-list objects. On Win64 `rcx = this`, and only `rdx` (a1) is a proven consumed register
/// argument: one bounded 32-bit scalar flag-shaped word with zero upper 32 bits observed. `r8`
/// (a2), `r9` (a3), and every stack word were zero or invariant caller/bridge residue across live
/// hits and are ignored. The word varied with direct vs compute list setup, but the live guest
/// advanced identically (same call counts, next boundary, zero faults) when the call returned
/// `E_NOTIMPL`, `S_OK`, or `E_FAIL`; return-value observation is therefore inconclusive and no
/// public metadata method name or official slot order is claimed.
///
/// Semantic category: opaque/ambiguous scalar flag word. Accepted live calls store the last
/// validated word and increment an accepted counter in `Recording` (cleared on creation, `Reset`,
/// and `ClearState`) and return `S_OK`. Null/unregistered `this` or a word wider than 32 bits
/// returns `E_INVALIDARG` before any state mutation. Gantry has no proven `HostGpu` mapping for
/// this opaque flag word, so no Vulkan command is emitted; this residual limitation is reported
/// honestly rather than fabricating a host effect.
unsafe extern "win64" fn xbox_cmdlist_ext_slot_132(
    this: *mut c_void,
    a1: usize,
    _a2: usize,
    _a3: usize,
) -> i32 {
    if !is_active_cmdlist(this) {
        let this_class = if this.is_null() {
            XboxCmdlistExtThisClass::Null
        } else {
            XboxCmdlistExtThisClass::Unregistered
        };
        trace_xbox_cmdlist_ext_handler(
            132,
            this_class,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    let parsed_a1 = u32::try_from(a1).ok();
    let Some(v1) = parsed_a1 else {
        trace_xbox_cmdlist_ext_handler(
            132,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: None },
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.ext_slot_132 = Some(v1);
        rec.ext_slot_132_accepted = rec.ext_slot_132_accepted.saturating_add(1);
    }
    trace_xbox_cmdlist_ext_handler(
        132,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot132 { a1: Some(v1) },
        S_OK,
    );
    S_OK
}
}

nyxia_guest_fn! {
/// Console-origin `ID3D12GraphicsCommandList::ResetX` handler for vtable slot 139.
///
/// Discovery index 79, byte offset 1112 (`0x458`). On Win64 `rcx = this`, `rdx = pAllocator`,
/// `r8 = pInitialState`, and `r9 = flags` (low 32-bit `UINT`; upper 32 bits may contain caller
/// residue and are ignored). Validates that `this` is a live registered command list and that
/// `allocator` is non-null before delegating to [`cmd_reset_inner`]. Emits a capped,
/// address-free trace line under `NYXIA_TRACE_D3D12`.
unsafe extern "win64" fn xbox_cmdlist_ext_slot_139(
    this: *mut c_void,
    allocator: usize,
    initial_state: usize,
    flags: usize,
) -> HRESULT {
    if !is_active_cmdlist(this) {
        let this_class = if this.is_null() {
            XboxCmdlistExtThisClass::Null
        } else {
            XboxCmdlistExtThisClass::Unregistered
        };
        trace_xbox_cmdlist_ext_handler(
            139,
            this_class,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    let reset_flags = flags as u32;
    let initial_state_present = initial_state != 0;
    if allocator == 0 {
        trace_xbox_cmdlist_ext_handler(
            139,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot139 {
                allocator_present: false,
                initial_state_present,
                flags: reset_flags,
            },
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    // `allocator` is confirmed non-null (and is not dereferenced by `cmd_reset_inner`), and
    // `initial_state` is either null or a caller-supplied `ID3D12PipelineState`.
    let hr =
        unsafe { cmd_reset_inner(this, allocator as *mut c_void, initial_state as *mut c_void) };
    trace_xbox_cmdlist_ext_handler(
        139,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot139 {
            allocator_present: true,
            initial_state_present,
            flags: reset_flags,
        },
        hr,
    );
    hr
}
}

macro_rules! xbox_cmdlist_discovery_stub {
    ($name:ident, $index:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` discovery stub that never dereferences its arguments.
        unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) -> i32 {
            trace_xbox_cmdlist_ext_slot(
                XBOX_CMDLIST_EXT_BASE_SLOT + $index,
                this,
                arg1,
                arg2,
                arg3,
            );
            E_NOTIMPL
        }
        }
    };
}

macro_rules! xbox_cmdlist_pre_heaps_stub {
    ($name:ident, $slot:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` Xbox pre-`SetDescriptorHeaps` discovery stub that never
        /// dereferences its arguments.
        unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) -> i32 {
            trace_xbox_cmdlist_pre_heaps_slot($slot, this, arg1, arg2, arg3);
            E_NOTIMPL
        }
        }
    };
}

xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_27, 27);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_28, 28);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_29, 29);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_30, 30);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_31, 31);

/// Format one bounded Xbox pre-`SetDescriptorHeaps` discovery slot trace line (`27..=31`).
#[must_use]
pub fn format_xbox_cmdlist_pre_heaps_slot_trace(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> Option<String> {
    let index = slot.checked_sub(XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT)?;
    if index as usize >= XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT {
        return None;
    }
    Some(format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    ))
}

/// Emit a once-per-slot trace line for Xbox pre-`SetDescriptorHeaps` slots (`27..=31`).
///
/// Uses a 256-entry `AtomicBool` table so every slot index `0..256` is bounds-safe without
/// underflow or out-of-bounds indexing.
fn trace_xbox_cmdlist_pre_heaps_slot(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static HIT_FLAGS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
    let Some(flag) = HIT_FLAGS.get(slot as usize) else {
        return;
    };
    if flag.swap(true, Ordering::Relaxed) {
        return;
    }
    if let Some(line) = format_xbox_cmdlist_pre_heaps_slot_trace(slot, this, arg1, arg2, arg3) {
        eprintln!("{line}");
    }
}

xbox_cmdlist_discovery_stub!(xbox_ext_slot_00, 0);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_01, 1);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_02, 2);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_03, 3);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_04, 4);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_05, 5);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_06, 6);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_07, 7);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_08, 8);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_09, 9);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_10, 10);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_11, 11);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_12, 12);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_13, 13);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_14, 14);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_15, 15);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_16, 16);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_17, 17);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_18, 18);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_19, 19);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_20, 20);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_21, 21);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_22, 22);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_23, 23);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_24, 24);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_25, 25);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_26, 26);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_27, 27);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_28, 28);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_29, 29);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_30, 30);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_31, 31);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_32, 32);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_33, 33);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_34, 34);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_35, 35);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_36, 36);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_37, 37);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_38, 38);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_39, 39);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_40, 40);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_41, 41);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_42, 42);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_43, 43);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_44, 44);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_45, 45);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_46, 46);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_47, 47);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_48, 48);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_49, 49);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_50, 50);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_51, 51);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_52, 52);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_53, 53);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_54, 54);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_55, 55);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_56, 56);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_57, 57);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_58, 58);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_59, 59);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_60, 60);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_61, 61);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_62, 62);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_63, 63);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_64, 64);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_65, 65);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_66, 66);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_67, 67);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_68, 68);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_69, 69);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_70, 70);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_73, 73);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_74, 74);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_75, 75);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_76, 76);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_77, 77);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_78, 78);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_80, 80);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_81, 81);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_82, 82);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_83, 83);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_84, 84);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_85, 85);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_86, 86);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_87, 87);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_88, 88);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_89, 89);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_90, 90);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_91, 91);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_92, 92);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_93, 93);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_94, 94);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_95, 95);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_96, 96);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_97, 97);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_98, 98);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_99, 99);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_100, 100);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_101, 101);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_102, 102);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_103, 103);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_104, 104);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_105, 105);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_106, 106);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_107, 107);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_108, 108);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_109, 109);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_110, 110);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_111, 111);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_112, 112);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_113, 113);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_114, 114);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_115, 115);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_116, 116);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_117, 117);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_118, 118);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_119, 119);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_120, 120);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_121, 121);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_122, 122);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_123, 123);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_124, 124);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_125, 125);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_126, 126);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_127, 127);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_128, 128);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_129, 129);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_130, 130);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_131, 131);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_132, 132);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_133, 133);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_134, 134);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_135, 135);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_136, 136);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_137, 137);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_138, 138);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_139, 139);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_140, 140);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_141, 141);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_142, 142);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_143, 143);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_144, 144);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_145, 145);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_146, 146);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_147, 147);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_148, 148);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_149, 149);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_150, 150);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_151, 151);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_152, 152);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_153, 153);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_154, 154);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_155, 155);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_156, 156);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_157, 157);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_158, 158);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_159, 159);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_160, 160);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_161, 161);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_162, 162);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_163, 163);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_164, 164);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_165, 165);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_166, 166);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_167, 167);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_168, 168);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_169, 169);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_170, 170);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_171, 171);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_172, 172);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_173, 173);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_174, 174);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_175, 175);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_176, 176);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_177, 177);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_178, 178);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_179, 179);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_180, 180);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_181, 181);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_182, 182);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_183, 183);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_184, 184);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_185, 185);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_186, 186);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_187, 187);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_188, 188);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_189, 189);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_190, 190);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_191, 191);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_192, 192);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_193, 193);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_194, 194);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_195, 195);

/// Build the nyxia-owned tail for slots `60..=255`.
///
/// Discovery indices `0..=70`, `73..=78`, and `80..=195` point at distinct traced `E_NOTIMPL`
/// stubs; indices `71`, `72`, and `79` (slots `131`, `132`, and `139`) point at the observed
/// console-origin handlers. The value initializes the trailing `xbox_discovery` field of the static
/// `CMDLIST_VTBL`.
const fn xbox_discovery_slots() -> [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT]
{
    [
        xbox_ext_slot_00,
        xbox_ext_slot_01,
        xbox_ext_slot_02,
        xbox_ext_slot_03,
        xbox_ext_slot_04,
        xbox_ext_slot_05,
        xbox_ext_slot_06,
        xbox_ext_slot_07,
        xbox_ext_slot_08,
        xbox_ext_slot_09,
        xbox_ext_slot_10,
        xbox_ext_slot_11,
        xbox_ext_slot_12,
        xbox_ext_slot_13,
        xbox_ext_slot_14,
        xbox_ext_slot_15,
        xbox_ext_slot_16,
        xbox_ext_slot_17,
        xbox_ext_slot_18,
        xbox_ext_slot_19,
        xbox_ext_slot_20,
        xbox_ext_slot_21,
        xbox_ext_slot_22,
        xbox_ext_slot_23,
        xbox_ext_slot_24,
        xbox_ext_slot_25,
        xbox_ext_slot_26,
        xbox_ext_slot_27,
        xbox_ext_slot_28,
        xbox_ext_slot_29,
        xbox_ext_slot_30,
        xbox_ext_slot_31,
        xbox_ext_slot_32,
        xbox_ext_slot_33,
        xbox_ext_slot_34,
        xbox_ext_slot_35,
        xbox_ext_slot_36,
        xbox_ext_slot_37,
        xbox_ext_slot_38,
        xbox_ext_slot_39,
        xbox_ext_slot_40,
        xbox_ext_slot_41,
        xbox_ext_slot_42,
        xbox_ext_slot_43,
        xbox_ext_slot_44,
        xbox_ext_slot_45,
        xbox_ext_slot_46,
        xbox_ext_slot_47,
        xbox_ext_slot_48,
        xbox_ext_slot_49,
        xbox_ext_slot_50,
        xbox_ext_slot_51,
        xbox_ext_slot_52,
        xbox_ext_slot_53,
        xbox_ext_slot_54,
        xbox_ext_slot_55,
        xbox_ext_slot_56,
        xbox_ext_slot_57,
        xbox_ext_slot_58,
        xbox_ext_slot_59,
        xbox_ext_slot_60,
        xbox_ext_slot_61,
        xbox_ext_slot_62,
        xbox_ext_slot_63,
        xbox_ext_slot_64,
        xbox_ext_slot_65,
        xbox_ext_slot_66,
        xbox_ext_slot_67,
        xbox_ext_slot_68,
        xbox_ext_slot_69,
        xbox_ext_slot_70,
        xbox_cmdlist_ext_slot_131,
        xbox_cmdlist_ext_slot_132,
        xbox_ext_slot_73,
        xbox_ext_slot_74,
        xbox_ext_slot_75,
        xbox_ext_slot_76,
        xbox_ext_slot_77,
        xbox_ext_slot_78,
        xbox_cmdlist_ext_slot_139,
        xbox_ext_slot_80,
        xbox_ext_slot_81,
        xbox_ext_slot_82,
        xbox_ext_slot_83,
        xbox_ext_slot_84,
        xbox_ext_slot_85,
        xbox_ext_slot_86,
        xbox_ext_slot_87,
        xbox_ext_slot_88,
        xbox_ext_slot_89,
        xbox_ext_slot_90,
        xbox_ext_slot_91,
        xbox_ext_slot_92,
        xbox_ext_slot_93,
        xbox_ext_slot_94,
        xbox_ext_slot_95,
        xbox_ext_slot_96,
        xbox_ext_slot_97,
        xbox_ext_slot_98,
        xbox_ext_slot_99,
        xbox_ext_slot_100,
        xbox_ext_slot_101,
        xbox_ext_slot_102,
        xbox_ext_slot_103,
        xbox_ext_slot_104,
        xbox_ext_slot_105,
        xbox_ext_slot_106,
        xbox_ext_slot_107,
        xbox_ext_slot_108,
        xbox_ext_slot_109,
        xbox_ext_slot_110,
        xbox_ext_slot_111,
        xbox_ext_slot_112,
        xbox_ext_slot_113,
        xbox_ext_slot_114,
        xbox_ext_slot_115,
        xbox_ext_slot_116,
        xbox_ext_slot_117,
        xbox_ext_slot_118,
        xbox_ext_slot_119,
        xbox_ext_slot_120,
        xbox_ext_slot_121,
        xbox_ext_slot_122,
        xbox_ext_slot_123,
        xbox_ext_slot_124,
        xbox_ext_slot_125,
        xbox_ext_slot_126,
        xbox_ext_slot_127,
        xbox_ext_slot_128,
        xbox_ext_slot_129,
        xbox_ext_slot_130,
        xbox_ext_slot_131,
        xbox_ext_slot_132,
        xbox_ext_slot_133,
        xbox_ext_slot_134,
        xbox_ext_slot_135,
        xbox_ext_slot_136,
        xbox_ext_slot_137,
        xbox_ext_slot_138,
        xbox_ext_slot_139,
        xbox_ext_slot_140,
        xbox_ext_slot_141,
        xbox_ext_slot_142,
        xbox_ext_slot_143,
        xbox_ext_slot_144,
        xbox_ext_slot_145,
        xbox_ext_slot_146,
        xbox_ext_slot_147,
        xbox_ext_slot_148,
        xbox_ext_slot_149,
        xbox_ext_slot_150,
        xbox_ext_slot_151,
        xbox_ext_slot_152,
        xbox_ext_slot_153,
        xbox_ext_slot_154,
        xbox_ext_slot_155,
        xbox_ext_slot_156,
        xbox_ext_slot_157,
        xbox_ext_slot_158,
        xbox_ext_slot_159,
        xbox_ext_slot_160,
        xbox_ext_slot_161,
        xbox_ext_slot_162,
        xbox_ext_slot_163,
        xbox_ext_slot_164,
        xbox_ext_slot_165,
        xbox_ext_slot_166,
        xbox_ext_slot_167,
        xbox_ext_slot_168,
        xbox_ext_slot_169,
        xbox_ext_slot_170,
        xbox_ext_slot_171,
        xbox_ext_slot_172,
        xbox_ext_slot_173,
        xbox_ext_slot_174,
        xbox_ext_slot_175,
        xbox_ext_slot_176,
        xbox_ext_slot_177,
        xbox_ext_slot_178,
        xbox_ext_slot_179,
        xbox_ext_slot_180,
        xbox_ext_slot_181,
        xbox_ext_slot_182,
        xbox_ext_slot_183,
        xbox_ext_slot_184,
        xbox_ext_slot_185,
        xbox_ext_slot_186,
        xbox_ext_slot_187,
        xbox_ext_slot_188,
        xbox_ext_slot_189,
        xbox_ext_slot_190,
        xbox_ext_slot_191,
        xbox_ext_slot_192,
        xbox_ext_slot_193,
        xbox_ext_slot_194,
        xbox_ext_slot_195,
    ]
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::Write32BitValueBottomOfPipeX` handler (slot 71).
unsafe extern "win64" fn xbox_cmdlist_ext_slot_71(
    this: *mut c_void,
    address: usize,
    value: usize,
    flags: usize,
) -> HRESULT {
    record_xbox_bop_write(71, this, address as u64, value as u64, flags as u32, false)
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::Write64BitValueBottomOfPipeX` handler (slot 72).
unsafe extern "win64" fn xbox_cmdlist_ext_slot_72(
    this: *mut c_void,
    address: usize,
    value: usize,
    flags: usize,
) -> HRESULT {
    record_xbox_bop_write(72, this, address as u64, value as u64, flags as u32, true)
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::Wait32BitValueX` handler (slot 73).
unsafe extern "win64" fn xbox_cmdlist_ext_slot_73(
    this: *mut c_void,
    address: usize,
    _value: usize,
    flags: usize,
) -> HRESULT {
    validate_xbox_value_wait(73, this, address as u64, flags as u32, 4)
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::Wait64BitValueX` handler (slot 74).
unsafe extern "win64" fn xbox_cmdlist_ext_slot_74(
    this: *mut c_void,
    address: usize,
    _value: usize,
    flags: usize,
) -> HRESULT {
    validate_xbox_value_wait(74, this, address as u64, flags as u32, 8)
}
}

fn trace_xbox_ext_slot_status(slot: u32, this_label: &'static str, detail: &str, hr: HRESULT) {
    static FIRST_HIT_MASK: AtomicU64 = AtomicU64::new(0);
    static REFUSAL_COUNTS: [AtomicU64; 5] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    if !d3d12_trace_enabled() {
        return;
    }
    let idx = match slot {
        71 => 0usize,
        72 => 1usize,
        73 => 2usize,
        74 => 3usize,
        146 => 4usize,
        _ => return,
    };
    let bit = 1u64 << idx;
    let first = FIRST_HIT_MASK.fetch_or(bit, Ordering::Relaxed) & bit == 0;
    if !first && hr >= 0 {
        return;
    }
    if hr < 0 && REFUSAL_COUNTS[idx].fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[{slot}] (this={this_label}{detail}) -> hr={}",
        crate::trace::format_hr(hr)
    );
}

fn record_xbox_bop_write(
    slot: u32,
    this: *mut c_void,
    address: u64,
    value: u64,
    flags: u32,
    is_64: bool,
) -> HRESULT {
    if !is_active_cmdlist(this) {
        let label = if this.is_null() {
            "null"
        } else {
            "unregistered"
        };
        trace_xbox_ext_slot_status(slot, label, "", E_INVALIDARG);
        return E_INVALIDARG;
    }
    let align = if is_64 { 8u64 } else { 4u64 };
    if address == 0 || !address.is_multiple_of(align) || usize::try_from(address).is_err() {
        trace_xbox_ext_slot_status(
            slot,
            "live",
            &format!(", addr=invalid, flags={flags:#010x}"),
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let write = if is_64 {
        PendingBottomOfPipeWrite::U64 { address, value }
    } else {
        PendingBottomOfPipeWrite::U32 {
            address,
            value: value as u32,
        }
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            trace_xbox_ext_slot_status(
                slot,
                "live",
                &format!(", state=closed, flags={flags:#010x}"),
                E_INVALIDARG,
            );
            return E_INVALIDARG;
        }
        rec.pending_bop_writes.push(write);
    }
    trace_xbox_ext_slot_status(
        slot,
        "live",
        &format!(", width={}, flags={flags:#010x}", align * 8),
        S_OK,
    );
    S_OK
}

fn validate_xbox_value_wait(
    slot: u32,
    this: *mut c_void,
    address: u64,
    flags: u32,
    align: u64,
) -> HRESULT {
    if !is_active_cmdlist(this) {
        let label = if this.is_null() {
            "null"
        } else {
            "unregistered"
        };
        trace_xbox_ext_slot_status(slot, label, "", E_INVALIDARG);
        return E_INVALIDARG;
    }
    if address == 0 || !address.is_multiple_of(align) || usize::try_from(address).is_err() {
        trace_xbox_ext_slot_status(
            slot,
            "live",
            &format!(", addr=invalid, flags={flags:#010x}"),
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    trace_xbox_ext_slot_status(
        slot,
        "live",
        &format!(", width={}, order=fifo, flags={flags:#010x}", align * 8),
        S_OK,
    );
    S_OK
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList7::Barrier` Enhanced Barriers handler (slot 146).
///
/// Byte offset `0x490`. On Win64 `rcx = this`, `rdx = num_barrier_groups` (`u32`, upper bits
/// ignored), `r8 = p_barrier_groups` (`*const D3D12_BARRIER_GROUP`). Lowers texture and buffer
/// barriers onto Gantry while driving `DualDepthUavState` companion sync and
/// `pending_xbox_texture_transitions` identically to legacy `ResourceBarrier`.
unsafe extern "win64" fn xbox_cmdlist_ext_slot_146(
    this: *mut c_void,
    num_barrier_groups: usize,
    p_barrier_groups: usize,
    _reserved: usize,
) -> HRESULT {
    if !is_active_cmdlist(this) {
        let label = if this.is_null() {
            "null"
        } else {
            "unregistered"
        };
        trace_xbox_ext_slot_status(146, label, "", E_INVALIDARG);
        return E_INVALIDARG;
    }
    let group_count = num_barrier_groups as u32;
    if group_count == 0 {
        return S_OK;
    }
    // SAFETY: Caller passes `group_count` valid `D3D12_BARRIER_GROUP` entries when accepted.
    let Some(groups) = (unsafe { ffi_array(p_barrier_groups as *const D3D12_BARRIER_GROUP, group_count, u32::MAX) }) else {
        trace_xbox_ext_slot_status(146, "live", ", groups=invalid", E_INVALIDARG);
        return E_INVALIDARG;
    };
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };

    let mut global_count = 0u32;
    let mut texture_count = 0u32;
    let mut buffer_count = 0u32;
    let mut skipped_count = 0u32;
    let mut has_dual = false;

    for g in groups {
        match g.ty {
            D3D12_BARRIER_TYPE_GLOBAL => {
                // SAFETY: `g.ty == GLOBAL`.
                let ptr = unsafe { g.u.p_global_barriers };
                if g.num_barriers > 0 {
                    // SAFETY: Caller supplies `g.num_barriers` global barriers.
                    let Some(gs) = (unsafe { ffi_array(ptr, g.num_barriers, u32::MAX) }) else {
                        trace_xbox_ext_slot_status(146, "live", ", global=invalid", E_INVALIDARG);
                        return E_INVALIDARG;
                    };
                    global_count = global_count.saturating_add(gs.len() as u32);
                }
            }
            D3D12_BARRIER_TYPE_TEXTURE => {
                // SAFETY: `g.ty == TEXTURE`.
                let ptr = unsafe { g.u.p_texture_barriers };
                if g.num_barriers > 0 {
                    // SAFETY: Caller supplies `g.num_barriers` texture barriers.
                    let Some(ts) = (unsafe { ffi_array(ptr, g.num_barriers, u32::MAX) }) else {
                        trace_xbox_ext_slot_status(146, "live", ", texture=invalid", E_INVALIDARG);
                        return E_INVALIDARG;
                    };
                    if ts.iter().any(|tb| {
                        // SAFETY: `from_raw` validates live object or returns `None`.
                        unsafe { ID3D12Resource::from_raw(tb.p_resource) }
                            .is_some_and(|r| r.state.inner.dual_depth_uav.is_some())
                    }) {
                        has_dual = true;
                    }
                    texture_count = texture_count.saturating_add(ts.len() as u32);
                }
            }
            D3D12_BARRIER_TYPE_BUFFER => {
                // SAFETY: `g.ty == BUFFER`.
                let ptr = unsafe { g.u.p_buffer_barriers };
                if g.num_barriers > 0 {
                    // SAFETY: Caller supplies `g.num_barriers` buffer barriers.
                    let Some(bs) = (unsafe { ffi_array(ptr, g.num_barriers, u32::MAX) }) else {
                        trace_xbox_ext_slot_status(146, "live", ", buffer=invalid", E_INVALIDARG);
                        return E_INVALIDARG;
                    };
                    buffer_count = buffer_count.saturating_add(bs.len() as u32);
                }
            }
            _ => {
                skipped_count = skipped_count.saturating_add(1);
            }
        }
    }

    if global_count > 0 {
        static GLOBAL_TRACED: AtomicBool = AtomicBool::new(false);
        if d3d12_trace_enabled() && !GLOBAL_TRACED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[nyxia-d3d12] EnhancedBarrier global group validated (count={global_count}); pinned Gantry Barrier exposes Buffer/Texture targets only"
            );
        }
    }

    if texture_count == 0 && buffer_count == 0 {
        trace_xbox_ext_slot_status(
            146,
            "live",
            &format!(", groups={group_count}, global={global_count}, skipped={skipped_count}"),
            S_OK,
        );
        return S_OK;
    }

    let mut translated = Vec::new();
    let mut pending_tex_transitions: Vec<(
        Arc<XboxTextureGuestBacking>,
        Option<u32>,
        ResourceState,
    )> = Vec::new();
    let mut pending_state_transitions: Vec<(Weak<ResourceInner>, ResourceState)> = Vec::new();

    if !has_dual {
        for g in groups {
            match g.ty {
                D3D12_BARRIER_TYPE_TEXTURE if g.num_barriers > 0 => {
                    // SAFETY: Validated above.
                    let Some(ts) = (unsafe { ffi_array(g.u.p_texture_barriers, g.num_barriers, u32::MAX) }) else {
                        continue;
                    };
                    for tb in ts {
                        // SAFETY: Valid `ID3D12Resource` pointer or null/invalid.
                        let Some(res) = (unsafe { ID3D12Resource::from_raw(tb.p_resource) }) else {
                            continue;
                        };
                        let ResourceHandle::Texture { id: tex_id, format } = res.state.inner.handle else {
                            continue;
                        };
                        let (Some(before), Some(after)) = (
                            barrier_layout_to_resource_state(tb.layout_before),
                            barrier_layout_to_resource_state(tb.layout_after),
                        ) else {
                            skipped_count = skipped_count.saturating_add(1);
                            continue;
                        };
                        if after == ResourceState::Undefined {
                            skipped_count = skipped_count.saturating_add(1);
                            continue;
                        }
                        let is_uav_barrier = before == ResourceState::UnorderedAccess
                            && after == ResourceState::UnorderedAccess;
                        if before == after && !is_uav_barrier {
                            continue;
                        }
                        let rd = &res.state.inner.desc;
                        let mip_levels = u32::from(rd.mip_levels).max(1);
                        let array_layers = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                            1
                        } else {
                            u32::from(rd.depth_or_array_size).max(1)
                        };
                        let Some(decoded) = decode_barrier_subresource_range(
                            tb.subresources,
                            mip_levels,
                            array_layers,
                            format.has_stencil(),
                        ) else {
                            skipped_count = skipped_count.saturating_add(1);
                            continue;
                        };
                        let sub_for_trace = decoded
                            .single_subresource
                            .unwrap_or(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
                        if should_trace_depth_uav_transition(rd.format, rd.flags, before, after) {
                            trace_depth_uav_sync_op(&DepthUavSyncDiag {
                                op: "EnhancedBarrierTexture",
                                res_dxgi_fmt: rd.format,
                                res_flags: rd.flags,
                                subresource: sub_for_trace,
                                before: resource_state_name(before),
                                after: resource_state_name(after),
                                before_raw: tb.layout_before,
                                after_raw: tb.layout_after,
                                sync_dir: if is_uav_barrier {
                                    "uav_barrier"
                                } else {
                                    classify_depth_uav_sync_dir(before, after)
                                },
                            });
                        }
                        if let Some(backing) = res.state.inner.xbox_texture_backing.as_ref()
                            && before != after
                        {
                            if decoded.is_whole {
                                pending_tex_transitions.push((Arc::clone(backing), None, after));
                            } else if let Some(idx) = decoded.single_subresource {
                                pending_tex_transitions.push((
                                    Arc::clone(backing),
                                    Some(idx),
                                    after,
                                ));
                            } else {
                                for layer in
                                    decoded.base_layer..decoded.base_layer + decoded.layer_count
                                {
                                    for mip in
                                        decoded.base_mip..decoded.base_mip + decoded.mip_count
                                    {
                                        pending_tex_transitions.push((
                                            Arc::clone(backing),
                                            Some(layer * mip_levels + mip),
                                            after,
                                        ));
                                    }
                                }
                            }
                        }
                        if before != after
                            && (decoded.is_whole || (decoded.base_mip == 0 && decoded.base_layer == 0))
                        {
                            pending_state_transitions.push((Arc::downgrade(&res.state.inner), after));
                        }
                        if before != after {
                            trace_cmdlist_barrier_tex("EnhancedBarrier", tex_id, before, after);
                        }
                        let range = SubresourceRange {
                            aspect: format.aspect(),
                            base_mip: decoded.base_mip,
                            mip_count: decoded.mip_count,
                            base_layer: decoded.base_layer,
                            layer_count: decoded.layer_count,
                        };
                        translated.push(Barrier::texture(tex_id, range, before, after));
                    }
                }
                D3D12_BARRIER_TYPE_BUFFER if g.num_barriers > 0 => {
                    // SAFETY: Validated above.
                    let Some(bs) = (unsafe { ffi_array(g.u.p_buffer_barriers, g.num_barriers, u32::MAX) }) else {
                        continue;
                    };
                    for bb in bs {
                        // SAFETY: Valid `ID3D12Resource` pointer or null/invalid.
                        let Some(res) = (unsafe { ID3D12Resource::from_raw(bb.p_resource) }) else {
                            continue;
                        };
                        let ResourceHandle::Buffer(buf_id) = res.state.inner.handle else {
                            continue;
                        };
                        let before = barrier_access_to_buffer_state(bb.access_before);
                        let after = barrier_access_to_buffer_state(bb.access_after);
                        let is_uav_barrier = (bb.access_before & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                            != 0
                            && bb.access_after & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS != 0)
                            || (before == ResourceState::UnorderedAccess
                                && after == ResourceState::UnorderedAccess);
                        if before == after && !is_uav_barrier {
                            continue;
                        }
                        translated.push(Barrier::buffer(buf_id, before, after));
                    }
                }
                _ => {}
            }
        }
        if !translated.is_empty() {
            let mut rec = obj
                .state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            rec.end_pass_if_active(&*obj.state.host);
            if let Some(seg) = rec.active_segment() {
                let cmd = seg.id;
                emit_barriers_with_tex_transitions(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    translated,
                    pending_tex_transitions,
                    pending_state_transitions,
                );
            }
        }
        trace_xbox_ext_slot_status(
            146,
            "live",
            &format!(
                ", groups={group_count}, global={global_count}, tex={texture_count}, buf={buffer_count}, skipped={skipped_count}"
            ),
            S_OK,
        );
        return S_OK;
    }

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return S_OK;
    };
    let cmd = seg.id;

    for g in groups {
        match g.ty {
            D3D12_BARRIER_TYPE_TEXTURE if g.num_barriers > 0 => {
                // SAFETY: Validated above.
                let Some(ts) = (unsafe { ffi_array(g.u.p_texture_barriers, g.num_barriers, u32::MAX) }) else {
                    continue;
                };
                for tb in ts {
                    // SAFETY: Valid `ID3D12Resource` pointer or null/invalid.
                    let Some(res) = (unsafe { ID3D12Resource::from_raw(tb.p_resource) }) else {
                        continue;
                    };
                    let ResourceHandle::Texture { id: tex_id, format } = res.state.inner.handle else {
                        continue;
                    };
                    let (Some(before), Some(after)) = (
                        barrier_layout_to_resource_state(tb.layout_before),
                        barrier_layout_to_resource_state(tb.layout_after),
                    ) else {
                        skipped_count = skipped_count.saturating_add(1);
                        continue;
                    };
                    if after == ResourceState::Undefined {
                        skipped_count = skipped_count.saturating_add(1);
                        continue;
                    }
                    let rd = &res.state.inner.desc;
                    let mip_levels = u32::from(rd.mip_levels).max(1);
                    let array_layers = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(rd.depth_or_array_size).max(1)
                    };
                    let Some(decoded) = decode_barrier_subresource_range(
                        tb.subresources,
                        mip_levels,
                        array_layers,
                        format.has_stencil(),
                    ) else {
                        skipped_count = skipped_count.saturating_add(1);
                        continue;
                    };
                    let sub_for_trace = decoded
                        .single_subresource
                        .unwrap_or(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
                    let is_uav_barrier = before == ResourceState::UnorderedAccess
                        && after == ResourceState::UnorderedAccess;
                    if let Some(dual) = res.state.inner.dual_depth_uav.as_ref() {
                        let pending = std::mem::take(&mut translated);
                        let pending_tx = std::mem::take(&mut pending_tex_transitions);
                        let pending_st = std::mem::take(&mut pending_state_transitions);
                        emit_barriers_with_tex_transitions(
                            &*obj.state.host,
                            &mut rec,
                            cmd,
                            pending,
                            pending_tx,
                            pending_st,
                        );
                        if is_uav_barrier {
                            let mut any_companion = false;
                            for (aspect, storage_id, storage_fmt) in
                                dual.storage_companions().into_iter().flatten()
                            {
                                any_companion = true;
                                sync_dual_plane_depth_to_storage(
                                    &*obj.state.host,
                                    &mut rec,
                                    cmd,
                                    dual,
                                    aspect,
                                    storage_id,
                                    storage_fmt,
                                    "EnhancedBarrierUav",
                                    rd,
                                    decoded.base_mip,
                                    decoded.mip_count,
                                    decoded.base_layer,
                                    decoded.layer_count,
                                    None,
                                    Some(ResourceState::UnorderedAccess),
                                );
                                let s_range = SubresourceRange {
                                    aspect: storage_fmt.aspect(),
                                    base_mip: decoded.base_mip,
                                    mip_count: decoded.mip_count,
                                    base_layer: decoded.base_layer,
                                    layer_count: decoded.layer_count,
                                };
                                emit_barriers_op(
                                    &*obj.state.host,
                                    &mut rec,
                                    cmd,
                                    vec![Barrier::texture(
                                        storage_id,
                                        s_range,
                                        ResourceState::UnorderedAccess,
                                        ResourceState::UnorderedAccess,
                                    )],
                                );
                            }
                            if any_companion {
                                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                                    op: "EnhancedBarrierUav",
                                    res_dxgi_fmt: rd.format,
                                    res_flags: rd.flags,
                                    subresource: sub_for_trace,
                                    before: "UnorderedAccess",
                                    after: "UnorderedAccess",
                                    before_raw: tb.layout_before,
                                    after_raw: tb.layout_after,
                                    sync_dir: "uav_barrier",
                                });
                            }
                        } else if before != after {
                            apply_dual_transition_range(
                                &*obj.state.host,
                                &mut rec,
                                cmd,
                                dual,
                                rd,
                                sub_for_trace,
                                decoded.base_mip,
                                decoded.mip_count,
                                decoded.base_layer,
                                decoded.layer_count,
                                before,
                                after,
                                tb.layout_before,
                                tb.layout_after,
                            );
                            if decoded.is_whole || (decoded.base_mip == 0 && decoded.base_layer == 0)
                            {
                                rec.pending_texture_state_transitions
                                    .push((Arc::downgrade(&res.state.inner), after));
                            }
                            trace_cmdlist_barrier_tex("EnhancedBarrier", tex_id, before, after);
                        }
                        continue;
                    }
                    if before == after && !is_uav_barrier {
                        continue;
                    }
                    if should_trace_depth_uav_transition(rd.format, rd.flags, before, after) {
                        trace_depth_uav_sync_op(&DepthUavSyncDiag {
                            op: "EnhancedBarrierTexture",
                            res_dxgi_fmt: rd.format,
                            res_flags: rd.flags,
                            subresource: sub_for_trace,
                            before: resource_state_name(before),
                            after: resource_state_name(after),
                            before_raw: tb.layout_before,
                            after_raw: tb.layout_after,
                            sync_dir: if is_uav_barrier {
                                "uav_barrier"
                            } else {
                                classify_depth_uav_sync_dir(before, after)
                            },
                        });
                    }
                    if let Some(backing) = res.state.inner.xbox_texture_backing.as_ref()
                        && before != after
                    {
                        if decoded.is_whole {
                            pending_tex_transitions.push((Arc::clone(backing), None, after));
                        } else if let Some(idx) = decoded.single_subresource {
                            pending_tex_transitions.push((Arc::clone(backing), Some(idx), after));
                        } else {
                            for layer in
                                decoded.base_layer..decoded.base_layer + decoded.layer_count
                            {
                                for mip in decoded.base_mip..decoded.base_mip + decoded.mip_count {
                                    pending_tex_transitions.push((
                                        Arc::clone(backing),
                                        Some(layer * mip_levels + mip),
                                        after,
                                    ));
                                }
                            }
                        }
                    }
                    if before != after
                        && (decoded.is_whole || (decoded.base_mip == 0 && decoded.base_layer == 0))
                    {
                        pending_state_transitions.push((Arc::downgrade(&res.state.inner), after));
                    }
                    if before != after {
                        trace_cmdlist_barrier_tex("EnhancedBarrier", tex_id, before, after);
                    }
                    let range = SubresourceRange {
                        aspect: format.aspect(),
                        base_mip: decoded.base_mip,
                        mip_count: decoded.mip_count,
                        base_layer: decoded.base_layer,
                        layer_count: decoded.layer_count,
                    };
                    translated.push(Barrier::texture(tex_id, range, before, after));
                }
            }
            D3D12_BARRIER_TYPE_BUFFER if g.num_barriers > 0 => {
                // SAFETY: Validated above.
                let Some(bs) = (unsafe { ffi_array(g.u.p_buffer_barriers, g.num_barriers, u32::MAX) }) else {
                    continue;
                };
                for bb in bs {
                    // SAFETY: Valid `ID3D12Resource` pointer or null/invalid.
                    let Some(res) = (unsafe { ID3D12Resource::from_raw(bb.p_resource) }) else {
                        continue;
                    };
                    let ResourceHandle::Buffer(buf_id) = res.state.inner.handle else {
                        continue;
                    };
                    let before = barrier_access_to_buffer_state(bb.access_before);
                    let after = barrier_access_to_buffer_state(bb.access_after);
                    let is_uav_barrier = (bb.access_before & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                        != 0
                        && bb.access_after & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS != 0)
                        || (before == ResourceState::UnorderedAccess
                            && after == ResourceState::UnorderedAccess);
                    if before == after && !is_uav_barrier {
                        continue;
                    }
                    translated.push(Barrier::buffer(buf_id, before, after));
                }
            }
            _ => {}
        }
    }

    emit_barriers_with_tex_transitions(
        &*obj.state.host,
        &mut rec,
        cmd,
        translated,
        pending_tex_transitions,
        pending_state_transitions,
    );
    trace_xbox_ext_slot_status(
        146,
        "live",
        &format!(
            ", groups={group_count}, global={global_count}, tex={texture_count}, buf={buffer_count}, skipped={skipped_count}"
        ),
        S_OK,
    );
    S_OK
}
}

/// Build the Xbox-origin command-list tail for slots `62..=255`.
///
/// Copies indices `2..` of [`xbox_discovery_slots`] verbatim and overrides Xbox-specific slots
/// `71` (`Write32BitValueBottomOfPipeX`), `72` (`Write64BitValueBottomOfPipeX`), `73`
/// (`Wait32BitValueX`), `74` (`Wait64BitValueX`), and `146` (Enhanced Barriers `Barrier`).
const fn xbox_cmdlist_tail_slots()
-> [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_TAIL_SLOT_COUNT] {
    let full = xbox_discovery_slots();
    let mut tail =
        [xbox_ext_slot_02 as XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_TAIL_SLOT_COUNT];
    let mut i = 0;
    while i < XBOX_CMDLIST_TAIL_SLOT_COUNT {
        tail[i] = full[i + 2];
        i += 1;
    }
    tail[71 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize] = xbox_cmdlist_ext_slot_71;
    tail[72 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize] = xbox_cmdlist_ext_slot_72;
    tail[73 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize] = xbox_cmdlist_ext_slot_73;
    tail[74 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize] = xbox_cmdlist_ext_slot_74;
    tail[146 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize] = xbox_cmdlist_ext_slot_146;
    tail
}

/// Format one bounded graphics-command-list discovery slot trace line.
///
/// Pure and allocation-bounded to the returned `String`: performs no environment read, no
/// atomic access, no stderr write, and no pointer dereference. Returns `None` when `slot` is
/// outside the bounded region `60..=255`. Emitted labels use only the nyxia-owned
/// `ID3D12GraphicsCommandList.ext_slot[<slot>]` form and never claim a real method name.
#[must_use]
pub fn format_xbox_cmdlist_ext_slot_trace(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> Option<String> {
    let index = slot.checked_sub(XBOX_CMDLIST_EXT_BASE_SLOT)?;
    if index as usize >= XBOX_CMDLIST_EXT_SLOT_COUNT {
        return None;
    }
    Some(format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    ))
}

/// Claim the per-slot first-hit bit in `mask`, bounds-checked before shifting.
///
/// Returns `true` only for an in-range discovery slot (`60..=255`) whose bit was previously
/// clear; returns `false` for out-of-range slots without touching `mask`. `mask` holds four
/// 64-bit words (256 bits), covering all 196 tail slots.
fn claim_xbox_cmdlist_ext_slot_once(mask: &[AtomicU64; 4], slot: u32) -> bool {
    let Some(index) = slot.checked_sub(XBOX_CMDLIST_EXT_BASE_SLOT) else {
        return false;
    };
    if index as usize >= XBOX_CMDLIST_EXT_SLOT_COUNT || (index as usize) >= mask.len() * 64 {
        return false;
    }
    let word = (index / u64::BITS) as usize;
    let bit = 1u64 << (index % u64::BITS);
    mask[word].fetch_or(bit, Ordering::Relaxed) & bit == 0
}

/// Dependency-injected first-hit trace helper used by the stubs and by unit tests.
///
/// When `enabled` is `false`, returns `None` before any atomic RMW or formatting. When
/// enabled, returns the formatted line only on the first hit for an in-range slot (claiming
/// its bit in `mask`), and `None` for out-of-range slots or repeated hits.
fn trace_xbox_cmdlist_ext_slot_with(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
    enabled: bool,
    mask: &[AtomicU64; 4],
) -> Option<String> {
    if !enabled {
        return None;
    }
    if !claim_xbox_cmdlist_ext_slot_once(mask, slot) {
        return None;
    }
    format_xbox_cmdlist_ext_slot_trace(slot, this, arg1, arg2, arg3)
}

/// Emit a first-hit trace line for a bounded graphics-command-list discovery slot.
///
/// The disabled fast path returns after one cached gate check with no formatting, atomic RMW,
/// or stderr write. At most 196 lines can be emitted per process (one bit per slot).
fn trace_xbox_cmdlist_ext_slot(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) {
    static HIT_MASK: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    if let Some(line) = trace_xbox_cmdlist_ext_slot_with(
        slot,
        this,
        arg1,
        arg2,
        arg3,
        crate::trace::d3d12_trace_enabled(),
        &HIT_MASK,
    ) {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xbox_cmdlist_discovery_trace_disabled_path_is_pure() {
        let mask = [
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ];
        let out = trace_xbox_cmdlist_ext_slot_with(
            60,
            0xDEAD_BEEFusize as *mut c_void,
            0x11,
            0x22,
            0x33,
            false,
            &mask,
        );
        assert!(out.is_none());
        assert_eq!(mask[0].load(Ordering::Relaxed), 0);
        assert_eq!(mask[1].load(Ordering::Relaxed), 0);
        assert_eq!(mask[2].load(Ordering::Relaxed), 0);
        assert_eq!(mask[3].load(Ordering::Relaxed), 0);
    }

    #[test]
    fn xbox_cmdlist_discovery_trace_claims_first_hit_per_slot() {
        let mask = [
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ];
        let this = 0xDEAD_BEEFusize as *mut c_void;
        let first =
            trace_xbox_cmdlist_ext_slot_with(60, this, 1, 2, 3, true, &mask).expect("first hit");
        assert!(first.contains("ID3D12GraphicsCommandList.ext_slot[60]"));
        assert!(first.contains("(this=0xdeadbeef, a1=0x1, a2=0x2, a3=0x3)"));
        assert!(first.contains("hr=0x80004001 (E_NOTIMPL)"));
        assert_eq!(mask[0].load(Ordering::Relaxed), 1u64 << 0);
        assert!(trace_xbox_cmdlist_ext_slot_with(60, this, 1, 2, 3, true, &mask).is_none());
        assert_eq!(mask[0].load(Ordering::Relaxed), 1);

        let other =
            trace_xbox_cmdlist_ext_slot_with(61, this, 9, 8, 7, true, &mask).expect("next slot");
        assert!(other.contains("ID3D12GraphicsCommandList.ext_slot[61]"));
        assert_eq!(mask[0].load(Ordering::Relaxed), (1u64 << 0) | (1u64 << 1));

        let mid =
            trace_xbox_cmdlist_ext_slot_with(139, this, 0, 0, 0, true, &mask).expect("slot 139");
        assert!(mid.contains("ID3D12GraphicsCommandList.ext_slot[139]"));
        assert_eq!(mask[0].load(Ordering::Relaxed), (1u64 << 0) | (1u64 << 1));
        assert_eq!(mask[1].load(Ordering::Relaxed), 1u64 << 15);
        assert!(trace_xbox_cmdlist_ext_slot_with(139, this, 0, 0, 0, true, &mask).is_none());

        let last =
            trace_xbox_cmdlist_ext_slot_with(255, this, 0, 0, 0, true, &mask).expect("slot 255");
        assert!(last.contains("ID3D12GraphicsCommandList.ext_slot[255]"));
        assert_eq!(mask[2].load(Ordering::Relaxed), 0);
        assert_eq!(mask[3].load(Ordering::Relaxed), 1u64 << 3);
        assert!(trace_xbox_cmdlist_ext_slot_with(255, this, 0, 0, 0, true, &mask).is_none());
    }

    #[test]
    fn xbox_cmdlist_discovery_trace_rejects_out_of_range_slots() {
        let mask = [
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ];
        let this = 0x1000usize as *mut c_void;
        for slot in [0u32, 59, 256, u32::MAX] {
            assert!(trace_xbox_cmdlist_ext_slot_with(slot, this, 1, 2, 3, true, &mask).is_none());
            assert!(!claim_xbox_cmdlist_ext_slot_once(&mask, slot));
            assert!(format_xbox_cmdlist_ext_slot_trace(slot, this, 1, 2, 3).is_none());
        }
        assert_eq!(mask[0].load(Ordering::Relaxed), 0);
        assert_eq!(mask[1].load(Ordering::Relaxed), 0);
        assert_eq!(mask[2].load(Ordering::Relaxed), 0);
        assert_eq!(mask[3].load(Ordering::Relaxed), 0);
        for slot in 60..256u32 {
            assert!(
                claim_xbox_cmdlist_ext_slot_once(&mask, slot),
                "slot {slot} must claim once"
            );
        }
        assert_eq!(mask[0].load(Ordering::Relaxed), u64::MAX);
        assert_eq!(mask[1].load(Ordering::Relaxed), u64::MAX);
        assert_eq!(mask[2].load(Ordering::Relaxed), u64::MAX);
        assert_eq!(mask[3].load(Ordering::Relaxed), 0xF);
        for slot in 60..256u32 {
            assert!(
                !claim_xbox_cmdlist_ext_slot_once(&mask, slot),
                "slot {slot} must stay claimed"
            );
            assert!(trace_xbox_cmdlist_ext_slot_with(slot, this, 0, 0, 0, true, &mask).is_none());
        }
        assert!(!claim_xbox_cmdlist_ext_slot_once(&mask, 59));
        assert!(!claim_xbox_cmdlist_ext_slot_once(&mask, 256));
        assert_eq!(mask[0].load(Ordering::Relaxed), u64::MAX);
        assert_eq!(mask[1].load(Ordering::Relaxed), u64::MAX);
        assert_eq!(mask[2].load(Ordering::Relaxed), u64::MAX);
        assert_eq!(mask[3].load(Ordering::Relaxed), 0xF);
    }

    #[test]
    fn xbox_cmdlist_ext_slot_formatter_is_bounded_and_pure() {
        let this = 0xDEAD_BEEFusize as *mut c_void;
        for slot in 60..256u32 {
            let first = format_xbox_cmdlist_ext_slot_trace(slot, this, 1, 2, 3)
                .unwrap_or_else(|| panic!("slot {slot} must format"));
            let second = format_xbox_cmdlist_ext_slot_trace(slot, this, 1, 2, 3)
                .unwrap_or_else(|| panic!("slot {slot} must format"));
            assert_eq!(first, second);
            assert!(first.contains(&format!("ID3D12GraphicsCommandList.ext_slot[{slot}]")));
            assert!(first.contains("(this=0xdeadbeef, a1=0x1, a2=0x2, a3=0x3)"));
            assert!(first.contains("hr=0x80004001 (E_NOTIMPL)"));
        }
    }

    #[test]
    fn xbox_cmdlist_ext_handler_formatter_is_parsed_and_address_free() {
        let slot131 = format_xbox_cmdlist_ext_handler_trace(
            131,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot131 {
                a1: Some(0x12),
                a2: Some(0x34),
            },
            S_OK,
        )
        .expect("slot 131 accepted line");
        assert_eq!(
            slot131,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[131] (this=live, a1=0x00000012, a2=0x00000034) -> hr=0x00000000 (S_OK)"
        );

        let slot132 = format_xbox_cmdlist_ext_handler_trace(
            132,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: Some(0x56) },
            S_OK,
        )
        .expect("slot 132 accepted line");
        assert_eq!(
            slot132,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[132] (this=live, a1=0x00000056) -> hr=0x00000000 (S_OK)"
        );

        let null_line = format_xbox_cmdlist_ext_handler_trace(
            131,
            XboxCmdlistExtThisClass::Null,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        )
        .expect("null refusal line");
        assert_eq!(
            null_line,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[131] (this=null) -> hr=0x80070057 (E_INVALIDARG)"
        );
        let unregistered_line = format_xbox_cmdlist_ext_handler_trace(
            132,
            XboxCmdlistExtThisClass::Unregistered,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        )
        .expect("unregistered refusal line");
        assert_eq!(
            unregistered_line,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[132] (this=unregistered) -> hr=0x80070057 (E_INVALIDARG)"
        );
        assert_ne!(null_line, unregistered_line);

        let invalid_131 = format_xbox_cmdlist_ext_handler_trace(
            131,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot131 {
                a1: None,
                a2: Some(0x34),
            },
            E_INVALIDARG,
        )
        .expect("invalid arg line");
        assert_eq!(
            invalid_131,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[131] (this=live, a1=invalid, a2=0x00000034) -> hr=0x80070057 (E_INVALIDARG)"
        );
        let invalid_132 = format_xbox_cmdlist_ext_handler_trace(
            132,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: None },
            E_INVALIDARG,
        )
        .expect("invalid flag line");
        assert_eq!(
            invalid_132,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[132] (this=live, a1=invalid) -> hr=0x80070057 (E_INVALIDARG)"
        );
        let slot139 = format_xbox_cmdlist_ext_handler_trace(
            139,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot139 {
                allocator_present: true,
                initial_state_present: true,
                flags: 0x0000_0001,
            },
            S_OK,
        )
        .expect("slot 139 accepted line");
        assert_eq!(
            slot139,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[139] (this=live, allocator=present, initial_state=present, flags=0x00000001) -> hr=0x00000000 (S_OK)"
        );

        let slot139_null_alloc = format_xbox_cmdlist_ext_handler_trace(
            139,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot139 {
                allocator_present: false,
                initial_state_present: false,
                flags: 0,
            },
            E_INVALIDARG,
        )
        .expect("slot 139 null allocator line");
        assert_eq!(
            slot139_null_alloc,
            "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[139] (this=live, allocator=null, initial_state=null, flags=0x00000000) -> hr=0x80070057 (E_INVALIDARG)"
        );

        for line in [
            &slot131,
            &slot132,
            &slot139,
            &slot139_null_alloc,
            &null_line,
            &unregistered_line,
            &invalid_131,
            &invalid_132,
        ] {
            assert!(!line.contains("0xdeadbeef"));
            assert!(!line.contains("0x00007fff"));
            assert!(!line.contains("1_0000"));
            assert!(!line.contains("pointer"));
        }

        for slot in [0u32, 59, 60, 130, 133, 138, 140, u32::MAX] {
            assert!(
                format_xbox_cmdlist_ext_handler_trace(
                    slot,
                    XboxCmdlistExtThisClass::Live,
                    XboxCmdlistExtTraceArgs::NotDecoded,
                    S_OK,
                )
                .is_none()
            );
        }
        assert!(
            format_xbox_cmdlist_ext_handler_trace(
                131,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::Slot132 { a1: Some(1) },
                S_OK,
            )
            .is_none()
        );
        assert!(
            format_xbox_cmdlist_ext_handler_trace(
                132,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::Slot131 {
                    a1: Some(1),
                    a2: Some(2),
                },
                S_OK,
            )
            .is_none()
        );
        assert!(
            format_xbox_cmdlist_ext_handler_trace(
                139,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::Slot132 { a1: Some(1) },
                S_OK,
            )
            .is_none()
        );
        assert!(
            format_xbox_cmdlist_ext_handler_trace(
                131,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::Slot139 {
                    allocator_present: true,
                    initial_state_present: false,
                    flags: 0,
                },
                S_OK,
            )
            .is_none()
        );
    }

    #[test]
    fn xbox_cmdlist_ext_handler_trace_gating_first_hit_and_error_cap() {
        let mask = AtomicU64::new(0);
        let counts = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
        let ok131 = XboxCmdlistExtTraceArgs::Slot131 {
            a1: Some(0x12),
            a2: Some(0x34),
        };

        // Disabled path returns before touching the mask or counters.
        assert!(
            trace_xbox_cmdlist_ext_handler_with(
                131,
                XboxCmdlistExtThisClass::Live,
                ok131,
                S_OK,
                false,
                &mask,
                &counts,
            )
            .is_none()
        );
        assert_eq!(mask.load(Ordering::Relaxed), 0);
        assert_eq!(counts[0].load(Ordering::Relaxed), 0);
        assert_eq!(counts[1].load(Ordering::Relaxed), 0);
        assert_eq!(counts[2].load(Ordering::Relaxed), 0);

        // Out-of-range slots do not touch the mask or counters.
        for slot in [0u32, 59, 60, 130, 133, 138, 140, u32::MAX] {
            assert!(
                trace_xbox_cmdlist_ext_handler_with(
                    slot,
                    XboxCmdlistExtThisClass::Live,
                    XboxCmdlistExtTraceArgs::NotDecoded,
                    S_OK,
                    true,
                    &mask,
                    &counts,
                )
                .is_none()
            );
        }
        assert_eq!(mask.load(Ordering::Relaxed), 0);
        assert_eq!(counts[0].load(Ordering::Relaxed), 0);
        assert_eq!(counts[1].load(Ordering::Relaxed), 0);
        assert_eq!(counts[2].load(Ordering::Relaxed), 0);

        // First hit emits once; repeated successful calls are suppressed.
        let first = trace_xbox_cmdlist_ext_handler_with(
            131,
            XboxCmdlistExtThisClass::Live,
            ok131,
            S_OK,
            true,
            &mask,
            &counts,
        )
        .expect("first slot 131 hit");
        assert!(first.contains("ID3D12GraphicsCommandListX.ext_slot[131]"));
        assert!(first.contains("a1=0x00000012"));
        assert_eq!(mask.load(Ordering::Relaxed), 1);
        for _ in 0..3 {
            assert!(
                trace_xbox_cmdlist_ext_handler_with(
                    131,
                    XboxCmdlistExtThisClass::Live,
                    ok131,
                    S_OK,
                    true,
                    &mask,
                    &counts,
                )
                .is_none()
            );
        }

        // Refusal/error lines are capped at 16 per slot.
        let mut emitted_131 = 0usize;
        for _ in 0..20 {
            if trace_xbox_cmdlist_ext_handler_with(
                131,
                XboxCmdlistExtThisClass::Unregistered,
                XboxCmdlistExtTraceArgs::NotDecoded,
                E_INVALIDARG,
                true,
                &mask,
                &counts,
            )
            .is_some()
            {
                emitted_131 += 1;
            }
        }
        assert_eq!(emitted_131, 16);
        assert_eq!(counts[0].load(Ordering::Relaxed), 20);
        assert_eq!(counts[1].load(Ordering::Relaxed), 0);
        assert_eq!(counts[2].load(Ordering::Relaxed), 0);

        // Slot 132 has its own first-hit bit and refusal counter, unaffected by slot 131.
        let first_132 = trace_xbox_cmdlist_ext_handler_with(
            132,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: Some(0x56) },
            S_OK,
            true,
            &mask,
            &counts,
        )
        .expect("first slot 132 hit");
        assert!(first_132.contains("ID3D12GraphicsCommandListX.ext_slot[132]"));
        assert_eq!(mask.load(Ordering::Relaxed), 0b11);
        assert_eq!(counts[1].load(Ordering::Relaxed), 0);
        assert!(
            trace_xbox_cmdlist_ext_handler_with(
                132,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::Slot132 { a1: Some(0x56) },
                S_OK,
                true,
                &mask,
                &counts,
            )
            .is_none()
        );
        let mut emitted_132 = 0usize;
        for _ in 0..20 {
            if trace_xbox_cmdlist_ext_handler_with(
                132,
                XboxCmdlistExtThisClass::Null,
                XboxCmdlistExtTraceArgs::NotDecoded,
                E_INVALIDARG,
                true,
                &mask,
                &counts,
            )
            .is_some()
            {
                emitted_132 += 1;
            }
        }
        assert_eq!(emitted_132, 16);
        assert_eq!(counts[1].load(Ordering::Relaxed), 20);
        assert_eq!(counts[2].load(Ordering::Relaxed), 0);
        assert_eq!(mask.load(Ordering::Relaxed), 0b11);

        // Slot 139 has its own first-hit bit and refusal counter, unaffected by slots 131/132.
        let first_139 = trace_xbox_cmdlist_ext_handler_with(
            139,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot139 {
                allocator_present: true,
                initial_state_present: false,
                flags: 1,
            },
            S_OK,
            true,
            &mask,
            &counts,
        )
        .expect("first slot 139 hit");
        assert!(first_139.contains("ID3D12GraphicsCommandListX.ext_slot[139]"));
        assert_eq!(mask.load(Ordering::Relaxed), 0b111);
        assert_eq!(counts[2].load(Ordering::Relaxed), 0);
        assert!(
            trace_xbox_cmdlist_ext_handler_with(
                139,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::Slot139 {
                    allocator_present: true,
                    initial_state_present: false,
                    flags: 1,
                },
                S_OK,
                true,
                &mask,
                &counts,
            )
            .is_none()
        );
        let mut emitted_139 = 0usize;
        for _ in 0..20 {
            if trace_xbox_cmdlist_ext_handler_with(
                139,
                XboxCmdlistExtThisClass::Null,
                XboxCmdlistExtTraceArgs::NotDecoded,
                E_INVALIDARG,
                true,
                &mask,
                &counts,
            )
            .is_some()
            {
                emitted_139 += 1;
            }
        }
        assert_eq!(emitted_139, 16);
        assert_eq!(counts[2].load(Ordering::Relaxed), 20);
        assert_eq!(mask.load(Ordering::Relaxed), 0b111);

        // A first hit that is itself a refusal is still visible and counts toward the cap.
        let fresh_mask = AtomicU64::new(0);
        let fresh_counts = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
        assert!(
            trace_xbox_cmdlist_ext_handler_with(
                132,
                XboxCmdlistExtThisClass::Null,
                XboxCmdlistExtTraceArgs::NotDecoded,
                E_INVALIDARG,
                true,
                &fresh_mask,
                &fresh_counts,
            )
            .is_some()
        );
        assert_eq!(fresh_counts[1].load(Ordering::Relaxed), 1);
        assert_eq!(fresh_counts[0].load(Ordering::Relaxed), 0);
        assert_eq!(fresh_counts[2].load(Ordering::Relaxed), 0);
    }

    #[test]
    fn ffi_array_validates_pointer_count_and_layout_without_dereference() {
        let viewports = [
            D3D12_VIEWPORT {
                top_left_x: 1.0,
                top_left_y: 2.0,
                width: 3.0,
                height: 4.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            D3D12_VIEWPORT {
                top_left_x: 5.0,
                top_left_y: 6.0,
                width: 7.0,
                height: 8.0,
                min_depth: 0.25,
                max_depth: 0.75,
            },
        ];
        // SAFETY: `viewports` is a live aligned array of two initialized elements.
        let slice = unsafe { ffi_array(viewports.as_ptr(), 2, MAX_VIEWPORTS_PER_PIPELINE) }
            .expect("aligned in-bound array accepted");
        assert_eq!(slice.len(), 2);
        assert_eq!(slice[0].top_left_x, 1.0);
        assert_eq!(slice[1].height, 8.0);

        // Zero count rejects even with a valid aligned non-null pointer.
        // SAFETY: The pointer is valid; the helper must reject without reading.
        assert!(unsafe { ffi_array(viewports.as_ptr(), 0, MAX_VIEWPORTS_PER_PIPELINE) }.is_none());
        // Null positive-count pointer rejects before any read.
        // SAFETY: The null pointer is never read by the helper.
        assert!(
            unsafe {
                ffi_array(
                    std::ptr::null::<D3D12_VIEWPORT>(),
                    1,
                    MAX_VIEWPORTS_PER_PIPELINE,
                )
            }
            .is_none()
        );
        // Counts above the public bound reject before reading the small valid-pointer buffer.
        // SAFETY: The helper validates the count before constructing a slice.
        assert!(
            unsafe {
                ffi_array(
                    viewports.as_ptr(),
                    MAX_VIEWPORTS_PER_PIPELINE + 1,
                    MAX_VIEWPORTS_PER_PIPELINE,
                )
            }
            .is_none()
        );
        // SAFETY: The helper validates the count before constructing a slice.
        assert!(
            unsafe { ffi_array(viewports.as_ptr(), u32::MAX, MAX_VIEWPORTS_PER_PIPELINE) }
                .is_none()
        );

        // Misaligned non-null pointer at byte offset 1 holding valid-looking viewport bytes
        // rejects without dereferencing the typed pointer.
        let mut guard = [0u64; 8];
        let misaligned = unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *const D3D12_VIEWPORT;
        // SAFETY: The unaligned destination has enough bytes for one viewport.
        unsafe { std::ptr::write_unaligned(misaligned as *mut D3D12_VIEWPORT, viewports[0]) };
        assert_ne!((misaligned as usize) % align_of::<D3D12_VIEWPORT>(), 0);
        // SAFETY: The helper must reject on alignment before constructing a slice.
        assert!(
            unsafe { ffi_array(misaligned, 1, MAX_VIEWPORTS_PER_PIPELINE) }.is_none(),
            "misaligned pointer must reject"
        );
        // SAFETY: The helper must reject on alignment before constructing a slice.
        assert!(
            unsafe { ffi_array(misaligned, 16, MAX_VIEWPORTS_PER_PIPELINE) }.is_none(),
            "misaligned pointer must reject before count/layout validation"
        );

        // Checked layout arithmetic rejects zero, multiplication overflow, and byte lengths
        // above `isize::MAX`, while accepting representative normal counts.
        assert!(checked_ffi_slice_len::<D3D12_VIEWPORT>(0).is_none());
        assert_eq!(
            checked_ffi_slice_len::<D3D12_VIEWPORT>(MAX_VIEWPORTS_PER_PIPELINE as usize),
            Some(MAX_VIEWPORTS_PER_PIPELINE as usize)
        );
        assert_eq!(checked_ffi_slice_len::<D3D12_RESOURCE_BARRIER>(1), Some(1));
        assert!(checked_ffi_slice_len::<D3D12_RESOURCE_BARRIER>(usize::MAX).is_none());
        let over_isize = (isize::MAX as usize) / size_of::<D3D12_RESOURCE_BARRIER>() + 1;
        assert!(checked_ffi_slice_len::<D3D12_RESOURCE_BARRIER>(over_isize).is_none());
    }

    #[test]
    fn root_descriptor_kind_matches_only_matching_root_parameter_variants() {
        let constants = RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        };
        let table = RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: Vec::new(),
        };
        let cbv = RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        };
        let srv = RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        };
        let uav = RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        };
        let resource_heap = RootParamMeta::ResourceHeap;
        let sampler_heap = RootParamMeta::SamplerHeap;

        assert!(RootDescriptorKind::Cbv.matches(&cbv));
        assert!(RootDescriptorKind::Srv.matches(&srv));
        assert!(RootDescriptorKind::Uav.matches(&uav));

        let kinds = [
            RootDescriptorKind::Cbv,
            RootDescriptorKind::Srv,
            RootDescriptorKind::Uav,
        ];
        for kind in kinds {
            for meta in [
                &constants,
                &table,
                &resource_heap,
                &sampler_heap,
                &cbv,
                &srv,
                &uav,
            ] {
                let expected = matches!(
                    (kind, meta),
                    (RootDescriptorKind::Cbv, RootParamMeta::Cbv { .. })
                        | (RootDescriptorKind::Srv, RootParamMeta::Srv { .. })
                        | (RootDescriptorKind::Uav, RootParamMeta::Uav { .. })
                );
                assert_eq!(kind.matches(meta), expected);
            }
        }
    }

    #[test]
    fn f32_to_f16_bits_handles_special_normal_and_subnormal_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        let nan_bits = f32_to_f16_bits(f32::NAN);
        assert_eq!(nan_bits & 0x7C00, 0x7C00);
        assert_ne!(nan_bits & 0x03FF, 0);
        // Overflow to +Inf.
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
        // Smallest positive f16 subnormal (2^-24).
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
        // Underflow to signed zero.
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-30)), 0x0000);
        assert_eq!(f32_to_f16_bits(-(2.0f32.powi(-30))), 0x8000);
        // Round-to-nearest-even tie: 1.0 + 2^-11 ties between 0x3C00 (even) and 0x3C01 (odd).
        assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3C00);
        // 1.0 + 3 * 2^-11 ties between 0x3C01 (odd) and 0x3C02 (even).
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);
    }

    #[test]
    fn f32_to_ufloat_bits_clamps_and_rounds() {
        assert_eq!(f32_to_ufloat_bits(0.0, 6), 0);
        assert_eq!(f32_to_ufloat_bits(-1.0, 6), 0);
        assert_eq!(f32_to_ufloat_bits(1.0, 6), 15 << 6);
        assert_eq!(f32_to_ufloat_bits(1.0, 5), 15 << 5);
        assert_eq!(f32_to_ufloat_bits(f32::INFINITY, 6), 0x1F << 6);
        assert_eq!(f32_to_ufloat_bits(f32::NAN, 5), (0x1F << 5) | 1);
    }

    #[test]
    fn pack_uav_clear_texel_uint_preserves_full_precision_and_masks_channels() {
        // Values > 2^24 must be preserved bit-for-bit in R32G32B32A32Uint.
        let big = [0x0102_0304, 0xFEDC_BA98, 0xDEAD_BEEF, 0x1234_5678];
        let (bytes, len) = pack_uav_clear_texel_uint(Format::R32G32B32A32Uint, big).unwrap();
        assert_eq!(len, 16);
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), big[0]);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), big[1]);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), big[2]);
        assert_eq!(
            u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            big[3]
        );

        let (bytes, len) =
            pack_uav_clear_texel_uint(Format::R16G16Uint, [0x1_00AB, 0x2_CDEF, 0, 0]).unwrap();
        assert_eq!(len, 4);
        assert_eq!(&bytes[..4], &[0xAB, 0x00, 0xEF, 0xCD]);

        let (bytes, len) =
            pack_uav_clear_texel_uint(Format::B8G8R8A8Unorm, [0x11, 0x22, 0x33, 0x44]).unwrap();
        assert_eq!(len, 4);
        assert_eq!(&bytes[..4], &[0x33, 0x22, 0x11, 0x44]);

        let (bytes, len) = pack_uav_clear_texel_uint(Format::A8Unorm, [1, 2, 3, 0x7A]).unwrap();
        assert_eq!(len, 1);
        assert_eq!(bytes[0], 0x7A);

        let (bytes, len) =
            pack_uav_clear_texel_uint(Format::R10G10B10A2Uint, [0x3FF, 1, 2, 3]).unwrap();
        assert_eq!(len, 4);
        let packed = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(packed, 0x3FF | (1 << 10) | (2 << 20) | (3 << 30));

        // Depth, BCn, and shared-exponent formats return None.
        assert!(pack_uav_clear_texel_uint(Format::D32Float, [0; 4]).is_none());
        assert!(pack_uav_clear_texel_uint(Format::Bc1Unorm, [0; 4]).is_none());
        assert!(pack_uav_clear_texel_uint(Format::R9G9B9E5Ufloat, [0; 4]).is_none());
    }

    #[test]
    fn pack_uav_clear_texel_float_handles_float_unorm_snorm_and_refuses_int() {
        let (bytes, len) =
            pack_uav_clear_texel_float(Format::R16G16B16A16Float, [1.0, 0.5, -2.0, 0.0]).unwrap();
        assert_eq!(len, 8);
        assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 0x3C00);
        assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 0x3800);
        assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 0xC000);
        assert_eq!(u16::from_le_bytes([bytes[6], bytes[7]]), 0x0000);

        let (bytes, len) =
            pack_uav_clear_texel_float(Format::R8G8B8A8Unorm, [0.0, 1.0, 2.0, -0.5]).unwrap();
        assert_eq!(len, 4);
        assert_eq!(&bytes[..4], &[0, 255, 255, 0]);

        let (bytes, len) =
            pack_uav_clear_texel_float(Format::B8G8R8A8Unorm, [1.0, 0.0, 0.5, 1.0]).unwrap();
        assert_eq!(len, 4);
        assert_eq!(&bytes[..4], &[128, 0, 255, 255]);

        let (bytes, len) =
            pack_uav_clear_texel_float(Format::R8Snorm, [-1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(len, 1);
        assert_eq!(bytes[0] as i8, -127);

        let (bytes, len) =
            pack_uav_clear_texel_float(Format::R11G11B10Float, [1.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(len, 4);
        let packed = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(packed, (15 << 6) | ((15 << 6) << 11) | ((15 << 5) << 22));

        // Integer, depth, and BCn formats return None.
        assert!(pack_uav_clear_texel_float(Format::R32Uint, [0.0; 4]).is_none());
        assert!(pack_uav_clear_texel_float(Format::D24UnormS8Uint, [0.0; 4]).is_none());
        assert!(pack_uav_clear_texel_float(Format::Bc7Unorm, [0.0; 4]).is_none());
    }

    #[test]
    fn recording_draw_diag_info_snapshots_bound_state() {
        let mut rec = Recording {
            list_type: 0,
            segments: Vec::new(),
            scratch_buffers: Vec::new(),
            scratch_retire_tickets: Vec::new(),
            pending_b4g4r4a4_readbacks: Vec::new(),
            pending_xbox_texture_transitions: Vec::new(),
            pending_texture_state_transitions: Vec::new(),
            pending_bop_writes: Vec::new(),
            bound_table_ranges: Vec::new(),
            closed: false,
            submitted_since_reset: false,
            in_pass: false,
            bound_rtvs: Vec::new(),
            bound_rtv0_dims: None,
            bound_rtv0_tex_id: None,
            last_drawn_rtv0: None,
            bound_dsv: None,
            compute_root: PhaseRootState::default(),
            graphics_root: PhaseRootState::default(),
            compute_pso: None,
            graphics_pso: None,
            bound_graphics_variant: None,
            topology: None,
            raw_topology: 0,
            descriptor_heaps: Vec::new(),
            viewports: Vec::new(),
            scissors: Vec::new(),
            stencil_ref: None,
            blend_factor: None,
            vertex_buffers: Vec::new(),
            guest_vertex_buffers: BTreeMap::new(),
            index_buffer: None,
            guest_index_buffer: None,
            last_error: None,
            ext_slot_131: None,
            ext_slot_132: None,
            ext_slot_131_accepted: 0,
            ext_slot_132_accepted: 0,
        };

        // Initially empty.
        let empty = rec.draw_diag_info("instanced", 1, 3, 1, 0, 0);
        assert_eq!(empty.kind, "instanced");
        assert_eq!(empty.ordinal, 1);
        assert_eq!(empty.count, 3);
        assert_eq!(empty.instance_count, 1);
        assert_eq!(empty.first, 0);
        assert_eq!(empty.base_vertex, 0);
        assert!(!empty.has_pipeline);
        assert!(!empty.has_root_sig);
        assert_eq!(empty.rtv_count, 0);
        assert!(!empty.has_dsv);
        assert_eq!(empty.vb_slot_mask, 0);
        assert!(!empty.has_ib);
        assert_eq!(empty.viewport_count, 0);
        assert_eq!(empty.scissor_count, 0);
        assert_eq!(empty.root_constants_count, 0);
        assert_eq!(empty.root_descriptors_count, 0);
        assert_eq!(empty.root_tables_count, 0);
        assert_eq!(empty.first_rtv_dims, None);
        assert_eq!(empty.cull, "none");
        assert!(!empty.front_ccw);
        assert!(!empty.depth_test);
        assert!(!empty.stencil_test);
        assert_eq!(empty.stencil_ref, 0);
        assert!(!empty.blend0);
        assert_eq!(empty.wmask0, 0);
        assert!(!empty.int_vfmt);
        assert_eq!(empty.vp0, None);
        assert_eq!(empty.sc0, None);
        assert_eq!(empty.rtv0_tex_id, None);

        // Populate bound state: root sig with zero params still reports has_root_sig = true.
        rec.graphics_root.bound = true;
        rec.graphics_root.constants.insert(0, vec![1, 2]);
        rec.graphics_root.descriptors.insert(1, (0x1000, 64));
        rec.graphics_root.descriptors.insert(2, (0x2000, 128));
        rec.graphics_root.tables.insert(
            3,
            BoundTable {
                heap: Arc::new(HeapEntry::empty_for_test()),
                ranges: Vec::new(),
            },
        );
        rec.bound_rtvs.push(TextureViewId::new(1, 0));
        rec.bound_rtvs.push(TextureViewId::new(2, 0));
        rec.bound_rtv0_dims = Some((3840, 2160));
        rec.bound_rtv0_tex_id = Some(TextureId::new(11, 1));
        rec.stencil_ref = Some(0x5a);
        rec.graphics_pso = Some(Arc::new(GraphicsPipelineTemplate {
            root_signature: gantry_host_api::RootSignatureId::new(1, 0),
            vs_words: Arc::new(Vec::new()),
            ps_words: Arc::new(Vec::new()),
            vertices: vec![gantry_host_api::pipeline::VertexElement {
                location: 0,
                buffer_slot: 0,
                offset: 0,
                format: gantry_host_api::pipeline::VertexFormat::Uint32x2,
            }],
            per_instance_slots: Vec::new(),
            render_targets: vec![gantry_host_api::pipeline::RenderTargetState {
                format: Format::R8G8B8A8Unorm,
                blend: gantry_host_api::pipeline::BlendState::alpha(),
                write_mask: gantry_host_api::pipeline::ColorWriteMask::from_bits(0x7).unwrap(),
            }],
            depth_format: Some(Format::D24UnormS8Uint),
            depth: gantry_host_api::pipeline::DepthState::default()
                .with_stencil(gantry_host_api::pipeline::StencilState::default()),
            raster: gantry_host_api::pipeline::RasterState {
                cull: gantry_host_api::pipeline::CullMode::Back,
                front_face: gantry_host_api::pipeline::FrontFace::CounterClockwise,
                ..Default::default()
            },
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: None,
            fragment_subgroup_size: None,
            variants: Mutex::new(HashMap::new()),
        }));
        rec.bound_dsv = Some(TextureViewId::new(3, 0));
        rec.viewports.push(Viewport {
            x: 0.0,
            y: 0.0,
            width: 3840.0,
            height: 2160.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        rec.scissors.push(ScissorRect {
            x: 0,
            y: 0,
            width: 3840,
            height: 2160,
        });
        rec.scissors.push(ScissorRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        });
        let dummy_vb = VertexBufferView {
            buffer: BufferId::new(1, 0),
            offset: 0,
            stride: 16,
            size: 64,
        };
        rec.vertex_buffers.push((0, vec![dummy_vb, dummy_vb]));
        rec.vertex_buffers.push((5, vec![dummy_vb]));
        rec.vertex_buffers.push((32, vec![dummy_vb])); // out-of-range slot ignored
        rec.index_buffer = Some(IndexBufferView {
            buffer: BufferId::new(2, 0),
            offset: 0,
            size: 128,
            format: gantry_host_api::command::IndexFormat::Uint32,
        });

        let indexed = rec.draw_diag_info("indexed", 7, 36, 4, 12, -3);
        assert_eq!(indexed.kind, "indexed");
        assert_eq!(indexed.ordinal, 7);
        assert_eq!(indexed.count, 36);
        assert_eq!(indexed.instance_count, 4);
        assert_eq!(indexed.first, 12);
        assert_eq!(indexed.base_vertex, -3);
        assert_eq!(indexed.has_pipeline, true);
        assert!(indexed.has_root_sig);
        assert_eq!(indexed.rtv_count, 2);
        assert!(indexed.has_dsv);
        assert_eq!(indexed.vb_slot_mask, 0b10_0011);
        assert!(indexed.has_ib);
        assert_eq!(indexed.viewport_count, 1);
        assert_eq!(indexed.scissor_count, 2);
        assert_eq!(indexed.root_constants_count, 1);
        assert_eq!(indexed.root_descriptors_count, 2);
        assert_eq!(indexed.root_tables_count, 1);
        assert_eq!(indexed.first_rtv_dims, Some((3840, 2160)));
        assert_eq!(indexed.cull, "back");
        assert!(indexed.front_ccw);
        assert!(indexed.depth_test);
        assert!(indexed.stencil_test);
        assert_eq!(indexed.stencil_ref, 0x5a);
        assert!(indexed.blend0);
        assert_eq!(indexed.wmask0, 0x7);
        assert!(indexed.int_vfmt);
        assert_eq!(indexed.vp0, Some((0, 0, 3840, 2160)));
        assert_eq!(indexed.sc0, Some((0, 0, 3840, 2160)));
        assert_eq!(indexed.rtv0_tex_id, Some((1u64 << 32) | 11u64));

        let formatted = crate::trace::format_cmdlist_draw_diag(&indexed);
        assert_eq!(
            formatted,
            "[nyxia-d3d12] cmdlist_draw ordinal=7 kind=indexed count=36 instances=4 first=12 base_vertex=-3 pso=true root_sig=true rtvs=2 dsv=true vbs=0x23 ib=true vp=1 sc=2 roots={const=1,desc=2,tbl=1} cull=back front_ccw=true depth_test=true stencil_test=true stencil_ref=90 blend0=true wmask0=0x7 int_vfmt=true raw_topo=0 rtv0=3840x2160 vp0=0,0,3840x2160 sc0=0,0,3840x2160 rtv0_tex=4294967307"
        );
    }

    struct ReplayTestHost {
        inner: gantry_host_api::mock::MockHost,
        ops: Mutex<HashMap<CommandListId, Vec<&'static str>>>,
        live_lists: Mutex<HashSet<CommandListId>>,
        fail_draw_after_create: AtomicUsize,
        fail_next_draw: AtomicBool,
        wait_idle_calls: AtomicUsize,
        created_count: AtomicUsize,
        destroyed_count: AtomicUsize,
        table_calls: Mutex<Vec<(CommandListId, u32, Vec<DescriptorRange>)>>,
        captured_copies: Mutex<Vec<(BufferTextureCopy, Vec<u8>)>>,
        captured_readbacks: Mutex<Vec<BufferTextureCopy>>,
        allow_deferred_waits: AtomicBool,
        deferred_waits: Mutex<Vec<(FenceId, u64)>>,
        import_align: Mutex<Option<u64>>,
        imported_descs: Mutex<Vec<(BufferId, BufferDesc)>>,
        imported_ptrs: Mutex<Vec<(usize, u64)>>,
        captured_buffer_copies: Mutex<Vec<BufferCopy>>,
        fail_wait_idle: AtomicBool,
        lifecycle_events: Mutex<Vec<&'static str>>,
        root_descriptor_calls: Mutex<Vec<RootDescriptor>>,
        features: gantry_host_api::device::Features,
    }

    impl ReplayTestHost {
        fn new() -> Self {
            let inner = gantry_host_api::mock::MockHost::new();
            let features = inner.features().clone();
            Self {
                inner,
                ops: Mutex::new(HashMap::new()),
                live_lists: Mutex::new(HashSet::new()),
                fail_draw_after_create: AtomicUsize::new(0),
                fail_next_draw: AtomicBool::new(false),
                wait_idle_calls: AtomicUsize::new(0),
                created_count: AtomicUsize::new(0),
                destroyed_count: AtomicUsize::new(0),
                table_calls: Mutex::new(Vec::new()),
                captured_copies: Mutex::new(Vec::new()),
                captured_readbacks: Mutex::new(Vec::new()),
                allow_deferred_waits: AtomicBool::new(false),
                deferred_waits: Mutex::new(Vec::new()),
                import_align: Mutex::new(None),
                imported_descs: Mutex::new(Vec::new()),
                imported_ptrs: Mutex::new(Vec::new()),
                captured_buffer_copies: Mutex::new(Vec::new()),
                fail_wait_idle: AtomicBool::new(false),
                lifecycle_events: Mutex::new(Vec::new()),
                root_descriptor_calls: Mutex::new(Vec::new()),
                features,
            }
        }

        fn with_dynamic_om_features(mut self) -> Self {
            self.features.blend_factor = true;
            self.features.stencil_reference = true;
            self
        }

        fn record(&self, list: CommandListId, op: &'static str) {
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .entry(list)
                .or_default()
                .push(op);
        }

        fn ops_for(&self, list: CommandListId) -> Vec<&'static str> {
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get(&list)
                .cloned()
                .unwrap_or_default()
        }

        fn live_count(&self) -> usize {
            self.live_lists
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len()
        }
    }

    impl HostGpu for ReplayTestHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            &self.features
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.lifecycle_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push("destroy_buffer");
            self.inner.destroy_buffer(buffer);
        }
        fn host_memory_import_alignment(&self) -> Option<u64> {
            *self.import_align.lock().unwrap_or_else(|p| p.into_inner())
        }
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            host_ptr: usize,
        ) -> GpuResult<BufferId> {
            let id = if self
                .import_align
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_some()
            {
                self.inner.create_buffer(desc)?
            } else {
                // SAFETY: Forwarded to `MockHost` which validates and tracks buffers for tests.
                unsafe { self.inner.import_host_buffer(desc, host_ptr) }?
            };
            self.imported_descs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((id, *desc));
            self.imported_ptrs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((host_ptr, desc.size));
            Ok(id)
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(
            &self,
            buffer: BufferId,
        ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(
            &self,
            texture: TextureId,
        ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            let id = self.inner.create_command_list(kind)?;
            self.created_count.fetch_add(1, Ordering::Relaxed);
            self.live_lists
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(id);
            Ok(id)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            if self
                .live_lists
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list)
            {
                self.destroyed_count.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)?;
            self.record(list, "barriers");
            Ok(())
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)?;
            self.captured_buffer_copies
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(*copy);
            self.record(list, "copy_buffer");
            Ok(())
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)?;
            self.record(list, "copy_texture");
            Ok(())
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            let sz = self.inner.buffer_desc(copy.buffer)?.size;
            let mut data = vec![0u8; sz as usize];
            let mut mapped = self.inner.map_buffer(copy.buffer, 0, sz)?;
            mapped.read(0, &mut data)?;
            self.inner.unmap_buffer(mapped);
            self.inner.copy_buffer_to_texture(list, copy)?;
            self.captured_copies
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((*copy, data));
            self.record(list, "copy_buffer_to_texture");
            Ok(())
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)?;
            self.captured_readbacks
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(*copy);
            self.record(list, "copy_texture_to_buffer");
            Ok(())
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)?;
            self.record(list, "clear_render_target");
            Ok(())
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)?;
            self.record(list, "clear_depth_stencil");
            Ok(())
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)?;
            self.record(list, "begin_render_pass");
            Ok(())
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)?;
            self.record(list, "end_render_pass");
            Ok(())
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)?;
            self.record(list, "set_viewports");
            Ok(())
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)?;
            self.record(list, "set_scissors");
            Ok(())
        }
        fn set_blend_factor(&self, list: CommandListId, _factor: [f32; 4]) -> GpuResult<()> {
            if !self.features.blend_factor {
                return Err(GpuError::Unsupported("blend factor"));
            }
            self.record(list, "set_blend_factor");
            Ok(())
        }
        fn set_stencil_reference(&self, list: CommandListId, _reference: u32) -> GpuResult<()> {
            if !self.features.stencil_reference {
                return Err(GpuError::Unsupported("stencil reference"));
            }
            self.record(list, "set_stencil_reference");
            Ok(())
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)?;
            self.record(list, "bind_graphics_pipeline");
            Ok(())
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)?;
            self.record(list, "bind_compute_pipeline");
            Ok(())
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)?;
            self.record(list, "set_root_constants");
            Ok(())
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)?;
            self.root_descriptor_calls
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(descriptor);
            self.record(list, "set_root_descriptor");
            Ok(())
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)?;
            self.table_calls
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((list, table.parameter, table.ranges.to_vec()));
            self.record(list, "set_descriptor_table");
            Ok(())
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)?;
            self.record(list, "set_vertex_buffers");
            Ok(())
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)?;
            self.record(list, "set_index_buffer");
            Ok(())
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            let _ = self.fail_draw_after_create.load(Ordering::Relaxed);
            if self.fail_next_draw.swap(false, Ordering::Relaxed) {
                return Err(GpuError::InvalidArgument("injected replay draw failure"));
            }
            self.inner.draw(list, args)?;
            self.record(list, "draw");
            Ok(())
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)?;
            self.record(list, "draw_indexed");
            Ok(())
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)?;
            self.record(list, "dispatch");
            Ok(())
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<gantry_host_api::FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: gantry_host_api::FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
            if self.allow_deferred_waits.load(Ordering::Acquire)
                && let Some(wait) = desc.wait
                && self.inner.fence_value(wait.fence).unwrap_or(0) < wait.value
            {
                self.deferred_waits
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push((wait.fence, wait.value));
                return Ok(());
            }
            let r = self.inner.submit(desc);
            if r.is_ok()
                && let Some(sig) = desc.signal
            {
                self.deferred_waits
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .retain(|&(f, v)| !(f == sig.fence && sig.value >= v));
            }
            r
        }
        fn wait_fence(
            &self,
            fence: gantry_host_api::FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            assert!(
                self.deferred_waits
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .is_empty(),
                "deadlock: wait_idle called with unsatisfied cross-queue wait"
            );
            self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
            self.lifecycle_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push("wait_idle");
            if self.fail_wait_idle.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
            }
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    #[test]
    fn materialize_replay_empty_and_unclosed_command_list() {
        let host = Arc::new(ReplayTestHost::new());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let cl = new_command_list(
            host_dyn,
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create command list");
        assert_eq!(host.created_count.load(Ordering::Relaxed), 1);

        // Unclosed list fails replay cleanly without allocating a new handle.
        assert!(matches!(
            cl.state.materialize_replay_segments(),
            Err(GpuError::InvalidArgument("command list is not closed"))
        ));
        assert_eq!(host.created_count.load(Ordering::Relaxed), 1);

        // Closed empty list materializes a fresh empty one-shot command list (never aliases orig).
        assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
        let orig = cl.state.collect_closed_segments().expect("closed")[0];
        let replay = cl
            .state
            .materialize_replay_segments()
            .expect("empty replay succeeds");
        assert_eq!(replay.len(), 1);
        assert_ne!(replay[0], orig);
        assert!(host.ops_for(replay[0]).is_empty());
        assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
        for id in replay {
            host.destroy_command_list(id);
        }
        assert_eq!(host.live_count(), 1);

        drop(cl);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn materialize_replay_copies_ops_and_cleans_up_on_error_and_reset() {
        let host = Arc::new(ReplayTestHost::new());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let descriptors = Arc::new(DescriptorRegistry::new());
        let cl = new_command_list(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::new(BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create command list");

        // Record a draw via a real pipeline + RTV so host validates every op.
        let rt_tex = host
            .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
                16,
                16,
                Format::R8G8B8A8Unorm,
                gantry_host_api::resource::TextureUsage {
                    render_target: true,
                    ..gantry_host_api::resource::TextureUsage::NONE
                },
            ))
            .expect("rt tex");
        let rt_view = host
            .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
                rt_tex,
                Format::R8G8B8A8Unorm,
            ))
            .expect("rt view");
        let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
        let rtv_heap = crate::heap::new_descriptor_heap(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 1,
                flags: 0,
                node_mask: 0,
            },
            None,
            crate::heap::HeapCpuBacking::Owned(rtv_storage),
            vec![CpuDescriptorSlot::Rtv {
                view: rt_view,
                texture: rt_tex,
                format: Format::R8G8B8A8Unorm,
                width: 16,
                height: 16,
                mip: 0,
            }],
        )
        .expect("rtv heap");
        let rtv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_heap.state.entry.cpu_base(),
        };
        let rs_id = host
            .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
            .expect("rs");
        let vs_words = Arc::new(vec![0u32; 1]);
        let ps_words = Arc::new(vec![0u32; 1]);
        let tmpl = GraphicsPipelineTemplate {
            root_signature: rs_id,
            vs_words,
            ps_words,
            vertices: Vec::new(),
            per_instance_slots: Vec::new(),
            render_targets: vec![gantry_host_api::pipeline::RenderTargetState::new(
                Format::R8G8B8A8Unorm,
            )],
            depth_format: None,
            depth: gantry_host_api::pipeline::DepthState::default(),
            raster: gantry_host_api::pipeline::RasterState::default(),
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: None,
            fragment_subgroup_size: None,
            variants: Mutex::new(HashMap::new()),
        };
        let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);

        let clear = [0.25f32, 0.5, 0.75, 1.0];
        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        };
        unsafe {
            cmd_clear_render_target_view(cl.as_void_ptr(), rtv_cpu, &clear, 0, std::ptr::null());
            cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr());
            cmd_rs_set_viewports(cl.as_void_ptr(), 1, &vp);
            cmd_rs_set_scissor_rects(cl.as_void_ptr(), 1, &sc);
            cmd_om_set_render_targets(cl.as_void_ptr(), 1, &rtv_cpu, 0, std::ptr::null());
            cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0);
            assert_eq!(cmd_close(cl.as_void_ptr()), S_OK);
        }

        let orig = cl.state.collect_closed_segments().expect("closed")[0];
        let orig_ops = host.ops_for(orig);
        assert!(orig_ops.contains(&"clear_render_target"));
        assert!(orig_ops.contains(&"bind_graphics_pipeline"));
        assert!(orig_ops.contains(&"begin_render_pass"));
        assert!(orig_ops.contains(&"draw"));
        assert!(orig_ops.contains(&"end_render_pass"));

        // Replay failure destroys the freshly created replay handle cleanly.
        host.fail_next_draw.store(true, Ordering::Relaxed);
        let err = cl
            .state
            .materialize_replay_segments()
            .expect_err("injected draw failure must abort replay");
        assert!(matches!(err, GpuError::InvalidArgument(_)));
        assert_eq!(host.live_count(), 1, "failed replay must not leak handles");

        // Successful replay creates a distinct handle with the exact same op sequence.
        let replay = cl
            .state
            .materialize_replay_segments()
            .expect("replay succeeds");
        assert_eq!(replay.len(), 1);
        assert_ne!(replay[0], orig);
        assert_eq!(host.ops_for(replay[0]), orig_ops);
        assert_eq!(host.live_count(), 2);

        for id in replay {
            host.destroy_command_list(id);
        }
        assert_eq!(host.live_count(), 1);

        // Reset clears replay_ops without forcing wait_idle when no scratch buffers exist.
        let wait_before = host.wait_idle_calls.load(Ordering::Relaxed);
        assert_eq!(
            unsafe { cmd_reset(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) },
            S_OK
        );
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), wait_before);
        assert_eq!(host.live_count(), 1);
        assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
        let orig_after_reset = cl.state.collect_closed_segments().expect("closed")[0];
        let post_reset_replay = cl
            .state
            .materialize_replay_segments()
            .expect("post-reset empty replay");
        assert_eq!(post_reset_replay.len(), 1);
        assert_ne!(post_reset_replay[0], orig_after_reset);
        assert!(host.ops_for(post_reset_replay[0]).is_empty());
        for id in post_reset_replay {
            host.destroy_command_list(id);
        }
        assert_eq!(host.live_count(), 1);

        drop(cl);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn set_root_descriptor_table_coalesces_multi_range_graphics_and_compute() {
        let host = Arc::new(ReplayTestHost::new());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let descriptors = Arc::new(DescriptorRegistry::new());

        let srv_ranges = vec![
            gantry_host_api::pipeline::TableRange::new(DescriptorKind::ConstantBufferView, 2),
            gantry_host_api::pipeline::TableRange::new(DescriptorKind::ShaderResourceView, 3),
            gantry_host_api::pipeline::TableRange::new(DescriptorKind::UnorderedAccessView, 1),
        ];
        let rs_meta = crate::root_sig::NyrsRootSignature {
            parameters: vec![RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: srv_ranges,
            }],
            static_samplers: Vec::new(),
        };
        let rs_id = rs_meta.create_on_host(&*host_dyn).expect("create root sig");
        let rs_obj = crate::root_sig::new_root_signature(
            Arc::clone(&host_dyn),
            rs_id,
            rs_meta.parameters,
            rs_meta.static_samplers,
        );

        let host_heap = host
            .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                16,
            ))
            .expect("host heap");
        let (storage, _) = crate::heap::try_alloc_descriptor_heap_storage(16).expect("storage");
        let srv_heap = crate::heap::new_descriptor_heap(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 16,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            Some(host_heap),
            crate::heap::HeapCpuBacking::Owned(storage),
            vec![CpuDescriptorSlot::Empty; 16],
        )
        .expect("srv heap");
        let start_slot = 3u32;
        let gpu_handle = crate::heap::encode_gpu_handle(srv_heap.state.heap_id, start_slot);

        let cl = new_command_list(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::new(BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("new command list");

        // Graphics table binding records 1 contiguous DescriptorRange(start_slot, 6).
        unsafe {
            cmd_set_graphics_root_signature(cl.as_void_ptr(), rs_obj.as_void_ptr());
            cmd_set_graphics_root_descriptor_table(cl.as_void_ptr(), 0, gpu_handle);
            cmd_set_compute_root_signature(cl.as_void_ptr(), rs_obj.as_void_ptr());
            cmd_set_compute_root_descriptor_table(cl.as_void_ptr(), 0, gpu_handle);
        }
        {
            let mut rec = cl.state.recording.lock().unwrap();
            let g_bound = rec.graphics_root.tables.get(&0).expect("graphics table 0");
            assert_eq!(g_bound.ranges, vec![DescriptorRange::new(host_heap, 3, 6)]);
            let c_bound = rec.compute_root.tables.get(&0).expect("compute table 0");
            assert_eq!(c_bound.ranges, vec![DescriptorRange::new(host_heap, 3, 6)]);

            // Flushing graphics and compute root state submits the single coalesced range.
            let cmd = rec.segments[0].id;
            let mut g_ops = Vec::new();
            rec.graphics_root
                .replay(&*host_dyn, cmd, "graphics", &mut g_ops)
                .expect("flush graphics root");
            let mut c_ops = Vec::new();
            rec.compute_root
                .replay(&*host_dyn, cmd, "compute", &mut c_ops)
                .expect("flush compute root");
        }
        let calls = host.table_calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].1, 0);
        assert_eq!(calls[0].2, vec![DescriptorRange::new(host_heap, 3, 6)]);
        assert_eq!(calls[1].1, 0);
        assert_eq!(calls[1].2, vec![DescriptorRange::new(host_heap, 3, 6)]);

        drop(cl);
        drop(rs_obj);
        drop(srv_heap);
    }

    #[test]
    fn decode_subresource_multi_plane_and_buffer_copy_aspect() {
        // 2 mips * 4 layers = 8 subresources per plane.
        for layer in 0..4u32 {
            for mip in 0..2u32 {
                let p0 = mip + layer * 2;
                let p1 = p0 + 8;
                assert_eq!(decode_d3d12_subresource(p0, 2, 4), (mip, layer));
                assert_eq!(decode_d3d12_subresource(p1, 2, 4), (mip, layer));
                assert_eq!(decode_d3d12_plane(p0, 2, 4), 0);
                assert_eq!(decode_d3d12_plane(p1, 2, 4), 1);
            }
        }
        let rd = crate::types::D3D12_RESOURCE_DESC {
            dimension: crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 32,
            height: 32,
            depth_or_array_size: 4,
            mip_levels: 2,
            format: crate::types::DXGI_FORMAT_R32G8X24_TYPELESS,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: crate::types::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        };
        let tex_id = TextureId::new(7, 0);
        for fmt in [Format::D32FloatS8Uint, Format::D24UnormS8Uint] {
            let p0_buf = single_texture_subresource(tex_id, fmt, &rd, 5, true);
            assert_eq!(p0_buf.subresource.aspect, TextureAspect::Depth);
            assert_eq!(
                (p0_buf.subresource.base_mip, p0_buf.subresource.base_layer),
                (1, 2)
            );
            let p1_buf = single_texture_subresource(tex_id, fmt, &rd, 11, true);
            assert_eq!(p1_buf.subresource.aspect, TextureAspect::Stencil);
            assert_eq!(
                (p1_buf.subresource.base_mip, p1_buf.subresource.base_layer),
                (1, 1)
            );
            let p1_tex = single_texture_subresource(tex_id, fmt, &rd, 11, false);
            assert_eq!(p1_tex.subresource.aspect, TextureAspect::DepthStencil);
            assert_eq!(
                (p1_tex.subresource.base_mip, p1_tex.subresource.base_layer),
                (1, 1)
            );
        }
        // Single-aspect depth keeps Depth even for buffer copies.
        let d32_buf = single_texture_subresource(tex_id, Format::D32Float, &rd, 3, true);
        assert_eq!(d32_buf.subresource.aspect, TextureAspect::Depth);
        assert_eq!(
            (d32_buf.subresource.base_mip, d32_buf.subresource.base_layer),
            (1, 1)
        );
    }

    #[test]
    fn copy_texture_region_b4g4r4a4_unpacks_to_b8g8r8a8() {
        use crate::resource::{UploadTracker, new_resource};
        use crate::types::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_COPY_LOCATION_UNION,
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        };
        use gantry_host_api::resource::{TextureDesc, TextureUsage};

        let host = Arc::new(ReplayTestHost::new());
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let tracker = UploadTracker::default();

        // Create 2x2 B4G4R4A4_UNORM destination texture backed by B8G8R8A8Unorm.
        let tex_id = dyn_host
            .create_texture(&TextureDesc::texture_2d(
                2,
                2,
                Format::B8G8R8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let tex_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 2,
            height: 2,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_B4G4R4A4_UNORM,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: 0,
        };
        let dst_res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::B8G8R8A8Unorm,
            },
            tex_rd,
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            0,
            MemoryClass::Device,
            0,
            &tracker,
        );

        // Create upload buffer with 2 rows (row_pitch = 256):
        // row 0: [0x0000, 0xFFFF], row 1: [0x0F00, 0xF841]
        let buf_size = 512u64;
        let buf_id = dyn_host
            .create_buffer(
                &BufferDesc::new(
                    buf_size,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        {
            let mut m = dyn_host.map_buffer(buf_id, 0, buf_size).unwrap();
            let mut row0 = Vec::new();
            row0.extend_from_slice(&0x0000u16.to_le_bytes());
            row0.extend_from_slice(&0xFFFFu16.to_le_bytes());
            let mut row1 = Vec::new();
            row1.extend_from_slice(&0x0F00u16.to_le_bytes());
            row1.extend_from_slice(&0xF841u16.to_le_bytes());
            m.write(0, &row0).unwrap();
            m.write(256, &row1).unwrap();
            dyn_host.unmap_buffer(m);
        }
        let buf_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: buf_size,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        };
        let src_res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Buffer(buf_id),
            buf_rd,
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            },
            0,
            MemoryClass::Upload,
            0x1000,
            &tracker,
        );

        let desc_reg = Arc::new(DescriptorRegistry::default());
        let buf_reg = Arc::new(BufferAddressRegistry::default());
        let list = new_command_list(
            Arc::clone(&dyn_host),
            desc_reg,
            buf_reg,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();

        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            resource: dst_res.as_void_ptr(),
            ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION {
                subresource_index: 0,
            },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            resource: src_res.as_void_ptr(),
            ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION {
                placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    offset: 0,
                    format: DXGI_FORMAT_B4G4R4A4_UNORM,
                    width: 2,
                    height: 2,
                    depth: 1,
                    row_pitch: 256,
                },
            },
        };
        unsafe {
            cmd_copy_texture_region(
                list.as_void_ptr(),
                &dst_loc,
                0,
                0,
                0,
                &src_loc,
                std::ptr::null(),
            );
        }

        let captured = host.captured_copies.lock().unwrap();
        assert_eq!(captured.len(), 1);
        let (copy, data) = &captured[0];
        assert_ne!(copy.buffer, buf_id);
        assert_eq!(copy.row_pitch, 256);
        assert_eq!(copy.extent, Extent3::texture_2d(2, 2));
        // Row 0: 0x0000 -> [0,0,0,0], 0xFFFF -> [255,255,255,255]
        assert_eq!(&data[0..8], &[0, 0, 0, 0, 255, 255, 255, 255]);
        // Row 1: 0x0F00 -> [0,0,255,0], 0xF841 -> [17,68,136,255]
        assert_eq!(&data[256..264], &[0, 0, 255, 0, 17, 68, 136, 255]);
    }

    #[test]
    fn copy_texture_region_b4g4r4a4_readback_repacks_with_wide_pitch_and_box() {
        use crate::queue::new_command_queue;
        use crate::resource::{UploadTracker, new_resource};
        use crate::types::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DIMENSION_BUFFER,
            D3D12_TEXTURE_COPY_LOCATION_UNION, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        };
        use gantry_host_api::resource::{TextureDesc, TextureUsage};

        let host = Arc::new(ReplayTestHost::new());
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let tracker = UploadTracker::default();

        // 4x2 B4G4R4A4_UNORM texture backed by B8G8R8A8Unorm.
        let tex_id = dyn_host
            .create_texture(&TextureDesc::texture_2d(
                4,
                2,
                Format::B8G8R8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_source: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let tex_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 4,
            height: 2,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_B4G4R4A4_UNORM,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: 0,
        };
        let tex_res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::B8G8R8A8Unorm,
            },
            tex_rd,
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            0,
            MemoryClass::Device,
            0,
            &tracker,
        );

        // Upload 2x2 sub-rect into texture at (1, 0, 0).
        let expected_texels: [u16; 4] = [0x000F, 0x00F0, 0x0F00, 0xF841];
        let upload_size = 512u64;
        let upload_id = dyn_host
            .create_buffer(
                &BufferDesc::new(
                    upload_size,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        {
            let mut m = dyn_host.map_buffer(upload_id, 0, upload_size).unwrap();
            let mut r0 = Vec::new();
            r0.extend_from_slice(&expected_texels[0].to_le_bytes());
            r0.extend_from_slice(&expected_texels[1].to_le_bytes());
            let mut r1 = Vec::new();
            r1.extend_from_slice(&expected_texels[2].to_le_bytes());
            r1.extend_from_slice(&expected_texels[3].to_le_bytes());
            m.write(0, &r0).unwrap();
            m.write(256, &r1).unwrap();
            dyn_host.unmap_buffer(m);
        }
        let buf_rd = |sz: u64| D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: sz,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        };
        let upload_res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Buffer(upload_id),
            buf_rd(upload_size),
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            },
            0,
            MemoryClass::Upload,
            0x2000,
            &tracker,
        );

        // Readback buffer with non-zero offset (256) and wide row_pitch (512).
        let readback_size = 1024u64;
        let readback_id = dyn_host
            .create_buffer(
                &BufferDesc::new(
                    readback_size,
                    BufferUsage {
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Readback),
            )
            .unwrap();
        let sentinel = vec![0xAAu8; readback_size as usize];
        {
            let mut m = dyn_host.map_buffer(readback_id, 0, readback_size).unwrap();
            m.write(0, &sentinel).unwrap();
            dyn_host.unmap_buffer(m);
        }
        let readback_res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Buffer(readback_id),
            buf_rd(readback_size),
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            },
            0,
            MemoryClass::Readback,
            0x4000,
            &tracker,
        );

        let desc_reg = Arc::new(DescriptorRegistry::default());
        let buf_reg = Arc::new(BufferAddressRegistry::default());
        let list = new_command_list(
            Arc::clone(&dyn_host),
            desc_reg,
            buf_reg,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();

        // 1. Upload 2x2 B4G4R4A4 -> texture at (1, 0, 0).
        let tex_loc = D3D12_TEXTURE_COPY_LOCATION {
            resource: tex_res.as_void_ptr(),
            ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION {
                subresource_index: 0,
            },
        };
        let upload_loc = D3D12_TEXTURE_COPY_LOCATION {
            resource: upload_res.as_void_ptr(),
            ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION {
                placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    offset: 0,
                    format: DXGI_FORMAT_B4G4R4A4_UNORM,
                    width: 2,
                    height: 2,
                    depth: 1,
                    row_pitch: 256,
                },
            },
        };
        unsafe {
            cmd_copy_texture_region(
                list.as_void_ptr(),
                &tex_loc,
                1,
                0,
                0,
                &upload_loc,
                std::ptr::null(),
            );
        }

        // 2. Readback src_box=(1,0,0)..(3,2,1) -> readback buffer (offset=256, row_pitch=512).
        let readback_loc = D3D12_TEXTURE_COPY_LOCATION {
            resource: readback_res.as_void_ptr(),
            ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION {
                placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    offset: 256,
                    format: DXGI_FORMAT_B4G4R4A4_UNORM,
                    width: 2,
                    height: 2,
                    depth: 1,
                    row_pitch: 512,
                },
            },
        };
        let src_box = D3D12_BOX {
            left: 1,
            top: 0,
            front: 0,
            right: 3,
            bottom: 2,
            back: 1,
        };
        unsafe {
            cmd_copy_texture_region(
                list.as_void_ptr(),
                &readback_loc,
                0,
                0,
                0,
                &tex_loc,
                &src_box,
            );
        }

        // Simulate GPU transferring the unpacked BGRA8 rows into the staging readback buffer.
        let unpacked_rows = host.captured_copies.lock().unwrap()[0].1.clone();
        let rb_copy = host.captured_readbacks.lock().unwrap()[0];
        assert_ne!(rb_copy.buffer, readback_id);
        assert_eq!(rb_copy.row_pitch, 256);
        assert_eq!(rb_copy.extent, Extent3::texture_2d(2, 2));
        assert_eq!(rb_copy.texture.offset, Offset3::new(1, 0, 0));
        {
            let mut m = dyn_host
                .map_buffer(rb_copy.buffer, 0, unpacked_rows.len() as u64)
                .unwrap();
            m.write(0, &unpacked_rows).unwrap();
            dyn_host.unmap_buffer(m);
        }

        // Close and execute through ID3D12CommandQueue::ExecuteCommandLists WITHOUT blocking
        // on `wait_idle()`, even with a pre-enqueued cross-queue `Wait(fence, 1)` on queue B.
        use crate::fence::new_fence;
        let fence_id = dyn_host.create_fence(0).unwrap();
        let fence = new_fence(Arc::clone(&dyn_host), fence_id, 0, None);
        let queue_a = new_command_queue(
            Arc::clone(&dyn_host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            },
        );
        let queue_b = new_command_queue(
            Arc::clone(&dyn_host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            },
        );

        // Persistently map readback buffer BEFORE ExecuteCommandLists.
        let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*readback_res.vtbl).map)(
                    readback_res.as_void_ptr(),
                    0,
                    std::ptr::null(),
                    &mut mapped_ptr,
                )
            },
            S_OK
        );
        assert!(!mapped_ptr.is_null());

        // Pre-enqueue cross-queue Wait(fence, 1) on queue B (modeling real VkHost timeline
        // semantics where Wait may be submitted before the producer Signal). If ExecuteCommandLists
        // calls wait_idle() while this wait is unsatisfied, ReplayTestHost::wait_idle panics.
        host.allow_deferred_waits.store(true, Ordering::Release);
        assert_eq!(
            unsafe { ((*queue_b.vtbl).wait)(queue_b.as_void_ptr(), fence.as_void_ptr(), 1) },
            S_OK
        );
        assert_eq!(host.deferred_waits.lock().unwrap().len(), 1);

        // Execute producer command list on queue A: must NOT call wait_idle().
        assert_eq!(unsafe { ((*list.vtbl).close)(list.as_void_ptr()) }, S_OK);
        let lists = [list.as_void_ptr()];
        unsafe {
            ((*queue_a.vtbl).execute_command_lists)(queue_a.as_void_ptr(), 1, lists.as_ptr());
        }
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);

        // Signal fence on queue A, then observe completion through GetCompletedValue.
        assert_eq!(
            unsafe { ((*queue_a.vtbl).signal)(queue_a.as_void_ptr(), fence.as_void_ptr(), 1) },
            S_OK
        );
        assert_eq!(
            unsafe { ((*fence.vtbl).get_completed_value)(fence.as_void_ptr()) },
            1
        );
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);

        // Verify repacked 2 B/texel output is visible through BOTH the persistently mapped
        // shadow pointer and the underlying host readback buffer.
        let mapped_slice =
            unsafe { std::slice::from_raw_parts(mapped_ptr as *const u8, readback_size as usize) };
        assert_eq!(
            u16::from_le_bytes([mapped_slice[256], mapped_slice[257]]),
            expected_texels[0]
        );
        assert_eq!(
            u16::from_le_bytes([mapped_slice[258], mapped_slice[259]]),
            expected_texels[1]
        );
        assert_eq!(
            u16::from_le_bytes([mapped_slice[768], mapped_slice[769]]),
            expected_texels[2]
        );
        assert_eq!(
            u16::from_le_bytes([mapped_slice[770], mapped_slice[771]]),
            expected_texels[3]
        );
        unsafe {
            ((*readback_res.vtbl).unmap)(readback_res.as_void_ptr(), 0, std::ptr::null());
        }

        let mut out = vec![0u8; readback_size as usize];
        {
            let mut m = dyn_host.map_buffer(readback_id, 0, readback_size).unwrap();
            m.read(0, &mut out).unwrap();
            dyn_host.unmap_buffer(m);
        }
        assert_eq!(u16::from_le_bytes([out[256], out[257]]), expected_texels[0]);
        assert_eq!(u16::from_le_bytes([out[258], out[259]]), expected_texels[1]);
        assert_eq!(u16::from_le_bytes([out[768], out[769]]), expected_texels[2]);
        assert_eq!(u16::from_le_bytes([out[770], out[771]]), expected_texels[3]);
        assert!(out[..256].iter().all(|&b| b == 0xAA));
        assert!(out[260..768].iter().all(|&b| b == 0xAA));
        assert!(out[772..].iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn xbox_cmdlist_uma_auto_imports_ib_vb_and_root_descriptors() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::types::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT,
        };

        const PAGE: usize = 4096;
        const PAGE_NOACCESS: u32 = 0x01;
        const PAGE_READWRITE: u32 = 0x04;

        struct TrackingPin {
            events: Arc<Mutex<Vec<&'static str>>>,
            drop_count: Arc<AtomicUsize>,
        }
        impl GuestMemoryPin for TrackingPin {}
        impl Drop for TrackingPin {
            fn drop(&mut self) {
                self.drop_count.fetch_add(1, Ordering::Relaxed);
                self.events
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push("pin_drop");
            }
        }
        struct TrackingPinner {
            events: Arc<Mutex<Vec<&'static str>>>,
            drop_count: Arc<AtomicUsize>,
            pin_count: AtomicUsize,
        }
        impl GuestMemoryPinner for TrackingPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pin_count.fetch_add(1, Ordering::Relaxed);
                Some(Box::new(TrackingPin {
                    events: Arc::clone(&self.events),
                    drop_count: Arc::clone(&self.drop_count),
                }))
            }
        }

        // Back the synthetic guest VA with real aligned readable memory so any host backend
        // checking readability works cleanly.
        let backing = vec![0u8; PAGE * 2];
        let base_va = (backing.as_ptr() as usize + PAGE - 1) & !(PAGE - 1);
        let base_va_u64 = base_va as u64;
        let unmapped_va = 0x0000_07FF_0000_0000u64;
        let uncommitted_va = base_va_u64 + 0x10_0000;
        let unreadable_va = base_va_u64 + 0x20_0000;

        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            let va = addr as u64;
            if (base_va_u64..base_va_u64 + PAGE as u64).contains(&va) {
                Some(GuestVirtualAllocation {
                    allocation_base: base_va,
                    allocation_size: PAGE,
                    region_base: base_va,
                    region_size: PAGE,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
            } else if va == uncommitted_va {
                Some(GuestVirtualAllocation {
                    allocation_base: addr,
                    allocation_size: PAGE,
                    region_base: addr,
                    region_size: PAGE,
                    committed: false,
                    protection: PAGE_READWRITE,
                })
            } else if va == unreadable_va {
                Some(GuestVirtualAllocation {
                    allocation_base: addr,
                    allocation_size: PAGE,
                    region_base: addr,
                    region_size: PAGE,
                    committed: true,
                    protection: PAGE_NOACCESS,
                })
            } else {
                None
            }
        });

        let host = Arc::new(ReplayTestHost::new());
        *host.import_align.lock().unwrap() = Some(PAGE as u64);
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let events = Arc::new(Mutex::new(Vec::new()));
        let pin_drops = Arc::new(AtomicUsize::new(0));
        let pinner = Arc::new(TrackingPinner {
            events: Arc::clone(&events),
            drop_count: Arc::clone(&pin_drops),
            pin_count: AtomicUsize::new(0),
        });
        let pinner_dyn: Arc<dyn GuestMemoryPinner> = pinner.clone();

        let uma = Arc::new(UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(Arc::clone(&query)),
            Some(Arc::clone(&pinner_dyn)),
            true,
        ));

        let descriptors = Arc::new(DescriptorRegistry::new());
        let cl = new_xbox_command_list_with_uma(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&uma)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist");

        // Set up a minimal graphics pipeline + root signature so DrawIndexedInstanced executes.
        let rt_tex = host_dyn
            .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
                16,
                16,
                Format::R8G8B8A8Unorm,
                gantry_host_api::resource::TextureUsage {
                    render_target: true,
                    ..gantry_host_api::resource::TextureUsage::NONE
                },
            ))
            .expect("rt tex");
        let rt_view = host_dyn
            .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
                rt_tex,
                Format::R8G8B8A8Unorm,
            ))
            .expect("rt view");
        let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
        let rtv_heap = crate::heap::new_descriptor_heap(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 1,
                flags: 0,
                node_mask: 0,
            },
            None,
            crate::heap::HeapCpuBacking::Owned(rtv_storage),
            vec![CpuDescriptorSlot::Rtv {
                view: rt_view,
                texture: rt_tex,
                format: Format::R8G8B8A8Unorm,
                width: 16,
                height: 16,
                mip: 0,
            }],
        )
        .expect("rtv heap");
        let rtv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_heap.state.entry.cpu_base(),
        };
        let rs_id = host_dyn
            .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
                gantry_host_api::pipeline::RootParameter::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
                gantry_host_api::pipeline::RootParameter::Srv {
                    shader_register: 0,
                    register_space: 0,
                },
            ]))
            .expect("rs");
        let rs = crate::root_sig::new_root_signature(
            Arc::clone(&host_dyn),
            rs_id,
            vec![
                RootParamMeta::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Srv {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            Vec::new(),
        );
        let vs_words = Arc::new(vec![0u32; 1]);
        let ps_words = Arc::new(vec![0u32; 1]);
        let cs_words = vec![0u32; 1];
        let tmpl = GraphicsPipelineTemplate {
            root_signature: rs_id,
            vs_words,
            ps_words,
            vertices: Vec::new(),
            per_instance_slots: Vec::new(),
            render_targets: vec![gantry_host_api::pipeline::RenderTargetState::new(
                Format::R8G8B8A8Unorm,
            )],
            depth_format: None,
            depth: gantry_host_api::pipeline::DepthState::default(),
            raster: gantry_host_api::pipeline::RasterState::default(),
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: None,
            fragment_subgroup_size: None,
            variants: Mutex::new(HashMap::new()),
        };
        let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);
        let cs_pipe = host_dyn
            .create_compute_pipeline(&gantry_host_api::pipeline::ComputePipelineDesc::new(
                rs_id,
                gantry_host_api::pipeline::ShaderDesc::new(
                    gantry_host_api::pipeline::ShaderStage::Compute,
                    gantry_host_api::pipeline::ShaderCode::Spirv(&cs_words),
                    "main",
                ),
            ))
            .expect("cs pipe");
        let cs_pso = crate::pipeline::new_compute_pipeline(Arc::clone(&host_dyn), cs_pipe);

        // Bind a raw committed Xbox UMA guest VA as index buffer, vertex buffer, and root views.
        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        };
        let ib_view = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + 64,
            size_in_bytes: 12,
            format: DXGI_FORMAT_R16_UINT,
        };
        let vb_view = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + 128,
            size_in_bytes: 48,
            stride_in_bytes: 16,
        };
        let cl_ptr = cl.as_void_ptr();
        let xvt = unsafe { &*(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        let xvt = unsafe { &**xvt };
        unsafe {
            (xvt.set_pipeline_state)(cl_ptr, pso.as_void_ptr());
            (xvt.rs_set_viewports)(cl_ptr, 1, &vp);
            (xvt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
            (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
            (xvt.set_compute_root_signature)(cl_ptr, rs.as_void_ptr());
            (xvt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 0, std::ptr::null());
            (xvt.ia_set_primitive_topology)(cl_ptr, 4); // TRIANGLELIST
            (xvt.ia_set_index_buffer)(cl_ptr, &ib_view);
            (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb_view);
            (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, base_va_u64 + 256);
            (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, base_va_u64 + 512);
            (xvt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
            (xvt.set_pipeline_state)(cl_ptr, cs_pso.as_void_ptr());
            (xvt.dispatch)(cl_ptr, 1, 1, 1);
        }

        // Verify the region was imported once with all required buffer usages and Upload memory.
        assert_eq!(pinner.pin_count.load(Ordering::Relaxed), 1);
        let imported = host.imported_descs.lock().unwrap().clone();
        assert_eq!(imported.len(), 1);
        let (imported_id, imported_desc) = imported[0];
        assert_eq!(imported_desc.size, PAGE as u64);
        assert_eq!(imported_desc.memory, MemoryClass::Upload);
        assert!(imported_desc.usage.copy_source);
        assert!(imported_desc.usage.copy_dest);
        assert!(imported_desc.usage.vertex);
        assert!(imported_desc.usage.index);
        assert!(imported_desc.usage.constant);
        assert!(imported_desc.usage.shader_read);
        assert!(imported_desc.usage.unordered_access);
        assert!(imported_desc.usage.indirect);

        // Verify IB, VB, and both root descriptors resolved to the imported buffer.
        let expected_bda = host_dyn.buffer_address(imported_id).expect("bda");
        {
            let rec = cl.state.recording.lock().unwrap();
            let bound_ib = rec.index_buffer.expect("index buffer bound");
            assert_eq!(bound_ib.buffer, imported_id);
            assert_eq!(bound_ib.offset, 64);
            assert_eq!(bound_ib.size, 12);
            let (_, vbs) = rec
                .vertex_buffers
                .iter()
                .find(|(s, _)| *s == 0)
                .expect("vb slot 0 bound");
            assert_eq!(vbs[0].buffer, imported_id);
            assert_eq!(vbs[0].offset, 128);
            assert_eq!(rec.last_error, None);
        }
        let root_calls = host.root_descriptor_calls.lock().unwrap().clone();
        assert_eq!(root_calls.len(), 2);
        assert_eq!(root_calls[0].parameter, 0);
        assert_eq!(root_calls[0].address, expected_bda + 256);
        assert_eq!(root_calls[1].parameter, 1);
        assert_eq!(root_calls[1].address, expected_bda + 512);

        // Close succeeds (DrawIndexedInstanced was NOT rejected with "no index buffer bound").
        assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);

        // Failed resolutions (bad format, zero, uncommitted, unreadable, unmapped) fail closed
        // without mutating existing bindings or triggering additional pins/imports.
        unsafe {
            let bad_fmt_ib = D3D12_INDEX_BUFFER_VIEW {
                buffer_location: base_va_u64 + 64,
                size_in_bytes: 12,
                format: 0, // unsupported format
            };
            (xvt.ia_set_index_buffer)(cl_ptr, &bad_fmt_ib);
            for bad_va in [0, uncommitted_va, unreadable_va, unmapped_va] {
                let bad_ib = D3D12_INDEX_BUFFER_VIEW {
                    buffer_location: bad_va,
                    size_in_bytes: 12,
                    format: DXGI_FORMAT_R32_UINT,
                };
                let bad_vb = D3D12_VERTEX_BUFFER_VIEW {
                    buffer_location: bad_va,
                    size_in_bytes: 16,
                    stride_in_bytes: 16,
                };
                (xvt.ia_set_index_buffer)(cl_ptr, &bad_ib);
                (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &bad_vb);
                (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, bad_va);
                (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, bad_va);
            }
        }
        assert_eq!(pinner.pin_count.load(Ordering::Relaxed), 1);
        {
            let rec = cl.state.recording.lock().unwrap();
            let bound_ib = rec.index_buffer.expect("ib preserved after failed calls");
            assert_eq!(bound_ib.buffer, imported_id);
            assert_eq!(bound_ib.offset, 64);
            let (_, vbs) = rec
                .vertex_buffers
                .iter()
                .find(|(s, _)| *s == 0)
                .expect("vb preserved after failed calls");
            assert_eq!(vbs[0].buffer, imported_id);
            assert_eq!(vbs[0].offset, 128);
            assert_eq!(
                rec.graphics_root.descriptors.get(&0),
                Some(&(expected_bda + 256, PAGE as u64 - 256))
            );
            assert_eq!(
                rec.compute_root.descriptors.get(&1),
                Some(&(expected_bda + 512, PAGE as u64 - 512))
            );
        }

        // IASetIndexBuffer(NULL) clears rec.index_buffer.
        unsafe {
            (xvt.ia_set_index_buffer)(cl_ptr, std::ptr::null());
        }
        assert!(cl.state.recording.lock().unwrap().index_buffer.is_none());

        // Pin stays alive after dropping the device-side `Arc<UmaAutoImporter>` while the command
        // list still holds its clone, and drops only after `wait_idle()` + `destroy_buffer()`.
        host.lifecycle_events.lock().unwrap().clear();
        drop(uma);
        assert_eq!(pin_drops.load(Ordering::Relaxed), 0);
        drop(cl);
        assert_eq!(pin_drops.load(Ordering::Relaxed), 1);
        let lifecycle = host.lifecycle_events.lock().unwrap().clone();
        let wait_pos = lifecycle
            .iter()
            .position(|&e| e == "wait_idle")
            .expect("wait_idle called");
        let destroy_pos = lifecycle
            .iter()
            .position(|&e| e == "destroy_buffer")
            .expect("destroy_buffer called");
        assert!(wait_pos < destroy_pos);
        assert_eq!(*events.lock().unwrap(), vec!["pin_drop"]);

        // Ensure guest backing lives until after teardown.
        drop(backing);
    }

    #[test]
    fn windows_cmdlist_does_not_auto_import_uma_and_wait_idle_failure_leaks_pin() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT};

        const PAGE: usize = 4096;
        const PAGE_READWRITE: u32 = 0x04;

        struct CountPin(Arc<AtomicUsize>);
        impl GuestMemoryPin for CountPin {}
        impl Drop for CountPin {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        struct CountPinner {
            pins: AtomicUsize,
            drops: Arc<AtomicUsize>,
        }
        impl GuestMemoryPinner for CountPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pins.fetch_add(1, Ordering::Relaxed);
                Some(Box::new(CountPin(Arc::clone(&self.drops))))
            }
        }

        let backing = vec![0u8; PAGE * 2];
        let base_va = (backing.as_ptr() as usize + PAGE - 1) & !(PAGE - 1);
        let base_va_u64 = base_va as u64;
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            let va = addr as u64;
            (base_va_u64..base_va_u64 + PAGE as u64)
                .contains(&va)
                .then_some(GuestVirtualAllocation {
                    allocation_base: base_va,
                    allocation_size: PAGE,
                    region_base: base_va,
                    region_size: PAGE,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
        });

        let host = Arc::new(ReplayTestHost::new());
        *host.import_align.lock().unwrap() = Some(PAGE as u64);
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let drops = Arc::new(AtomicUsize::new(0));
        let pinner = Arc::new(CountPinner {
            pins: AtomicUsize::new(0),
            drops: Arc::clone(&drops),
        });
        let pinner_dyn: Arc<dyn GuestMemoryPinner> = pinner.clone();

        // Windows-origin command list never auto-imports IB/VB/root descriptors.
        let win_cl = new_command_list(
            Arc::clone(&host_dyn),
            Arc::new(DescriptorRegistry::new()),
            Arc::clone(&buffer_addrs),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("windows cmdlist");
        let wvt = unsafe { &*win_cl.vtbl };
        let ib_view = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: base_va_u64,
            size_in_bytes: 12,
            format: DXGI_FORMAT_R16_UINT,
        };
        let vb_view = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: base_va_u64,
            size_in_bytes: 16,
            stride_in_bytes: 16,
        };
        unsafe {
            (wvt.ia_set_index_buffer)(win_cl.as_void_ptr(), &ib_view);
            (wvt.ia_set_vertex_buffers)(win_cl.as_void_ptr(), 0, 1, &vb_view);
        }
        assert!(
            win_cl
                .state
                .recording
                .lock()
                .unwrap()
                .index_buffer
                .is_none()
        );
        assert!(
            win_cl
                .state
                .recording
                .lock()
                .unwrap()
                .vertex_buffers
                .is_empty()
        );
        assert_eq!(pinner.pins.load(Ordering::Relaxed), 0);

        // Windows-origin UmaAutoImporter also refuses auto-import.
        let win_uma = UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(Arc::clone(&query)),
            Some(Arc::clone(&pinner_dyn)),
            false,
        );
        assert_eq!(
            win_uma.resolve_or_auto_import_buffer(base_va_u64, 16),
            Err("unmapped_va")
        );
        assert_eq!(pinner.pins.load(Ordering::Relaxed), 0);

        // Wait-idle failure leaks pins rather than unpinning potentially in-flight memory.
        let xbox_uma = UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(query),
            Some(pinner_dyn),
            true,
        );
        assert!(
            xbox_uma
                .resolve_or_auto_import_buffer(base_va_u64, 16)
                .is_ok()
        );
        assert_eq!(pinner.pins.load(Ordering::Relaxed), 1);
        host.fail_wait_idle.store(true, Ordering::Release);
        drop(xbox_uma);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        drop(backing);
    }

    #[test]
    fn xbox_cmdlist_uma_straddling_capped_window_and_span_enforcement() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT};

        const PAGE: usize = 4096;
        const CAP: u64 = 64 * 1024;
        const REGION_SIZE: usize = 256 * 1024;
        const PAGE_READWRITE: u32 = 0x04;

        struct NoopPin;
        impl GuestMemoryPin for NoopPin {}
        struct CountPinner(AtomicUsize);
        impl GuestMemoryPinner for CountPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Some(Box::new(NoopPin))
            }
        }

        let backing = vec![0u8; REGION_SIZE + CAP as usize];
        let base_va = (backing.as_ptr() as usize + CAP as usize - 1) & !(CAP as usize - 1);
        let base_va_u64 = base_va as u64;
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            let va = addr as u64;
            (base_va_u64..base_va_u64 + REGION_SIZE as u64)
                .contains(&va)
                .then_some(GuestVirtualAllocation {
                    allocation_base: base_va,
                    allocation_size: REGION_SIZE,
                    region_base: base_va,
                    region_size: REGION_SIZE,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
        });

        let host = Arc::new(ReplayTestHost::new());
        *host.import_align.lock().unwrap() = Some(PAGE as u64);
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let pinner = Arc::new(CountPinner(AtomicUsize::new(0)));
        let uma = Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host_dyn),
                Arc::clone(&buffer_addrs),
                Some(query.clone()),
                Some(pinner.clone()),
                true,
            )
            .with_max_window_for_test(CAP),
        );

        let descriptors = Arc::new(DescriptorRegistry::new());
        let cl = new_xbox_command_list_with_uma(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&uma)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist");

        let rs_id = host_dyn
            .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
                gantry_host_api::pipeline::RootParameter::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
            ]))
            .expect("rs");
        let rs = crate::root_sig::new_root_signature(
            Arc::clone(&host_dyn),
            rs_id,
            vec![RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            }],
            Vec::new(),
        );

        let cl_ptr = cl.as_void_ptr();
        let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

        // 1. First bind imports a capped 64 KiB window at the start of the 256 KiB region.
        let ib1 = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + 64,
            size_in_bytes: 32,
            format: DXGI_FORMAT_R16_UINT,
        };
        unsafe {
            (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
            (xvt.ia_set_index_buffer)(cl_ptr, &ib1);
        }
        assert_eq!(pinner.0.load(Ordering::Relaxed), 1);
        let first_ib = cl
            .state
            .recording
            .lock()
            .unwrap()
            .index_buffer
            .expect("ib1 bound");
        let first_desc = host_dyn.buffer_desc(first_ib.buffer).expect("desc1");
        assert_eq!(first_desc.size, CAP);
        let first_end = base_va_u64 + first_desc.size;

        // 2a. While the capped 64 KiB window is live, a straddling bind at `first_end - 32` would
        //     require an overlapping import [base, base + 68 KiB); `ActiveHostImportRegistry`
        //     rejects the overlapping reservation and `ensure_imported` fails closed instead of
        //     issuing a second overlapping `import_host_buffer`.
        let straddle_va = first_end - 32;
        let ib2 = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: straddle_va,
            size_in_bytes: 128,
            format: DXGI_FORMAT_R16_UINT,
        };
        let vb2 = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: straddle_va,
            size_in_bytes: 128,
            stride_in_bytes: 16,
        };
        assert!(
            uma.active_host_imports
                .try_reserve(base_va, CAP as usize)
                .is_none(),
            "live capped window must remain reserved in ActiveHostImportRegistry"
        );
        assert_eq!(
            uma.resolve_or_auto_import_buffer(straddle_va, 128),
            Err("span_exceeds_buffer")
        );
        unsafe {
            (xvt.ia_set_index_buffer)(cl_ptr, &ib2);
        }
        assert_eq!(
            pinner.0.load(Ordering::Relaxed),
            1,
            "overlapping straddle bind must not issue a second import_host_buffer"
        );
        assert_eq!(
            cl.state.recording.lock().unwrap().index_buffer,
            Some(first_ib)
        );

        // 2b. After releasing the first importer (freeing its reservation), a fresh importer
        //     binding at `straddle_va` imports the extended covering window and enforces bounds.
        drop(cl);
        drop(uma);
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let uma = Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host_dyn),
                Arc::clone(&buffer_addrs),
                Some(query.clone()),
                Some(pinner.clone()),
                true,
            )
            .with_max_window_for_test(CAP),
        );
        let cl = new_xbox_command_list_with_uma(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&uma)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist 2");
        let cl_ptr = cl.as_void_ptr();
        let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        unsafe {
            (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
            (xvt.ia_set_index_buffer)(cl_ptr, &ib2);
            (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb2);
            (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, straddle_va);
        }
        assert_eq!(
            pinner.0.load(Ordering::Relaxed),
            2,
            "fresh straddling bind must import a covering extended window"
        );
        let (ib2_bound, vb2_bound, root_bound) = {
            let rec = cl.state.recording.lock().unwrap();
            let ib = rec.index_buffer.expect("ib2 bound");
            let vb = rec.vertex_buffers[0].1[0];
            let root = *rec.graphics_root.descriptors.get(&0).expect("root0 bound");
            assert_eq!(rec.last_error, None);
            (ib, vb, root)
        };
        let ib2_desc = host_dyn.buffer_desc(ib2_bound.buffer).expect("ib2 desc");
        assert!(ib2_desc.size > CAP, "extended window must exceed cap");
        assert!(ib2_bound.offset + ib2_bound.size <= ib2_desc.size);
        let vb2_desc = host_dyn.buffer_desc(vb2_bound.buffer).expect("vb2 desc");
        assert!(vb2_bound.offset + vb2_bound.size <= vb2_desc.size);
        assert!(root_bound.1 >= 256, "root descriptor must expand past cap");

        // 3. Binding back at the start of the extended window still succeeds without re-importing.
        let pins_before_back = pinner.0.load(Ordering::Relaxed);
        unsafe {
            (xvt.ia_set_index_buffer)(cl_ptr, &ib1);
        }
        assert_eq!(pinner.0.load(Ordering::Relaxed), pins_before_back);
        let ib1_again = cl
            .state
            .recording
            .lock()
            .unwrap()
            .index_buffer
            .expect("ib1 rebound");
        assert_eq!(ib1_again.size, 32);

        // 4. Binding past the end of the committed guest region fails closed without importing.
        let pins_before_oob = pinner.0.load(Ordering::Relaxed);
        let oob_ib = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + REGION_SIZE as u64 - 32,
            size_in_bytes: 128,
            format: DXGI_FORMAT_R16_UINT,
        };
        let oob_vb = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + REGION_SIZE as u64 - 32,
            size_in_bytes: 128,
            stride_in_bytes: 16,
        };
        unsafe {
            (xvt.ia_set_index_buffer)(cl_ptr, &oob_ib);
            (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &oob_vb);
        }
        assert_eq!(pinner.0.load(Ordering::Relaxed), pins_before_oob);
        {
            let rec = cl.state.recording.lock().unwrap();
            assert_eq!(rec.index_buffer.expect("ib preserved"), ib1_again);
            assert_eq!(rec.vertex_buffers[0].1[0], vb2_bound);
        }

        // 5. Explicit small placed/committed buffer (64 bytes outside the UMA region):
        //    - IB/VB requesting 128 bytes fails closed (`span_exceeds_buffer`).
        //    - Root CBV at its base keeps its true 64-byte remaining size (never 256).
        let explicit_va = 0x0000_0500_0000_0000u64;
        let explicit_buf = host_dyn
            .create_buffer(&BufferDesc::new(
                64,
                BufferUsage {
                    vertex: true,
                    index: true,
                    constant: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("explicit 64B buffer");
        buffer_addrs.insert(explicit_va, 64, explicit_buf);
        let explicit_bda = host_dyn.buffer_address(explicit_buf).expect("explicit bda");
        let too_wide_ib = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: explicit_va,
            size_in_bytes: 128,
            format: DXGI_FORMAT_R16_UINT,
        };
        unsafe {
            (xvt.ia_set_index_buffer)(cl_ptr, &too_wide_ib);
            (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, explicit_va);
        }
        assert_eq!(pinner.0.load(Ordering::Relaxed), pins_before_oob);
        {
            let rec = cl.state.recording.lock().unwrap();
            assert_eq!(rec.index_buffer.expect("ib preserved"), ib1_again);
            assert_eq!(
                rec.graphics_root.descriptors.get(&0),
                Some(&(explicit_bda, 64))
            );
        }

        drop(cl);
        drop(uma);
        host_dyn.destroy_buffer(explicit_buf);
        drop(backing);
    }

    #[test]
    fn enhanced_barriers_lower_texture_buffer_global_dual_and_xbox_backing() {
        use crate::enhanced_barriers::{
            D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_UNION,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SUBRESOURCE_RANGE,
            D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
            D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER,
            D3D12_TEXTURE_BARRIER,
        };
        use crate::resource::{
            ResourceHandle, UploadTracker, XboxTextureGuestBacking, compute_xbox_texture_layout,
            new_resource, new_resource_with_dual_depth_uav, new_resource_with_xbox_texture_backing,
        };
        use crate::types::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
        };

        struct CaptureBarriersHost {
            inner: gantry_host_api::mock::MockHost,
            recorded: Mutex<Vec<Barrier>>,
        }
        impl HostGpu for CaptureBarriersHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &gantry_host_api::device::Features {
                self.inner.features()
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: BufferId) {
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: BufferId,
            ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(
                &self,
                desc: &gantry_host_api::resource::TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(
                &self,
                id: TextureId,
            ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                first: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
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
                self.recorded.lock().unwrap().extend_from_slice(barriers);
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
            fn set_viewports(&self, list: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, vps)
            }
            fn set_scissors(&self, list: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                list: CommandListId,
                p: GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(list, p)
            }
            fn bind_compute_pipeline(
                &self,
                list: CommandListId,
                p: ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(list, p)
            }
            fn set_root_constants(
                &self,
                list: CommandListId,
                constants: RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(list, constants)
            }
            fn set_root_descriptor(
                &self,
                list: CommandListId,
                descriptor: RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(list, descriptor)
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
            fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(initial)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(id)
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(id, value, timeout_ns)
            }
            fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.inner.wait_idle()
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(id);
            }
            fn swapchain_info(
                &self,
                id: gantry_host_api::SwapchainId,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(id)
            }
            fn resize_swapchain(
                &self,
                id: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(id, width, height)
            }
            fn acquire_next_image(
                &self,
                id: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(id, timeout_ns)
            }
            fn present(
                &self,
                id: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(id, image)
            }
        }

        let host_impl = Arc::new(CaptureBarriersHost {
            inner: gantry_host_api::mock::MockHost::new(),
            recorded: Mutex::new(Vec::new()),
        });
        let host: Arc<dyn HostGpu> = host_impl.clone();

        let tex_desc = gantry_host_api::resource::TextureDesc {
            dimension: gantry_host_api::resource::TextureDimension::D2,
            format: Format::R8G8B8A8Unorm,
            width: 8,
            height: 8,
            depth: 1,
            mip_levels: 2,
            array_layers: 2,
            sample_count: 1,
            usage: gantry_host_api::resource::TextureUsage {
                sampled: true,
                unordered_access: true,
                render_target: true,
                copy_source: true,
                copy_dest: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        };
        let tex_id = host.create_texture(&tex_desc).expect("tex");
        let buf_id = host
            .create_buffer(&BufferDesc::new(
                256,
                BufferUsage {
                    unordered_access: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let dummy_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(|_| None);
        let tex_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 8,
            height: 8,
            depth_or_array_size: 2,
            mip_levels: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let layout = compute_xbox_texture_layout(&tex_rd).expect("layout");
        let backing = Arc::new(XboxTextureGuestBacking::new(
            0,
            layout,
            dummy_query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            ResourceState::Common,
        ));
        let upload_tracker = UploadTracker::default();
        let tex_res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            tex_rd,
            D3D12_HEAP_PROPERTIES::default(),
            0,
            MemoryClass::Device,
            0,
            &upload_tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        let buf_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            ..tex_rd
        };
        let buf_res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Buffer(buf_id),
            buf_rd,
            D3D12_HEAP_PROPERTIES::default(),
            0,
            MemoryClass::Device,
            0,
            &upload_tracker,
        );

        // Dual depth+UAV texture with companion storage image.
        let depth_desc = gantry_host_api::resource::TextureDesc {
            format: Format::D32Float,
            array_layers: 1,
            mip_levels: 1,
            usage: gantry_host_api::resource::TextureUsage {
                depth_stencil: true,
                sampled: true,
                copy_source: true,
                copy_dest: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
            initial_state: ResourceState::DepthStencilWrite,
            ..tex_desc
        };
        let depth_id = host.create_texture(&depth_desc).expect("depth");
        let dual_state = Arc::new(DualDepthUavState::new(
            depth_id,
            DXGI_FORMAT_D32_FLOAT,
            Format::D32Float,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            8,
            8,
            1,
            1,
            ResourceState::DepthStencilWrite,
        ));
        let (storage_id, _) = dual_state
            .ensure_storage(host.as_ref(), Format::R32Float)
            .expect("companion storage");
        let depth_rd = D3D12_RESOURCE_DESC {
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_D32_FLOAT,
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..tex_rd
        };
        let depth_res = new_resource_with_dual_depth_uav(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id: depth_id,
                format: Format::D32Float,
            },
            depth_rd,
            D3D12_HEAP_PROPERTIES::default(),
            0,
            MemoryClass::Device,
            0,
            &upload_tracker,
            Arc::clone(&dual_state),
            Box::new(|| {}),
        );

        let cl = new_xbox_command_list(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            Arc::new(RwLock::new(HashMap::new())),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist");
        let cl_ptr = cl.as_void_ptr();

        // Invalid this and invalid group pointers return E_INVALIDARG without panicking.
        assert_eq!(
            unsafe { xbox_cmdlist_ext_slot_146(std::ptr::null_mut(), 1, 0, 0) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, 1, 0, 0) },
            E_INVALIDARG
        );
        assert_eq!(unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, 0, 0, 0) }, S_OK);

        let globals = [D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        }];
        let textures = [
            // UNDEFINED -> RenderTarget on explicit clamped window (mip 1..2, layer 1..2 -> idx 3).
            D3D12_TEXTURE_BARRIER {
                sync_before: D3D12_BARRIER_SYNC_ALL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: 0,
                access_after: 0,
                layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED,
                layout_after: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                p_resource: tex_res.as_void_ptr(),
                subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: 1,
                    num_mip_levels: 99,
                    first_array_slice: 1,
                    num_array_slices: 99,
                    first_plane: 0,
                    num_planes: 1,
                },
                flags: 0,
            },
            // No-op SHADER_RESOURCE -> SHADER_RESOURCE must be skipped.
            D3D12_TEXTURE_BARRIER {
                sync_before: D3D12_BARRIER_SYNC_ALL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: 0,
                access_after: 0,
                layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                p_resource: tex_res.as_void_ptr(),
                subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                flags: 0,
            },
            // UAV -> UAV barrier on all subresources must be emitted.
            D3D12_TEXTURE_BARRIER {
                sync_before: D3D12_BARRIER_SYNC_ALL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                p_resource: tex_res.as_void_ptr(),
                subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                flags: 0,
            },
        ];
        let buffers = [
            D3D12_BUFFER_BARRIER {
                sync_before: D3D12_BARRIER_SYNC_ALL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                p_resource: buf_res.as_void_ptr(),
                offset: 0,
                size: 256,
            },
            D3D12_BUFFER_BARRIER {
                sync_before: D3D12_BARRIER_SYNC_ALL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                p_resource: buf_res.as_void_ptr(),
                offset: 0,
                size: 256,
            },
        ];
        let groups = [
            D3D12_BARRIER_GROUP {
                ty: D3D12_BARRIER_TYPE_GLOBAL,
                num_barriers: globals.len() as u32,
                u: D3D12_BARRIER_GROUP_UNION {
                    p_global_barriers: globals.as_ptr(),
                },
            },
            D3D12_BARRIER_GROUP {
                ty: D3D12_BARRIER_TYPE_TEXTURE,
                num_barriers: textures.len() as u32,
                u: D3D12_BARRIER_GROUP_UNION {
                    p_texture_barriers: textures.as_ptr(),
                },
            },
            D3D12_BARRIER_GROUP {
                ty: D3D12_BARRIER_TYPE_BUFFER,
                num_barriers: buffers.len() as u32,
                u: D3D12_BARRIER_GROUP_UNION {
                    p_buffer_barriers: buffers.as_ptr(),
                },
            },
        ];

        assert_eq!(
            unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, groups.len(), groups.as_ptr() as usize, 0) },
            S_OK
        );

        let recorded = host_impl.recorded.lock().unwrap().clone();
        assert_eq!(recorded.len(), 4);
        assert_eq!(recorded[0].before, ResourceState::Undefined);
        assert_eq!(recorded[0].after, ResourceState::RenderTarget);
        assert_eq!(
            recorded[0].target,
            gantry_host_api::command::BarrierTarget::Texture {
                texture: tex_id,
                subresource: SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: 1,
                    mip_count: 1,
                    base_layer: 1,
                    layer_count: 1,
                },
            }
        );
        assert_eq!(recorded[1].before, ResourceState::UnorderedAccess);
        assert_eq!(recorded[1].after, ResourceState::UnorderedAccess);
        assert_eq!(
            recorded[2],
            Barrier::buffer(
                buf_id,
                ResourceState::CopyDest,
                ResourceState::ShaderResource
            )
        );
        assert_eq!(
            recorded[3],
            Barrier::buffer(
                buf_id,
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess
            )
        );

        // XboxTextureGuestBacking transition is queued on Recording and applied only on submit.
        {
            let rec = cl.state.recording.lock().unwrap();
            assert_eq!(rec.pending_xbox_texture_transitions.len(), 1);
            assert_eq!(rec.pending_xbox_texture_transitions[0].1, Some(3));
            assert_eq!(
                rec.pending_xbox_texture_transitions[0].2,
                ResourceState::RenderTarget
            );
        }
        cl.state.apply_xbox_texture_state_transitions();

        // Dual depth+UAV companion sync via Enhanced Barriers.
        host_impl.recorded.lock().unwrap().clear();
        let dual_barriers = [
            D3D12_TEXTURE_BARRIER {
                sync_before: D3D12_BARRIER_SYNC_ALL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: 0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                p_resource: depth_res.as_void_ptr(),
                subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                flags: 0,
            },
            D3D12_TEXTURE_BARRIER {
                sync_before: D3D12_BARRIER_SYNC_ALL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                p_resource: depth_res.as_void_ptr(),
                subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                flags: 0,
            },
        ];
        let dual_group = [D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_TEXTURE,
            num_barriers: dual_barriers.len() as u32,
            u: D3D12_BARRIER_GROUP_UNION {
                p_texture_barriers: dual_barriers.as_ptr(),
            },
        }];
        assert_eq!(
            unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, 1, dual_group.as_ptr() as usize, 0) },
            S_OK
        );
        let dual_recorded = host_impl.recorded.lock().unwrap().clone();
        assert!(dual_recorded.iter().any(|b| matches!(
            b.target,
            gantry_host_api::command::BarrierTarget::Texture { texture, .. } if texture == storage_id
        )));

        // Reset clears recorded bottom-of-pipe writes.
        let mut slot = 0u32;
        let slot_addr = (&mut slot as *mut u32) as usize;
        assert_eq!(
            unsafe { xbox_cmdlist_ext_slot_71(cl_ptr, slot_addr, 0xCAFE_BABE, 0) },
            S_OK
        );
        assert_eq!(cl.state.snapshot_pending_bop_writes().len(), 1);
        assert_eq!(
            unsafe { cmd_reset(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
            S_OK
        );
        assert!(cl.state.snapshot_pending_bop_writes().is_empty());

        drop(cl);
        drop(depth_res);
        drop(buf_res);
        drop(tex_res);
    }

    #[test]
    fn uma_auto_importer_clamps_windows_and_isolates_slab_ownership() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::resource::ActiveHostImportRegistry;
        use std::alloc::{Layout, alloc_zeroed, dealloc};

        const ALIGN: usize = 4096;
        const REGION_SIZE: usize = ALIGN * 8;
        const PAGE_READWRITE: u32 = 0x04;

        struct NoopPin;
        impl GuestMemoryPin for NoopPin {}
        struct OkPinner;
        impl GuestMemoryPinner for OkPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                Some(Box::new(NoopPin))
            }
        }

        let layout = Layout::from_size_align(REGION_SIZE, ALIGN).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        assert!(!raw.is_null());
        let base = raw as usize;
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            (addr >= base && addr < base + REGION_SIZE).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: REGION_SIZE,
                region_base: base,
                region_size: REGION_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
            })
        });
        let host_impl = Arc::new(ReplayTestHost::new());
        *host_impl.import_align.lock().unwrap() = Some(ALIGN as u64);
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let active_imports = Arc::new(ActiveHostImportRegistry::default());
        let uma = UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Some(query),
            Some(Arc::new(OkPinner)),
            true,
        )
        .with_active_host_imports(Arc::clone(&active_imports))
        .with_max_window_for_test(REGION_SIZE as u64);

        // Hold lower [base, base + 4096) and upper [base + 24576, base + 32768) reservations.
        let _lower = active_imports.try_reserve(base, ALIGN).expect("lower");
        let _upper = active_imports
            .try_reserve(base + ALIGN * 6, ALIGN * 2)
            .expect("upper");

        // An auto-import inside the middle gap clamps to [base + 4096, base + 24576) with no
        // import_overlap error.
        let (slab_id, off, rem) = uma
            .resolve_or_auto_import_buffer((base + ALIGN + 0x200) as u64, 128)
            .expect("clamped auto import");
        assert_eq!(off, 0x200);
        assert_eq!(rem, (ALIGN * 5 - 0x200) as u64);
        assert_eq!(
            *host_impl.imported_ptrs.lock().unwrap(),
            vec![(base + ALIGN, (ALIGN * 5) as u64)]
        );

        // Oversized request (> max_window) returns None so caller falls back to standalone import.
        assert!(
            uma.resolve_or_import_slab((base + ALIGN) as u64, REGION_SIZE as u64 + 1)
                .is_none()
        );

        // Register an unrelated standalone buffer in buffer_addrs inside the lower reservation.
        let foreign_buf = host
            .create_buffer(&BufferDesc::new(
                ALIGN as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("foreign");
        buffer_addrs.insert(base as u64, ALIGN as u64, foreign_buf);

        // `resolve_or_import_slab` must NEVER alias `foreign_buf` (not owned by `uma`), and
        // cannot reserve [base, base + ALIGN) because `_lower` owns it -> returns None.
        assert!(uma.resolve_or_import_slab(base as u64, 256).is_none());
        // Inside the owned slab it succeeds with exact offset.
        assert_eq!(
            uma.resolve_or_import_slab((base + ALIGN + 0x980) as u64, 208),
            Some((slab_id, 0x980))
        );

        host.destroy_buffer(foreign_buf);
        drop(uma);
        unsafe { dealloc(raw, layout) };
    }

    #[test]
    fn copy_buffer_and_copy_resource_honor_host_buffer_offset() {
        use crate::resource::new_resource_with_aliased_host_import;
        use crate::types::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
            D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
            DXGI_SAMPLE_DESC,
        };

        let host_impl = Arc::new(ReplayTestHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let slab_id = host
            .create_buffer(
                &BufferDesc::new(
                    4096,
                    BufferUsage {
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("slab");
        let tracker = crate::resource::UploadTracker::default();
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let make_desc = |width: u64| D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let src = new_resource_with_aliased_host_import(
            Arc::clone(&host),
            ResourceHandle::Buffer(slab_id),
            0x100,
            make_desc(256),
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            0x5000_0100,
            &tracker,
            0x5000_0100,
            Arc::clone(&owner),
        );
        let dst = new_resource_with_aliased_host_import(
            Arc::clone(&host),
            ResourceHandle::Buffer(slab_id),
            0x500,
            make_desc(128),
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            0x5000_0500,
            &tracker,
            0x5000_0500,
            Arc::clone(&owner),
        );
        let cl = new_command_list(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::default()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cmdlist");
        let cl_ptr = cl.as_void_ptr();
        unsafe {
            cmd_copy_buffer_region(cl_ptr, dst.as_void_ptr(), 16, src.as_void_ptr(), 32, 64);
            cmd_copy_resource(cl_ptr, dst.as_void_ptr(), src.as_void_ptr());
        }
        let recorded = host_impl.captured_buffer_copies.lock().unwrap().clone();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].src.buffer, slab_id);
        assert_eq!(recorded[0].src.offset, 0x100 + 32);
        assert_eq!(recorded[0].src.size, 64);
        assert_eq!(recorded[0].dst_buffer, slab_id);
        assert_eq!(recorded[0].dst_offset, 0x500 + 16);
        assert_eq!(recorded[1].src.offset, 0x100);
        assert_eq!(recorded[1].src.size, 128);
        assert_eq!(recorded[1].dst_offset, 0x500);

        drop(cl);
        drop(src);
        drop(dst);
        host.destroy_buffer(slab_id);
    }

    #[test]
    fn om_stencil_ref_and_blend_factor_persist_across_segments_reset_and_clear_state() {
        let host = Arc::new(ReplayTestHost::new().with_dynamic_om_features());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let cl = new_command_list(
            Arc::clone(&host_dyn),
            Arc::new(DescriptorRegistry::default()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            std::ptr::null_mut(),
        )
        .expect("compute cmdlist");
        let cl_ptr = cl.as_void_ptr();
        let factor = [0.25f32, 0.5, 0.75, 1.0];

        // Setting OM dynamic state while on a Compute segment must persist in Recording
        // even though no Graphics segment is active yet.
        unsafe {
            cmd_om_set_blend_factor(cl_ptr, &factor);
            cmd_om_set_stencil_ref(cl_ptr, 0x33);
        }
        {
            let mut rec = cl.state.recording.lock().unwrap();
            assert_eq!(rec.blend_factor, Some(factor));
            assert_eq!(rec.stencil_ref, Some(0x33));
            // Switching Compute -> Graphics replays both stored values onto the new segment.
            let gfx_cmd = rec
                .ensure_segment_kind(&*host_dyn, CommandListKind::Graphics)
                .expect("graphics segment");
            let ops = host
                .ops
                .lock()
                .unwrap()
                .get(&gfx_cmd)
                .cloned()
                .unwrap_or_default();
            assert!(
                ops.contains(&"set_blend_factor"),
                "expected set_blend_factor replay on graphics segment, got {ops:?}"
            );
            assert!(
                ops.contains(&"set_stencil_reference"),
                "expected set_stencil_reference replay on graphics segment, got {ops:?}"
            );
            // Opening a render pass on the same Graphics segment also replays dynamic OM state.
            let tex = host_dyn
                .create_texture(
                    &gantry_host_api::resource::TextureDesc::texture_2d(
                        4,
                        4,
                        Format::R8G8B8A8Unorm,
                        gantry_host_api::resource::TextureUsage {
                            render_target: true,
                            ..Default::default()
                        },
                    )
                    .starting_in(ResourceState::RenderTarget),
                )
                .expect("rt");
            let rtv = host_dyn
                .create_texture_view(&gantry_host_api::resource::TextureViewDesc {
                    texture: tex,
                    dimension: gantry_host_api::resource::TextureViewDimension::D2,
                    format: Format::R8G8B8A8Unorm,
                    aspect: TextureAspect::Color,
                    base_mip: 0,
                    mip_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                })
                .expect("rtv");
            rec.bound_rtvs.push(rtv);
            let before_pass_ops = host.ops.lock().unwrap().get(&gfx_cmd).map_or(0, Vec::len);
            let pass_cmd = rec.ensure_pass_open(&*host_dyn).expect("render pass open");
            assert_eq!(pass_cmd, gfx_cmd);
            let pass_ops = host
                .ops
                .lock()
                .unwrap()
                .get(&gfx_cmd)
                .map(|v| v[before_pass_ops..].to_vec())
                .unwrap_or_default();
            assert!(
                pass_ops.contains(&"set_blend_factor"),
                "expected set_blend_factor replay in ensure_pass_open, got {pass_ops:?}"
            );
            assert!(
                pass_ops.contains(&"set_stencil_reference"),
                "expected set_stencil_reference replay in ensure_pass_open, got {pass_ops:?}"
            );
        }

        // ClearState clears both persisted dynamic OM values so a subsequent Graphics segment
        // does not replay stale values.
        unsafe {
            cmd_clear_state(cl_ptr, std::ptr::null_mut());
        }
        {
            let mut rec = cl.state.recording.lock().unwrap();
            assert_eq!(rec.blend_factor, None);
            assert_eq!(rec.stencil_ref, None);
            let _ = rec.ensure_segment_kind(&*host_dyn, CommandListKind::Compute);
            let gfx_cmd2 = rec
                .ensure_segment_kind(&*host_dyn, CommandListKind::Graphics)
                .expect("graphics segment 2");
            let ops2 = host
                .ops
                .lock()
                .unwrap()
                .get(&gfx_cmd2)
                .cloned()
                .unwrap_or_default();
            assert!(!ops2.contains(&"set_blend_factor"));
            assert!(!ops2.contains(&"set_stencil_reference"));
        }

        // Re-set then Reset clears both persisted dynamic OM values as well.
        unsafe {
            cmd_om_set_blend_factor(cl_ptr, &factor);
            cmd_om_set_stencil_ref(cl_ptr, 0x77);
            assert_eq!(
                cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()),
                S_OK
            );
        }
        {
            let rec = cl.state.recording.lock().unwrap();
            assert_eq!(rec.blend_factor, None);
            assert_eq!(rec.stencil_ref, None);
        }
    }

    #[test]
    fn uma_auto_import_halves_failed_slab_and_clamps_to_host_max_buffer_bytes() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use gantry_host_api::device::Features;

        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;
        const REGION_SIZE: usize = 1024 * 1024;
        const MAX_IMPORT_BYTES: u64 = 256 * KIB;
        const PAGE_READWRITE: u32 = 0x04;

        struct NoopPin;
        impl GuestMemoryPin for NoopPin {}
        struct CountPinner {
            pins: AtomicUsize,
            last_size: AtomicUsize,
        }
        impl GuestMemoryPinner for CountPinner {
            fn pin_readable(&self, _addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pins.fetch_add(1, Ordering::Relaxed);
                self.last_size.store(size, Ordering::Relaxed);
                Some(Box::new(NoopPin))
            }
        }

        struct CappedImportHost {
            inner: gantry_host_api::mock::MockHost,
            import_limit: u64,
            attempted_sizes: Mutex<Vec<u64>>,
        }
        impl HostGpu for CappedImportHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &Features {
                self.inner.features()
            }
            fn host_memory_import_alignment(&self) -> Option<u64> {
                Some(64 * KIB)
            }
            unsafe fn import_host_buffer(
                &self,
                desc: &BufferDesc,
                _host_ptr: usize,
            ) -> GpuResult<BufferId> {
                self.attempted_sizes.lock().unwrap().push(desc.size);
                if desc.size > self.import_limit {
                    return Err(GpuError::OutOfMemory);
                }
                self.inner.create_buffer(desc)
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: BufferId) {
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: BufferId,
            ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(
                &self,
                desc: &gantry_host_api::resource::TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(
                &self,
                id: TextureId,
            ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                first: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, id: CommandListId) {
                self.inner.destroy_command_list(id);
            }
            fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.begin_command_list(id)
            }
            fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_command_list(id)
            }
            fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.reset_command_list(id)
            }
            fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(id, barriers)
            }
            fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
                self.inner.copy_buffer(id, copy)
            }
            fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
                self.inner.copy_texture(id, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer_to_texture(id, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture_to_buffer(id, copy)
            }
            fn clear_render_target(
                &self,
                id: CommandListId,
                view: TextureViewId,
                color: [f32; 4],
            ) -> GpuResult<()> {
                self.inner.clear_render_target(id, view, color)
            }
            fn clear_depth_stencil(
                &self,
                id: CommandListId,
                view: TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> GpuResult<()> {
                self.inner.clear_depth_stencil(id, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                id: CommandListId,
                desc: &RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(id, desc)
            }
            fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(id)
            }
            fn set_viewports(&self, id: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(id, vps)
            }
            fn set_scissors(&self, id: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(id, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                id: CommandListId,
                pipe: GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(id, pipe)
            }
            fn bind_compute_pipeline(
                &self,
                id: CommandListId,
                pipe: ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(id, pipe)
            }
            fn set_root_constants(
                &self,
                id: CommandListId,
                constants: RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(id, constants)
            }
            fn set_root_descriptor(
                &self,
                id: CommandListId,
                descriptor: RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(id, descriptor)
            }
            fn set_descriptor_table(
                &self,
                id: CommandListId,
                table: DescriptorTable<'_>,
            ) -> GpuResult<()> {
                self.inner.set_descriptor_table(id, table)
            }
            fn set_vertex_buffers(
                &self,
                id: CommandListId,
                slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(id, slot, views)
            }
            fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
                self.inner.set_index_buffer(id, view)
            }
            fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
                self.inner.draw(id, args)
            }
            fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
                self.inner.draw_indexed(id, args)
            }
            fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
                self.inner.dispatch(id, args)
            }
            fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(value)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(id)
            }
            fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(id, value, timeout_ns)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.inner.wait_idle()
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(swapchain);
            }
            fn swapchain_info(
                &self,
                swapchain: gantry_host_api::SwapchainId,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(swapchain)
            }
            fn acquire_next_image(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(swapchain, timeout_ns)
            }
            fn present(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(swapchain, image)
            }
            fn resize_swapchain(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(swapchain, width, height)
            }
        }

        assert_eq!(
            effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 8 * 1024 * MIB, 64 * KIB),
            MAX_UMA_AUTO_IMPORT_WINDOW
        );
        assert_eq!(
            effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 2 * 1024 * MIB, 64 * KIB),
            2 * 1024 * MIB
        );
        assert_eq!(
            effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 128 * MIB + 123, 64 * KIB),
            128 * MIB
        );
        assert_eq!(
            effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 0, 64 * KIB),
            MAX_UMA_AUTO_IMPORT_WINDOW
        );
        assert_eq!(
            effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 32 * KIB, 64 * KIB),
            0
        );

        let backing = vec![0u8; REGION_SIZE + 64 * 1024];
        let base_va = (backing.as_ptr() as usize + 65535) & !65535;
        let base_va_u64 = base_va as u64;
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            let va = addr as u64;
            (base_va_u64..base_va_u64 + REGION_SIZE as u64)
                .contains(&va)
                .then_some(GuestVirtualAllocation {
                    allocation_base: base_va,
                    allocation_size: REGION_SIZE,
                    region_base: base_va,
                    region_size: REGION_SIZE,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
        });

        let host = Arc::new(CappedImportHost {
            inner: gantry_host_api::mock::MockHost::new(),
            import_limit: MAX_IMPORT_BYTES,
            attempted_sizes: Mutex::new(Vec::new()),
        });
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let pinner = Arc::new(CountPinner {
            pins: AtomicUsize::new(0),
            last_size: AtomicUsize::new(0),
        });
        let uma = Arc::new(UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(query),
            Some(pinner.clone()),
            true,
        ));
        assert_eq!(
            uma.max_window,
            effective_uma_max_window(
                MAX_UMA_AUTO_IMPORT_WINDOW,
                host_dyn.features().max_buffer_bytes,
                64 * KIB
            )
        );

        let target_va = base_va_u64 + 512 * KIB + 128;
        let (buf_id, off, rem) = uma
            .resolve_or_auto_import_buffer(target_va, 1024)
            .expect("halving fallback should succeed at 256 KiB");
        assert_eq!(
            *host.attempted_sizes.lock().unwrap(),
            vec![1024 * KIB, 512 * KIB, 256 * KIB]
        );
        assert_eq!(pinner.pins.load(Ordering::Relaxed), 3);
        assert_eq!(pinner.last_size.load(Ordering::Relaxed), 256 * KIB as usize);
        assert!(rem >= 1024);
        assert_eq!(host_dyn.buffer_desc(buf_id).unwrap().size, 256 * KIB);
        assert_eq!(off % 128, 0);
    }

    #[test]
    fn texture_state_transitions_commit_only_after_submit_and_clear_on_reset() {
        use crate::resource::{UploadTracker, new_resource};
        use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;

        let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
        let tex_desc = gantry_host_api::resource::TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                copy_source: true,
                sampled: true,
                ..Default::default()
            },
        )
        .with_mips(2)
        .starting_in(ResourceState::RenderTarget);
        let tex_id = host.create_texture(&tex_desc).expect("texture");
        let tracker = UploadTracker::default();
        let res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 2,
                format: 28,
                flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            },
            crate::types::D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
            crate::types::D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            &tracker,
        );
        res.state
            .inner
            .set_tracked_texture_state(ResourceState::RenderTarget);

        let cl = new_xbox_command_list_with_uma(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::default()),
            Arc::new(BufferAddressRegistry::default()),
            Arc::new(RwLock::new(HashMap::new())),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist");
        let cl_ptr = cl.as_void_ptr();

        // 1. Subresource-1-only barrier must NOT update subresource-0 tracked state.
        let sub1_barrier = D3D12_RESOURCE_BARRIER {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            u: crate::types::D3D12_RESOURCE_BARRIER_UNION {
                transition: crate::types::D3D12_RESOURCE_TRANSITION_BARRIER {
                    resource: res.as_void_ptr(),
                    subresource: 1,
                    state_before: 0x4,  // RENDER_TARGET
                    state_after: 0x800, // COPY_SOURCE
                },
            },
        };
        unsafe {
            cmd_resource_barrier(cl_ptr, 1, &sub1_barrier);
        }
        cl.state.apply_texture_state_transitions();
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::RenderTarget
        );

        // 2. Whole-resource legacy ResourceBarrier records pending transition without mutating
        //    live state until commit; Reset drops it cleanly.
        let whole_barrier = D3D12_RESOURCE_BARRIER {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            u: crate::types::D3D12_RESOURCE_BARRIER_UNION {
                transition: crate::types::D3D12_RESOURCE_TRANSITION_BARRIER {
                    resource: res.as_void_ptr(),
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: 0x4,  // RENDER_TARGET
                    state_after: 0x800, // COPY_SOURCE
                },
            },
        };
        unsafe {
            cmd_resource_barrier(cl_ptr, 1, &whole_barrier);
        }
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::RenderTarget
        );
        unsafe {
            assert_eq!(
                cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()),
                S_OK
            );
        }
        cl.state.apply_texture_state_transitions();
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::RenderTarget
        );

        // 3. Re-record and commit via apply_texture_state_transitions (simulating submit Ok).
        unsafe {
            cmd_resource_barrier(cl_ptr, 1, &whole_barrier);
        }
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::RenderTarget
        );
        cl.state.apply_texture_state_transitions();
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::CopySource
        );

        // 4. Enhanced Barrier (slot 146) transitions CopySource -> PixelShaderResource on commit.
        let tb = crate::enhanced_barriers::D3D12_TEXTURE_BARRIER {
            sync_before: 0,
            sync_after: 0,
            access_before: 0,
            access_after: 0,
            layout_before: crate::enhanced_barriers::D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            layout_after: crate::enhanced_barriers::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            p_resource: res.as_void_ptr(),
            subresources: crate::enhanced_barriers::D3D12_BARRIER_SUBRESOURCE_RANGE {
                index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                num_mip_levels: 0,
                first_array_slice: 0,
                num_array_slices: 0,
                first_plane: 0,
                num_planes: 0,
            },
            flags: 0,
        };
        let group = crate::enhanced_barriers::D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_TEXTURE,
            num_barriers: 1,
            u: crate::enhanced_barriers::D3D12_BARRIER_GROUP_UNION {
                p_texture_barriers: &tb,
            },
        };
        unsafe {
            assert_eq!(
                xbox_cmdlist_ext_slot_146(cl_ptr, 1, (&group as *const _) as usize, 0),
                S_OK
            );
        }
        // Uncommitted enhanced barrier must NOT mutate live state.
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::CopySource
        );
        cl.state.apply_texture_state_transitions();
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::ShaderResource
        );
    }

    #[test]
    fn uma_contiguous_committed_readable_span_coalesces_adjacent_runs() {
        use crate::exports::GuestVirtualAllocation;

        const KIB: u64 = 1024;
        const BASE: u64 = 0x0000_0500_0000_0000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_NOACCESS: u32 = 0x01;

        let make_run = |start: u64, size: u64, committed: bool, protection: u32| {
            (start, size, committed, protection)
        };
        let runs = vec![
            make_run(BASE, 64 * KIB, false, PAGE_READWRITE), // uncommitted guard
            make_run(BASE + 64 * KIB, 64 * KIB, true, PAGE_READWRITE), // run 1 (before)
            make_run(BASE + 128 * KIB, 64 * KIB, true, PAGE_READWRITE), // run 2 (initial)
            make_run(BASE + 192 * KIB, 64 * KIB, true, PAGE_READWRITE), // run 3 (after)
            make_run(BASE + 256 * KIB, 64 * KIB, true, PAGE_NOACCESS), // unreadable stop
            // Disjoint run past a gap.
            make_run(BASE + 512 * KIB, 64 * KIB, true, PAGE_READWRITE),
        ];
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            let va = addr as u64;
            runs.iter()
                .find(|&&(start, size, _, _)| va >= start && va < start + size)
                .map(
                    |&(start, size, committed, protection)| GuestVirtualAllocation {
                        allocation_base: BASE as usize,
                        allocation_size: (576 * KIB) as usize,
                        region_base: start as usize,
                        region_size: size as usize,
                        committed,
                        protection,
                    },
                )
        });

        // Coalesces run 1 + run 2 + run 3, stops at uncommitted head and unreadable tail.
        assert_eq!(
            contiguous_committed_readable_span(&query, BASE + 128 * KIB + 16, 4 * KIB, 1024 * KIB),
            Ok((BASE + 64 * KIB, 192 * KIB))
        );
        // Respects max_window once [va .. va + min_span) is covered (run 2 + run 3 = 128 KiB).
        assert_eq!(
            contiguous_committed_readable_span(&query, BASE + 128 * KIB, 4 * KIB, 128 * KIB),
            Ok((BASE + 128 * KIB, 128 * KIB))
        );
        // When min_span straddles forward past max_window, forward walk still includes the next
        // contiguous run so valid straddling spans aren't falsely rejected.
        assert_eq!(
            contiguous_committed_readable_span(
                &query,
                BASE + 128 * KIB + 48 * KIB,
                32 * KIB,
                64 * KIB
            ),
            Ok((BASE + 128 * KIB, 128 * KIB))
        );
        // Rejects zero, unmapped, uncommitted, and unreadable initial runs.
        assert_eq!(
            contiguous_committed_readable_span(&query, 0, 16, 64 * KIB),
            Err("zero_va")
        );
        assert_eq!(
            contiguous_committed_readable_span(&query, BASE + 400 * KIB, 16, 64 * KIB),
            Err("unmapped_va")
        );
        assert_eq!(
            contiguous_committed_readable_span(&query, BASE + 16, 16, 64 * KIB),
            Err("uncommitted")
        );
        assert_eq!(
            contiguous_committed_readable_span(&query, BASE + 256 * KIB + 16, 16, 64 * KIB),
            Err("unreadable")
        );
    }

    #[test]
    fn uma_auto_importer_coalesces_multi_run_arena_for_buffer_and_slab() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

        const KIB: usize = 1024;
        const RUN_SIZE: usize = 64 * KIB;
        const ARENA_SIZE: usize = 3 * RUN_SIZE;
        const PAGE_READWRITE: u32 = 0x04;

        struct NoopPin;
        impl GuestMemoryPin for NoopPin {}
        struct NoopPinner;
        impl GuestMemoryPinner for NoopPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                Some(Box::new(NoopPin))
            }
        }

        let backing = vec![0u8; ARENA_SIZE + RUN_SIZE];
        let base_va = (backing.as_ptr() as usize + (RUN_SIZE - 1)) & !(RUN_SIZE - 1);
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            if addr < base_va || addr >= base_va + ARENA_SIZE {
                return None;
            }
            let run_idx = (addr - base_va) / RUN_SIZE;
            Some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: ARENA_SIZE,
                region_base: base_va + run_idx * RUN_SIZE,
                region_size: RUN_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
            })
        });

        let host_impl = Arc::new(ReplayTestHost::new());
        *host_impl.import_align.lock().unwrap() = Some(RUN_SIZE as u64);
        let host: Arc<dyn HostGpu> = host_impl;
        // 1. resolve_or_auto_import_buffer discovers all 3 contiguous 64 KiB runs as one slab.
        let reg1 = Arc::new(BufferAddressRegistry::default());
        let uma1 = UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&reg1),
            Some(Arc::clone(&query)),
            Some(Arc::new(NoopPinner)),
            true,
        );
        let (buf1, off1, rem1) = uma1
            .resolve_or_auto_import_buffer((base_va + RUN_SIZE - 256) as u64, 1024)
            .expect("multi-run buffer import");
        assert_eq!(off1, (RUN_SIZE - 256) as u64);
        assert_eq!(rem1, (ARENA_SIZE - (RUN_SIZE - 256)) as u64);
        assert_eq!(host.buffer_desc(buf1).unwrap().size, ARENA_SIZE as u64);

        // 2. resolve_or_import_slab also discovers all 3 contiguous runs as one slab.
        let reg2 = Arc::new(BufferAddressRegistry::default());
        let uma2 = UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&reg2),
            Some(query),
            Some(Arc::new(NoopPinner)),
            true,
        );
        let (buf2, off2) = uma2
            .resolve_or_import_slab((base_va + RUN_SIZE - 256) as u64, 1024)
            .expect("multi-run slab import");
        assert_eq!(off2, (RUN_SIZE - 256) as u64);
        assert_eq!(host.buffer_desc(buf2).unwrap().size, ARENA_SIZE as u64);
    }

    #[test]
    fn uma_import_overlap_fallback_creates_coherent_guest_va_sync_buffer_and_drops_safely() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::resource::{ActiveHostImportRegistry, UploadTracker};
        use gantry_host_api::device::Features;

        const KIB: usize = 1024;
        const PAGE: usize = 4 * KIB;
        const ALIGN: usize = 64 * KIB;
        const ARENA_SIZE: usize = 4 * ALIGN;
        const PAGE_READWRITE: u32 = 0x04;

        struct TrackingPin {
            dropped: Arc<AtomicUsize>,
        }
        impl Drop for TrackingPin {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        impl GuestMemoryPin for TrackingPin {}

        struct TrackingPinner {
            pinned: AtomicUsize,
            dropped: Arc<AtomicUsize>,
        }
        impl GuestMemoryPinner for TrackingPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pinned.fetch_add(1, Ordering::Relaxed);
                Some(Box::new(TrackingPin {
                    dropped: Arc::clone(&self.dropped),
                }))
            }
        }

        struct FallbackTestHost {
            inner: gantry_host_api::mock::MockHost,
            features: Features,
            created_buffers: AtomicUsize,
            destroyed_buffers: Arc<AtomicUsize>,
            fail_wait_idle: AtomicBool,
        }
        impl HostGpu for FallbackTestHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &Features {
                &self.features
            }
            fn host_memory_import_alignment(&self) -> Option<u64> {
                Some(ALIGN as u64)
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.created_buffers.fetch_add(1, Ordering::Relaxed);
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: BufferId) {
                self.destroyed_buffers.fetch_add(1, Ordering::Relaxed);
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: BufferId,
            ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(
                &self,
                desc: &gantry_host_api::resource::TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(
                &self,
                id: TextureId,
            ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                first: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, id: CommandListId) {
                self.inner.destroy_command_list(id);
            }
            fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.begin_command_list(id)
            }
            fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_command_list(id)
            }
            fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.reset_command_list(id)
            }
            fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(id, barriers)
            }
            fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
                self.inner.copy_buffer(id, copy)
            }
            fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
                self.inner.copy_texture(id, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer_to_texture(id, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture_to_buffer(id, copy)
            }
            fn clear_render_target(
                &self,
                id: CommandListId,
                view: TextureViewId,
                color: [f32; 4],
            ) -> GpuResult<()> {
                self.inner.clear_render_target(id, view, color)
            }
            fn clear_depth_stencil(
                &self,
                id: CommandListId,
                view: TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> GpuResult<()> {
                self.inner.clear_depth_stencil(id, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                id: CommandListId,
                desc: &RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(id, desc)
            }
            fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(id)
            }
            fn set_viewports(&self, id: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(id, vps)
            }
            fn set_scissors(&self, id: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(id, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                id: CommandListId,
                pipe: GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(id, pipe)
            }
            fn bind_compute_pipeline(
                &self,
                id: CommandListId,
                pipe: ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(id, pipe)
            }
            fn set_root_constants(
                &self,
                id: CommandListId,
                constants: RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(id, constants)
            }
            fn set_root_descriptor(
                &self,
                id: CommandListId,
                descriptor: RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(id, descriptor)
            }
            fn set_descriptor_table(
                &self,
                id: CommandListId,
                table: DescriptorTable<'_>,
            ) -> GpuResult<()> {
                self.inner.set_descriptor_table(id, table)
            }
            fn set_vertex_buffers(
                &self,
                id: CommandListId,
                slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(id, slot, views)
            }
            fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
                self.inner.set_index_buffer(id, view)
            }
            fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
                self.inner.draw(id, args)
            }
            fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
                self.inner.draw_indexed(id, args)
            }
            fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
                self.inner.dispatch(id, args)
            }
            fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(value)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(id)
            }
            fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(id, value, timeout_ns)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                if self.fail_wait_idle.load(Ordering::Relaxed) {
                    return Err(GpuError::DeviceLost);
                }
                self.inner.wait_idle()
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(swapchain);
            }
            fn swapchain_info(
                &self,
                swapchain: gantry_host_api::SwapchainId,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(swapchain)
            }
            fn acquire_next_image(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(swapchain, timeout_ns)
            }
            fn present(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(swapchain, image)
            }
            fn resize_swapchain(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(swapchain, width, height)
            }
        }

        let mut backing = vec![0u8; ARENA_SIZE + ALIGN];
        let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
        let base_off = base_va - backing.as_ptr() as usize;
        // Seed initial vertex data in guest RAM.
        backing[base_off + 128..base_off + 136].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            (base_va..base_va + ARENA_SIZE)
                .contains(&addr)
                .then_some(GuestVirtualAllocation {
                    allocation_base: base_va,
                    allocation_size: ARENA_SIZE,
                    region_base: base_va,
                    region_size: ARENA_SIZE,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
        });

        let active_imports = Arc::new(ActiveHostImportRegistry::default());
        // Reserve a conflicting live host import directly inside `[base_va .. base_va + ALIGN)`.
        let _blocker = active_imports
            .try_reserve(base_va, ALIGN)
            .expect("reserve conflicting import");

        // 1. Without upload_tracker, backwards-compatible UmaAutoImporter returns Err("import_overlap").
        let mock_no_tracker_impl = Arc::new(ReplayTestHost::new());
        *mock_no_tracker_impl.import_align.lock().unwrap() = Some(ALIGN as u64);
        let mock_no_tracker: Arc<dyn HostGpu> = mock_no_tracker_impl;
        let reg_no_tracker = Arc::new(BufferAddressRegistry::default());
        let uma_no_tracker = UmaAutoImporter::new(
            Arc::clone(&mock_no_tracker),
            Arc::clone(&reg_no_tracker),
            Some(Arc::clone(&query)),
            Some(Arc::new(TrackingPinner {
                pinned: AtomicUsize::new(0),
                dropped: Arc::new(AtomicUsize::new(0)),
            })),
            true,
        )
        .with_active_host_imports(Arc::clone(&active_imports));
        assert_eq!(
            uma_no_tracker.resolve_or_auto_import_buffer((base_va + 128) as u64, 512),
            Err("import_overlap")
        );

        // 2. With upload_tracker, fallback creates a coherent GuestVaSync buffer, populates initial
        //    bytes, deduplicates on repeat calls, syncs updates on flush_all_mapped, and cleans up
        //    safely on Drop when wait_idle succeeds.
        let inner_mock = gantry_host_api::mock::MockHost::new();
        let mut features = inner_mock.features().clone();
        features.max_buffer_bytes = 64 * KIB as u64;
        let destroyed = Arc::new(AtomicUsize::new(0));
        let host = Arc::new(FallbackTestHost {
            inner: inner_mock,
            features,
            created_buffers: AtomicUsize::new(0),
            destroyed_buffers: Arc::clone(&destroyed),
            fail_wait_idle: AtomicBool::new(false),
        });
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let dropped_pins = Arc::new(AtomicUsize::new(0));
        let pinner = Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::clone(&dropped_pins),
        });
        let tracker = Arc::new(UploadTracker::default());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let uma = UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(Arc::clone(&query)),
            Some(pinner.clone()),
            true,
        )
        .with_active_host_imports(Arc::clone(&active_imports))
        .with_upload_tracker(Arc::clone(&tracker))
        .with_max_window_for_test(ARENA_SIZE as u64);

        // Request exceeding host max_buffer_bytes cap (64 KiB) fails cleanly with import_overlap.
        assert_eq!(
            uma.resolve_or_auto_import_buffer((base_va + 128) as u64, (128 * KIB) as u64),
            Err("import_overlap")
        );
        assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);

        let (buf_id, off, rem) = uma
            .resolve_or_auto_import_buffer((base_va + 128) as u64, 512)
            .expect("overlap fallback should succeed");
        assert_eq!(off, 128);
        assert!(rem >= 512);
        assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);
        assert_eq!(pinner.pinned.load(Ordering::Relaxed), 1);
        assert_eq!(host_dyn.buffer_desc(buf_id).unwrap().size, PAGE as u64);

        // Initial bytes are immediately populated in host buffer.
        let mut readback = [0u8; 8];
        let mut mapped = host_dyn.map_buffer(buf_id, 128, 8).unwrap();
        mapped.read(0, &mut readback).unwrap();
        host_dyn.unmap_buffer(mapped);
        assert_eq!(readback, [1, 2, 3, 4, 5, 6, 7, 8]);

        // Repeat IASetVertexBuffers call hits BufferAddressRegistry in O(1) with zero re-alloc.
        let (buf_id2, off2, _rem2) = uma
            .resolve_or_auto_import_buffer((base_va + 128) as u64, 512)
            .expect("deduplicated fallback hit");
        assert_eq!(buf_id2, buf_id);
        assert_eq!(off2, off);
        assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);

        // Mutating guest RAM and flushing UploadTracker updates the host buffer coherently.
        backing[base_off + 128..base_off + 136].copy_from_slice(&[9, 8, 7, 6, 5, 4, 3, 2]);
        tracker.flush_all_mapped().unwrap();
        let mut mapped = host_dyn.map_buffer(buf_id, 128, 8).unwrap();
        mapped.read(0, &mut readback).unwrap();
        host_dyn.unmap_buffer(mapped);
        assert_eq!(readback, [9, 8, 7, 6, 5, 4, 3, 2]);

        // Dropping UmaAutoImporter after wait_idle() == Ok destroys buffer and drops pin.
        assert_eq!(destroyed.load(Ordering::Relaxed), 0);
        assert_eq!(dropped_pins.load(Ordering::Relaxed), 0);
        drop(uma);
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(dropped_pins.load(Ordering::Relaxed), 1);

        // 3. Respects MAX_UMA_OVERLAP_FALLBACK_COUNT cap and leaks buffer+pin on wait_idle error.
        let fail_destroyed = Arc::new(AtomicUsize::new(0));
        let fail_inner = gantry_host_api::mock::MockHost::new();
        let fail_features = fail_inner.features().clone();
        let fail_host = Arc::new(FallbackTestHost {
            inner: fail_inner,
            features: fail_features,
            created_buffers: AtomicUsize::new(0),
            destroyed_buffers: Arc::clone(&fail_destroyed),
            fail_wait_idle: AtomicBool::new(true),
        });
        let fail_dropped_pins = Arc::new(AtomicUsize::new(0));
        let fail_pinner = Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::clone(&fail_dropped_pins),
        });
        let fail_tracker = Arc::new(UploadTracker::default());
        let fail_reg = Arc::new(BufferAddressRegistry::default());
        let fail_uma = UmaAutoImporter::new(
            fail_host.clone(),
            Arc::clone(&fail_reg),
            Some(Arc::clone(&query)),
            Some(fail_pinner),
            true,
        )
        .with_active_host_imports(Arc::clone(&active_imports))
        .with_upload_tracker(fail_tracker);
        // Pre-fill count to MAX_UMA_OVERLAP_FALLBACK_COUNT - 1 and verify one succeeds, next fails.
        let (_ok_id, _, _) = fail_uma
            .resolve_or_auto_import_buffer((base_va + 128) as u64, 64)
            .expect("fallback before wait_idle failure");
        {
            let mut st = fail_uma.imported_regions.lock().unwrap();
            assert_eq!(st.fallback_buffers.len(), 1);
            let dummy = Arc::clone(&st.fallback_buffers[0].resource_inner);
            let dummy_id = st.fallback_buffers[0].buf_id;
            while st.fallback_buffers.len() < MAX_UMA_OVERLAP_FALLBACK_COUNT {
                st.fallback_buffers.push(OverlapFallbackBuffer {
                    base: base_va as u64,
                    size: PAGE as u64,
                    buf_id: dummy_id,
                    resource_inner: Arc::clone(&dummy),
                });
            }
        }
        assert_eq!(
            fail_uma.resolve_or_auto_import_buffer((base_va + 2 * PAGE) as u64, 64),
            Err("import_overlap")
        );
        // Drop with failing wait_idle() MUST NOT destroy the buffer or drop the pin.
        drop(fail_uma);
        assert_eq!(fail_destroyed.load(Ordering::Relaxed), 0);
        assert_eq!(fail_dropped_pins.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn uma_no_import_align_fallback_cmdlist_ib_vb_root_cbv_and_sync() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::resource::UploadTracker;
        use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT};
        use gantry_host_api::device::Features;

        const KIB: usize = 1024;
        const PAGE: usize = 4 * KIB;
        const ALIGN: usize = 64 * KIB;
        const ARENA_SIZE: usize = 2 * ALIGN;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_NOACCESS: u32 = 0x01;

        struct TrackingPin(Arc<AtomicUsize>);
        impl Drop for TrackingPin {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        impl GuestMemoryPin for TrackingPin {}

        struct TrackingPinner {
            pinned: AtomicUsize,
            dropped: Arc<AtomicUsize>,
        }
        impl GuestMemoryPinner for TrackingPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pinned.fetch_add(1, Ordering::Relaxed);
                Some(Box::new(TrackingPin(Arc::clone(&self.dropped))))
            }
        }

        let mut backing = vec![0u8; ARENA_SIZE + ALIGN];
        let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
        let base_off = base_va - backing.as_ptr() as usize;
        let base_va_u64 = base_va as u64;
        let unreadable_va = base_va_u64 + 0x40_0000;

        // Place IB, VB, and root CBV in separate 4 KiB pages to exercise multi-buffer fallback.
        let ib_off = 0x0000 + 64;
        let vb_off = PAGE + 128;
        let cbv_off = 2 * PAGE + 256;
        backing[base_off + ib_off..base_off + ib_off + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
        backing[base_off + vb_off..base_off + vb_off + 8]
            .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        backing[base_off + cbv_off..base_off + cbv_off + 8]
            .copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);

        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            let va = addr as u64;
            if (base_va..base_va + ARENA_SIZE).contains(&addr) {
                Some(GuestVirtualAllocation {
                    allocation_base: base_va,
                    allocation_size: ARENA_SIZE,
                    region_base: base_va,
                    region_size: ARENA_SIZE,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
            } else if va == unreadable_va {
                Some(GuestVirtualAllocation {
                    allocation_base: addr,
                    allocation_size: PAGE,
                    region_base: addr,
                    region_size: PAGE,
                    committed: true,
                    protection: PAGE_NOACCESS,
                })
            } else {
                None
            }
        });

        // 1. Without upload_tracker, missing import alignment still fails closed with no_import_align.
        let no_tracker_host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
        let no_tracker_uma = UmaAutoImporter::new(
            Arc::clone(&no_tracker_host),
            Arc::new(BufferAddressRegistry::default()),
            Some(Arc::clone(&query)),
            Some(Arc::new(TrackingPinner {
                pinned: AtomicUsize::new(0),
                dropped: Arc::new(AtomicUsize::new(0)),
            })),
            true,
        );
        assert_eq!(
            no_tracker_uma.resolve_or_auto_import_buffer(base_va_u64 + ib_off as u64, 6),
            Err("no_import_align")
        );

        // 2. With upload_tracker + memory_pinner and import_alignment == None, IB, VB, and root CBV
        //    succeed through GuestVaSync fallback and mirror subsequent guest writes.
        let host_impl = Arc::new(ReplayTestHost::new());
        assert_eq!(host_impl.host_memory_import_alignment(), None);
        let host_dyn: Arc<dyn HostGpu> = host_impl;
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let tracker = Arc::new(UploadTracker::default());
        let dropped_pins = Arc::new(AtomicUsize::new(0));
        let pinner = Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::clone(&dropped_pins),
        });
        let uma = Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host_dyn),
                Arc::clone(&buffer_addrs),
                Some(Arc::clone(&query)),
                Some(pinner.clone()),
                true,
            )
            .with_upload_tracker(Arc::clone(&tracker)),
        );

        // Sibling `resolve_or_import_slab` stays zero-copy-only and returns None cleanly.
        assert_eq!(
            uma.resolve_or_import_slab(base_va_u64 + ib_off as u64, 6),
            None
        );

        // Unreadable VA fails closed; `require_full_span` enforces span bounds.
        assert_eq!(
            uma.resolve_or_auto_import_buffer(unreadable_va, 16),
            Err("unreadable")
        );
        assert_eq!(
            uma.resolve_or_auto_import_buffer(base_va_u64 + ARENA_SIZE as u64 - 16, 64),
            Err("span_exceeds_buffer")
        );

        let descriptors = Arc::new(DescriptorRegistry::new());
        let cl = new_xbox_command_list_with_uma(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&uma)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist");
        let rs_id = host_dyn
            .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
                gantry_host_api::pipeline::RootParameter::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
            ]))
            .expect("rs");
        let rs = crate::root_sig::new_root_signature(
            Arc::clone(&host_dyn),
            rs_id,
            vec![RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            }],
            Vec::new(),
        );

        let ib_view = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + ib_off as u64,
            size_in_bytes: 6,
            format: DXGI_FORMAT_R16_UINT,
        };
        let vb_view = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + vb_off as u64,
            size_in_bytes: 8,
            stride_in_bytes: 4,
        };
        let cl_ptr = cl.as_void_ptr();
        let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        unsafe {
            (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
            (xvt.ia_set_index_buffer)(cl_ptr, &ib_view);
            (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb_view);
            (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, base_va_u64 + cbv_off as u64);
        }

        let (ib_buf, ib_bound_off, vb_buf, vb_bound_off, cbv_host_addr) = {
            let rec = cl.state.recording.lock().unwrap();
            let ib = rec.index_buffer.expect("index buffer bound");
            let (_, vbs) = rec
                .vertex_buffers
                .iter()
                .find(|(slot, _)| *slot == 0)
                .expect("vertex buffer bound");
            let (cbv_addr, cbv_rem) = rec
                .graphics_root
                .descriptors
                .get(&0)
                .copied()
                .expect("root cbv bound");
            assert!(cbv_rem >= 256);
            (ib.buffer, ib.offset, vbs[0].buffer, vbs[0].offset, cbv_addr)
        };
        let (cbv_buf, cbv_bound_off, _) = buffer_addrs
            .resolve(base_va_u64 + cbv_off as u64)
            .expect("cbv registered");
        assert_eq!(
            host_dyn.buffer_address(cbv_buf).unwrap() + cbv_bound_off,
            cbv_host_addr
        );
        assert_eq!(pinner.pinned.load(Ordering::Relaxed), 3);

        let read_host = |buf: BufferId, off: u64, len: usize| {
            let mut out = vec![0u8; len];
            let mut mapped = host_dyn.map_buffer(buf, off, len as u64).unwrap();
            mapped.read(0, &mut out).unwrap();
            host_dyn.unmap_buffer(mapped);
            out
        };
        assert_eq!(read_host(ib_buf, ib_bound_off, 6), [0, 0, 1, 0, 2, 0]);
        assert_eq!(read_host(vb_buf, vb_bound_off, 8), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            read_host(cbv_buf, cbv_bound_off, 8),
            [10, 20, 30, 40, 50, 60, 70, 80]
        );

        // Mutate guest RAM and verify flush_all_mapped updates all three fallback buffers.
        backing[base_off + ib_off..base_off + ib_off + 6].copy_from_slice(&[2, 0, 1, 0, 0, 0]);
        backing[base_off + vb_off..base_off + vb_off + 8]
            .copy_from_slice(&[8, 7, 6, 5, 4, 3, 2, 1]);
        backing[base_off + cbv_off..base_off + cbv_off + 8]
            .copy_from_slice(&[80, 70, 60, 50, 40, 30, 20, 10]);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(read_host(ib_buf, ib_bound_off, 6), [2, 0, 1, 0, 0, 0]);
        assert_eq!(read_host(vb_buf, vb_bound_off, 8), [8, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(
            read_host(cbv_buf, cbv_bound_off, 8),
            [80, 70, 60, 50, 40, 30, 20, 10]
        );

        // 3. Cap exhaustion returns original `no_import_align` token (not `import_overlap`).
        {
            let mut st = uma.imported_regions.lock().unwrap();
            let dummy = Arc::clone(&st.fallback_buffers[0].resource_inner);
            let dummy_id = st.fallback_buffers[0].buf_id;
            while st.fallback_buffers.len() < MAX_UMA_NO_IMPORT_FALLBACK_COUNT {
                st.fallback_buffers.push(OverlapFallbackBuffer {
                    base: base_va_u64,
                    size: PAGE as u64,
                    buf_id: dummy_id,
                    resource_inner: Arc::clone(&dummy),
                });
            }
        }
        assert_eq!(
            uma.resolve_or_auto_import_buffer(base_va_u64 + (4 * PAGE) as u64, 64),
            Err("no_import_align")
        );
        // Reset count and verify total-byte cap also returns `no_import_align`.
        {
            let mut st = uma.imported_regions.lock().unwrap();
            st.fallback_buffers.truncate(3);
            st.fallback_total_bytes = MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES;
        }
        assert_eq!(
            uma.resolve_or_auto_import_buffer(base_va_u64 + (4 * PAGE) as u64, 64),
            Err("no_import_align")
        );

        drop(cl);
        drop(uma);
        assert_eq!(dropped_pins.load(Ordering::Relaxed), 3);

        // 4. Single-buffer cap exceeding max_buffer_bytes preserves `no_import_align`.
        let mut small_host = ReplayTestHost::new();
        let mut small_features: Features = small_host.features.clone();
        small_features.max_buffer_bytes = 64 * KIB as u64;
        small_host.features = small_features;
        let small_uma = UmaAutoImporter::new(
            Arc::new(small_host),
            Arc::new(BufferAddressRegistry::default()),
            Some(query),
            Some(Arc::new(TrackingPinner {
                pinned: AtomicUsize::new(0),
                dropped: Arc::new(AtomicUsize::new(0)),
            })),
            true,
        )
        .with_upload_tracker(Arc::new(UploadTracker::default()))
        .with_max_window_for_test(ARENA_SIZE as u64);
        assert_eq!(
            small_uma.resolve_or_auto_import_buffer(base_va_u64, (96 * KIB) as u64),
            Err("no_import_align")
        );
    }

    #[test]
    fn uma_import_unsupported_falls_back_immediately_without_bisection() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::resource::UploadTracker;
        use gantry_host_api::device::Features;

        const KIB: usize = 1024;
        const PAGE: usize = 4 * KIB;
        const ALIGN: usize = 64 * KIB;
        const ARENA_SIZE: usize = 4 * ALIGN;
        const PAGE_READWRITE: u32 = 0x04;

        struct TrackingPin(Arc<AtomicUsize>);
        impl Drop for TrackingPin {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        impl GuestMemoryPin for TrackingPin {}

        struct TrackingPinner {
            pinned: AtomicUsize,
            dropped: Arc<AtomicUsize>,
        }
        impl GuestMemoryPinner for TrackingPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pinned.fetch_add(1, Ordering::Relaxed);
                Some(Box::new(TrackingPin(Arc::clone(&self.dropped))))
            }
        }

        struct UnsupportedImportHost {
            inner: gantry_host_api::mock::MockHost,
            features: Features,
            import_attempts: AtomicUsize,
            created_buffers: AtomicUsize,
            destroyed_buffers: AtomicUsize,
        }
        impl HostGpu for UnsupportedImportHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &Features {
                &self.features
            }
            fn host_memory_import_alignment(&self) -> Option<u64> {
                Some(ALIGN as u64)
            }
            unsafe fn import_host_buffer(
                &self,
                _desc: &BufferDesc,
                _host_ptr: usize,
            ) -> GpuResult<BufferId> {
                self.import_attempts.fetch_add(1, Ordering::Relaxed);
                Err(GpuError::Unsupported("external host memory unsupported"))
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.created_buffers.fetch_add(1, Ordering::Relaxed);
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: BufferId) {
                self.destroyed_buffers.fetch_add(1, Ordering::Relaxed);
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: BufferId,
            ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(
                &self,
                desc: &gantry_host_api::resource::TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(
                &self,
                id: TextureId,
            ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                first: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, id: CommandListId) {
                self.inner.destroy_command_list(id);
            }
            fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.begin_command_list(id)
            }
            fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_command_list(id)
            }
            fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.reset_command_list(id)
            }
            fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(id, barriers)
            }
            fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
                self.inner.copy_buffer(id, copy)
            }
            fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
                self.inner.copy_texture(id, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer_to_texture(id, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture_to_buffer(id, copy)
            }
            fn clear_render_target(
                &self,
                id: CommandListId,
                view: TextureViewId,
                color: [f32; 4],
            ) -> GpuResult<()> {
                self.inner.clear_render_target(id, view, color)
            }
            fn clear_depth_stencil(
                &self,
                id: CommandListId,
                view: TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> GpuResult<()> {
                self.inner.clear_depth_stencil(id, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                id: CommandListId,
                desc: &RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(id, desc)
            }
            fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(id)
            }
            fn set_viewports(&self, id: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(id, vps)
            }
            fn set_scissors(&self, id: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(id, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                id: CommandListId,
                pipe: GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(id, pipe)
            }
            fn bind_compute_pipeline(
                &self,
                id: CommandListId,
                pipe: ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(id, pipe)
            }
            fn set_root_constants(
                &self,
                id: CommandListId,
                constants: RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(id, constants)
            }
            fn set_root_descriptor(
                &self,
                id: CommandListId,
                descriptor: RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(id, descriptor)
            }
            fn set_descriptor_table(
                &self,
                id: CommandListId,
                table: DescriptorTable<'_>,
            ) -> GpuResult<()> {
                self.inner.set_descriptor_table(id, table)
            }
            fn set_vertex_buffers(
                &self,
                id: CommandListId,
                slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(id, slot, views)
            }
            fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
                self.inner.set_index_buffer(id, view)
            }
            fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
                self.inner.draw(id, args)
            }
            fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
                self.inner.draw_indexed(id, args)
            }
            fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
                self.inner.dispatch(id, args)
            }
            fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(value)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(id)
            }
            fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(id, value, timeout_ns)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.inner.wait_idle()
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(swapchain);
            }
            fn swapchain_info(
                &self,
                swapchain: gantry_host_api::SwapchainId,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(swapchain)
            }
            fn acquire_next_image(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(swapchain, timeout_ns)
            }
            fn present(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(swapchain, image)
            }
            fn resize_swapchain(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(swapchain, width, height)
            }
        }

        let mut backing = vec![0u8; ARENA_SIZE + ALIGN];
        let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
        let base_off = base_va - backing.as_ptr() as usize;
        backing[base_off + 64..base_off + 72].copy_from_slice(&[11, 22, 33, 44, 55, 66, 77, 88]);

        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            (base_va..base_va + ARENA_SIZE)
                .contains(&addr)
                .then_some(GuestVirtualAllocation {
                    allocation_base: base_va,
                    allocation_size: ARENA_SIZE,
                    region_base: base_va,
                    region_size: ARENA_SIZE,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
        });

        let make_host = |max_buffer_bytes: u64| {
            let inner = gantry_host_api::mock::MockHost::new();
            let mut features = inner.features().clone();
            features.max_buffer_bytes = max_buffer_bytes;
            Arc::new(UnsupportedImportHost {
                inner,
                features,
                import_attempts: AtomicUsize::new(0),
                created_buffers: AtomicUsize::new(0),
                destroyed_buffers: AtomicUsize::new(0),
            })
        };

        // 1. Without upload_tracker, returns `import_unsupported` with exactly one import attempt.
        let host_no_tracker = make_host(ARENA_SIZE as u64);
        let uma_no_tracker = UmaAutoImporter::new(
            host_no_tracker.clone(),
            Arc::new(BufferAddressRegistry::default()),
            Some(Arc::clone(&query)),
            Some(Arc::new(TrackingPinner {
                pinned: AtomicUsize::new(0),
                dropped: Arc::new(AtomicUsize::new(0)),
            })),
            true,
        );
        assert_eq!(
            uma_no_tracker.resolve_or_auto_import_buffer((base_va + 64) as u64, 128),
            Err("import_unsupported")
        );
        assert_eq!(host_no_tracker.import_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(host_no_tracker.created_buffers.load(Ordering::Relaxed), 0);

        // 2. With upload_tracker, falls back immediately on `Unsupported` with exactly one attempt.
        let host = make_host(ARENA_SIZE as u64);
        let tracker = Arc::new(UploadTracker::default());
        let dropped_pins = Arc::new(AtomicUsize::new(0));
        let pinner = Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::clone(&dropped_pins),
        });
        let uma = UmaAutoImporter::new(
            host.clone(),
            Arc::new(BufferAddressRegistry::default()),
            Some(Arc::clone(&query)),
            Some(pinner.clone()),
            true,
        )
        .with_upload_tracker(Arc::clone(&tracker));

        // Sibling `resolve_or_import_slab` returns None cleanly with one import attempt.
        assert_eq!(uma.resolve_or_import_slab((base_va + 64) as u64, 128), None);
        assert_eq!(host.import_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);

        let (buf_id, off, rem) = uma
            .resolve_or_auto_import_buffer((base_va + 64) as u64, 128)
            .expect("unsupported import falls back to GuestVaSync");
        assert_eq!(host.import_attempts.load(Ordering::Relaxed), 2);
        assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);
        assert_eq!(off, 64);
        assert!(rem >= 128);
        assert_eq!(host.buffer_desc(buf_id).unwrap().size, PAGE as u64);

        let mut readback = [0u8; 8];
        let mut mapped = host.map_buffer(buf_id, 64, 8).unwrap();
        mapped.read(0, &mut readback).unwrap();
        host.unmap_buffer(mapped);
        assert_eq!(readback, [11, 22, 33, 44, 55, 66, 77, 88]);

        backing[base_off + 64..base_off + 72].copy_from_slice(&[88, 77, 66, 55, 44, 33, 22, 11]);
        tracker.flush_all_mapped().unwrap();
        let mut mapped = host.map_buffer(buf_id, 64, 8).unwrap();
        mapped.read(0, &mut readback).unwrap();
        host.unmap_buffer(mapped);
        assert_eq!(readback, [88, 77, 66, 55, 44, 33, 22, 11]);

        drop(uma);
        assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 1);
        // 1 pin dropped immediately after failed import in resolve_or_import_slab,
        // 1 pin dropped after failed import in ensure_imported, 1 pin owned by GuestVaSync.
        assert_eq!(dropped_pins.load(Ordering::Relaxed), 3);

        // 3. Over-cap request returns `import_unsupported` (not `import_overlap`).
        let small_host = make_host(64 * KIB as u64);
        let small_uma = UmaAutoImporter::new(
            small_host.clone(),
            Arc::new(BufferAddressRegistry::default()),
            Some(query),
            Some(Arc::new(TrackingPinner {
                pinned: AtomicUsize::new(0),
                dropped: Arc::new(AtomicUsize::new(0)),
            })),
            true,
        )
        .with_upload_tracker(Arc::new(UploadTracker::default()))
        .with_max_window_for_test(ARENA_SIZE as u64);
        assert_eq!(
            small_uma.resolve_or_auto_import_buffer((base_va + 64) as u64, (96 * KIB) as u64),
            Err("import_unsupported")
        );
        assert_eq!(small_host.created_buffers.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn f16_conversion_roundtrip_and_edge_cases() {
        // Signed zeros, exact normals, subnormal, infinities, NaN.
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);

        for val in [1.0f32, -1.0, 0.5, 2.5, 65504.0, -65504.0, 0.00006103515625] {
            let h = f32_to_f16(val);
            assert_eq!(f16_to_f32(h), val, "roundtrip failed for {val}");
        }

        // Smallest positive subnormal f16 = 2^-24.
        let min_sub = f16_to_f32(0x0001);
        assert_eq!(min_sub, 2.0f32.powi(-24));
        assert_eq!(f32_to_f16(min_sub), 0x0001);

        // Overflow -> Inf, NaN -> quiet NaN.
        assert_eq!(f32_to_f16(100_000.0), 0x7C00);
        assert_eq!(f32_to_f16(-100_000.0), 0xFC00);
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn expand_rectlist_vertex_data_float_half_norm_and_bounds() {
        // Layout (stride 28 bytes):
        //  0.. 8: Float32x2 (pos)
        //  8..12: Float16x2 (uv)
        // 12..16: Unorm8x4  (color)
        // 16..18: Snorm8x2  (nrm8)
        // 18..22: Unorm16x2 (u16n)
        // 22..24: Snorm16   (s16n)
        // 24..28: Uint32    (tag - preserved from v0)
        // Plus an out-of-stride element at offset 26 (Float32 reaches 30 > 28) which must not panic.
        let elems = vec![
            VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
            VertexElement::new(1, 0, 8, VertexFormat::Float16x2),
            VertexElement::new(2, 0, 12, VertexFormat::Unorm8x4),
            VertexElement::new(3, 0, 16, VertexFormat::Snorm8x2),
            VertexElement::new(4, 0, 18, VertexFormat::Unorm16x2),
            VertexElement::new(5, 0, 22, VertexFormat::Snorm16),
            VertexElement::new(6, 0, 24, VertexFormat::Uint32),
            VertexElement::new(7, 0, 26, VertexFormat::Float32),
        ];
        let stride = 28usize;
        let encode = |pos: [f32; 2],
                      uv: [f32; 2],
                      rgba: [u8; 4],
                      sn8: [i8; 2],
                      un16: [u16; 2],
                      sn16: i16,
                      tag: u32| {
            let mut v = vec![0u8; stride];
            v[0..4].copy_from_slice(&pos[0].to_le_bytes());
            v[4..8].copy_from_slice(&pos[1].to_le_bytes());
            v[8..10].copy_from_slice(&f32_to_f16(uv[0]).to_le_bytes());
            v[10..12].copy_from_slice(&f32_to_f16(uv[1]).to_le_bytes());
            v[12..16].copy_from_slice(&rgba);
            v[16] = sn8[0] as u8;
            v[17] = sn8[1] as u8;
            v[18..20].copy_from_slice(&un16[0].to_le_bytes());
            v[20..22].copy_from_slice(&un16[1].to_le_bytes());
            v[22..24].copy_from_slice(&sn16.to_le_bytes());
            v[24..28].copy_from_slice(&tag.to_le_bytes());
            v
        };
        let mut src = Vec::new();
        // Rectangle corners: v0=(0,0), v1=(10,0), v2=(10,20) => v3=(0,20)
        src.extend_from_slice(&encode(
            [0.0, 0.0],
            [0.0, 0.0],
            [10, 200, 0, 255],
            [-128, 50],
            [1000, 60000],
            -32768,
            0xDEAD_BEEF,
        ));
        src.extend_from_slice(&encode(
            [10.0, 0.0],
            [1.0, 0.0],
            [10, 50, 200, 255],
            [0, 10],
            [0, 1000],
            0,
            0x1111_1111,
        ));
        src.extend_from_slice(&encode(
            [10.0, 20.0],
            [1.0, 1.0],
            [20, 200, 100, 255],
            [10, 120],
            [2000, 50000],
            1000,
            0x2222_2222,
        ));

        let out = expand_rectlist_vertex_data(&src, stride, 1, &elems).expect("expand");
        assert_eq!(out.len(), 6 * stride);
        let v0 = &src[0..stride];
        let v1 = &src[stride..2 * stride];
        let v2 = &src[2 * stride..3 * stride];
        // Verify emitted order: (v0, v1, v2, v0, v2, v3)
        assert_eq!(&out[0..stride], v0);
        assert_eq!(&out[stride..2 * stride], v1);
        assert_eq!(&out[2 * stride..3 * stride], v2);
        assert_eq!(&out[3 * stride..4 * stride], v0);
        assert_eq!(&out[4 * stride..5 * stride], v2);
        let v3 = &out[5 * stride..6 * stride];
        assert_eq!(f32::from_le_bytes(v3[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(v3[4..8].try_into().unwrap()), 20.0);
        assert_eq!(f16_to_f32(u16::from_le_bytes([v3[8], v3[9]])), 0.0);
        assert_eq!(f16_to_f32(u16::from_le_bytes([v3[10], v3[11]])), 1.0);
        // Unorm8x4 clamped to [0, 255]: [10+20-10=20, 200+200-50=350->255, 0+100-200=-100->0, 255]
        assert_eq!(&v3[12..16], &[20, 255, 0, 255]);
        // Snorm8x2 clamped to [-127, 127]: [-127+10-0=-117, 50+120-10=160->127]
        assert_eq!(v3[16] as i8, -117);
        assert_eq!(v3[17] as i8, 127);
        // Unorm16x2 clamped to [0, 65535]: [3000, 65535]
        assert_eq!(u16::from_le_bytes([v3[18], v3[19]]), 3000);
        assert_eq!(u16::from_le_bytes([v3[20], v3[21]]), 65535);
        // Snorm16 clamped to [-32767, 32767]: [-32767+1000-0=-31767]
        assert_eq!(i16::from_le_bytes([v3[22], v3[23]]), -31767);
        // Uint32 tag preserved from v0
        assert_eq!(
            u32::from_le_bytes(v3[24..28].try_into().unwrap()),
            0xDEAD_BEEF
        );
    }

    struct TopoCaptureHost {
        inner: gantry_host_api::mock::MockHost,
        features: gantry_host_api::device::Features,
        events: Mutex<Vec<String>>,
        uploaded_buffers: Mutex<HashMap<BufferId, Vec<u8>>>,
        destroyed_buffers: Mutex<Vec<BufferId>>,
        wait_idle_calls: AtomicUsize,
    }

    impl TopoCaptureHost {
        fn new() -> Self {
            let inner = gantry_host_api::mock::MockHost::new();
            let features = inner.features().clone();
            Self {
                inner,
                features,
                events: Mutex::new(Vec::new()),
                uploaded_buffers: Mutex::new(HashMap::new()),
                destroyed_buffers: Mutex::new(Vec::new()),
                wait_idle_calls: AtomicUsize::new(0),
            }
        }
    }

    impl HostGpu for TopoCaptureHost {
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            &self.features
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn destroy_buffer(&self, id: BufferId) {
            self.destroyed_buffers.lock().unwrap().push(id);
            self.inner.destroy_buffer(id);
        }
        fn buffer_address(&self, id: BufferId) -> GpuResult<u64> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(
            &self,
            id: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, mut range: gantry_host_api::resource::MappedRange<'_>) {
            let buf_id = range.buffer();
            let mut copy = vec![0u8; range.len() as usize];
            let _ = range.read(0, &mut copy);
            self.uploaded_buffers.lock().unwrap().insert(buf_id, copy);
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn texture_desc(&self, id: TextureId) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.inner.destroy_texture(id);
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(id)
        }
        fn destroy_command_list(&self, id: CommandListId) {
            self.inner.destroy_command_list(id);
        }
        fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(id)
        }
        fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(id)
        }
        fn barriers(&self, cmd: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(cmd, barriers)
        }
        fn copy_buffer(&self, cmd: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(cmd, copy)
        }
        fn copy_texture(&self, cmd: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(cmd, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            cmd: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(cmd, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            cmd: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(cmd, copy)
        }
        fn clear_render_target(
            &self,
            cmd: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(cmd, view, color)
        }
        fn clear_depth_stencil(
            &self,
            cmd: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(cmd, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            cmd: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(cmd, desc)
        }
        fn end_render_pass(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(cmd)
        }
        fn bind_graphics_pipeline(
            &self,
            cmd: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(cmd, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            cmd: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(cmd, pipeline)
        }
        fn set_root_constants(
            &self,
            cmd: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(cmd, constants)
        }
        fn set_root_descriptor(
            &self,
            cmd: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(cmd, descriptor)
        }
        fn set_descriptor_table(
            &self,
            cmd: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(cmd, table)
        }
        fn set_viewports(&self, cmd: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(cmd, viewports)
        }
        fn set_scissors(&self, cmd: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(cmd, scissors)
        }
        fn set_vertex_buffers(
            &self,
            cmd: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.events.lock().unwrap().push(format!(
                "set_vb slot={first_slot} buf={}",
                opaque_buffer_id(views[0].buffer)
            ));
            self.inner.set_vertex_buffers(cmd, first_slot, views)
        }
        fn set_index_buffer(&self, cmd: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.events.lock().unwrap().push(format!(
                "set_ib buf={} fmt={:?}",
                opaque_buffer_id(view.buffer),
                view.format
            ));
            self.inner.set_index_buffer(cmd, view)
        }
        fn draw(&self, cmd: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.events.lock().unwrap().push(format!(
                "draw vc={} ic={} fv={} fi={}",
                args.vertex_count, args.instance_count, args.first_vertex, args.first_instance
            ));
            self.inner.draw(cmd, args)
        }
        fn draw_indexed(&self, cmd: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.events.lock().unwrap().push(format!(
                "draw_idx ic={} inst={} fi={} bv={} finst={}",
                args.index_count,
                args.instance_count,
                args.first_index,
                args.base_vertex,
                args.first_instance
            ));
            self.inner.draw_indexed(cmd, args)
        }
        fn dispatch(&self, cmd: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(cmd, args)
        }
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(id)
        }
        fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    fn make_topo_test_env(
        is_xbox: bool,
        query: Option<crate::exports::VirtualAllocationQueryCallback>,
        vertices: Vec<VertexElement>,
        per_instance_slots: Vec<u32>,
    ) -> (
        Arc<TopoCaptureHost>,
        Arc<BufferAddressRegistry>,
        ComPtr<ID3D12GraphicsCommandList>,
        ComPtr<ID3D12PipelineState>,
    ) {
        let host = Arc::new(TopoCaptureHost::new());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let uma_importer = query.map(|q| {
            Arc::new(UmaAutoImporter::new(
                Arc::clone(&host_dyn),
                Arc::clone(&buffer_addrs),
                Some(q),
                None,
                is_xbox,
            ))
        });
        let cl = new_command_list_with_vtbl(
            &CMDLIST_VTBL,
            Arc::clone(&host_dyn),
            Arc::new(DescriptorRegistry::default()),
            Arc::clone(&buffer_addrs),
            Arc::new(DualDepthUavRegistry::default()),
            uma_importer,
            0,
            std::ptr::null_mut(),
            is_xbox,
        )
        .expect("cmdlist");
        let rs_id = host_dyn
            .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
            .unwrap();
        let tmpl = GraphicsPipelineTemplate {
            root_signature: rs_id,
            vs_words: Arc::new(vec![0u32; 1]),
            ps_words: Arc::new(vec![0u32; 1]),
            vertices,
            per_instance_slots,
            render_targets: vec![gantry_host_api::pipeline::RenderTargetState::new(
                Format::R8G8B8A8Unorm,
            )],
            depth_format: None,
            depth: gantry_host_api::pipeline::DepthState::default(),
            raster: gantry_host_api::pipeline::RasterState::default(),
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: None,
            fragment_subgroup_size: None,
            variants: Mutex::new(HashMap::new()),
        };
        let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);
        let rt_tex = host_dyn
            .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
                1,
                1,
                Format::R8G8B8A8Unorm,
                gantry_host_api::resource::TextureUsage {
                    render_target: true,
                    ..gantry_host_api::resource::TextureUsage::NONE
                },
            ))
            .unwrap();
        let rt_view = host_dyn
            .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
                rt_tex,
                Format::R8G8B8A8Unorm,
            ))
            .unwrap();
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.bound_rtvs.push(rt_view);
            rec.bound_rtv0_dims = Some((1, 1));
            rec.bound_rtv0_tex_id = Some(rt_tex);
        }
        unsafe { ((*cl.vtbl).set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr()) };
        (host, buffer_addrs, cl, pso)
    }

    #[test]
    fn xbox_rectlist_instanced_expands_multi_slot_skips_per_instance_and_restores_vb() {
        // Slot 0: Float32x2 pos (per-vertex), Slot 1: Float32x2 uv (per-vertex), Slot 2: Float32 inst (per-instance).
        let mut vb0: Vec<u8> = Vec::new();
        for [x, y] in [[0.0f32, 0.0], [2.0, 0.0], [2.0, 3.0]] {
            vb0.extend_from_slice(&x.to_le_bytes());
            vb0.extend_from_slice(&y.to_le_bytes());
        }
        let mut vb1: Vec<u8> = Vec::new();
        for [u, v] in [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0]] {
            vb1.extend_from_slice(&u.to_le_bytes());
            vb1.extend_from_slice(&v.to_le_bytes());
        }
        let vb2 = [1.0f32, 2.0, 3.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>();
        let ranges = vec![
            (vb0.as_ptr() as u64, vb0.len() as u64),
            (vb1.as_ptr() as u64, vb1.len() as u64),
            (vb2.as_ptr() as u64, vb2.len() as u64),
        ];
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            ranges
                .iter()
                .find(|(b, s)| addr >= *b as usize && addr < (*b + *s) as usize)
                .map(|(b, s)| crate::exports::GuestVirtualAllocation {
                    allocation_base: *b as usize,
                    allocation_size: *s as usize,
                    region_base: *b as usize,
                    region_size: *s as usize,
                    committed: true,
                    protection: 0x04, // PAGE_READWRITE
                })
        });
        let (host, buffer_addrs, cl, _pso) = make_topo_test_env(
            true,
            Some(query),
            vec![
                VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
                VertexElement::new(1, 1, 0, VertexFormat::Float32x2),
                VertexElement::new(2, 2, 0, VertexFormat::Float32),
            ],
            vec![2],
        );
        let h_vb0 = host
            .create_buffer(
                &BufferDesc::new(
                    vb0.len() as u64,
                    BufferUsage {
                        vertex: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        let h_vb1 = host
            .create_buffer(
                &BufferDesc::new(
                    vb1.len() as u64,
                    BufferUsage {
                        vertex: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        let h_vb2 = host
            .create_buffer(
                &BufferDesc::new(
                    vb2.len() as u64,
                    BufferUsage {
                        vertex: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        buffer_addrs.insert(vb0.as_ptr() as u64, vb0.len() as u64, h_vb0);
        buffer_addrs.insert(vb1.as_ptr() as u64, vb1.len() as u64, h_vb1);
        buffer_addrs.insert(vb2.as_ptr() as u64, vb2.len() as u64, h_vb2);
        let views = [
            D3D12_VERTEX_BUFFER_VIEW {
                buffer_location: vb0.as_ptr() as u64,
                size_in_bytes: vb0.len() as u32,
                stride_in_bytes: 8,
            },
            D3D12_VERTEX_BUFFER_VIEW {
                buffer_location: vb1.as_ptr() as u64,
                size_in_bytes: vb1.len() as u32,
                stride_in_bytes: 8,
            },
            D3D12_VERTEX_BUFFER_VIEW {
                buffer_location: vb2.as_ptr() as u64,
                size_in_bytes: vb2.len() as u32,
                stride_in_bytes: 4,
            },
        ];
        unsafe {
            ((*cl.vtbl).ia_set_vertex_buffers)(cl.as_void_ptr(), 0, 3, views.as_ptr());
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
            );
            ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 2, 0, 1);
        }

        // Only slots 0 and 1 got temp buffers (slot 2 per-instance untouched).
        assert_eq!(host.uploaded_buffers.lock().unwrap().len(), 2);
        let events = host.events.lock().unwrap().clone();
        assert!(events.iter().any(|e| e == "draw vc=6 ic=2 fv=0 fi=1"));
        assert_eq!(
            events[events.len() - 2],
            format!("set_vb slot=0 buf={}", opaque_buffer_id(h_vb0))
        );
        assert_eq!(
            events[events.len() - 1],
            format!("set_vb slot=1 buf={}", opaque_buffer_id(h_vb1))
        );
        assert_eq!(cl.state.recording.lock().unwrap().scratch_buffers.len(), 2);
        assert_eq!(cl.state.recording.lock().unwrap().raw_topology, 17);

        // Verify v3 position in uploaded slot-0 buffer is (0, 3).
        let buf_ids: Vec<BufferId> = cl.state.recording.lock().unwrap().scratch_buffers.clone();
        let data0 = host
            .uploaded_buffers
            .lock()
            .unwrap()
            .get(&buf_ids[0])
            .unwrap()
            .clone();
        assert_eq!(f32::from_le_bytes(data0[40..44].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(data0[44..48].try_into().unwrap()), 3.0);
        let data1 = host
            .uploaded_buffers
            .lock()
            .unwrap()
            .get(&buf_ids[1])
            .unwrap()
            .clone();
        assert_eq!(f32::from_le_bytes(data1[40..44].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(data1[44..48].try_into().unwrap()), 1.0);

        // Close + Reset of a never-submitted command list destroys temp scratch buffers
        // immediately with zero `wait_idle()` calls.
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            unsafe {
                ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
            },
            S_OK
        );
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);
        assert_eq!(cl.state.recording.lock().unwrap().raw_topology, 0);
    }

    #[test]
    fn xbox_rectlist_instanced_non_readable_vb_falls_back_to_triangle_list() {
        let (host, _addrs, cl, _pso) = make_topo_test_env(true, None, Vec::new(), Vec::new());
        unsafe {
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
            );
            ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
        }
        assert!(host.uploaded_buffers.lock().unwrap().is_empty());
        assert_eq!(
            *host.events.lock().unwrap(),
            vec!["draw vc=3 ic=1 fv=0 fi=0"]
        );
    }

    #[test]
    fn xbox_rectlist_indexed_u16_and_u32_expands_with_base_vertex_and_restores_vb() {
        // 4 vertices; index triple (1, 2, 3) with base_vertex = -1 gathers (0, 1, 2).
        let mut vb: Vec<u8> = Vec::new();
        for [x, y] in [[0.0f32, 0.0], [5.0, 0.0], [5.0, 7.0], [99.0, 99.0]] {
            vb.extend_from_slice(&x.to_le_bytes());
            vb.extend_from_slice(&y.to_le_bytes());
        }
        let ib16: Vec<u8> = [1u16, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
        let ib32: Vec<u8> = [1u32, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
        for (ib_bytes, dxgi_fmt) in [
            (ib16, crate::types::DXGI_FORMAT_R16_UINT),
            (ib32, crate::types::DXGI_FORMAT_R32_UINT),
        ] {
            let ranges = vec![
                (vb.as_ptr() as u64, vb.len() as u64),
                (ib_bytes.as_ptr() as u64, ib_bytes.len() as u64),
            ];
            let query: crate::exports::VirtualAllocationQueryCallback =
                Arc::new(move |addr: usize| {
                    ranges
                        .iter()
                        .find(|(b, s)| addr >= *b as usize && addr < (*b + *s) as usize)
                        .map(|(b, s)| crate::exports::GuestVirtualAllocation {
                            allocation_base: *b as usize,
                            allocation_size: *s as usize,
                            region_base: *b as usize,
                            region_size: *s as usize,
                            committed: true,
                            protection: 0x04,
                        })
                });
            let (host, buffer_addrs, cl, _pso) = make_topo_test_env(
                true,
                Some(query),
                vec![VertexElement::new(0, 0, 0, VertexFormat::Float32x2)],
                Vec::new(),
            );
            let h_vb = host
                .create_buffer(&BufferDesc::new(
                    vb.len() as u64,
                    BufferUsage {
                        vertex: true,
                        ..BufferUsage::NONE
                    },
                ))
                .unwrap();
            let h_ib = host
                .create_buffer(&BufferDesc::new(
                    ib_bytes.len() as u64,
                    BufferUsage {
                        index: true,
                        ..BufferUsage::NONE
                    },
                ))
                .unwrap();
            buffer_addrs.insert(vb.as_ptr() as u64, vb.len() as u64, h_vb);
            buffer_addrs.insert(ib_bytes.as_ptr() as u64, ib_bytes.len() as u64, h_ib);
            let vbv = D3D12_VERTEX_BUFFER_VIEW {
                buffer_location: vb.as_ptr() as u64,
                size_in_bytes: vb.len() as u32,
                stride_in_bytes: 8,
            };
            let ibv = D3D12_INDEX_BUFFER_VIEW {
                buffer_location: ib_bytes.as_ptr() as u64,
                size_in_bytes: ib_bytes.len() as u32,
                format: dxgi_fmt,
            };
            unsafe {
                ((*cl.vtbl).ia_set_vertex_buffers)(cl.as_void_ptr(), 0, 1, &vbv);
                ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &ibv);
                ((*cl.vtbl).ia_set_primitive_topology)(
                    cl.as_void_ptr(),
                    D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
                );
                ((*cl.vtbl).draw_indexed_instanced)(cl.as_void_ptr(), 3, 1, 0, -1, 0);
            }
            let events = host.events.lock().unwrap().clone();
            assert!(events.iter().any(|e| e == "draw vc=6 ic=1 fv=0 fi=0"));
            assert_eq!(
                events.last().unwrap(),
                &format!("set_vb slot=0 buf={}", opaque_buffer_id(h_vb))
            );
            let buf_id = cl.state.recording.lock().unwrap().scratch_buffers[0];
            let data = host
                .uploaded_buffers
                .lock()
                .unwrap()
                .get(&buf_id)
                .unwrap()
                .clone();
            assert_eq!(f32::from_le_bytes(data[40..44].try_into().unwrap()), 0.0);
            assert_eq!(f32::from_le_bytes(data[44..48].try_into().unwrap()), 7.0);
        }
    }

    #[test]
    fn xbox_quadlist_instanced_generates_indices_and_restores_ib() {
        let (host, buffer_addrs, cl, _pso) = make_topo_test_env(true, None, Vec::new(), Vec::new());
        let h_ib = host
            .create_buffer(&BufferDesc::new(
                16,
                BufferUsage {
                    index: true,
                    ..BufferUsage::NONE
                },
            ))
            .unwrap();
        buffer_addrs.insert(0x4000_0000, 16, h_ib);
        let orig_ib = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: 0x4000_0000,
            size_in_bytes: 16,
            format: crate::types::DXGI_FORMAT_R16_UINT,
        };
        unsafe {
            ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &orig_ib);
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
            );
            // 2 quads (8 vertices) with start_vertex = 4 -> base_vertex = 4, 12 indices.
            ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 8, 3, 4, 2);
        }
        let events = host.events.lock().unwrap().clone();
        assert!(
            events
                .iter()
                .any(|e| e == "draw_idx ic=12 inst=3 fi=0 bv=4 finst=2")
        );
        assert_eq!(
            events.last().unwrap(),
            &format!("set_ib buf={} fmt=Uint16", opaque_buffer_id(h_ib))
        );
        let ib_buf = cl.state.recording.lock().unwrap().scratch_buffers[0];
        let raw = host
            .uploaded_buffers
            .lock()
            .unwrap()
            .get(&ib_buf)
            .unwrap()
            .clone();
        let indices: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
    }

    #[test]
    fn xbox_quadlist_indexed_u16_and_u32_expands_indices_and_restores_ib() {
        // Two quads starting at start_index = 4 (leading sentinel quad skipped).
        let ib16: Vec<u8> = [99u16, 98, 97, 96, 10, 11, 12, 13, 20, 21, 22, 23]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let ib32: Vec<u8> = [99u32, 98, 97, 96, 10, 11, 12, 13, 20, 21, 22, 23]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        for (ib_bytes, dxgi_fmt, expect_fmt_dbg, elem_size) in [
            (ib16, crate::types::DXGI_FORMAT_R16_UINT, "Uint16", 2usize),
            (ib32, crate::types::DXGI_FORMAT_R32_UINT, "Uint32", 4usize),
        ] {
            let ib_base = ib_bytes.as_ptr() as usize;
            let ib_len = ib_bytes.len();
            let query: crate::exports::VirtualAllocationQueryCallback =
                Arc::new(move |addr: usize| {
                    (addr >= ib_base && addr < ib_base + ib_len).then_some(
                        crate::exports::GuestVirtualAllocation {
                            allocation_base: ib_base,
                            allocation_size: ib_len,
                            region_base: ib_base,
                            region_size: ib_len,
                            committed: true,
                            protection: 0x04,
                        },
                    )
                });
            let (host, buffer_addrs, cl, _pso) =
                make_topo_test_env(true, Some(query), Vec::new(), Vec::new());
            let h_ib = host
                .create_buffer(&BufferDesc::new(
                    ib_len as u64,
                    BufferUsage {
                        index: true,
                        ..BufferUsage::NONE
                    },
                ))
                .unwrap();
            buffer_addrs.insert(ib_base as u64, ib_len as u64, h_ib);
            let orig_ib = D3D12_INDEX_BUFFER_VIEW {
                buffer_location: ib_base as u64,
                size_in_bytes: ib_len as u32,
                format: dxgi_fmt,
            };
            unsafe {
                ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &orig_ib);
                ((*cl.vtbl).ia_set_primitive_topology)(
                    cl.as_void_ptr(),
                    D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
                );
                ((*cl.vtbl).draw_indexed_instanced)(cl.as_void_ptr(), 8, 2, 4, -3, 1);
            }
            let events = host.events.lock().unwrap().clone();
            assert!(
                events
                    .iter()
                    .any(|e| e == "draw_idx ic=12 inst=2 fi=0 bv=-3 finst=1")
            );
            assert_eq!(
                events.last().unwrap(),
                &format!("set_ib buf={} fmt={expect_fmt_dbg}", opaque_buffer_id(h_ib))
            );
            let temp_ib_id = cl.state.recording.lock().unwrap().scratch_buffers[0];
            let raw = host
                .uploaded_buffers
                .lock()
                .unwrap()
                .get(&temp_ib_id)
                .unwrap()
                .clone();
            let got: Vec<u32> = raw
                .chunks_exact(elem_size)
                .map(|c| {
                    if elem_size == 2 {
                        u32::from(u16::from_le_bytes([c[0], c[1]]))
                    } else {
                        u32::from_le_bytes(c.try_into().unwrap())
                    }
                })
                .collect();
            assert_eq!(got, vec![10, 11, 12, 10, 12, 13, 20, 21, 22, 20, 22, 23]);
        }

        // Unreadable IB falls back cleanly to plain draw_indexed without dropping the draw.
        let (host, buffer_addrs, cl, _pso) = make_topo_test_env(true, None, Vec::new(), Vec::new());
        let h_ib = host
            .create_buffer(&BufferDesc::new(
                16,
                BufferUsage {
                    index: true,
                    ..BufferUsage::NONE
                },
            ))
            .unwrap();
        buffer_addrs.insert(0x5000_0000, 16, h_ib);
        let orig_ib = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: 0x5000_0000,
            size_in_bytes: 16,
            format: crate::types::DXGI_FORMAT_R32_UINT,
        };
        unsafe {
            ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &orig_ib);
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
            );
            ((*cl.vtbl).draw_indexed_instanced)(cl.as_void_ptr(), 4, 1, 0, 0, 0);
        }
        assert!(host.uploaded_buffers.lock().unwrap().is_empty());
        assert!(
            host.events
                .lock()
                .unwrap()
                .iter()
                .any(|e| e == "draw_idx ic=4 inst=1 fi=0 bv=0 finst=0")
        );
    }

    #[test]
    fn windows_cmdlist_does_not_lower_xbox_rectlist_or_quadlist() {
        let (host, _addrs, cl, _pso) = make_topo_test_env(false, None, Vec::new(), Vec::new());
        unsafe {
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
            );
            ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
            );
            ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 4, 1, 0, 0);
        }
        assert!(host.uploaded_buffers.lock().unwrap().is_empty());
        assert_eq!(
            *host.events.lock().unwrap(),
            vec!["draw vc=3 ic=1 fv=0 fi=0", "draw vc=4 ic=1 fv=0 fi=0"]
        );
    }
}
