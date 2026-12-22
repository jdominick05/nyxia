//! `ID3D12Device` COM object and `create_device` / `d3d12_create_device` entry points.

mod descriptors;
mod pipelines;
mod resources;
mod sync;
mod vtable;
mod xbox_slots;

#[cfg(test)]
pub(crate) mod tests;

use crate::cmdlist::{BufferAddressRegistry, UmaAutoImporter};
use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_POINTER, GUID, HRESULT, IID_ID3D12DEVICE,
    IID_ID3D12DEVICE1, IID_ID3D12DEVICE2, IID_ID3D12DEVICE3, IID_ID3D12DEVICE4, IID_ID3D12DEVICE5,
    IID_ID3D12DEVICE6, IID_ID3D12DEVICE7, IID_ID3D12DEVICE8, IID_ID3D12DEVICE9, IID_ID3D12DEVICE10,
    IID_ID3D12DEVICE11, IID_ID3D12OBJECT, S_OK,
};
use crate::device_registry;
use crate::exports::{GuestMemoryPinner, GuestResourceAllocator};
use crate::fence::FenceEventSignaler;
use crate::heap::{DeferredTextureViewReaper, DescriptorRegistry};
use crate::pipeline::OwnedAugmentedRootSignature;
use crate::resource::{DualDepthUavRegistry, UploadTracker, XboxTextureGuestBacking};
use crate::shader::{InlineStaticSampler, ShaderCache};
use crate::trace::trace_device_slot;
use crate::types::{
    D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_2, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D_SHADER_MODEL_6_6, D3D12_FEATURE, D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_ARCHITECTURE1,
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_D3D12_OPTIONS5,
    D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_ARCHITECTURE,
    D3D12_FEATURE_DATA_ARCHITECTURE1, D3D12_FEATURE_DATA_D3D12_OPTIONS,
    D3D12_FEATURE_DATA_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS5,
    D3D12_FEATURE_DATA_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS12,
    D3D12_FEATURE_DATA_EXISTING_HEAPS, D3D12_FEATURE_DATA_FEATURE_LEVELS,
    D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT,
    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS, D3D12_FEATURE_DATA_ROOT_SIGNATURE,
    D3D12_FEATURE_DATA_SHADER_CACHE, D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_EXISTING_HEAPS,
    D3D12_FEATURE_FEATURE_LEVELS, D3D12_FEATURE_FORMAT_SUPPORT,
    D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
    D3D12_FEATURE_ROOT_SIGNATURE, D3D12_FEATURE_SHADER_CACHE, D3D12_FEATURE_SHADER_MODEL,
    D3D12_FORMAT_SUPPORT1_BLENDABLE, D3D12_FORMAT_SUPPORT1_BUFFER,
    D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
    D3D12_FORMAT_SUPPORT1_DISPLAY, D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER,
    D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER, D3D12_FORMAT_SUPPORT1_MIP,
    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET,
    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE, D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
    D3D12_FORMAT_SUPPORT1_SHADER_LOAD, D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE,
    D3D12_FORMAT_SUPPORT1_TEXTURE1D, D3D12_FORMAT_SUPPORT1_TEXTURE2D,
    D3D12_FORMAT_SUPPORT1_TEXTURE3D, D3D12_FORMAT_SUPPORT1_TEXTURECUBE,
    D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW, D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE, D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX, D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD,
    D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE, D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE,
    DXGI_FORMAT, DXGI_FORMAT_B4G4R4A4_UNORM, DXGI_FORMAT_B5G5R5A1_UNORM, DXGI_FORMAT_B5G6R5_UNORM,
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8X8_UNORM,
    DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC1_UNORM_SRGB,
    DXGI_FORMAT_BC2_UNORM, DXGI_FORMAT_BC2_UNORM_SRGB, DXGI_FORMAT_BC3_UNORM,
    DXGI_FORMAT_BC3_UNORM_SRGB, DXGI_FORMAT_BC4_SNORM, DXGI_FORMAT_BC4_UNORM,
    DXGI_FORMAT_BC5_SNORM, DXGI_FORMAT_BC5_UNORM, DXGI_FORMAT_BC6H_SF16, DXGI_FORMAT_BC6H_UF16,
    DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_BC7_UNORM_SRGB, DXGI_FORMAT_D16_UNORM_S8_UINT,
    DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32A32_FLOAT,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{HostGpu, TextureId, TextureViewId};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use vtable::{DEVICE_VTBL, XBOX_DEVICE_VTBL};

pub(crate) use pipelines::exceeds_host_spirv_word_budget;
pub use pipelines::{
    DEFAULT_MAX_HOST_SPIRV_WORDS, max_host_spirv_words, parse_max_host_spirv_words,
};
#[allow(unused_imports)]
pub(crate) use pipelines::{dev_create_pipeline_state, sanitize_d3d12_depth_state};
pub(crate) use sync::dev_xbox_get_resource_allocation_info1;
pub use vtable::{
    ID3D12DeviceSlot62Fn, ID3D12DeviceSlot73Fn, ID3D12DeviceSlot78Fn, ID3D12DeviceSlot79Fn,
    ID3D12DeviceVtbl,
};
#[allow(unused_imports)]
pub(crate) use xbox_slots::dev_xbox_create_compute_pipeline_state_x;
pub(crate) use xbox_slots::{
    dev_xbox_create_committed_resource3, dev_xbox_create_pipeline_state,
    dev_xbox_create_placed_resource_x, dev_xbox_wait_frame_event_x,
};

#[cfg(test)]
use crate::allocator::new_command_allocator;
#[cfg(test)]
use crate::cmdlist::{
    MAX_UMA_AUTO_IMPORT_WINDOW, compute_uma_auto_import_window, new_command_list,
};
#[cfg(test)]
use crate::com::{E_FAIL, E_NOTIMPL, E_OUTOFMEMORY, IUnknownVtbl, S_FALSE};
#[cfg(test)]
use crate::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, HeapCpuBacking,
    MAX_DESCRIPTOR_HEAP_DESCRIPTORS, RegistryInsertError, UavTextureSubresource,
    new_descriptor_heap, new_memory_heap, try_alloc_descriptor_heap_mirror,
    try_alloc_descriptor_heap_storage,
};
#[cfg(test)]
use crate::pipeline::{GraphicsPipelineTemplate, ID3D12PipelineState};
#[cfg(test)]
use crate::placement::DescriptorPlacementExtension;
#[cfg(test)]
use crate::resource::{DualDepthUavState, ID3D12Resource, ResourceHandle, new_resource};
#[cfg(test)]
use crate::root_sig::{NyrsRootSignature, new_root_signature};
#[cfg(test)]
use crate::trace::{
    PsoDiagEvent, PsoFailureCategory, PsoTraceStage, XboxCreateSrvXInlineMeta,
    snapshot_gpu_execution_milestones,
};
#[cfg(test)]
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_QUEUE_DESC,
    D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_DESC,
    D3D12_DEPTH_STENCIL_DESC1, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_DSV_DIMENSION_TEXTURE2D,
    D3D12_DSV_DIMENSION_TEXTURE2DARRAY, D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD, D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_ALLOCATION_INFO1,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RT_FORMAT_ARRAY,
    D3D12_SAMPLER_DESC, D3D12_SHADER_BYTECODE, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_TEXTURE2D,
    D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_SRV_DIMENSION_TEXTURECUBE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT_R16_TYPELESS,
    DXGI_FORMAT_R16_UNORM_X8_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS,
    DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_X16_TYPELESS_G8_UINT,
    DXGI_SAMPLE_DESC, d3d12_topology_type_to_gantry, dxgi_format_block_info,
    dxgi_resource_to_format, dxgi_to_format,
};
#[cfg(test)]
use descriptors::{
    DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
    DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
    create_descriptor_heap_inner_with_probe, depth_stencil_plane_srv_format, dev_copy_descriptors,
    dev_copy_descriptors_simple, dev_create_constant_buffer_view, dev_create_descriptor_heap,
    dev_create_render_target_view, dev_create_sampler, dev_create_unordered_access_view,
    resolve_descriptor_destination, resolve_dual_uav_storage_format,
    resolve_or_auto_import_xbox_host_address, srv_aspect_for_format, validate_descriptor_heap_desc,
};
#[cfg(test)]
use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorKind};
#[cfg(test)]
use gantry_host_api::pipeline::{DepthState, RenderTargetState, ShaderStage};
#[cfg(test)]
use gantry_host_api::resource::{
    BufferUsage, MemoryClass, ResourceState, TextureAspect, TextureUsage,
};
#[cfg(test)]
use pipelines::{
    CreatePipelineStateTrace, STREAM_ALIGN, create_compute_pipeline_state_object_with_budget,
    create_graphics_pipeline_state_object_with_budget, dev_create_compute_pipeline_state,
    dev_create_graphics_pipeline_state, get_or_create_augmented_root_signature,
    graphics_pso_validation_failure_events, parse_pipeline_state_stream,
};
#[cfg(test)]
use resources::{GantryResourceDesc, dev_create_reserved_resource2};
#[cfg(test)]
use std::sync::OnceLock;
#[cfg(test)]
use sync::{estimate_texture_size, resource_alloc_info_for_desc, xbox_fallback_format_block_info};
#[cfg(test)]
use xbox_slots::{
    XboxCreateSrvXTrace, allocate_frame_pipeline_token, compute_placed_buffer_import_size,
    dev_xbox_create_shader_resource_view_x, dev_xbox_create_unordered_access_view_x,
    xbox_create_shader_resource_view_x_inner, xbox_slot133_dual_depth_uav_desc,
};

/// Creation origin of an `ID3D12Device`, selecting Windows vs Xbox slot-48 semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceOrigin {
    /// Created through the Windows `D3D12CreateDevice` path (public 80-slot layout).
    Windows,
    /// Created through `D3D12XboxCreateDevice` (console slot-48 queue-creation extension).
    Xbox,
}

/// Recorded Xbox-origin slot-74 virtual memory GPU page mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XboxVirtualMemoryMapping {
    /// Guest virtual base address passed to slot 74.
    pub va: u64,
    /// Number of 64 KiB pages requested.
    pub num_pages: u32,
    /// Mapped byte length (`u64::from(num_pages) * 65536`).
    pub byte_len: u64,
}

/// Registered Xbox-origin texture entry indexed by guest GPU virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureVaEntry {
    /// Backing Gantry texture handle.
    pub texture_id: TextureId,
    /// Backing Gantry texture format.
    pub format: Format,
    /// D3D12 resource dimension (`D3D12_RESOURCE_DIMENSION_TEXTURE1D/2D/3D`).
    pub dimension: u32,
    /// Texture width in texels.
    pub width: u64,
    /// Texture height in texels.
    pub height: u32,
    /// Depth (for 3D textures) or array layer count (for 1D/2D textures).
    pub depth_or_array: u16,
    /// Expanded mip level count (always `>= 1`).
    pub mip_levels: u16,
}

/// Device-scoped registry of live Xbox-origin textures keyed by guest GPU virtual address.
///
/// Textures registered by Xbox-origin `CreatePlacedResourceX` and guest-allocated committed
/// resource creation are removed before their backing host handle is destroyed (and before any
/// committed guest allocation is freed) on `ID3D12Resource::Release`, preventing stale
/// `TextureId` lookups.
#[derive(Default)]
pub struct TextureAddressRegistry {
    entries: RwLock<Vec<(u64, TextureVaEntry)>>,
}

impl TextureAddressRegistry {
    /// Register a live placed texture at `gpu_va`.
    pub fn insert(&self, gpu_va: u64, entry: TextureVaEntry) {
        if gpu_va != 0 {
            self.entries
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .push((gpu_va, entry));
        }
    }

    /// Unregister the entry matching `(gpu_va, texture_id)`.
    pub fn remove(&self, gpu_va: u64, texture_id: TextureId) {
        let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = guard
            .iter()
            .rposition(|&(va, entry)| va == gpu_va && entry.texture_id == texture_id)
        {
            guard.remove(pos);
        }
    }

    /// Look up the most recently registered placed texture at `gpu_va`.
    pub fn resolve(&self, gpu_va: u64) -> Option<TextureVaEntry> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        guard
            .iter()
            .rev()
            .find(|&&(va, _)| va == gpu_va)
            .map(|&(_, entry)| entry)
    }
}

/// Cache key for device-owned textures synthesized inline by Xbox-origin
/// `CreateShaderResourceViewX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct InlineTextureKey {
    guest_va: u64,
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    format: Format,
    layout: u32,
    unordered_access: bool,
}

/// Device-wide coalesced set of pairwise-disjoint, non-adjacent half-open `[start, end)` guest
/// virtual-address intervals targeted by `ID3D12CommandQueue::UpdatePageMappingsX`.
///
/// Intervals are monotonic (never removed on `Unmap`), so once a page subrange is dynamically
/// remapped, `UmaAutoImporter` and `CreatePlacedResourceX` keep overlapping views on
/// transient-pinned `GuestVaSync` while leaving non-remapped portions of the same `MEM_PHYSICAL`
/// reservation eligible for zero-copy `import_host_buffer`.
///
/// Invariant: every entry `(s, e)` in `intervals` satisfies `s < e`, and consecutive entries
/// `(s1, e1)`, `(s2, e2)` satisfy `e1 < s2` (overlapping and adjacent intervals are coalesced).
///
/// Lock order: acquire `SparseRemappedReservations` (read or write) BEFORE
/// `UmaAutoImporter::imported_regions` (which precedes any leaf evictable placed-import mutex),
/// and never hold a write lock across guest queries or host GPU calls.
#[derive(Default)]
pub(crate) struct SparseRemappedIntervalSet {
    intervals: RwLock<BTreeMap<u64, u64>>,
}

/// Shared device-wide handle to the coalesced [`SparseRemappedIntervalSet`].
pub(crate) type SparseRemappedReservations = Arc<SparseRemappedIntervalSet>;

impl SparseRemappedIntervalSet {
    /// Acquire a read guard on the underlying interval map, recovering from lock poison.
    pub(crate) fn read(&self) -> std::sync::RwLockReadGuard<'_, BTreeMap<u64, u64>> {
        self.intervals.read().unwrap_or_else(|p| p.into_inner())
    }

    /// Insert a single half-open `[start, end)` interval into `map`, coalescing overlapping or
    /// adjacent intervals to maintain the pairwise-disjoint non-adjacent invariant.
    fn insert_locked(map: &mut BTreeMap<u64, u64>, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let mut merged_start = start;
        let mut merged_end = end;
        if let Some((&prev_start, &prev_end)) = map.range(..=start).next_back()
            && prev_end >= start
        {
            if prev_end >= end {
                return;
            }
            merged_start = prev_start;
            merged_end = end;
        }
        let scan_end = merged_end;
        let mut to_remove = Vec::new();
        for (&s, &e) in map.range(merged_start..=scan_end) {
            if e > merged_end {
                merged_end = e;
            }
            to_remove.push(s);
        }
        for key in to_remove {
            map.remove(&key);
        }
        map.insert(merged_start, merged_end);
    }

    /// Record half-open `[start, end)` intervals targeted by `UpdatePageMappingsX`, coalescing
    /// any overlapping or adjacent ranges under a single write lock.
    pub(crate) fn record_ranges(&self, ranges: &[(u64, u64)]) {
        if ranges.iter().all(|&(start, end)| start >= end) {
            return;
        }
        let mut guard = self.intervals.write().unwrap_or_else(|p| p.into_inner());
        for &(start, end) in ranges {
            Self::insert_locked(&mut guard, start, end);
        }
    }

    /// Return `true` if `[start, start + len)` overlaps any recorded sparse-remapped interval.
    ///
    /// Runs in `O(log N)` using the pairwise-disjoint invariant of `map`.
    pub(crate) fn overlaps_locked(map: &BTreeMap<u64, u64>, start: u64, len: u64) -> bool {
        if map.is_empty() || len == 0 {
            return false;
        }
        let Some(end) = start.checked_add(len) else {
            // Fail closed on overflow: check whether any interval reaches or starts at `>= start`.
            return map
                .range(..=start)
                .next_back()
                .is_some_and(|(_, &prev_end)| prev_end > start)
                || map.range(start..).next().is_some();
        };
        map.range(..end)
            .next_back()
            .is_some_and(|(_, &prev_end)| prev_end > start)
    }

    /// Return `true` if `[start, start + len)` overlaps any recorded sparse-remapped interval.
    pub(crate) fn overlaps(&self, start: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let guard = self.read();
        Self::overlaps_locked(&guard, start, len)
    }

    /// Trim a candidate `align`-aligned slab window `[win_start, win_end)` inward against the
    /// nearest preceding and following sparse-remapped intervals in `map`.
    ///
    /// Each blocking sparse interval is expanded outward to `align` boundaries before clipping so
    /// the returned `(clipped_start, clipped_end)` never shares an `align`-sized block with a
    /// remapped page while still covering `[guest_va, guest_va + min_span.max(1))`.
    ///
    /// Returns `None` if `[guest_va, guest_va + min_span.max(1))` (or the minimum `align`-aligned
    /// block containing it) overlaps any recorded sparse interval, or if inputs are invalid.
    pub(crate) fn clip_window_locked(
        map: &BTreeMap<u64, u64>,
        guest_va: u64,
        min_span: u64,
        win_start: u64,
        win_end: u64,
        align: u64,
    ) -> Option<(u64, u64)> {
        if guest_va == 0 || align == 0 || !align.is_power_of_two() {
            return None;
        }
        let req_span = min_span.max(1);
        let req_end = guest_va.checked_add(req_span)?;
        if win_start == 0
            || win_start > guest_va
            || req_end > win_end
            || !win_start.is_multiple_of(align)
            || !win_end.is_multiple_of(align)
        {
            return None;
        }
        if map.is_empty() {
            return Some((win_start, win_end));
        }
        let align_mask = align - 1;
        let clipped_start = if let Some((_, &prev_end)) = map.range(..=guest_va).next_back() {
            if prev_end > guest_va {
                return None;
            }
            let prev_end_aligned = prev_end.checked_next_multiple_of(align)?;
            win_start.max(prev_end_aligned)
        } else {
            win_start
        };
        let clipped_end = if let Some((&next_start, _)) = map
            .range((
                std::ops::Bound::Excluded(guest_va),
                std::ops::Bound::Unbounded,
            ))
            .next()
        {
            if next_start < req_end {
                return None;
            }
            let next_start_aligned = next_start & !align_mask;
            win_end.min(next_start_aligned)
        } else {
            win_end
        };
        if clipped_start > guest_va
            || req_end > clipped_end
            || clipped_start >= clipped_end
            || !clipped_start.is_multiple_of(align)
            || !clipped_end.is_multiple_of(align)
        {
            return None;
        }
        Some((clipped_start, clipped_end))
    }

    /// Trim `[win_start, win_end)` inward against recorded sparse-remapped intervals under a read
    /// lock.
    pub(crate) fn clip_window(
        &self,
        guest_va: u64,
        min_span: u64,
        win_start: u64,
        win_end: u64,
        align: u64,
    ) -> Option<(u64, u64)> {
        let guard = self.read();
        Self::clip_window_locked(&guard, guest_va, min_span, win_start, win_end, align)
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Vec<(u64, u64)> {
        self.read().iter().map(|(&s, &e)| (s, e)).collect()
    }
}

/// Return `true` if any tracked guest virtual allocation overlapping `[addr .. addr + size)` is a
/// `MEM_PHYSICAL` reservation whose `allocation_base` differs from `allowed_physical_base`.
///
/// Used to prevent alignment rounding tails from bleeding across a `MEM_PHYSICAL` reservation
/// boundary (or from a non-physical buffer into an adjacent `MEM_PHYSICAL` reservation when
/// `allowed_physical_base` is `None`).
pub(crate) fn range_touches_other_physical_allocation(
    query: &crate::exports::VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
    allowed_physical_base: Option<usize>,
) -> bool {
    if addr == 0 || size == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    let mut cursor = addr;
    while cursor < end {
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            return false;
        };
        let Some(info) = query(cursor_usize) else {
            return false;
        };
        if info.is_physical && Some(info.allocation_base) != allowed_physical_base {
            return true;
        }
        let region_base = info.region_base as u64;
        let next = match region_base.checked_add(info.region_size as u64) {
            Some(region_end)
                if info.region_size != 0 && cursor >= region_base && region_end > cursor =>
            {
                region_end
            }
            _ => {
                let alloc_base = info.allocation_base as u64;
                match alloc_base.checked_add(info.allocation_size as u64) {
                    Some(alloc_end)
                        if info.allocation_size != 0
                            && cursor >= alloc_base
                            && alloc_end > cursor =>
                    {
                        alloc_end
                    }
                    _ => return false,
                }
            }
        };
        cursor = next;
    }
    false
}

/// Inner state of `ID3D12Device`.
pub struct DeviceState {
    /// Backing Gantry `HostGpu`.
    pub host: Arc<dyn HostGpu>,
    /// BLAKE3 shader module cache.
    pub shader_cache: Arc<ShaderCache>,
    /// Descriptor heap registry.
    pub descriptors: Arc<DescriptorRegistry>,
    /// Live upload buffer tracker.
    pub upload_tracker: Arc<UploadTracker>,
    /// Buffer GPU VA registry.
    pub buffer_addrs: Arc<BufferAddressRegistry>,
    /// Xbox-origin texture GPU VA registry (placed and guest-allocated committed textures).
    pub texture_addrs: Arc<TextureAddressRegistry>,
    /// Live Xbox slot-133 dual depth+UAV companion texture states keyed by primary `depth_id`.
    pub dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    /// Device-owned textures synthesized inline by Xbox-origin `CreateShaderResourceViewX` and
    /// `CreateUnorderedAccessViewX`, paired with their optional guest UMA upload backing.
    pub(crate) xbox_inline_textures:
        Mutex<HashMap<InlineTextureKey, (TextureVaEntry, Option<Arc<XboxTextureGuestBacking>>)>>,
    /// Device-owned texture views created over `xbox_inline_textures`, destroyed before them on drop.
    pub(crate) xbox_inline_texture_views: Mutex<Vec<TextureViewId>>,
    /// Deferred destruction queue for previously-exposed RTV/DSV texture views overwritten or
    /// released while open or in-flight command lists may still reference them.
    pub deferred_view_reaper: Arc<DeferredTextureViewReaper>,
    /// Optional host event signaler for `ID3D12Fence::SetEventOnCompletion`.
    pub event_signaler: Option<FenceEventSignaler>,
    /// Optional guest virtual-allocation query for `ID3D12Device3::OpenExistingHeapFromAddress`.
    pub virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    /// Optional guest allocator for committed-resource creation (slots 27 and 127).
    pub resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    /// Optional guest virtual-memory pinner gating zero-copy host buffer imports.
    pub memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    /// Origin of this device; selects Windows vs Xbox slot-48/61/73/74/78/79 semantics.
    pub device_origin: DeviceOrigin,
    /// Last Xbox-origin slot-78 `SetFrameIntervalX` period in microseconds (`0` before first call).
    pub xbox_frame_interval_us: AtomicU32,
    /// Last Xbox-origin slot-78 `SetFrameIntervalX` maximum frame latency.
    pub xbox_frame_latency: AtomicU32,
    /// Accepted Xbox-origin slot-79 `ScheduleFrameEventX` calls recorded on this device.
    pub xbox_frame_event_count: AtomicU32,
    /// Monotonic counter backing Xbox-origin slot-80 `WaitFrameEventX` pipeline tokens.
    pub(crate) frame_pipeline_token: AtomicU64,
    /// Virtual memory ranges registered via Xbox-origin slot 74.
    pub xbox_virtual_mappings: Mutex<Vec<XboxVirtualMemoryMapping>>,
    /// Shared Xbox UMA guest-VA auto-importer retaining pins until after `wait_idle()` and
    /// `destroy_buffer()` across both this device and any live Xbox command lists.
    pub(crate) uma_importer: Arc<UmaAutoImporter>,
    /// Shared set of `MEM_PHYSICAL` reservation bases targeted by `UpdatePageMappingsX`,
    /// synchronized with `uma_importer` and every queue created from this device.
    pub(crate) sparse_reservations: SparseRemappedReservations,
    /// Device-wide active imported host-buffer range tracker enforcing non-overlap across
    /// committed, placed, and auto-imported host buffers.
    pub(crate) active_host_imports: Arc<crate::resource::ActiveHostImportRegistry>,
    /// Device-owned augmented root signatures appending synthetic static samplers
    /// for shaders with compile-time inline `SQ_IMG_SAMP` descriptors.
    ///
    /// Shared via `Arc<OwnedAugmentedRootSignature>` with every live
    /// `GraphicsPipelineTemplate` using it so releasing the device before a PSO
    /// drops cannot invalidate lazy per-topology variants.
    pub(crate) inline_sampler_root_sigs:
        Mutex<HashMap<(Vec<u8>, Vec<InlineStaticSampler>), Arc<OwnedAugmentedRootSignature>>>,
    /// Exact heap address of this COM object as registered in the live-device registry.
    ///
    /// Kept private so registration cannot be bypassed by external literal construction.
    com_this: AtomicUsize,
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            device_registry::unregister_device(this as *mut c_void);
        }
        let inline_root_sigs = self
            .inline_sampler_root_sigs
            .get_mut()
            .unwrap_or_else(|p| p.into_inner());
        // Dropping the device's `Arc` releases each signature immediately if no
        // live PSO/template still references it, or defers destruction until the
        // last referencing `GraphicsPipelineTemplate` drops.
        inline_root_sigs.clear();
        let deferred_views = self.deferred_view_reaper.take_for_device_drop();
        let inline_views = self
            .xbox_inline_texture_views
            .get_mut()
            .unwrap_or_else(|p| p.into_inner());
        let inline_textures = self
            .xbox_inline_textures
            .get_mut()
            .unwrap_or_else(|p| p.into_inner());
        if !deferred_views.is_empty() || !inline_views.is_empty() || !inline_textures.is_empty() {
            if self.host.wait_idle().is_ok() {
                for view in deferred_views {
                    self.host.destroy_texture_view(view);
                }
                for view in inline_views.drain(..) {
                    self.host.destroy_texture_view(view);
                }
                for (_, (entry, backing)) in inline_textures.drain() {
                    let can_destroy = backing
                        .as_ref()
                        .is_none_or(|b| b.destroy_host_resources(&*self.host));
                    if can_destroy {
                        self.host.destroy_texture(entry.texture_id);
                    }
                }
            } else {
                self.deferred_view_reaper.mark_quiesce_failed();
                for (_, (_, backing)) in inline_textures.drain() {
                    if let Some(b) = backing.as_ref() {
                        b.mark_destroyed();
                    }
                }
                inline_views.clear();
            }
        }
        let reaper = self.upload_tracker.staging_reaper();
        if Arc::strong_count(&self.upload_tracker) == 1 && Arc::strong_count(reaper) == 1 {
            reaper.drain_and_destroy(&*self.host);
        } else {
            // Surviving placed resources or queues still hold an Arc to the reaper; wait and reap
            // completed staging buffers now and defer fence destruction to Drop on the last Arc.
            reaper.reap_and_wait_all(&*self.host);
        }
    }
}

impl ComImpl for DeviceState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE,
        IID_ID3D12DEVICE1,
        IID_ID3D12DEVICE2,
        IID_ID3D12DEVICE3,
        IID_ID3D12DEVICE4,
        IID_ID3D12DEVICE5,
        IID_ID3D12DEVICE6,
        IID_ID3D12DEVICE7,
        IID_ID3D12DEVICE8,
        IID_ID3D12DEVICE9,
        IID_ID3D12DEVICE10,
        IID_ID3D12DEVICE11,
    ];
}

/// `ID3D12Device` COM object type.
pub type ID3D12Device = ComObject<ID3D12DeviceVtbl, DeviceState>;

/// Create a new `ID3D12Device` COM object backed by `host`.
pub fn create_device(host: Arc<dyn HostGpu>) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks(host, None, None)
}

/// Create a new `ID3D12Device` COM object with an optional Win32 event signaler
/// callback invoked by `ID3D12Fence::SetEventOnCompletion`.
pub fn create_device_with_event_signaler(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks(host, event_signaler, None)
}

/// Create a new `ID3D12Device` COM object with an optional Win32 event signaler
/// callback and an optional guest virtual-allocation query for
/// `ID3D12Device3::OpenExistingHeapFromAddress`.
pub fn create_device_with_callbacks(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks_and_origin(
        host,
        event_signaler,
        virtual_allocation_query,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    )
}

/// Create a new `ID3D12Device` COM object for the requested creation origin.
///
/// Windows-origin devices use the public 80-slot vtable including
/// `ID3D12Device3::OpenExistingHeapFromAddress` at slot 48. Xbox-origin devices use the
/// console slot-48 queue-creation extension (`CreateCommandQueueX`) selected by
/// `D3D12XboxCreateDevice`.
pub(crate) fn create_device_with_callbacks_and_origin(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    dirty_page_tracker: Option<Arc<dyn crate::exports::DirtyPageTracker>>,
    device_origin: DeviceOrigin,
) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks_and_origin_and_shader_cache(
        host,
        event_signaler,
        virtual_allocation_query,
        resource_allocator,
        memory_pinner,
        dirty_page_tracker,
        None,
        device_origin,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_device_with_callbacks_and_origin_and_shader_cache(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    dirty_page_tracker: Option<Arc<dyn crate::exports::DirtyPageTracker>>,
    shader_cache: Option<Arc<ShaderCache>>,
    device_origin: DeviceOrigin,
) -> ComPtr<ID3D12Device> {
    let vtbl: &'static ID3D12DeviceVtbl = match device_origin {
        DeviceOrigin::Windows => &DEVICE_VTBL,
        DeviceOrigin::Xbox => &XBOX_DEVICE_VTBL,
    };
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let active_host_imports = Arc::new(crate::resource::ActiveHostImportRegistry::default());
    let sparse_reservations = SparseRemappedReservations::default();
    let upload_tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(
        &host,
        dirty_page_tracker,
    ));
    let uma_importer = Arc::new(
        UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            virtual_allocation_query.clone(),
            memory_pinner.clone(),
            device_origin == DeviceOrigin::Xbox,
        )
        .with_active_host_imports(Arc::clone(&active_host_imports))
        .with_upload_tracker(Arc::clone(&upload_tracker))
        .with_sparse_reservations(Arc::clone(&sparse_reservations)),
    );
    let descriptors = Arc::new(DescriptorRegistry::new());
    if device_origin == DeviceOrigin::Xbox {
        descriptors.set_memory_hooks(virtual_allocation_query.clone(), memory_pinner.clone());
    }
    let dev = ComObject::new(
        vtbl,
        DeviceState {
            host,
            shader_cache: shader_cache.unwrap_or_else(|| Arc::new(ShaderCache::new())),
            descriptors,
            upload_tracker,
            buffer_addrs,
            texture_addrs: Arc::new(TextureAddressRegistry::default()),
            dual_depth_uav_textures: Arc::new(RwLock::new(HashMap::new())),
            xbox_inline_textures: Mutex::new(HashMap::new()),
            xbox_inline_texture_views: Mutex::new(Vec::new()),
            deferred_view_reaper: Arc::new(DeferredTextureViewReaper::new()),
            event_signaler,
            virtual_allocation_query,
            resource_allocator,
            memory_pinner,
            device_origin,
            xbox_frame_interval_us: AtomicU32::new(0),
            xbox_frame_latency: AtomicU32::new(0),
            xbox_frame_event_count: AtomicU32::new(0),
            frame_pipeline_token: AtomicU64::new(0),
            xbox_virtual_mappings: Mutex::new(Vec::new()),
            uma_importer,
            sparse_reservations,
            active_host_imports,
            inline_sampler_root_sigs: Mutex::new(HashMap::new()),
            com_this: AtomicUsize::new(0),
        },
    );
    let this = dev.as_void_ptr() as usize;
    dev.state.com_this.store(this, Ordering::Release);
    device_registry::register_device(this as *mut c_void);
    dev
}

/// Return whether `this` is a currently live `ID3D12Device` COM pointer.
///
/// Pointer-value-only diagnostic/test hook: the argument is cast to `usize` for live-device
/// registry membership and is never dereferenced.
pub fn is_active_device(this: *const c_void) -> bool {
    device_registry::is_active_device(this)
}

nyxia_guest_fn! {
/// `extern "win64"` ABI helper for `D3D12CreateDevice`-style HLE dispatch.
///
/// # Safety
/// `host_raw` must be a valid `Arc<dyn HostGpu>` pointer (borrowed as `&Arc<dyn HostGpu>`
/// or null to fail with `E_INVALIDARG`), and `pp_device` must be a valid writable pointer.
pub unsafe extern "win64" fn d3d12_create_device(
    host: *const Arc<dyn HostGpu>,
    _minimum_feature_level: u32,
    riid: *const GUID,
    pp_device: *mut *mut c_void,
) -> HRESULT {
    if pp_device.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_device = std::ptr::null_mut() };
    if host.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees `host` points to a valid `Arc<dyn HostGpu>`.
    let dev = create_device(Arc::clone(unsafe { &*host }));
    if !riid.is_null() {
        let hr =
            unsafe { ((*dev.vtbl).unknown.query_interface)(dev.as_void_ptr(), riid, pp_device) };
        drop(dev);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_device = dev.into_raw() as *mut c_void };
    S_OK
}
}

/// Number of adapter nodes exposed by the synthetic device (`GetNodeCount`).
pub(super) const DEVICE_NODE_COUNT: u32 = 1;

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_get_node_count(this: *mut c_void) -> u32 {
    trace_device_slot(7, "GetNodeCount", this);
    DEVICE_NODE_COUNT
}
}

pub(super) fn format_support_for_dxgi(format: DXGI_FORMAT) -> (u32, u32) {
    let color_rt_s1 = D3D12_FORMAT_SUPPORT1_TEXTURE1D
        | D3D12_FORMAT_SUPPORT1_TEXTURE2D
        | D3D12_FORMAT_SUPPORT1_TEXTURE3D
        | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
        | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
        | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
        | D3D12_FORMAT_SUPPORT1_MIP
        | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
        | D3D12_FORMAT_SUPPORT1_BLENDABLE
        | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE
        | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT
        | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET
        | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD;
    let uav_rw_s2 = D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
    let bc_s1 = D3D12_FORMAT_SUPPORT1_TEXTURE2D
        | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
        | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
        | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
        | D3D12_FORMAT_SUPPORT1_MIP
        | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT;

    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_DISPLAY
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2,
        ),
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => (color_rt_s1 | D3D12_FORMAT_SUPPORT1_DISPLAY, 0),
        DXGI_FORMAT_B5G6R5_UNORM | DXGI_FORMAT_B5G5R5A1_UNORM | DXGI_FORMAT_B4G4R4A4_UNORM => {
            (color_rt_s1, 0)
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2,
        ),
        DXGI_FORMAT_R32_FLOAT => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2 | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE,
        ),
        DXGI_FORMAT_R32_UINT => (
            D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TEXTURE1D
                | D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TEXTURE3D
                | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_MIP
                | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX,
        ),
        DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_D16_UNORM_S8_UINT => (
            D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_MIP
                | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD,
            0,
        ),
        DXGI_FORMAT_BC1_UNORM
        | DXGI_FORMAT_BC1_UNORM_SRGB
        | DXGI_FORMAT_BC2_UNORM
        | DXGI_FORMAT_BC2_UNORM_SRGB
        | DXGI_FORMAT_BC3_UNORM
        | DXGI_FORMAT_BC3_UNORM_SRGB
        | DXGI_FORMAT_BC4_UNORM
        | DXGI_FORMAT_BC4_SNORM
        | DXGI_FORMAT_BC5_UNORM
        | DXGI_FORMAT_BC5_SNORM
        | DXGI_FORMAT_BC6H_UF16
        | DXGI_FORMAT_BC6H_SF16
        | DXGI_FORMAT_BC7_UNORM
        | DXGI_FORMAT_BC7_UNORM_SRGB => (bc_s1, 0),
        _ => (0, 0),
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_check_feature_support(
    this: *mut c_void,
    feature: D3D12_FEATURE,
    p_feature_support_data: *mut c_void,
    feature_support_data_size: u32,
) -> HRESULT {
    trace_device_slot(13, "CheckFeatureSupport", this);
    const DXGI_ERROR_UNSUPPORTED: HRESULT = 0x887A_0004_u32 as i32;

    if p_feature_support_data.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };

    let size = feature_support_data_size as usize;
    match feature {
        D3D12_FEATURE_D3D12_OPTIONS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS {
                double_precision_float_shader_ops: 0,
                output_merger_logic_op: 0,
                min_precision_support: 0,
                tiled_resources_tier: u32::from(dev.state.host.features().sparse_resources),
                resource_binding_tier: 3,
                ps_specified_stencil_ref_supported: 1,
                typed_uav_load_additional_formats: 1,
                rovs_supported: 0,
                conservative_rasterization_tier: 0,
                max_gpu_virtual_address_bits_per_resource: 40,
                standard_swizzle_64kb_supported: 0,
                cross_node_sharing_tier: 0,
                cross_adapter_row_major_texture_supported: 0,
                vp_and_rt_array_index_from_any_shader_feeding_rasterizer_supported_without_gs_emulation: 1,
                resource_heap_tier: 2,
            };
            S_OK
        }
        D3D12_FEATURE_ARCHITECTURE => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_ARCHITECTURE>() };
            out.tile_based_renderer = 0;
            out.uma = 0;
            out.cache_coherent_uma = 0;
            S_OK
        }
        D3D12_FEATURE_ARCHITECTURE1 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE1>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_ARCHITECTURE1>() };
            out.tile_based_renderer = 0;
            out.uma = 0;
            out.cache_coherent_uma = 0;
            out.isolated_mmu = 0;
            S_OK
        }
        D3D12_FEATURE_FEATURE_LEVELS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() };
            if out.num_feature_levels == 0 || out.p_feature_levels_requested.is_null() {
                return E_INVALIDARG;
            }
            // SAFETY: Caller guarantees `num_feature_levels` elements are readable.
            let requested = unsafe {
                std::slice::from_raw_parts(
                    out.p_feature_levels_requested,
                    out.num_feature_levels as usize,
                )
            };
            let best = requested
                .iter()
                .copied()
                .filter(|&lvl| (D3D_FEATURE_LEVEL_11_0..=D3D_FEATURE_LEVEL_12_2).contains(&lvl))
                .max();
            match best {
                Some(lvl) => {
                    out.max_supported_feature_level = lvl;
                    S_OK
                }
                None => {
                    out.max_supported_feature_level = 0;
                    DXGI_ERROR_UNSUPPORTED
                }
            }
        }
        D3D12_FEATURE_FORMAT_SUPPORT => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() };
            let (s1, s2) = format_support_for_dxgi(out.format);
            out.support1 = s1;
            out.support2 = s2;
            S_OK
        }
        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS>()
            };
            let (s1, _) = format_support_for_dxgi(out.format);
            let supports_msaa = (s1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0;
            out.num_quality_levels = match out.sample_count {
                1 if s1 != 0 => 1,
                2 | 4 | 8 if supports_msaa => 1,
                _ => 0,
            };
            S_OK
        }
        D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data
                    .cast::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>()
            };
            out.max_gpu_virtual_address_bits_per_resource = 40;
            out.max_gpu_virtual_address_bits_per_process = 48;
            S_OK
        }
        D3D12_FEATURE_SHADER_MODEL => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_SHADER_MODEL>() };
            out.highest_shader_model = out.highest_shader_model.min(D3D_SHADER_MODEL_6_6);
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS1 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
                wave_ops: 0,
                wave_lane_count_min: 0,
                wave_lane_count_max: 0,
                total_lane_count: 0,
                expanded_compute_resource_states: 1,
                int64_shader_ops: 0,
            };
            S_OK
        }
        D3D12_FEATURE_ROOT_SIGNATURE => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>() };
            out.highest_version = out.highest_version.min(D3D_ROOT_SIGNATURE_VERSION_1_1);
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS5 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS5 {
                srv_only_tiled_resource_tier3: 0,
                render_passes_tier: 0,
                raytracing_tier: 0,
            };
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS7 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS7 {
                mesh_shader_tier: 0,
                sampler_feedback_tier: 0,
            };
            S_OK
        }
        D3D12_FEATURE_EXISTING_HEAPS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_EXISTING_HEAPS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_EXISTING_HEAPS>() };
            out.supported = i32::from(
                dev.state.device_origin == DeviceOrigin::Windows
                    && dev.state.host.features().placed_resources
                    && dev.state.virtual_allocation_query.is_some(),
            );
            S_OK
        }
        D3D12_FEATURE_SHADER_CACHE => {
            if dev.state.device_origin != DeviceOrigin::Windows {
                return E_INVALIDARG;
            }
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_SHADER_CACHE>() };
            out.support_flags = D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE;
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS12 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>()
            };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS12 {
                ms_primitives_pipeline_statistic_includes_culled_primitives: 0,
                enhanced_barriers_supported: 0,
                relaxed_format_casting_supported: 0,
            };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}
}

pub(super) fn return_com_interface<V: 'static, S: ComImpl>(
    ptr: ComPtr<ComObject<V, S>>,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !riid.is_null() {
        // SAFETY: `ptr` is a valid `ComObject` whose first field is `*const V`,
        // and `V`'s first field is `IUnknownVtbl`.
        let hr = unsafe {
            let vtbl = *(ptr.as_ptr() as *const *const crate::com::IUnknownVtbl);
            ((*vtbl).query_interface)(ptr.as_void_ptr(), riid, ppv)
        };
        drop(ptr);
        hr
    } else {
        // SAFETY: `ppv` checked non-null by caller.
        unsafe { *ppv = ptr.into_raw() as *mut c_void };
        S_OK
    }
}
