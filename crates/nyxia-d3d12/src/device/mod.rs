//! `ID3D12Device` COM object and `create_device` / `d3d12_create_device` entry points.

#[cfg(not(test))]
mod descriptors;
#[cfg(test)]
pub(crate) mod descriptors;
mod pipelines;
mod resources;
mod sync;
mod vtable;
pub(crate) mod xbox_slots;

#[cfg(test)]
pub(crate) mod tests;

use crate::cmdlist::{BufferAddressRegistry, GpuVaTableOwner, UmaAutoImporter, VaTableBinding};
use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_POINTER, GUID, HRESULT, IID_ID3D12DEVICE,
    IID_ID3D12DEVICE1, IID_ID3D12DEVICE2, IID_ID3D12DEVICE3, IID_ID3D12DEVICE4, IID_ID3D12DEVICE5,
    IID_ID3D12DEVICE6, IID_ID3D12DEVICE7, IID_ID3D12DEVICE8, IID_ID3D12DEVICE9, IID_ID3D12DEVICE10,
    IID_ID3D12DEVICE11, IID_ID3D12OBJECT, S_OK,
};
use crate::device_child::{DeviceChild, adopt};
use crate::device_registry;
use crate::exports::{GuestMemoryPinner, GuestResourceAllocator};
use crate::fence::FenceEventSignaler;
use crate::heap::{DeferredTextureViewReaper, DescriptorRegistry};
use crate::host_handle::{DeferredHostHandleReaper, RootSignatureOwnerMap};
use crate::resource::{
    DeferredBufferReaper, DeferredInlineTextureReaper, DeferredTextureReaper, DeviceTimeline,
    DualDepthUavRegistry, ID3D12Resource, UploadTracker, destroy_retired_buffer,
    destroy_retired_texture, fail_closed_retired_buffer, fail_closed_retired_texture,
};
#[cfg(test)]
use crate::shader::InlineStaticSampler;
use crate::shader::ShaderCache;
use crate::trace::trace_device_slot;
use crate::types::{
    D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_2, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D_SHADER_MODEL_6_6, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FEATURE, D3D12_FEATURE_ARCHITECTURE,
    D3D12_FEATURE_ARCHITECTURE1, D3D12_FEATURE_COMMAND_QUEUE_PRIORITY, D3D12_FEATURE_CROSS_NODE,
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_D3D12_OPTIONS2,
    D3D12_FEATURE_D3D12_OPTIONS3, D3D12_FEATURE_D3D12_OPTIONS4, D3D12_FEATURE_D3D12_OPTIONS5,
    D3D12_FEATURE_D3D12_OPTIONS6, D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_D3D12_OPTIONS8,
    D3D12_FEATURE_D3D12_OPTIONS9, D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_D3D12_OPTIONS13,
    D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_ARCHITECTURE,
    D3D12_FEATURE_DATA_ARCHITECTURE1, D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY,
    D3D12_FEATURE_DATA_CROSS_NODE, D3D12_FEATURE_DATA_D3D12_OPTIONS,
    D3D12_FEATURE_DATA_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS2,
    D3D12_FEATURE_DATA_D3D12_OPTIONS3, D3D12_FEATURE_DATA_D3D12_OPTIONS4,
    D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS6,
    D3D12_FEATURE_DATA_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS8,
    D3D12_FEATURE_DATA_D3D12_OPTIONS9, D3D12_FEATURE_DATA_D3D12_OPTIONS12,
    D3D12_FEATURE_DATA_D3D12_OPTIONS13, D3D12_FEATURE_DATA_D3D12_OPTIONS16,
    D3D12_FEATURE_DATA_EXISTING_HEAPS, D3D12_FEATURE_DATA_FEATURE_LEVELS,
    D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_DATA_FORMAT_SUPPORT,
    D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS,
    D3D12_FEATURE_DATA_ROOT_SIGNATURE, D3D12_FEATURE_DATA_SHADER_CACHE,
    D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_EXISTING_HEAPS, D3D12_FEATURE_FEATURE_LEVELS,
    D3D12_FEATURE_FORMAT_INFO, D3D12_FEATURE_FORMAT_SUPPORT,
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
    DXGI_FORMAT, DXGI_FORMAT_A8_UNORM, DXGI_FORMAT_B4G4R4A4_UNORM, DXGI_FORMAT_B5G5R5A1_UNORM,
    DXGI_FORMAT_B5G6R5_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
    DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, DXGI_FORMAT_BC1_UNORM,
    DXGI_FORMAT_BC1_UNORM_SRGB, DXGI_FORMAT_BC2_UNORM, DXGI_FORMAT_BC2_UNORM_SRGB,
    DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_BC3_UNORM_SRGB, DXGI_FORMAT_BC4_SNORM,
    DXGI_FORMAT_BC4_UNORM, DXGI_FORMAT_BC5_SNORM, DXGI_FORMAT_BC5_UNORM, DXGI_FORMAT_BC6H_SF16,
    DXGI_FORMAT_BC6H_UF16, DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_BC7_UNORM_SRGB,
    DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_D24_UNORM_S8_UINT,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_SINT,
    DXGI_FORMAT_R8_SNORM, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_SINT,
    DXGI_FORMAT_R8G8_SNORM, DXGI_FORMAT_R8G8_UINT, DXGI_FORMAT_R8G8_UNORM,
    DXGI_FORMAT_R8G8B8A8_SINT, DXGI_FORMAT_R8G8B8A8_SNORM, DXGI_FORMAT_R8G8B8A8_UINT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
    DXGI_FORMAT_R10G10B10A2_UINT, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R11G11B10_FLOAT,
    DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_SINT, DXGI_FORMAT_R16_SNORM, DXGI_FORMAT_R16_UINT,
    DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16_SINT,
    DXGI_FORMAT_R16G16_SNORM, DXGI_FORMAT_R16G16_UINT, DXGI_FORMAT_R16G16_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_SINT, DXGI_FORMAT_R16G16B16A16_SNORM,
    DXGI_FORMAT_R16G16B16A16_UINT, DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_FORMAT_R24G8_TYPELESS,
    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32_SINT,
    DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    DXGI_FORMAT_R32G32B32A32_SINT, DXGI_FORMAT_R32G32B32A32_UINT, dxgi_format_block_info,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{HostGpu, TextureId};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use vtable::{DEVICE_VTBL, XBOX_DEVICE_VTBL};

pub use pipelines::{
    DEFAULT_MAX_HOST_SPIRV_WORDS, max_host_spirv_words, parse_max_host_spirv_words,
};
#[allow(unused_imports)]
pub(crate) use pipelines::{dev_create_pipeline_state, sanitize_d3d12_depth_state};
pub(crate) use pipelines::{
    exceeds_host_spirv_word_budget, peek_paired_ps_param_widths, synthesize_empty_fragment_spirv,
};
pub use resources::{
    DEFAULT_INLINE_TEXTURE_BUDGET_BYTES, DEFAULT_INLINE_TEXTURE_MAX_ENTRIES, InlineTextureCache,
    parse_inline_texture_budget_bytes, parse_inline_texture_max_entries,
};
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
use crate::resource::{DualDepthUavState, ResourceHandle, new_resource};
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
    DXGI_FORMAT_R16_UNORM_X8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN,
    DXGI_FORMAT_X16_TYPELESS_G8_UINT, DXGI_SAMPLE_DESC, d3d12_topology_type_to_gantry,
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
    entries: RwLock<HashMap<u64, Vec<TextureVaEntry>>>,
}

impl TextureAddressRegistry {
    /// Register a live placed texture at `gpu_va`.
    pub fn insert(&self, gpu_va: u64, entry: TextureVaEntry) {
        if gpu_va != 0 {
            self.entries
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .entry(gpu_va)
                .or_default()
                .push(entry);
        }
    }

    /// Unregister the entry matching `(gpu_va, texture_id)`.
    pub fn remove(&self, gpu_va: u64, texture_id: TextureId) {
        let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
        if let Some(bucket) = guard.get_mut(&gpu_va) {
            if let Some(pos) = bucket
                .iter()
                .rposition(|entry| entry.texture_id == texture_id)
            {
                bucket.remove(pos);
            }
            if bucket.is_empty() {
                guard.remove(&gpu_va);
            }
        }
    }

    /// The guest address and entry of a registered texture. A linear search, for diagnostics.
    pub(crate) fn find(&self, texture_id: TextureId) -> Option<(u64, TextureVaEntry)> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        guard.iter().find_map(|(&gpu_va, bucket)| {
            let entry = bucket.iter().rev().find(|e| e.texture_id == texture_id)?;
            Some((gpu_va, *entry))
        })
    }

    /// Look up the most recently registered placed texture at `gpu_va`.
    pub fn resolve(&self, gpu_va: u64) -> Option<TextureVaEntry> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        guard.get(&gpu_va).and_then(|bucket| bucket.last().copied())
    }

    /// Number of distinct live guest virtual addresses currently tracked.
    #[cfg(test)]
    pub(crate) fn bucket_count(&self) -> usize {
        self.entries.read().unwrap_or_else(|p| p.into_inner()).len()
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
///
/// `#[repr(C, align(16))]` freezes field order so the private inline ABI header occupies
/// COM `+0x10..+0x58` (the object header is 16 bytes, `state` at `+0x10`).
#[repr(C, align(16))]
pub struct DeviceState {
    /// Inline ABI header at COM `+0x10..+0x18`: null CBV GPU VA read by guest inline helpers.
    ///
    /// Must stay at struct offset `0x00` so it lands at COM `+0x10`; kept private so
    /// nothing outside this module can disturb the invariant.
    xbox_inline_null_cbv_va: AtomicU64,
    /// Inline ABI header at COM `+0x18..+0x58`: sixteen 32-bit out-of-line dispatch flags.
    ///
    /// Slot `0` is always `1` (unconditionally for both origins) so guest inline helpers
    /// dispatch out-of-line through the vtable; slots `1..16` stay `0`.
    xbox_out_of_line_flags: [AtomicU32; 16],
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
    /// Bounded LRU cache and timeline-gated deferred retirement queue for device-owned textures
    /// synthesized inline by Xbox-origin `CreateShaderResourceViewX` / `CreateUnorderedAccessViewX`
    /// and their cached child texture views (`#1083`).
    pub(crate) xbox_inline_textures: Arc<InlineTextureCache>,
    /// Deferred destruction queue for previously-exposed RTV/DSV texture views overwritten or
    /// released while open or in-flight command lists may still reference them.
    pub deferred_view_reaper: Arc<DeferredTextureViewReaper>,
    /// Deferred destruction queue for host textures (and their dual-depth companions, staging
    /// buffers, and guest allocations) released while bindless descriptor heaps or open command
    /// lists may still reference child views.
    pub deferred_texture_reaper: Arc<DeferredTextureReaper>,
    /// Device-scoped monotonic submission timeline shared across queues for deferred reclamation.
    pub device_timeline: Arc<DeviceTimeline>,
    /// Deferred destruction queue for imported host buffers, pins, range guards, and guest
    /// allocations released while GPU submissions may still reference them.
    pub deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    /// Deferred destruction queue for host root signatures, compute/graphics pipelines, and
    /// shader-visible descriptor heaps released while dependent PSOs or open/in-flight command
    /// lists may still reference them.
    pub deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    /// Weak side-table mapping live host `RootSignatureId` handles to their
    /// `OwnedRootSignature` owners so `Create*PipelineState` retains base root signatures
    /// without editing `src/root_sig.rs`.
    pub(crate) root_sig_owners: Arc<RootSignatureOwnerMap>,
    /// Optional host event signaler for `ID3D12Fence::SetEventOnCompletion`.
    pub event_signaler: Option<FenceEventSignaler>,
    /// Optional guest virtual-allocation query for `ID3D12Device3::OpenExistingHeapFromAddress`.
    pub virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    /// Optional read-only guest XMem logical-extent query captured at device creation so worker
    /// threads recording command lists never lose it when thread-local context is absent.
    pub guest_logical_extent_query: Option<crate::exports::GuestLogicalExtentQueryCallback>,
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
    /// Clock-injected console frame pacer backing slots 78/79/80 and `PresentX`.
    pub frame_pacer: Arc<crate::frame_pacer::FramePacer>,
    /// Strong owner keeping the `FrameSink::request_stop` hook alive for this device's lifetime.
    pub(crate) frame_pacer_stop_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// Virtual memory ranges registered via Xbox-origin slot 74.
    pub xbox_virtual_mappings: Mutex<Vec<XboxVirtualMemoryMapping>>,
    /// Shared Xbox UMA guest-VA auto-importer retaining pins until after `wait_idle()` and
    /// `destroy_buffer()` across both this device and any live Xbox command lists.
    pub(crate) uma_importer: Arc<UmaAutoImporter>,
    /// Optional live `UpdatePageMappingsX` backing-VA alias resolver shared with
    /// `BufferAddressRegistry`, `UmaAutoImporter`, and `CreatePlacedResourceX`.
    #[allow(dead_code)]
    pub(crate) backing_alias_resolver: Option<crate::exports::BackingAliasResolver>,
    /// Optional direct ReBAR slab backing resolver (`#1075`).
    pub rebar_resolver: Option<crate::exports::RebarBackingResolver>,
    /// Optional guest allocation-origin query for `ShadowArena` slab diagnostics (`#1075`).
    pub allocation_origin_query: Option<crate::exports::GuestAllocationOriginQueryCallback>,
    /// Shared per-device ReBAR telemetry counter block (`#1075`).
    pub rebar_telemetry: Arc<crate::trace::RebarTelemetry>,
    /// Device-wide active imported host-buffer range tracker enforcing non-overlap across
    /// committed, placed, and auto-imported host buffers.
    pub(crate) active_host_imports: Arc<crate::resource::ActiveHostImportRegistry>,
    /// Device-owned augmented root signatures appending synthetic static samplers
    /// for shaders with compile-time inline `SQ_IMG_SAMP` descriptors.
    ///
    /// Shared via `Arc<OwnedRootSignature>` with every live PSO and
    /// `GraphicsPipelineTemplate` using it so releasing the device before a PSO
    /// drops cannot invalidate lazy per-topology variants.
    pub(crate) inline_sampler_root_sigs: Arc<crate::compute_translation::InlineSamplerRootSigCache>,
    /// Canonical graphics PSO registry sharing one [`GraphicsPipelineTemplate`] among identical
    /// translated PSOs (every guest `Create*` still gets a distinct COM object).
    pub(crate) graphics_pso_registry: crate::graphics_pso_registry::GraphicsPsoRegistry,
    /// Canonical mesh PSO registry (same scheme as `graphics_pso_registry`).
    pub(crate) mesh_pso_registry: crate::canonical_registry::CanonicalRegistry<
        crate::mesh_compute_templates::MeshPsoCanonicalKey,
        crate::mesh_compute_templates::MeshPipelineTemplate,
    >,
    /// Canonical compute PSO registry keyed by effective root signature, CS SPIR-V digest and CS
    /// subgroup size.
    pub(crate) compute_pso_registry: crate::canonical_registry::CanonicalRegistry<
        crate::mesh_compute_templates::ComputePsoCanonicalKey,
        crate::mesh_compute_templates::ComputePipelineTemplate,
    >,
    /// Bounded background prewarm pool (workers spawn lazily on the first accepted job and are
    /// joined when the device state drops).
    pub(crate) prewarm: crate::pipeline_prewarm::PipelinePrewarmPool,
    /// Device-scoped PSO creation-to-first-bind lead-time telemetry tracker (#1099).
    pub(crate) lead_time: Arc<crate::pipeline_lead_time::PsoLeadTimeTracker>,
    /// Shared demand-aware heavy-shader concurrency and memory-reservation gate (#1099).
    pub(crate) heavy_gate: Arc<crate::pipeline_prewarm::HeavyCompileGate>,
    /// `true` when `NYXIA_PREWARM_MESH=1` asks every newly created canonical mesh PSO to be
    /// prewarmed in the background (A/B experiment hook; the default is demand-only).
    pub(crate) prewarm_mesh: AtomicBool,
    /// Tri-state `NYXIA_PREWARM_COLD_COMPUTE` policy (`COLD_COMPUTE_AUTO` = 0,
    /// `COLD_COMPUTE_FORCE_OFF` = 1, `COLD_COMPUTE_FORCE_ON` = 2). Evaluated at enqueue time in
    /// `create_compute_pipeline_state_object_with_budget` because the usage journal attaches
    /// after device creation.
    pub(crate) prewarm_cold_compute: AtomicU8,
    /// `true` when `NYXIA_EAGER_PIPELINES=1` requested diagnostic eager host pipeline creation
    /// inside `CreateGraphicsPipelineState` instead of deferred demand materialization at the
    /// first bind/draw.
    pub(crate) eager_pipelines: AtomicBool,
    /// `true` when `NYXIA_EAGER_TRANSLATION=1` requested diagnostic create-time SPIR-V
    /// translation on Xbox-origin devices (#783). Windows-origin devices always translate at
    /// create. Implied by `eager_pipelines` (see `DeviceState::eager_translation`).
    pub(crate) eager_translation: AtomicBool,
    /// Persistent canonical PSO usage history (recorder and prewarm source). Attached once,
    /// before the first guest `Create*PipelineState`, by the runtime that loaded the journal
    /// file; stays empty when no journal is injected or `NYXIA_PIPELINE_USAGE_DISABLE=1`.
    usage_journal: std::sync::OnceLock<Arc<crate::pipeline_usage::PipelineUsageJournal>>,
    /// Lazily-allocated GPU-readable Guest-VA -> Host-BDA translation table owner and dedicated
    /// read-only zero / writable scratch-sink OOB sentinel buffers (`#933`).
    pub va_table: Arc<GpuVaTableOwner>,
    /// Device-scoped retained GPU-only shadow arena owner (`#1015`).
    pub shadow_arena: Arc<crate::cmdlist::ShadowArenaOwner>,
    /// Device-scoped RT bringup stage gate, PSO allow/deny filter, and timestamp enable flag (`#937`).
    pub rt_control: Arc<crate::rt_control::RtControlState>,
    /// Lazily-allocated bounded internal RT GPU timestamp query ring (`#937`).
    pub rt_timestamps: Arc<crate::rt_control::RtTimestampCollector>,
    /// Lazily-allocated device-scoped `u32[8]` software BVH telemetry counter buffer (`#1019`).
    /// Zero host buffers are allocated unless `bvh_telemetry_enabled` is true.
    pub bvh_telemetry: Arc<crate::rt_control::BvhTelemetryBuffer>,
    /// Device-scoped cross-queue `Wait32/64BitValueX` / `WriteBottomOfPipeX` scheduler.
    pub(crate) value_sync_scheduler: Arc<crate::queue::ValueSyncScheduler>,
    /// Shared ticket-aware pool of retired host command lists across resets, splits, and
    /// `ValueSyncScheduler` segment execution.
    pub(crate) cmdlist_pool: Arc<crate::queue::CommandListPool>,
    /// Exact heap address of this COM object as registered in the live-device registry.
    ///
    /// Kept private so registration cannot be bypassed by external literal construction.
    com_this: AtomicUsize,
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        // Leave the registry before anything is torn down, so that no object finds the device
        // and takes a reference on it while it goes.
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            device_registry::unregister_device(this as *mut c_void);
        }
        // Then stop and join the prewarm workers: they hold only the host and the reaper, and any
        // template they release must retire into the reaper before it is drained below.
        self.value_sync_scheduler.drain_and_abort_all();
        self.prewarm.shutdown();
        crate::pipeline_wait::drain(self.deferred_host_handle_reaper.id());
        crate::pipeline_lead_time::retire_global_lead_time_tracker(&self.lead_time);
        let mut inline_root_sigs = self
            .inline_sampler_root_sigs
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // Dropping the device's `Arc` retires each unreferenced signature into
        // `deferred_host_handle_reaper` so it drains under the single `wait_idle()`
        // below (after pipelines), or defers retirement until the last referencing
        // PSO/`GraphicsPipelineTemplate` drops.
        inline_root_sigs.clear();
        drop(inline_root_sigs);
        self.va_table.retire_all_for_device_drop();
        self.shadow_arena.retire_all_for_device_drop();
        let deferred_views = self.deferred_view_reaper.take_for_device_drop();
        let deferred_textures = self.deferred_texture_reaper.take_for_device_drop();
        let deferred_buffers = self.deferred_buffer_reaper.take_for_device_drop();
        let deferred_handles = self.deferred_host_handle_reaper.take_for_device_drop();
        let inline_drop = self.xbox_inline_textures.take_for_device_drop();
        let drain_uma_here =
            Arc::strong_count(&self.uma_importer) == 1 && self.uma_importer.has_pending_imports();
        let drain_rt_timestamps = self.rt_timestamps.has_allocated_host_resources();
        let drain_bvh_telemetry = Arc::strong_count(&self.bvh_telemetry) == 1
            && self.bvh_telemetry.has_allocated_host_resources();
        if !deferred_views.is_empty()
            || !deferred_textures.is_empty()
            || !deferred_buffers.is_empty()
            || !deferred_handles.is_empty()
            || !inline_drop.is_empty()
            || drain_uma_here
            || drain_rt_timestamps
            || drain_bvh_telemetry
        {
            if self.host.wait_idle().is_ok() {
                if drain_rt_timestamps {
                    self.rt_timestamps.destroy_after_quiesce();
                }
                if drain_bvh_telemetry {
                    self.bvh_telemetry.destroy_after_quiesce();
                }
                for view in deferred_views {
                    self.host.destroy_texture_view(view);
                }
                let mut dead_inline_views: std::collections::HashSet<
                    gantry_host_api::TextureViewId,
                > = inline_drop.live_views.iter().copied().collect();
                dead_inline_views.extend(inline_drop.pending_retired_views.iter().copied());
                for (_, _, view_ids, _) in &inline_drop.pending_retired {
                    dead_inline_views.extend(view_ids.iter().copied());
                }
                if !dead_inline_views.is_empty() {
                    let _ = self
                        .descriptors
                        .scrub_texture_views(&*self.host, &dead_inline_views);
                }
                for view in inline_drop.live_views {
                    self.host.destroy_texture_view(view);
                }
                for view in inline_drop.pending_retired_views {
                    self.host.destroy_texture_view(view);
                }
                for (entry, backing) in inline_drop.live_textures {
                    let can_destroy = backing
                        .as_ref()
                        .is_none_or(|b| b.destroy_host_resources(&*self.host));
                    if can_destroy {
                        self.host.destroy_texture(entry.texture_id);
                    }
                }
                let mut retired_destroyed_count = 0u64;
                let mut retired_destroyed_bytes = 0u64;
                let mut retired_failed_count = 0u64;
                let mut retired_failed_bytes = 0u64;
                for (tex_id, backing, view_ids, estimated_bytes) in inline_drop.pending_retired {
                    for view in view_ids {
                        self.host.destroy_texture_view(view);
                    }
                    let can_destroy = backing
                        .as_ref()
                        .is_none_or(|b| b.destroy_host_resources(&*self.host));
                    if can_destroy {
                        self.host.destroy_texture(tex_id);
                        retired_destroyed_count = retired_destroyed_count.saturating_add(1);
                        retired_destroyed_bytes =
                            retired_destroyed_bytes.saturating_add(estimated_bytes);
                    } else {
                        retired_failed_count = retired_failed_count.saturating_add(1);
                        retired_failed_bytes = retired_failed_bytes.saturating_add(estimated_bytes);
                    }
                }
                if !dead_inline_views.is_empty() {
                    self.descriptors
                        .clear_retired_texture_views(dead_inline_views);
                }
                self.xbox_inline_textures.record_drop_retired_destroyed(
                    retired_destroyed_count,
                    retired_destroyed_bytes,
                );
                self.xbox_inline_textures
                    .record_drop_retired_failed_closed(retired_failed_count, retired_failed_bytes);
                for entry in deferred_textures {
                    destroy_retired_texture(&*self.host, entry);
                }
                let dead_buffer_ranges: Vec<(u64, u64)> = deferred_buffers
                    .iter()
                    .filter_map(|e| e.host_bda_range)
                    .collect();
                if !dead_buffer_ranges.is_empty() {
                    let _ = self
                        .descriptors
                        .scrub_buffer_views(&*self.host, &dead_buffer_ranges);
                }
                for entry in deferred_buffers {
                    destroy_retired_buffer(&*self.host, entry);
                }
                deferred_handles.destroy_after_quiesce(&*self.host);
                self.deferred_host_handle_reaper
                    .finish_device_drop(&*self.host);
                if drain_uma_here {
                    self.uma_importer.drain_after_quiesce();
                }
            } else {
                self.deferred_view_reaper.mark_quiesce_failed();
                self.deferred_texture_reaper.mark_quiesce_failed();
                self.deferred_buffer_reaper.mark_quiesce_failed();
                self.deferred_host_handle_reaper.mark_quiesce_failed();
                for entry in deferred_textures {
                    fail_closed_retired_texture(entry);
                }
                for entry in deferred_buffers {
                    fail_closed_retired_buffer(entry);
                }
                for (_, backing) in inline_drop.live_textures {
                    if let Some(b) = backing.as_ref() {
                        b.mark_destroyed();
                    }
                }
                let mut retired_failed_count = 0u64;
                let mut retired_failed_bytes = 0u64;
                for (_, backing, _, estimated_bytes) in inline_drop.pending_retired {
                    retired_failed_count = retired_failed_count.saturating_add(1);
                    retired_failed_bytes = retired_failed_bytes.saturating_add(estimated_bytes);
                    if let Some(b) = backing.as_ref() {
                        b.mark_destroyed();
                    }
                }
                self.xbox_inline_textures
                    .record_drop_retired_failed_closed(retired_failed_count, retired_failed_bytes);
                if drain_uma_here {
                    self.uma_importer.fail_closed_on_quiesce_failure();
                }
                if drain_rt_timestamps {
                    self.rt_timestamps.fail_closed_on_quiesce_failure();
                }
                if drain_bvh_telemetry {
                    self.bvh_telemetry.fail_closed_on_quiesce_failure();
                }
            }
        } else {
            self.deferred_host_handle_reaper
                .finish_device_drop(&*self.host);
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

impl DeviceState {
    /// Whether host pipeline creation (graphics, mesh and compute) is eager
    /// (`NYXIA_EAGER_PIPELINES=1`) instead of the default deferred demand materialization at
    /// first bind/draw/dispatch.
    #[must_use]
    pub fn eager_pipelines(&self) -> bool {
        self.eager_pipelines.load(Ordering::Relaxed)
    }

    /// Override eager host pipeline creation for this device (diagnostics and tests).
    pub fn set_eager_pipelines(&self, eager: bool) {
        self.eager_pipelines.store(eager, Ordering::Relaxed);
    }

    /// Whether SPIR-V translation runs inside `Create*PipelineState`
    /// (`NYXIA_EAGER_TRANSLATION=1`, or implied by `NYXIA_EAGER_PIPELINES=1`) instead of the
    /// default deferred translation at first bind/prewarm on Xbox-origin devices. Windows-origin
    /// devices are always eager regardless of this flag; see `DeviceState::defers_translation`.
    #[must_use]
    pub fn eager_translation(&self) -> bool {
        self.eager_translation.load(Ordering::Relaxed) || self.eager_pipelines()
    }

    /// Override eager SPIR-V translation for this device (diagnostics and tests).
    pub fn set_eager_translation(&self, eager: bool) {
        self.eager_translation.store(eager, Ordering::Relaxed);
    }

    /// Whether `CreateComputePipelineState` defers SPIR-V translation to first bind/prewarm:
    /// Xbox-origin devices without an eager override. Windows-origin devices stay strictly eager
    /// and fail-closed at create.
    #[must_use]
    pub(crate) fn defers_translation(&self) -> bool {
        self.device_origin == DeviceOrigin::Xbox && !self.eager_translation()
    }

    /// Override the `NYXIA_PREWARM_MESH` experiment hook for this device (diagnostics and tests).
    pub fn set_prewarm_mesh(&self, prewarm: bool) {
        self.prewarm_mesh.store(prewarm, Ordering::Relaxed);
    }

    /// Override the `NYXIA_PREWARM_COLD_COMPUTE` hook for this device (`true` = force on,
    /// `false` = force off).
    pub fn set_prewarm_cold_compute(&self, prewarm: bool) {
        let mode = crate::pipeline_prewarm::encode_cold_compute_mode(Some(prewarm));
        self.prewarm_cold_compute.store(mode, Ordering::Relaxed);
        crate::trace::record_pso_prewarm_cold_compute_mode(u64::from(mode));
    }

    /// Reset `NYXIA_PREWARM_COLD_COMPUTE` to automatic mode (prewarm unseen cold compute PSOs
    /// only when the usage journal is absent or has zero loaded entries).
    #[cfg(test)]
    pub(crate) fn set_prewarm_cold_compute_auto(&self) {
        self.prewarm_cold_compute.store(
            crate::pipeline_prewarm::COLD_COMPUTE_AUTO,
            Ordering::Relaxed,
        );
        crate::trace::record_pso_prewarm_cold_compute_mode(u64::from(
            crate::pipeline_prewarm::COLD_COMPUTE_AUTO,
        ));
    }

    /// The attached persistent usage journal, if any.
    #[must_use]
    pub(crate) fn usage_journal(
        &self,
    ) -> Option<&Arc<crate::pipeline_usage::PipelineUsageJournal>> {
        self.usage_journal.get()
    }

    /// Read-only accessor exposing the latest published GPU VA->BDA table binding and OOB
    /// sentinel BDAs for `#934`/`#935` private root-constant binding, or `None` before first sync.
    #[must_use]
    pub fn current_va_table_binding(&self) -> Option<VaTableBinding> {
        self.va_table.current_va_table_binding()
    }

    /// Synchronize the device's immutable GPU VA->BDA table snapshot from `buffer_addrs` and
    /// return its active [`VaTableBinding`].
    pub fn sync_va_table(&self) -> gantry_host_api::GpuResult<VaTableBinding> {
        self.va_table.sync_snapshot()
    }

    /// Override the device's incremental RT stage gate, PSO allow/deny filter, and timestamp
    /// collection toggle without mutating process environment variables (for tests and tooling).
    pub fn set_rt_control(&self, cfg: crate::rt_control::RtControlConfig) {
        let was_enabled = self.rt_control.bvh_telemetry_enabled();
        if !was_enabled && cfg.bvh_telemetry_enabled {
            let _ = self.bvh_telemetry.ensure_bda(true);
        }
        self.rt_control.set_config(cfg);
    }

    /// Non-blockingly harvest completed RT timestamp slots and return this device's snapshot.
    #[must_use]
    pub fn rt_timestamps_snapshot(&self) -> crate::rt_control::RtTimestampsSnapshot {
        self.rt_timestamps.snapshot()
    }

    /// Read back cumulative software BVH telemetry counters since device creation (`#1019`),
    /// logging classified non-zero `F_va` miss samples once when `NYXIA_RT_DIAG_VALIDATE=1`
    /// (`#1140`).
    #[must_use]
    pub fn bvh_telemetry_snapshot(&self) -> Option<crate::rt_control::BvhTelemetrySnapshot> {
        let snap = self.bvh_telemetry.readback()?;
        if self.rt_control.diag_validate_enabled()
            && snap.fva_miss_sample_count > 0
            && self.bvh_telemetry.claim_miss_sample_log_once()
        {
            log_classified_fva_miss_samples(
                &snap,
                &self.buffer_addrs,
                &self.va_table,
                self.virtual_allocation_query.as_ref(),
            );
        }
        Some(snap)
    }

    /// Snapshot this device's ReBAR direct-aliasing and bypass telemetry counters (`#1075`).
    #[must_use]
    pub fn rebar_telemetry_snapshot(&self) -> crate::trace::RebarTelemetrySnapshot {
        self.rebar_telemetry.snapshot()
    }

    /// Snapshot this device's `ShadowArena` slab creation counts and bytes grouped by allocator
    /// origin (`#1075`).
    #[must_use]
    pub fn shadow_slabs_by_origin_snapshot(&self) -> crate::trace::ShadowSlabOriginSnapshot {
        self.shadow_arena.origin_stats_snapshot()
    }

    /// Snapshot this device's `ShadowArena` range-ownership and pre-submit copy flush telemetry
    /// counters (`#1066`, `#1095`).
    #[must_use]
    pub fn shadow_ownership_telemetry_snapshot(
        &self,
    ) -> crate::cmdlist::shadow_arena::ShadowOwnershipTelemetry {
        self.shadow_arena.ownership_telemetry()
    }

    /// Snapshot this device's inline Xbox texture cache residency counters (`#1083`).
    #[must_use]
    pub fn inline_texture_residency_snapshot(
        &self,
    ) -> crate::trace::InlineTextureResidencySnapshot {
        self.xbox_inline_textures.telemetry_snapshot()
    }

    /// Override this device's inline Xbox texture cache budget and entry count caps (`0` =
    /// unbounded on that axis) for diagnostics and tests (`#1083`).
    pub fn set_inline_texture_limits(&self, budget_bytes: u64, max_entries: usize) {
        self.xbox_inline_textures
            .set_limits(budget_bytes, max_entries);
    }

    /// Non-blockingly reap any evicted inline Xbox textures whose timeline fence and recording
    /// epoch have completed (`#1083`).
    pub fn reap_retired_inline_textures(&self) -> usize {
        self.xbox_inline_textures.reap_completed(&*self.host)
    }

    /// Snapshot combined ReBAR, `ShadowArena` slab-origin, and inline texture residency telemetry
    /// for this device (`#1075`, `#1083`).
    #[must_use]
    pub fn telemetry_summary(&self) -> crate::trace::D3D12TelemetrySummary {
        crate::trace::D3D12TelemetrySummary {
            rebar: self.rebar_telemetry_snapshot(),
            shadow_slabs_by_origin: self.shadow_slabs_by_origin_snapshot(),
            inline_textures: self.inline_texture_residency_snapshot(),
        }
    }

    /// Evict `buf_id` from `buffer_addrs` and retire it through this device's
    /// [`DeferredBufferReaper`] timeline without blocking mid-frame (`#1075`).
    ///
    /// Intended for zero-UAF retirement of allocator-owned ReBAR slab buffers.
    pub fn rebar_retire_on_timeline(
        &self,
        buf_id: gantry_host_api::BufferId,
        estimated_bytes: u64,
    ) {
        self.buffer_addrs.remove_by_id(buf_id);
        self.deferred_buffer_reaper
            .retire_buffer(&*self.host, buf_id, estimated_bytes);
    }

    /// Attach the persistent usage journal. Only the first attach wins, and nothing is attached
    /// when `NYXIA_PIPELINE_USAGE_DISABLE` is truthy (A/B diagnostic toggle). Call before any
    /// `Create*PipelineState` so every canonical template gets a usage identity. Returns `true`
    /// when the journal was attached.
    pub fn attach_usage_journal(
        &self,
        journal: Arc<crate::pipeline_usage::PipelineUsageJournal>,
    ) -> bool {
        self.attach_usage_journal_unless(journal, crate::pipeline_usage::usage_journal_disabled())
    }

    pub(crate) fn attach_usage_journal_unless(
        &self,
        journal: Arc<crate::pipeline_usage::PipelineUsageJournal>,
        disabled: bool,
    ) -> bool {
        if disabled {
            return false;
        }
        let loaded = journal.loaded_entries() as u64;
        let attached = self.usage_journal.set(Arc::clone(&journal)).is_ok();
        if attached {
            self.lead_time.attach_usage_journal(&journal);
            crate::trace::record_usage_journal_loaded(loaded);
        }
        attached
    }
}

fn log_classified_fva_miss_samples(
    snap: &crate::rt_control::BvhTelemetrySnapshot,
    buffer_addrs: &BufferAddressRegistry,
    va_table: &GpuVaTableOwner,
    virtual_allocation_query: Option<&crate::exports::VirtualAllocationQueryCallback>,
) {
    let vt = va_table
        .latest_shadow_safe_snapshot()
        .or_else(|| va_table.latest_snapshot());
    for (idx, sample) in snap.fva_miss_samples_slice().iter().enumerate() {
        let in_reg = buffer_addrs.resolve(sample.guest_va).is_some();
        let reg_wp = vt.as_ref().is_some_and(|table| {
            matches!(
                table.lookup_guest_va(sample.guest_va, u64::from(sample.access_bytes)),
                crate::cmdlist::va_table::VaLookupResult::Hit { flags, .. }
                    if (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED) != 0
            )
        });
        let (va_query, region_size) = virtual_allocation_query
            .and_then(|q| q(sample.guest_va as usize))
            .map_or(("unmapped", 0usize), |info| {
                let kind = if !info.committed {
                    "reserved"
                } else if info.is_physical {
                    "committed_physical"
                } else {
                    "committed_private"
                };
                (kind, info.region_size)
            });
        eprintln!(
            "[nyxia-rt-validate] fva_miss_sample idx={idx} kind={} va=0x{:016x} access={} in_reg={in_reg} reg_wp={reg_wp} va_query={va_query} region_bytes={region_size}",
            sample.kind_name(),
            sample.guest_va,
            sample.access_bytes,
        );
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

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::offset_of!(ID3D12Device, state) == 0x10);
    assert!(std::mem::offset_of!(DeviceState, xbox_inline_null_cbv_va) == 0x00);
    assert!(std::mem::offset_of!(DeviceState, xbox_out_of_line_flags) == 0x08);
    assert!(std::mem::size_of::<[AtomicU32; 16]>() == 0x40);
    assert!(std::mem::align_of::<DeviceState>() >= 16);
    assert!(std::mem::align_of::<ID3D12Device>() >= 16);
};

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
        None,
        resource_allocator,
        memory_pinner,
        dirty_page_tracker,
        None,
        None,
        device_origin,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_device_with_callbacks_and_origin_and_shader_cache(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    guest_logical_extent_query: Option<crate::exports::GuestLogicalExtentQueryCallback>,
    resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    dirty_page_tracker: Option<Arc<dyn crate::exports::DirtyPageTracker>>,
    shader_cache: Option<Arc<ShaderCache>>,
    backing_alias_resolver: Option<crate::exports::BackingAliasResolver>,
    device_origin: DeviceOrigin,
) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks_and_origin_and_rebar(
        host,
        event_signaler,
        virtual_allocation_query,
        guest_logical_extent_query,
        resource_allocator,
        memory_pinner,
        dirty_page_tracker,
        shader_cache,
        backing_alias_resolver,
        None,
        None,
        device_origin,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_device_with_callbacks_and_origin_and_rebar(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    guest_logical_extent_query: Option<crate::exports::GuestLogicalExtentQueryCallback>,
    resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    dirty_page_tracker: Option<Arc<dyn crate::exports::DirtyPageTracker>>,
    shader_cache: Option<Arc<ShaderCache>>,
    backing_alias_resolver: Option<crate::exports::BackingAliasResolver>,
    rebar_resolver: Option<crate::exports::RebarBackingResolver>,
    allocation_origin_query: Option<crate::exports::GuestAllocationOriginQueryCallback>,
    device_origin: DeviceOrigin,
) -> ComPtr<ID3D12Device> {
    let vtbl: &'static ID3D12DeviceVtbl = match device_origin {
        DeviceOrigin::Windows => &DEVICE_VTBL,
        DeviceOrigin::Xbox => &XBOX_DEVICE_VTBL,
    };
    let buffer_addrs = Arc::new(BufferAddressRegistry::with_backing_alias_resolver(
        backing_alias_resolver.clone(),
    ));
    let active_host_imports = Arc::new(crate::resource::ActiveHostImportRegistry::default());
    let device_timeline = Arc::new(DeviceTimeline::new());
    let deferred_buffer_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(
        &device_timeline,
    )));
    let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
        &host,
        dirty_page_tracker,
        Arc::clone(&device_timeline),
        Arc::clone(&deferred_buffer_reaper),
    ));
    let rebar_telemetry = Arc::new(crate::trace::RebarTelemetry::new());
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
        .with_device_timeline(Arc::clone(&device_timeline))
        .with_deferred_buffer_reaper(Arc::clone(&deferred_buffer_reaper))
        .with_backing_alias_resolver(backing_alias_resolver.clone())
        .with_guest_logical_extent_query(guest_logical_extent_query.clone())
        .with_rebar_resolver(rebar_resolver.clone())
        .with_allocation_origin_query(allocation_origin_query.clone())
        .with_rebar_telemetry(Arc::clone(&rebar_telemetry)),
    );
    let descriptors = Arc::new(DescriptorRegistry::new());
    if device_origin == DeviceOrigin::Xbox {
        descriptors.set_memory_hooks(virtual_allocation_query.clone(), memory_pinner.clone());
        if let Some(mode) = crate::heap::WriteTrackingMode::from_env() {
            descriptors.set_write_tracking(nyxia_os::write_track::default_write_tracker(), mode);
        }
    }
    deferred_buffer_reaper.attach_descriptors(&descriptors);
    let deferred_texture_reaper = Arc::new(DeferredTextureReaper::with_descriptors_and_timeline(
        Arc::downgrade(&descriptors),
        Arc::clone(&device_timeline),
    ));
    upload_tracker.attach_deferred_texture_reaper(&deferred_texture_reaper);
    let xbox_inline_textures = Arc::new(InlineTextureCache::from_env(
        Arc::clone(&device_timeline),
        Arc::downgrade(&descriptors),
    ));
    let inline_reaper_hook: Arc<dyn DeferredInlineTextureReaper> =
        Arc::clone(&xbox_inline_textures) as Arc<dyn DeferredInlineTextureReaper>;
    upload_tracker.attach_inline_texture_reaper(&inline_reaper_hook);
    let deferred_host_handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let heavy_gate = Arc::new(crate::pipeline_prewarm::HeavyCompileGate::from_env());
    let lead_time = Arc::new(crate::pipeline_lead_time::PsoLeadTimeTracker::from_env());
    lead_time.attach_heavy_gate(&heavy_gate);
    crate::pipeline_lead_time::register_global_lead_time_tracker(&lead_time);
    let prewarm = crate::pipeline_prewarm::PipelinePrewarmPool::new_with_gate(
        Arc::clone(&host),
        Arc::clone(&deferred_host_handle_reaper),
        crate::pipeline_prewarm::PrewarmConfig::from_env(),
        Arc::clone(&heavy_gate),
    );
    let prewarm_cold_compute_mode = crate::pipeline_prewarm::encode_cold_compute_mode(
        crate::pipeline_prewarm::parse_prewarm_cold_compute(
            std::env::var("NYXIA_PREWARM_COLD_COMPUTE").ok().as_deref(),
        ),
    );
    crate::trace::record_pso_prewarm_cold_compute_mode(u64::from(prewarm_cold_compute_mode));
    let shadow_arena = Arc::new(
        crate::cmdlist::ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&deferred_buffer_reaper),
        )
        .with_device_timeline(Arc::clone(&device_timeline))
        .with_guest_memory_hooks(virtual_allocation_query.clone(), memory_pinner.clone())
        .with_allocation_origin_query(allocation_origin_query.clone())
        .with_rebar_telemetry(Arc::clone(&rebar_telemetry)),
    );
    upload_tracker.attach_shadow_arena(&shadow_arena);
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&deferred_buffer_reaper),
    ));
    let rt_control = Arc::new(crate::rt_control::RtControlState::from_env());
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));
    va_table.attach_uma_importer(Arc::downgrade(&uma_importer));
    let rt_timestamps = crate::rt_control::RtTimestampCollector::new(Arc::clone(&host));
    let bvh_telemetry = crate::rt_control::BvhTelemetryBuffer::new(Arc::clone(&host));
    {
        let va_table_weak = Arc::downgrade(&va_table);
        bvh_telemetry.set_miss_sample_handler(move |snap| {
            if let Some(vt) = va_table_weak.upgrade() {
                let _ = vt.demand_import_miss_samples(snap.fva_miss_samples_slice());
            }
        });
    }
    {
        let rt_control_weak = Arc::downgrade(&rt_control);
        let buffer_addrs_weak = Arc::downgrade(&buffer_addrs);
        let va_table_weak = Arc::downgrade(&va_table);
        let va_query_clone = virtual_allocation_query.clone();
        bvh_telemetry.set_miss_sample_logger(move |snap| {
            let (Some(rc), Some(ba), Some(vt)) = (
                rt_control_weak.upgrade(),
                buffer_addrs_weak.upgrade(),
                va_table_weak.upgrade(),
            ) else {
                return false;
            };
            if !rc.diag_validate_enabled() {
                return false;
            }
            log_classified_fva_miss_samples(snap, &ba, &vt, va_query_clone.as_ref());
            true
        });
    }
    if rt_control.bvh_telemetry_enabled() {
        let _ = bvh_telemetry.ensure_bda(true);
    }
    let deferred_view_reaper = Arc::new(DeferredTextureViewReaper::new());
    crate::mem_ledger::register_device(crate::mem_ledger::DeviceProbe {
        descriptors: Arc::downgrade(&descriptors),
        inline_textures: Arc::downgrade(&xbox_inline_textures),
        resource_textures: Arc::downgrade(&upload_tracker.resource_textures),
        baselines: Arc::downgrade(upload_tracker.staging_reaper().baselines()),
        imported_guest_bytes: active_host_imports.guest_import_counter(),
        import_ranges: active_host_imports.weak_imports(),
        buffer_reaper: Arc::downgrade(&deferred_buffer_reaper),
        texture_reaper: Arc::downgrade(&deferred_texture_reaper),
        view_reaper: Arc::downgrade(&deferred_view_reaper),
        staging_reaper: Arc::downgrade(upload_tracker.staging_reaper()),
    });
    let shader_cache = shader_cache.unwrap_or_else(|| Arc::new(ShaderCache::new()));
    crate::mem_ledger::register_shader_cache(&shader_cache);
    let cmdlist_pool = crate::queue::get_or_create_cmdlist_pool(&host);
    let dev = ComObject::new(
        vtbl,
        DeviceState {
            xbox_inline_null_cbv_va: AtomicU64::new(0),
            xbox_out_of_line_flags: std::array::from_fn(|i| AtomicU32::new(u32::from(i == 0))),
            host,
            shader_cache,
            descriptors,
            upload_tracker,
            buffer_addrs,
            texture_addrs: Arc::new(TextureAddressRegistry::default()),
            dual_depth_uav_textures: Arc::new(RwLock::new(HashMap::new())),
            xbox_inline_textures,
            deferred_view_reaper,
            deferred_texture_reaper,
            device_timeline,
            deferred_buffer_reaper,
            deferred_host_handle_reaper,
            root_sig_owners: Arc::new(Mutex::new(HashMap::new())),
            event_signaler: event_signaler.clone(),
            virtual_allocation_query,
            guest_logical_extent_query,
            resource_allocator,
            memory_pinner,
            device_origin,
            xbox_frame_interval_us: AtomicU32::new(0),
            xbox_frame_latency: AtomicU32::new(0),
            xbox_frame_event_count: AtomicU32::new(0),
            frame_pipeline_token: AtomicU64::new(0),
            frame_pacer: Arc::new(crate::frame_pacer::FramePacer::new(event_signaler)),
            frame_pacer_stop_hook: Mutex::new(None),
            xbox_virtual_mappings: Mutex::new(Vec::new()),
            uma_importer,
            backing_alias_resolver,
            rebar_resolver,
            allocation_origin_query,
            rebar_telemetry,
            active_host_imports,
            inline_sampler_root_sigs: Arc::new(Mutex::new(HashMap::new())),
            graphics_pso_registry: crate::graphics_pso_registry::GraphicsPsoRegistry::default(),
            mesh_pso_registry: crate::canonical_registry::CanonicalRegistry::default(),
            compute_pso_registry: crate::canonical_registry::CanonicalRegistry::default(),
            prewarm,
            lead_time,
            heavy_gate,
            prewarm_mesh: AtomicBool::new(crate::pipeline_prewarm::parse_prewarm_mesh(
                std::env::var("NYXIA_PREWARM_MESH").ok().as_deref(),
            )),
            prewarm_cold_compute: AtomicU8::new(prewarm_cold_compute_mode),
            eager_pipelines: AtomicBool::new(pipelines::eager_pipelines_from_env()),
            eager_translation: AtomicBool::new(pipelines::eager_translation_from_env()),
            usage_journal: std::sync::OnceLock::new(),
            va_table,
            shadow_arena,
            rt_control,
            rt_timestamps,
            bvh_telemetry,
            value_sync_scheduler: Arc::new(crate::queue::ValueSyncScheduler::new()),
            cmdlist_pool,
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
    let uav_int32_atomic_s2 = uav_rw_s2
        | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD
        | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS
        | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE
        | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE
        | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX
        | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX;
    let int_rt_s1 = D3D12_FORMAT_SUPPORT1_BUFFER
        | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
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
        | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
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
        DXGI_FORMAT_R10G10B10A2_UNORM => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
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
        DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_FLOAT => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2,
        ),
        DXGI_FORMAT_A8_UNORM => (
            D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_TEXTURE1D
                | D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TEXTURE3D
                | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_MIP
                | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                | D3D12_FORMAT_SUPPORT1_BLENDABLE,
            0,
        ),
        DXGI_FORMAT_R32G32B32_FLOAT => (
            D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TEXTURE1D
                | D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TEXTURE3D
                | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_MIP,
            0,
        ),
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => (
            D3D12_FORMAT_SUPPORT1_TEXTURE1D
                | D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TEXTURE3D
                | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_MIP,
            0,
        ),
        DXGI_FORMAT_R32_FLOAT => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2 | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE,
        ),
        DXGI_FORMAT_R32_UINT => (
            int_rt_s1 | D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER,
            uav_int32_atomic_s2,
        ),
        DXGI_FORMAT_R32_SINT => (int_rt_s1, uav_int32_atomic_s2),
        DXGI_FORMAT_R16_UINT => (int_rt_s1 | D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER, uav_rw_s2),
        DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SINT
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SINT
        | DXGI_FORMAT_R8G8B8A8_UINT
        | DXGI_FORMAT_R8G8B8A8_SINT
        | DXGI_FORMAT_R16_SINT
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SINT
        | DXGI_FORMAT_R16G16B16A16_UINT
        | DXGI_FORMAT_R16G16B16A16_SINT
        | DXGI_FORMAT_R10G10B10A2_UINT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => (int_rt_s1, uav_rw_s2),
        DXGI_FORMAT_D16_UNORM
        | DXGI_FORMAT_D32_FLOAT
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
        D3D12_FEATURE_FORMAT_INFO => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_FORMAT_INFO>() };
            out.plane_count = match out.format {
                DXGI_FORMAT_D24_UNORM_S8_UINT
                | DXGI_FORMAT_R24G8_TYPELESS
                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                | DXGI_FORMAT_R32G8X24_TYPELESS
                | DXGI_FORMAT_D16_UNORM_S8_UINT => 2,
                fmt if dxgi_format_block_info(fmt).is_some() => 1,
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
        D3D12_FEATURE_D3D12_OPTIONS2 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS2 {
                depth_bounds_test_supported: i32::from(dev.state.host.features().depth_bounds),
                programmable_sample_positions_tier: 0,
            };
            S_OK
        }
        D3D12_FEATURE_COMMAND_QUEUE_PRIORITY => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY>()
            };
            const D3D12_COMMAND_QUEUE_PRIORITY_NORMAL: u32 = 0;
            const D3D12_COMMAND_QUEUE_PRIORITY_HIGH: u32 = 100;
            let valid_type = matches!(
                out.command_list_type,
                D3D12_COMMAND_LIST_TYPE_DIRECT
                    | D3D12_COMMAND_LIST_TYPE_COMPUTE
                    | D3D12_COMMAND_LIST_TYPE_COPY
            );
            out.priority_for_type_is_supported = i32::from(
                valid_type
                    && matches!(
                        out.priority,
                        D3D12_COMMAND_QUEUE_PRIORITY_NORMAL | D3D12_COMMAND_QUEUE_PRIORITY_HIGH
                    ),
            );
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS3 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS3 {
                copy_queue_timestamp_queries_supported: 1,
                ..Default::default()
            };
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS4 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS4>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS4>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
            S_OK
        }
        D3D12_FEATURE_CROSS_NODE => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_CROSS_NODE>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_CROSS_NODE>() };
            *out = D3D12_FEATURE_DATA_CROSS_NODE::default();
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS6 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS6>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS6>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS8 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS8>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS8>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS9 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS9>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS9>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS13 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS13>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS13>()
            };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS13::default();
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS16 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>()
            };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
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

/// Return an object that the device `device` made, which it then answers from `GetDevice`.
pub(super) fn return_device_child<V: 'static, S: DeviceChild>(
    device: *mut c_void,
    child: ComPtr<ComObject<V, S>>,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    adopt(&child.state, device);
    return_com_interface(child, riid, ppv)
}

/// Return a freshly created `ID3D12Resource` COM interface, destroying unexposed texture
/// resources immediately if `QueryInterface` fails before the handle is ever exposed.
pub(super) fn return_com_resource(
    device: *mut c_void,
    res: ComPtr<ID3D12Resource>,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    adopt(&res.state, device);
    if !riid.is_null() {
        // SAFETY: `res` is a valid `ID3D12Resource` COM object.
        let hr = unsafe {
            let vtbl = *(res.as_ptr() as *const *const crate::com::IUnknownVtbl);
            ((*vtbl).query_interface)(res.as_void_ptr(), riid, ppv)
        };
        if hr < 0 {
            res.state.inner.mark_unexposed_for_immediate_drop();
        }
        drop(res);
        hr
    } else {
        // SAFETY: `ppv` checked non-null by caller.
        unsafe { *ppv = res.into_raw() as *mut c_void };
        S_OK
    }
}
