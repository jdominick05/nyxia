//! Committed, placed, and reserved resources, memory heaps, and Xbox inline texture resolution.

mod committed;
mod placed;
mod reserved;
mod xbox_texture;

#[allow(unused_imports)]
pub(super) use committed::owned_committed_allocation_query;
pub(super) use committed::{
    CommittedBackingError, build_committed_xbox_texture_backing,
    create_committed_buffer_with_guest, create_committed_texture_with_guest,
    dev_create_committed_resource, dev_create_committed_resource2, dev_create_committed_resource3,
    register_committed_xbox_texture_va, xbox_committed_texture_layout_and_footprint,
};
pub(super) use placed::{
    dev_create_placed_resource, dev_create_placed_resource1, dev_create_placed_resource2,
};
pub(super) use reserved::{
    dev_create_heap, dev_create_heap1, dev_create_reserved_resource2,
    dev_open_existing_heap_from_address,
};
#[cfg(test)]
pub(super) use xbox_texture::resolve_or_create_xbox_texture;
pub(super) use xbox_texture::resolve_xbox_texture_for_view;
pub use xbox_texture::{
    DEFAULT_INLINE_TEXTURE_BUDGET_BYTES, DEFAULT_INLINE_TEXTURE_MAX_ENTRIES, InlineTextureCache,
    parse_inline_texture_budget_bytes, parse_inline_texture_max_entries,
};
#[cfg(test)]
pub(super) use xbox_texture::{IDLE_AGE, IDLE_AGE_UNDER_PRESSURE, idle_age};

use crate::com::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HRESULT};
use crate::trace::{CreateResourceFailureDiag, trace_create_resource_failure};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_FORMAT_SUPPORT1_DISPLAY,
    D3D12_HEAP_FLAG_ALLOW_DISPLAY, D3D12_HEAP_FLAG_DENY_BUFFERS,
    D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES, D3D12_HEAP_FLAGS,
    D3D12_HEAP_FLAGS_DOCUMENTED_MASK, D3D12_HEAP_FLAGS_REFUSED_MASK, D3D12_HEAP_PROPERTIES,
    D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
    D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC, d3d12_barrier_layout_to_gantry, d3d12_state_to_gantry,
    dxgi_resource_to_format,
};
use gantry_host_api::GpuError;
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
};

use super::descriptors::is_valid_node_mask;
use super::{DEVICE_NODE_COUNT, format_support_for_dxgi};

pub(super) enum GantryResourceDesc {
    Buffer(BufferDesc),
    Texture(TextureDesc, Format),
}

/// Resolve `MipLevels == 0` on a texture descriptor to the full mip chain count
/// (`floor(log2(max(width, height, depth))) + 1`; one for a multisampled texture), leaving
/// explicit mip counts and buffers unchanged.
pub(super) fn resolve_texture_mip_levels(rd: &D3D12_RESOURCE_DESC) -> u16 {
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER || rd.mip_levels != 0 {
        return rd.mip_levels;
    }
    if rd.sample_desc.count > 1 {
        return 1;
    }
    let w = (rd.width.min(u64::from(u32::MAX)) as u32).max(1);
    let h = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        rd.height.max(1)
    };
    let d = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let max_dim = w.max(h).max(d);
    (32 - max_dim.leading_zeros()) as u16
}

/// Return a copy of `rd` with `MipLevels == 0` expanded to the resolved full mip chain count for
/// texture resources so `ID3D12Resource::GetDesc` and view creation observe the actual mip count.
pub(super) fn with_resolved_mip_levels(mut rd: D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    rd.mip_levels = resolve_texture_mip_levels(&rd);
    rd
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
                MemoryClass::Device | MemoryClass::DeviceHostCoherent => BufferUsage {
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
            .with_mips(u32::from(resolve_texture_mip_levels(rd)).max(1))
            .in_memory(memory_class)
            .starting_in(initial_state);
            tex_desc.sample_count = rd.sample_desc.count.max(1);
            Ok(GantryResourceDesc::Texture(tex_desc, format))
        }
        _ => Err(E_INVALIDARG),
    }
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
