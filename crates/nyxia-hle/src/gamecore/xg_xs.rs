//! Clean-room `xg_xs.dll` texture layout, tiling, copy, and address computer implementation.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::dstorage::E_NOTIMPL;
use crate::gdk::{E_INVALIDARG, S_OK};

use super::xg_types::{
    IXGTextureAddressComputerVtbl, XG_DEFAULT_RESOURCE_ALIGNMENT, XG_MAX_MIP_LEVELS,
    XG_PACKED_TILE, XG_PLANE_USAGE_DEFAULT, XG_PLANE_USAGE_DEPTH, XG_PLANE_USAGE_STENCIL,
    XG_RESOURCE_DIMENSION_BUFFER, XG_RESOURCE_DIMENSION_TEXTURE1D, XG_RESOURCE_DIMENSION_TEXTURE2D,
    XG_RESOURCE_DIMENSION_TEXTURE3D, XG_ROW_PITCH_ALIGNMENT, XG_STANDARD_TILE_BYTES,
    XG_STENCIL_PLANE_ALIGNMENT, XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
    XG_TEXTURE_LAYOUT_ROW_MAJOR, XG_TEXTURE_LAYOUT_XBOX_LINEAR, XG_TEXTURE_LAYOUT_XBOX_SWIZZLE_2D,
    XGMipLevelLayout, XGPackedMipInfo, XGPlaneLayout, XGResourceDesc, XGResourceLayout,
    XGSubresourceTiling, XGTextureComputerObject, XGTileShape,
};

fn xg_trace(render: impl FnOnce() -> String) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::XgTextureComputer) {
        crate::trace::record_hle_call(render());
    }
}

/// With `NYXIA_TRACE_D3D12`, state the size and alignment a new computer will answer (capped at
/// 512 per process), beside the Direct3D allocation query lines.
fn trace_computer_size(d: &XGResourceDesc) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !*ENABLED.get_or_init(|| std::env::var_os("NYXIA_TRACE_D3D12").is_some())
        || EMITTED.fetch_add(1, Ordering::Relaxed) >= 512
    {
        return;
    }
    let layout = compute_xg_resource_layout(d);
    eprintln!(
        "[nyxia-hle] XGCreateTextureComputer(dim={} width={} height={} depthOrArray={} mips={} format={} samples={} tile_mode={:#x} flags={:#x} align={:#x}) -> size={:#x}, align={:#x}",
        d.dimension,
        d.width,
        d.height,
        d.depth_or_array_size,
        d.mip_levels,
        d.format,
        d.sample_count,
        d.tile_mode,
        d.misc_flags,
        d.alignment,
        layout.size_bytes,
        layout.base_alignment_bytes,
    );
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut XGTextureComputerObject)) };
        return 0;
    }
    prev - 1
}
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    if align.is_power_of_two() {
        let mask = align - 1;
        val.saturating_add(mask) & !mask
    } else {
        val.div_ceil(align).saturating_mul(align)
    }
}

/// Returns `(bytes_per_element, is_4x4_block_compressed)` for a DXGI format.
fn dxgi_format_element_layout(format: u32) -> (u64, bool) {
    match format {
        1..=4 => (16, false),
        5..=8 => (12, false),
        9..=22 => (8, false),
        23..=47 | 87..=93 => (4, false),
        48..=59 | 85..=86 | 115 | 118 => (2, false),
        60..=65 => (1, false),
        70..=72 | 79..=81 => (8, true),
        73..=78 | 82..=84 | 94..=99 => (16, true),
        _ => (4, false),
    }
}

/// Returns the per-plane `(usage, bytes_per_element, is_bc)` descriptors for a DXGI format.
fn dxgi_format_planes(format: u32) -> (u32, [(u32, u64, bool); 2]) {
    match format {
        // D32_FLOAT_S8X24_UINT, its typeless parent and views: plane 0 = depth (4 B/px),
        // plane 1 = stencil (1 B/px)
        19..=22 => (
            2,
            [
                (XG_PLANE_USAGE_DEPTH, 4, false),
                (XG_PLANE_USAGE_STENCIL, 1, false),
            ],
        ),
        // D24_UNORM_S8_UINT: plane 0 = depth (4 B/px), plane 1 = stencil (1 B/px)
        45 => (
            2,
            [
                (XG_PLANE_USAGE_DEPTH, 4, false),
                (XG_PLANE_USAGE_STENCIL, 1, false),
            ],
        ),
        // D16_UNORM_S8_UINT: plane 0 = depth (2 B/px), plane 1 = stencil (1 B/px)
        118 => (
            2,
            [
                (XG_PLANE_USAGE_DEPTH, 2, false),
                (XG_PLANE_USAGE_STENCIL, 1, false),
            ],
        ),
        _ => {
            let (bpe, is_bc) = dxgi_format_element_layout(format);
            (1, [(XG_PLANE_USAGE_DEFAULT, bpe, is_bc), (0, 0, false)])
        }
    }
}

fn xg_is_linear_layout(tile_mode: u32) -> bool {
    tile_mode == XG_TEXTURE_LAYOUT_ROW_MAJOR || tile_mode == XG_TEXTURE_LAYOUT_XBOX_LINEAR
}

struct XgNormalizedDesc {
    width: u64,
    height: u64,
    base_depth: u64,
    array_size: u64,
    samples: u64,
    mips: usize,
    is_buffer: bool,
    is_1d: bool,
    is_3d: bool,
    is_linear: bool,
    base_align: u64,
}

fn normalize_xg_desc(d: &XGResourceDesc) -> XgNormalizedDesc {
    let is_buffer = d.dimension == XG_RESOURCE_DIMENSION_BUFFER;
    let is_1d = d.dimension == XG_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = d.dimension == XG_RESOURCE_DIMENSION_TEXTURE3D;
    let base_align = if d.alignment == 0 {
        XG_DEFAULT_RESOURCE_ALIGNMENT
    } else {
        d.alignment
    };
    let width = d.width.max(1);
    let height = if is_buffer || is_1d {
        1
    } else {
        u64::from(d.height.max(1))
    };
    let depth_or_array = if is_buffer {
        1
    } else {
        u64::from(d.depth_or_array_size.max(1))
    };
    let base_depth = if is_3d { depth_or_array } else { 1 };
    let array_size = if is_3d { 1 } else { depth_or_array };
    let samples = if is_buffer {
        1
    } else {
        u64::from(d.sample_count.max(1))
    };
    let mips = if is_buffer || (d.mip_levels == 0 && samples > 1) {
        // A multisampled texture has one level, also when 0 asks for the full chain.
        1
    } else if d.mip_levels == 0 {
        let max_dim = width.max(height).max(base_depth);
        (64 - max_dim.leading_zeros() as usize).min(XG_MAX_MIP_LEVELS)
    } else {
        usize::from(d.mip_levels).min(XG_MAX_MIP_LEVELS)
    };
    let is_linear = is_buffer || xg_is_linear_layout(d.tile_mode);

    XgNormalizedDesc {
        width,
        height,
        base_depth,
        array_size,
        samples,
        mips,
        is_buffer,
        is_1d,
        is_3d,
        is_linear,
        base_align,
    }
}

/// Compute the GFX10 64 KiB macro-tiled `(num_standard_mips, num_packed_mips)` split
/// using public MIT-licensed AMD PAL `addrlib` rules (`Gfx10Lib::ComputeSurfaceInfoMacroTiled` /
/// `Lib::GetMipTailDim` / `Gfx10Lib::IsInMipTail` / `Gfx10Lib::GetMaxNumMipsInTail`),
/// shared by both `compute_xg_resource_layout` and `xg_get_resource_tiling`.
fn xg_compute_standard_packed_mips(
    norm: &XgNormalizedDesc,
    bpe: u64,
    is_bc: bool,
) -> (usize, usize) {
    if norm.is_buffer {
        return (1, 0);
    }
    let (tw_elem, th_elem, _) = xg_standard_tile_shape_elements(norm, bpe.max(1));
    let num_standard_mips = if norm.mips <= 1 {
        norm.mips
    } else {
        // For `block_size_log2 = 16`, `GetMipTailDim` halves width for both
        // 2D/1D thin and 3D thick surfaces (`16 % 3 == 1`).
        let tail_max_w = (tw_elem >> 1).max(1);
        let tail_max_h = th_elem;
        // `Gfx10Lib::GetMaxNumMipsInTail(16, !norm.is_3d)`.
        let max_mips_in_tail = if norm.is_3d { 10usize } else { 12usize };
        let mut first_in_tail = norm.mips;
        for mip in 0..norm.mips {
            let mw = (norm.width >> mip).max(1);
            let mh = (norm.height >> mip).max(1);
            let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
            let elem_h = if is_bc { mh.div_ceil(4) } else { mh };
            if elem_w <= tail_max_w && elem_h <= tail_max_h && (norm.mips - mip) <= max_mips_in_tail
            {
                first_in_tail = mip;
                break;
            }
        }
        first_in_tail
    };
    let num_packed_mips = norm.mips - num_standard_mips;
    (num_standard_mips, num_packed_mips)
}

fn compute_xg_resource_layout(d: &XGResourceDesc) -> XGResourceLayout {
    let norm = normalize_xg_desc(d);
    let mut layout = XGResourceLayout {
        base_alignment_bytes: norm.base_align,
        mip_levels: norm.mips as u32,
        dimension: d.dimension,
        ..XGResourceLayout::default()
    };

    if norm.is_buffer {
        let bytes = norm.width;
        let bytes_u32 = bytes.min(u32::MAX as u64) as u32;
        let (num_standard_mips, num_packed_mips) = xg_compute_standard_packed_mips(&norm, 1, false);
        layout.planes = 1;
        layout.size_bytes = align_up_u64(bytes, norm.base_align);
        let p = &mut layout.plane[0];
        p.usage = XG_PLANE_USAGE_DEFAULT;
        p.size_bytes = bytes;
        p.array_slice_stride_bytes = bytes;
        p.base_offset_bytes = 0;
        p.base_alignment_bytes = norm.base_align;
        p.bytes_per_element = 1;
        p.num_standard_mips = num_standard_mips as u32;
        p.num_packed_mips = num_packed_mips as u32;
        p.mip_layout[0] = XGMipLevelLayout {
            size_bytes: bytes,
            offset_bytes: 0,
            slice_2d_size_bytes: bytes,
            pitch_pixels: bytes_u32,
            pitch_bytes: bytes_u32,
            alignment_bytes: 1,
            padded_width_elements: bytes_u32,
            padded_height_elements: 1,
            padded_depth_or_array_size: 1,
            _reserved: [0u8; 0x40],
        };
        return layout;
    }

    let (plane_count, plane_descs) = dxgi_format_planes(d.format);
    layout.planes = plane_count;

    let mut total_offset = 0u64;
    for (plane_idx, &(usage, bpe, is_bc)) in
        plane_descs.iter().enumerate().take(plane_count as usize)
    {
        let plane_align = if plane_idx == 0 {
            norm.base_align
        } else {
            XG_STENCIL_PLANE_ALIGNMENT
        };
        let plane_base_offset = if plane_idx == 0 {
            0
        } else {
            align_up_u64(total_offset, plane_align)
        };
        let (num_standard_mips, num_packed_mips) =
            xg_compute_standard_packed_mips(&norm, bpe, is_bc);
        let mut mip_offset = 0u64;
        let plane_layout = &mut layout.plane[plane_idx];
        plane_layout.usage = usage;
        plane_layout.base_offset_bytes = plane_base_offset;
        plane_layout.base_alignment_bytes = plane_align;
        plane_layout.bytes_per_element = bpe.min(u32::MAX as u64) as u32;
        plane_layout.num_standard_mips = num_standard_mips as u32;
        plane_layout.num_packed_mips = num_packed_mips as u32;

        for (mip, mip_layout) in plane_layout
            .mip_layout
            .iter_mut()
            .enumerate()
            .take(norm.mips)
        {
            let mw = (norm.width >> mip).max(1);
            let mh = (norm.height >> mip).max(1);
            let md = if norm.is_3d {
                (norm.base_depth >> mip).max(1)
            } else {
                1
            };
            let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
            let elem_h = if is_bc { mh.div_ceil(4) } else { mh };
            let row_bytes = elem_w.saturating_mul(bpe);
            let pitch_bytes = if norm.is_linear {
                align_up_u64(row_bytes, XG_ROW_PITCH_ALIGNMENT)
            } else {
                row_bytes
            };
            let padded_w_elems = if bpe > 0 {
                pitch_bytes.div_ceil(bpe).max(elem_w)
            } else {
                elem_w
            };
            let pitch_pixels = if is_bc {
                padded_w_elems.saturating_mul(4)
            } else {
                padded_w_elems
            };
            let slice_2d_size_bytes = pitch_bytes.saturating_mul(elem_h);
            let mip_size_bytes = slice_2d_size_bytes
                .saturating_mul(md)
                .saturating_mul(norm.samples);
            let mip_align = if norm.is_linear {
                XG_ROW_PITCH_ALIGNMENT as u32
            } else {
                bpe.max(1).min(u32::MAX as u64) as u32
            };

            *mip_layout = XGMipLevelLayout {
                size_bytes: mip_size_bytes,
                offset_bytes: mip_offset,
                slice_2d_size_bytes,
                pitch_pixels: pitch_pixels.min(u32::MAX as u64) as u32,
                pitch_bytes: pitch_bytes.min(u32::MAX as u64) as u32,
                alignment_bytes: mip_align,
                padded_width_elements: padded_w_elems.min(u32::MAX as u64) as u32,
                padded_height_elements: elem_h.min(u32::MAX as u64) as u32,
                padded_depth_or_array_size: if norm.is_3d { md } else { norm.array_size }
                    .min(u32::MAX as u64) as u32,
                _reserved: [0u8; 0x40],
            };
            mip_offset = mip_offset.saturating_add(mip_size_bytes);
        }

        plane_layout.array_slice_stride_bytes = mip_offset;
        plane_layout.size_bytes = mip_offset.saturating_mul(norm.array_size);
        total_offset = plane_base_offset.saturating_add(plane_layout.size_bytes);
    }

    if let Some(surface) = xg_console_surface(d, &norm, plane_count, plane_descs[0])
        && let Some(bytes) = nyxia_os::surface::texture_2d_bytes(&surface)
    {
        layout.plane[0].size_bytes = bytes;
        total_offset = bytes;
        let pixels = if plane_descs[0].2 { 4 } else { 1 };
        xg_console_slices(&mut layout.plane[0], &surface, pixels);
    }
    if let Some((depth, stencil)) = xg_console_depth_stencil(d, &norm) {
        layout.plane[0].size_bytes = depth;
        layout.plane[1].base_offset_bytes = align_up_u64(depth, XG_STENCIL_PLANE_ALIGNMENT);
        layout.plane[1].size_bytes = stencil;
        total_offset = layout.plane[1].base_offset_bytes.saturating_add(stencil);
        for plane in &mut layout.plane[..2] {
            let surface = nyxia_os::surface::Texture2d {
                width: norm.width,
                height: norm.height,
                layers: 1,
                bytes_per_element: u64::from(plane.bytes_per_element),
                layout: d.tile_mode,
                gpu_written: true,
            };
            xg_console_slices(plane, &surface, 1);
        }
    }

    layout.size_bytes = align_up_u64(total_offset, norm.base_align);
    layout
}

/// The depth and stencil planes the Direct3D answers add up for the same texture
/// ([`nyxia_os::surface`]): 2D with one sample and one mip level.
fn xg_console_depth_stencil(d: &XGResourceDesc, norm: &XgNormalizedDesc) -> Option<(u64, u64)> {
    if d.dimension != XG_RESOURCE_DIMENSION_TEXTURE2D
        || !nyxia_os::surface::is_depth32_stencil8(d.format)
        || norm.mips != 1
        || norm.samples != 1
    {
        return None;
    }
    nyxia_os::surface::depth32_stencil8_bytes(norm.width, norm.height, norm.array_size, d.tile_mode)
}

/// Restate the slices of a plane with one mip level and one sample by the padding its size was
/// counted with, so that texel addresses and subresource copies step through them. `surface`
/// counts in elements of `pixels` pixels a side.
fn xg_console_slices(
    plane: &mut XGPlaneLayout,
    surface: &nyxia_os::surface::Texture2d,
    pixels: u64,
) {
    let Some((width, height)) = nyxia_os::surface::texture_2d_extent(surface) else {
        return;
    };
    let pitch = width.saturating_mul(surface.bytes_per_element);
    let slice = pitch.saturating_mul(height);
    let narrow = |value: u64| value.min(u32::MAX as u64) as u32;
    plane.array_slice_stride_bytes = slice;
    let mip = &mut plane.mip_layout[0];
    mip.size_bytes = slice;
    mip.slice_2d_size_bytes = slice;
    mip.pitch_pixels = narrow(width.saturating_mul(pixels));
    mip.pitch_bytes = narrow(pitch);
    mip.padded_width_elements = narrow(width);
    mip.padded_height_elements = narrow(height);
}

/// The surface whose size the Direct3D answers state for the same texture
/// ([`nyxia_os::surface`]): 2D colour with one sample and one mip level.
fn xg_console_surface(
    d: &XGResourceDesc,
    norm: &XgNormalizedDesc,
    planes: u32,
    (_, bytes_per_element, is_bc): (u32, u64, bool),
) -> Option<nyxia_os::surface::Texture2d> {
    // Public `D3D12_RESOURCE_FLAGS` bits.
    const RENDER_TARGET: u32 = 0x1;
    const DEPTH_STENCIL: u32 = 0x2;
    const UNORDERED_ACCESS: u32 = 0x4;
    if d.dimension != XG_RESOURCE_DIMENSION_TEXTURE2D
        || planes != 1
        || norm.mips != 1
        || norm.samples != 1
        || d.misc_flags & DEPTH_STENCIL != 0
    {
        return None;
    }
    let block = if is_bc { 4 } else { 1 };
    Some(nyxia_os::surface::Texture2d {
        width: norm.width.div_ceil(block),
        height: norm.height.div_ceil(block),
        layers: norm.array_size,
        bytes_per_element,
        layout: d.tile_mode,
        gpu_written: d.misc_flags & (RENDER_TARGET | UNORDERED_ACCESS) != 0,
    })
}

fn xg_standard_tile_shape_elements(norm: &XgNormalizedDesc, bpe: u64) -> (u64, u64, u64) {
    let bpe = bpe.max(1);
    let elems_per_tile = (XG_STANDARD_TILE_BYTES / bpe).max(1);
    if norm.is_buffer || norm.is_1d {
        return (elems_per_tile, 1, 1);
    }
    if norm.is_3d {
        return match bpe {
            1 => (64, 32, 32),
            2 => (32, 32, 32),
            4 => (32, 32, 16),
            8 => (32, 16, 16),
            12 | 16 => (16, 16, 16),
            _ => {
                let log2 = elems_per_tile.ilog2();
                let x_bits = log2.div_ceil(3);
                let y_bits = (log2 + 1) / 3;
                let z_bits = log2 - x_bits - y_bits;
                (1u64 << x_bits, 1u64 << y_bits, 1u64 << z_bits)
            }
        };
    }
    match bpe {
        1 => (256, 256, 1),
        2 => (256, 128, 1),
        4 => (128, 128, 1),
        8 => (128, 64, 1),
        12 | 16 => (64, 64, 1),
        _ => {
            let log2 = elems_per_tile.ilog2();
            let x_bits = log2.div_ceil(2);
            let y_bits = log2 / 2;
            (1u64 << x_bits, 1u64 << y_bits, 1)
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_layout(
    this: *mut c_void,
    layout_out: *mut XGResourceLayout,
) -> i32 {
    if this.is_null() || layout_out.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let layout = compute_xg_resource_layout(&obj.desc);
    // SAFETY: `layout_out` is verified non-null and caller provides writable `XGResourceLayout`.
    unsafe { std::ptr::write_unaligned(layout_out, layout) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_size_bytes(this: *mut c_void) -> u64 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    compute_xg_resource_layout(&obj.desc).size_bytes
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_base_alignment_bytes(this: *mut c_void) -> u64 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    normalize_xg_desc(&obj.desc).base_align
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_mip_level_offset_bytes(
    this: *mut c_void,
    plane: u32,
    mip: u32,
) -> u64 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let norm = normalize_xg_desc(&obj.desc);
    let layout = compute_xg_resource_layout(&obj.desc);
    if plane >= layout.planes || (mip as usize) >= norm.mips {
        return 0;
    }
    let pl = &layout.plane[plane as usize];
    pl.base_offset_bytes
        .saturating_add(pl.mip_layout[mip as usize].offset_bytes)
}
}

nyxia_guest_fn! {
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn xg_get_texel_element_offset_bytes(
    this: *mut c_void,
    plane: u32,
    mip: u32,
    x: u64,
    y: u32,
    z: u32,
    sample: u32,
    bit_position: *mut u32,
) -> u64 {
    if !bit_position.is_null() {
        // SAFETY: `bit_position` is verified non-null and caller provides a writable `u32`.
        unsafe { std::ptr::write_unaligned(bit_position, 0) };
    }
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let norm = normalize_xg_desc(d);
    let layout = compute_xg_resource_layout(d);
    if plane >= layout.planes || (mip as usize) >= norm.mips {
        return 0;
    }
    let pl = &layout.plane[plane as usize];
    let ml = &pl.mip_layout[mip as usize];
    if norm.is_buffer {
        return pl.base_offset_bytes.saturating_add(x);
    }
    let (_, plane_descs) = dxgi_format_planes(d.format);
    let (_, bpe, is_bc) = plane_descs[plane as usize];
    let y64 = u64::from(y);
    let ex = if is_bc { x / 4 } else { x };
    let ey = if is_bc { y64 / 4 } else { y64 };
    let md = if norm.is_3d {
        (norm.base_depth >> mip).max(1)
    } else {
        1
    };
    let slice_base = if norm.is_3d {
        u64::from(z).saturating_mul(ml.slice_2d_size_bytes)
    } else {
        u64::from(z).saturating_mul(pl.array_slice_stride_bytes)
    };
    let sample_stride = ml.slice_2d_size_bytes.saturating_mul(md);
    pl.base_offset_bytes
        .saturating_add(slice_base)
        .saturating_add(ml.offset_bytes)
        .saturating_add(u64::from(sample).saturating_mul(sample_stride))
        .saturating_add(ey.saturating_mul(u64::from(ml.pitch_bytes)))
        .saturating_add(ex.saturating_mul(bpe))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_texel_coordinate(
    this: *mut c_void,
    offset: u64,
    plane: *mut u32,
    mip: *mut u32,
    x: *mut u64,
    y: *mut u64,
    z: *mut u32,
    sample: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let norm = normalize_xg_desc(d);
    let layout = compute_xg_resource_layout(d);
    let (_, plane_descs) = dxgi_format_planes(d.format);

    let mut found_plane = None;
    for (p_idx, pl) in layout.plane.iter().enumerate().take(layout.planes as usize) {
        let end = pl.base_offset_bytes.saturating_add(pl.size_bytes);
        if offset >= pl.base_offset_bytes && offset < end {
            found_plane = Some(p_idx);
            break;
        }
    }
    let Some(p_idx) = found_plane else {
        return E_INVALIDARG;
    };
    let pl = &layout.plane[p_idx];
    let rel_plane = offset - pl.base_offset_bytes;

    if norm.is_buffer {
        unsafe {
            if !plane.is_null() {
                std::ptr::write_unaligned(plane, 0);
            }
            if !mip.is_null() {
                std::ptr::write_unaligned(mip, 0);
            }
            if !x.is_null() {
                std::ptr::write_unaligned(x, rel_plane);
            }
            if !y.is_null() {
                std::ptr::write_unaligned(y, 0);
            }
            if !z.is_null() {
                std::ptr::write_unaligned(z, 0);
            }
            if !sample.is_null() {
                std::ptr::write_unaligned(sample, 0);
            }
        }
        return S_OK;
    }

    let array_slice = if norm.is_3d || pl.array_slice_stride_bytes == 0 {
        0u64
    } else {
        rel_plane / pl.array_slice_stride_bytes
    };
    let rel_slice = if norm.is_3d || pl.array_slice_stride_bytes == 0 {
        rel_plane
    } else {
        rel_plane % pl.array_slice_stride_bytes
    };

    let mut found_mip = None;
    for (m_idx, ml) in pl.mip_layout.iter().enumerate().take(norm.mips) {
        let end = ml.offset_bytes.saturating_add(ml.size_bytes);
        if rel_slice >= ml.offset_bytes && rel_slice < end {
            found_mip = Some(m_idx);
            break;
        }
    }
    let Some(m_idx) = found_mip else {
        return E_INVALIDARG;
    };
    let ml = &pl.mip_layout[m_idx];
    let (_, bpe, is_bc) = plane_descs[p_idx];
    let md = if norm.is_3d {
        (norm.base_depth >> m_idx).max(1)
    } else {
        1
    };
    let sample_stride = ml.slice_2d_size_bytes.saturating_mul(md);
    let pitch = u64::from(ml.pitch_bytes);
    if sample_stride == 0 || pitch == 0 || bpe == 0 || ml.slice_2d_size_bytes == 0 {
        return E_INVALIDARG;
    }
    let rel_mip = rel_slice - ml.offset_bytes;
    let sample_idx = rel_mip / sample_stride;
    let rel_sample = rel_mip % sample_stride;
    let depth_idx = rel_sample / ml.slice_2d_size_bytes;
    let rel_2d = rel_sample % ml.slice_2d_size_bytes;
    let ey = rel_2d / pitch;
    let ex = (rel_2d % pitch) / bpe;
    let out_z = if norm.is_3d { depth_idx } else { array_slice };
    let out_x = if is_bc { ex * 4 } else { ex };
    let out_y = if is_bc { ey * 4 } else { ey };

    unsafe {
        if !plane.is_null() {
            std::ptr::write_unaligned(plane, p_idx as u32);
        }
        if !mip.is_null() {
            std::ptr::write_unaligned(mip, m_idx as u32);
        }
        if !x.is_null() {
            std::ptr::write_unaligned(x, out_x);
        }
        if !y.is_null() {
            std::ptr::write_unaligned(y, out_y);
        }
        if !z.is_null() {
            std::ptr::write_unaligned(z, out_z.min(u32::MAX as u64) as u32);
        }
        if !sample.is_null() {
            std::ptr::write_unaligned(sample, sample_idx.min(u32::MAX as u64) as u32);
        }
    }
    S_OK
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn xg_copy_subresource_impl(
    this: *mut c_void,
    base_address: *mut u8,
    plane: u32,
    subresource: u32,
    sample: u32,
    cpu_data: *mut u8,
    cpu_row_pitch: u32,
    cpu_slice_pitch: u32,
    into_resource: bool,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let op = if into_resource {
        "CopyIntoSubresource"
    } else {
        "CopyFromSubresource"
    };
    xg_trace(|| {
        format!(
            "IXGTextureAddressComputer::{op}(dim={}, fmt={}, {}x{}x{}, mips={}, tile_mode={:#x}, plane={}, subresource={}, sample={}, row_pitch={}, slice_pitch={})",
            d.dimension,
            d.format,
            d.width,
            d.height,
            d.depth_or_array_size,
            d.mip_levels,
            d.tile_mode,
            plane,
            subresource,
            sample,
            cpu_row_pitch,
            cpu_slice_pitch,
        )
    });
    if base_address.is_null() || cpu_data.is_null() {
        return E_INVALIDARG;
    }
    let norm = normalize_xg_desc(d);
    let layout = compute_xg_resource_layout(d);

    if u64::from(sample) >= norm.samples {
        return E_INVALIDARG;
    }

    if norm.is_buffer {
        if plane != 0 || subresource != 0 {
            return E_INVALIDARG;
        }
        let Ok(len) = usize::try_from(norm.width) else {
            return E_INVALIDARG;
        };
        if len > isize::MAX as usize {
            return E_INVALIDARG;
        }
        // SAFETY: caller provides valid readable/writable `base_address` and `cpu_data` for `len` bytes.
        unsafe {
            if into_resource {
                std::ptr::copy(cpu_data as *const u8, base_address, len);
            } else {
                std::ptr::copy(base_address as *const u8, cpu_data, len);
            }
        }
        return S_OK;
    }

    if plane >= layout.planes {
        return E_INVALIDARG;
    }
    let Some(total_subresources) = (norm.mips as u64).checked_mul(norm.array_size) else {
        return E_INVALIDARG;
    };
    if u64::from(subresource) >= total_subresources {
        return E_INVALIDARG;
    }
    let mips_u32 = norm.mips as u32;
    let mip = (subresource % mips_u32) as usize;
    let array_slice = u64::from(subresource / mips_u32);

    let pl = &layout.plane[plane as usize];
    let ml = &pl.mip_layout[mip];
    let (_, plane_descs) = dxgi_format_planes(d.format);
    let (_, bpe, is_bc) = plane_descs[plane as usize];

    let mw = (norm.width >> mip).max(1);
    let mh = (norm.height >> mip).max(1);
    let mip_depth = if norm.is_3d {
        (norm.base_depth >> mip).max(1)
    } else {
        1
    };
    let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
    let elem_h = if is_bc { mh.div_ceil(4) } else { mh };

    let Some(row_bytes) = elem_w.checked_mul(bpe) else {
        return E_INVALIDARG;
    };
    let Ok(row_bytes_usize) = usize::try_from(row_bytes) else {
        return E_INVALIDARG;
    };
    let res_pitch = u64::from(ml.pitch_bytes);
    if res_pitch < row_bytes {
        return E_INVALIDARG;
    }

    let eff_row_pitch = if cpu_row_pitch == 0 && elem_h == 1 {
        row_bytes
    } else {
        u64::from(cpu_row_pitch)
    };
    if eff_row_pitch < row_bytes {
        return E_INVALIDARG;
    }
    let Some(min_slice_pitch) = eff_row_pitch.checked_mul(elem_h) else {
        return E_INVALIDARG;
    };
    let eff_slice_pitch = if cpu_slice_pitch == 0 && mip_depth == 1 {
        min_slice_pitch
    } else {
        u64::from(cpu_slice_pitch)
    };
    if mip_depth > 1 && eff_slice_pitch < min_slice_pitch {
        return E_INVALIDARG;
    }

    let Some(slice_offset) = array_slice.checked_mul(pl.array_slice_stride_bytes) else {
        return E_INVALIDARG;
    };
    let Some(sample_stride) = ml.slice_2d_size_bytes.checked_mul(mip_depth) else {
        return E_INVALIDARG;
    };
    let Some(sample_offset) = u64::from(sample).checked_mul(sample_stride) else {
        return E_INVALIDARG;
    };
    let Some(subres_base) = pl
        .base_offset_bytes
        .checked_add(slice_offset)
        .and_then(|v| v.checked_add(ml.offset_bytes))
        .and_then(|v| v.checked_add(sample_offset))
    else {
        return E_INVALIDARG;
    };
    let Some(last_res_end) = (mip_depth - 1)
        .checked_mul(ml.slice_2d_size_bytes)
        .and_then(|v| v.checked_add((elem_h - 1).checked_mul(res_pitch)?))
        .and_then(|v| v.checked_add(row_bytes))
        .and_then(|v| subres_base.checked_add(v))
    else {
        return E_INVALIDARG;
    };
    if last_res_end > layout.size_bytes || last_res_end > isize::MAX as u64 {
        return E_INVALIDARG;
    }
    let Some(last_cpu_end) = (mip_depth - 1)
        .checked_mul(eff_slice_pitch)
        .and_then(|v| v.checked_add((elem_h - 1).checked_mul(eff_row_pitch)?))
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return E_INVALIDARG;
    };
    if last_cpu_end > isize::MAX as u64 {
        return E_INVALIDARG;
    }

    for z in 0..mip_depth {
        let res_slice_off = subres_base + z * ml.slice_2d_size_bytes;
        let cpu_slice_off = z * eff_slice_pitch;
        for y in 0..elem_h {
            let res_off = (res_slice_off + y * res_pitch) as usize;
            let cpu_off = (cpu_slice_off + y * eff_row_pitch) as usize;
            // SAFETY: offsets and `row_bytes_usize` were checked against `layout.size_bytes` and `isize::MAX`.
            unsafe {
                if into_resource {
                    std::ptr::copy(
                        cpu_data.add(cpu_off) as *const u8,
                        base_address.add(res_off),
                        row_bytes_usize,
                    );
                } else {
                    std::ptr::copy(
                        base_address.add(res_off) as *const u8,
                        cpu_data.add(cpu_off),
                        row_bytes_usize,
                    );
                }
            }
        }
    }
    S_OK
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_copy_into_subresource(
    this: *mut c_void,
    base_address: *mut c_void,
    plane: u32,
    subresource: u32,
    src_data: *const c_void,
    src_row_pitch: u32,
    src_slice_pitch: u32,
) -> i32 {
    unsafe {
        xg_copy_subresource_impl(
            this,
            base_address as *mut u8,
            plane,
            subresource,
            0,
            src_data as *mut u8,
            src_row_pitch,
            src_slice_pitch,
            true,
        )
    }
}
}

nyxia_guest_fn! {
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn xg_copy_from_subresource(
    this: *mut c_void,
    dst_data: *mut c_void,
    plane: u32,
    subresource: u32,
    sample: u32,
    base_address: *const c_void,
    dst_row_pitch: u32,
    dst_slice_pitch: u32,
) -> i32 {
    unsafe {
        xg_copy_subresource_impl(
            this,
            base_address as *mut u8,
            plane,
            subresource,
            sample,
            dst_data as *mut u8,
            dst_row_pitch,
            dst_slice_pitch,
            false,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_tiling(
    this: *mut c_void,
    num_tiles_for_entire_resource: *mut u32,
    packed_mip_desc: *mut XGPackedMipInfo,
    standard_tile_shape: *mut XGTileShape,
    num_subresource_tilings: *mut u32,
    first_subresource_tiling_to_get: u32,
    subresource_tilings: *mut XGSubresourceTiling,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let norm = normalize_xg_desc(d);
    let (_, bpe, is_bc) = dxgi_format_planes(d.format).1[0];
    let bpe = if norm.is_buffer { 1 } else { bpe.max(1) };

    let (tw_elem, th_elem, td_elem) = xg_standard_tile_shape_elements(&norm, bpe);
    let tile_shape = XGTileShape {
        width_in_texels: if is_bc {
            tw_elem.saturating_mul(4)
        } else {
            tw_elem
        }
        .min(u32::MAX as u64) as u32,
        height_in_texels: if is_bc {
            th_elem.saturating_mul(4)
        } else {
            th_elem
        }
        .min(u32::MAX as u64) as u32,
        depth_in_texels: td_elem.min(u32::MAX as u64) as u32,
    };

    let (total_tiles, packed_info, tilings) = if norm.is_buffer {
        let tiles = norm
            .width
            .div_ceil(XG_STANDARD_TILE_BYTES)
            .min(u32::MAX as u64) as u32;
        (
            tiles,
            XGPackedMipInfo {
                num_standard_mips: 1,
                num_packed_mips: 0,
                _pad: [0; 2],
                num_tiles_for_packed_mips: 0,
                start_tile_index_in_overall_resource: tiles,
            },
            vec![XGSubresourceTiling {
                width_in_tiles: tiles,
                height_in_tiles: 1,
                depth_in_tiles: 1,
                start_tile_index_in_overall_resource: 0,
            }],
        )
    } else {
        let (num_standard_mips, num_packed_mips) =
            xg_compute_standard_packed_mips(&norm, bpe, is_bc);
        let packed_tiles_per_slice = if num_packed_mips == 0 {
            0
        } else if norm.is_3d {
            ((norm.base_depth >> num_standard_mips).max(1))
                .div_ceil(td_elem)
                .max(1)
        } else {
            1
        };

        let total_subresources = norm.mips.saturating_mul(norm.array_size as usize);
        let mut tilings = vec![
            XGSubresourceTiling {
                width_in_tiles: 0,
                height_in_tiles: 0,
                depth_in_tiles: 0,
                start_tile_index_in_overall_resource: XG_PACKED_TILE,
            };
            total_subresources
        ];
        let mut running_tiles = 0u64;
        for slice in 0..norm.array_size {
            let slice_base = running_tiles;
            let mut cursor = slice_base.saturating_add(packed_tiles_per_slice);
            let sr_base = (slice as usize).saturating_mul(norm.mips);
            // Per-slice layout places the packed mip tail first, followed by
            // standard mips coarsest-to-finest, while keeping output entries in
            // D3D12 subresource order (`slice * mips + mip`).
            for mip in (0..num_standard_mips).rev() {
                let mw = (norm.width >> mip).max(1);
                let mh = (norm.height >> mip).max(1);
                let md = if norm.is_3d {
                    (norm.base_depth >> mip).max(1)
                } else {
                    1
                };
                let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
                let elem_h = if is_bc { mh.div_ceil(4) } else { mh };
                let wt = elem_w.div_ceil(tw_elem);
                let ht = elem_h.div_ceil(th_elem);
                let dt = md.div_ceil(td_elem);
                let mip_tiles = wt.saturating_mul(ht).saturating_mul(dt);
                tilings[sr_base + mip] = XGSubresourceTiling {
                    width_in_tiles: wt.min(u32::MAX as u64) as u32,
                    height_in_tiles: ht.min(u16::MAX as u64) as u16,
                    depth_in_tiles: dt.min(u16::MAX as u64) as u16,
                    start_tile_index_in_overall_resource: cursor.min(u32::MAX as u64) as u32,
                };
                cursor = cursor.saturating_add(mip_tiles);
            }
            running_tiles = cursor;
        }
        let packed_info = XGPackedMipInfo {
            num_standard_mips: num_standard_mips.min(u8::MAX as usize) as u8,
            num_packed_mips: num_packed_mips.min(u8::MAX as usize) as u8,
            _pad: [0; 2],
            num_tiles_for_packed_mips: packed_tiles_per_slice
                .saturating_mul(norm.array_size)
                .min(u32::MAX as u64) as u32,
            start_tile_index_in_overall_resource: 0,
        };
        (
            running_tiles.min(u32::MAX as u64) as u32,
            packed_info,
            tilings,
        )
    };

    // SAFETY: each optional out-pointer is checked non-null before writing.
    unsafe {
        if !num_tiles_for_entire_resource.is_null() {
            std::ptr::write_unaligned(num_tiles_for_entire_resource, total_tiles);
        }
        if !packed_mip_desc.is_null() {
            std::ptr::write_unaligned(packed_mip_desc, packed_info);
        }
        if !standard_tile_shape.is_null() {
            std::ptr::write_unaligned(standard_tile_shape, tile_shape);
        }
        if !num_subresource_tilings.is_null() {
            let total_sr = tilings.len() as u32;
            let capacity = std::ptr::read_unaligned(num_subresource_tilings);
            if first_subresource_tiling_to_get >= total_sr {
                std::ptr::write_unaligned(num_subresource_tilings, 0);
            } else {
                let available = total_sr - first_subresource_tiling_to_get;
                if subresource_tilings.is_null() {
                    std::ptr::write_unaligned(num_subresource_tilings, available);
                } else {
                    let count = capacity.min(available);
                    for i in 0..count {
                        let idx = (first_subresource_tiling_to_get + i) as usize;
                        std::ptr::write_unaligned(subresource_tilings.add(i as usize), tilings[idx]);
                    }
                    std::ptr::write_unaligned(num_subresource_tilings, count);
                }
            }
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_texture_view_descriptor(
    _this: *mut c_void,
    _plane: u32,
    _descriptor_out: *mut c_void,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_is_tiled_resource(this: *mut c_void) -> i32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    i32::from(obj.desc.tile_mode == XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_swizzle_pattern_info(
    _this: *mut c_void,
    _plane: u32,
    _info_out: *mut c_void,
) -> i32 {
    E_NOTIMPL
}
}

fn xg_computer_vtbl() -> &'static IXGTextureAddressComputerVtbl {
    static VTBL: std::sync::OnceLock<IXGTextureAddressComputerVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXGTextureAddressComputerVtbl {
            add_ref: xg_add_ref,
            release: xg_release,
            get_resource_layout: xg_get_resource_layout,
            get_resource_size_bytes: xg_get_resource_size_bytes,
            get_resource_base_alignment_bytes: xg_get_resource_base_alignment_bytes,
            get_mip_level_offset_bytes: xg_get_mip_level_offset_bytes,
            get_texel_element_offset_bytes: xg_get_texel_element_offset_bytes,
            get_texel_coordinate: xg_get_texel_coordinate,
            copy_into_subresource: xg_copy_into_subresource,
            copy_from_subresource: xg_copy_from_subresource,
            get_resource_tiling: xg_get_resource_tiling,
            get_texture_view_descriptor: xg_get_texture_view_descriptor,
            is_tiled_resource: xg_is_tiled_resource,
            get_swizzle_pattern_info: xg_get_swizzle_pattern_info,
        };
        // SAFETY: `IXGTextureAddressComputerVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xg_create_texture_computer(
    desc: *const XGResourceDesc,
    computer: *mut *mut c_void,
) -> i32 {
    if desc.is_null() || computer.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` is verified non-null; use `read_unaligned` for guest pointers.
    let d = unsafe { std::ptr::read_unaligned(desc) };
    xg_trace(|| {
        format!(
            "XGCreateTextureComputer(dim={}, fmt={}, {}x{}x{}, mips={}, samples={}, tile_mode={:#x}, align={})",
            d.dimension,
            d.format,
            d.width,
            d.height,
            d.depth_or_array_size,
            d.mip_levels,
            d.sample_count,
            d.tile_mode,
            d.alignment,
        )
    });
    trace_computer_size(&d);
    let obj = Box::new(XGTextureComputerObject {
        lp_vtbl: xg_computer_vtbl(),
        refcount: AtomicU32::new(1),
        desc: d,
    });
    // SAFETY: `computer` is non-null.
    unsafe { std::ptr::write_unaligned(computer, Box::into_raw(obj) as *mut c_void) };
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xg_suggest_swizzle_mode(
    desc: *const XGResourceDesc,
    flags: u32,
    suggested_layout: *mut u32,
) -> i32 {
    if desc.is_null() || suggested_layout.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` and `suggested_layout` are verified non-null.
    let d = unsafe { std::ptr::read_unaligned(desc) };
    let layout = if d.dimension == XG_RESOURCE_DIMENSION_BUFFER
        || d.dimension == XG_RESOURCE_DIMENSION_TEXTURE1D
        || xg_is_linear_layout(d.tile_mode)
        || (flags & 1) != 0
        || d.width <= 1
        || d.height <= 1
    {
        XG_TEXTURE_LAYOUT_XBOX_LINEAR
    } else {
        XG_TEXTURE_LAYOUT_XBOX_SWIZZLE_2D
    };
    // SAFETY: `suggested_layout` is verified non-null.
    unsafe { std::ptr::write_unaligned(suggested_layout, layout) };
    S_OK
}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{
        HLE_TRACE_CAPACITY, HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT, clear_hle_trace,
        hle_trace_stderr_enabled, lock_trace_for_test, recent_hle_calls, set_hle_trace_stderr,
    };

    struct TraceRestoreGuard {
        prev: bool,
    }

    impl Drop for TraceRestoreGuard {
        fn drop(&mut self) {
            clear_hle_trace();
            set_hle_trace_stderr(self.prev);
        }
    }

    fn recent_xg_calls() -> Vec<String> {
        recent_hle_calls(HLE_TRACE_CAPACITY)
            .into_iter()
            .filter(|line| {
                line.contains("XGCreateTextureComputer(")
                    || line.contains("IXGTextureAddressComputer::")
            })
            .collect()
    }

    #[test]
    fn a_multisampled_texture_with_zero_mip_levels_has_one() {
        let mut desc = XGResourceDesc {
            dimension: XG_RESOURCE_DIMENSION_TEXTURE2D,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 4,
            ..XGResourceDesc::default()
        };
        let one = compute_xg_resource_layout(&desc);
        desc.mip_levels = 0;
        let zero = compute_xg_resource_layout(&desc);
        assert_eq!(zero.mip_levels, 1);
        assert_eq!(zero.size_bytes, one.size_bytes);

        desc.sample_count = 1;
        assert_eq!(compute_xg_resource_layout(&desc).mip_levels, 9);
    }

    #[test]
    fn a_depth_array_steps_through_its_slices_by_the_padded_size() {
        let desc = XGResourceDesc {
            dimension: XG_RESOURCE_DIMENSION_TEXTURE2D,
            width: 1920,
            height: 1080,
            depth_or_array_size: 3,
            mip_levels: 1,
            format: 20,
            sample_count: 1,
            ..XGResourceDesc::default()
        };
        let layout = compute_xg_resource_layout(&desc);
        // 4 and 1 bytes per element in 64 KiB blocks of 128 x 128 and 256 x 256.
        for (plane, (width, height, bytes)) in layout.plane[..2]
            .iter()
            .zip([(1920, 1152, 4), (2048, 1280, 1)])
        {
            let slice = width * height * bytes;
            assert_eq!(plane.array_slice_stride_bytes, slice);
            assert_eq!(plane.size_bytes, 3 * slice);
            let mip = plane.mip_layout[0];
            assert_eq!(mip.slice_2d_size_bytes, slice);
            assert_eq!(u64::from(mip.pitch_bytes), width * bytes);
            assert_eq!(u64::from(mip.padded_height_elements), height);
        }
    }

    #[test]
    fn a_colour_array_steps_through_its_slices_by_the_padded_size() {
        // Render target in 64 KiB blocks of 128 x 128, and a sampled BC1 texture in 4 KiB
        // blocks of 32 x 16 compressed blocks.
        for (format, side, flags, padded, bytes, pitch_pixels) in [
            (28, (1920, 1080), 0x1, (1920, 1152), 4, 1920),
            (71, (1000, 1000), 0, (256, 256), 8, 1024),
        ] {
            let desc = XGResourceDesc {
                dimension: XG_RESOURCE_DIMENSION_TEXTURE2D,
                width: side.0,
                height: side.1,
                depth_or_array_size: 3,
                mip_levels: 1,
                format,
                sample_count: 1,
                misc_flags: flags,
                ..XGResourceDesc::default()
            };
            let layout = compute_xg_resource_layout(&desc);
            let plane = &layout.plane[0];
            let slice = padded.0 * padded.1 * bytes;
            assert_eq!(plane.array_slice_stride_bytes, slice, "format {format}");
            assert_eq!(plane.size_bytes, 3 * slice, "format {format}");
            let mip = plane.mip_layout[0];
            assert_eq!(mip.slice_2d_size_bytes, slice);
            assert_eq!(u64::from(mip.pitch_bytes), padded.0 * bytes);
            assert_eq!(mip.pitch_pixels, pitch_pixels);
            assert_eq!(u64::from(mip.padded_height_elements), padded.1);
        }
    }

    #[test]
    fn xg_texture_computer_tracing_is_gated_bounded_and_pointer_free() {
        let _lock = lock_trace_for_test();
        let _restore = TraceRestoreGuard {
            prev: hle_trace_stderr_enabled(),
        };
        clear_hle_trace();

        let desc = XGResourceDesc {
            dimension: 3,
            alignment: 65_536,
            width: 16,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 2,
            format: 28,
            sample_count: 2,
            tile_mode: XG_TEXTURE_LAYOUT_XBOX_LINEAR,
            ..XGResourceDesc::default()
        };

        let mut layout = XGResourceLayout::default();
        let mut backing = vec![0u8; 65_536];
        let src = vec![0x3Cu8; 16 * 4 * 8];
        let mut dst = vec![0u8; 16 * 4 * 8];

        // Disabled tracing records nothing and consumes no budget.
        set_hle_trace_stderr(false);
        let mut comp: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_xg_create_texture_computer(&desc, &mut comp) },
            S_OK
        );
        assert_eq!(unsafe { xg_get_resource_layout(comp, &mut layout) }, S_OK);
        assert_eq!(
            unsafe {
                xg_copy_into_subresource(
                    comp,
                    backing.as_mut_ptr().cast(),
                    0,
                    0,
                    src.as_ptr().cast(),
                    64,
                    0,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                xg_copy_from_subresource(
                    comp,
                    dst.as_mut_ptr().cast(),
                    0,
                    0,
                    1,
                    backing.as_ptr().cast(),
                    64,
                    0,
                )
            },
            S_OK
        );
        assert!(recent_xg_calls().is_empty());
        assert_eq!(unsafe { xg_release(comp) }, 0);

        // Enabled tracing records create + copy calls with metadata only (no raw pointers).
        clear_hle_trace();
        set_hle_trace_stderr(true);
        let mut comp2: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_xg_create_texture_computer(&desc, &mut comp2) },
            S_OK
        );
        assert_eq!(
            unsafe {
                xg_copy_into_subresource(
                    comp2,
                    backing.as_mut_ptr().cast(),
                    0,
                    0,
                    src.as_ptr().cast(),
                    64,
                    512,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                xg_copy_from_subresource(
                    comp2,
                    dst.as_mut_ptr().cast(),
                    0,
                    0,
                    1,
                    backing.as_ptr().cast(),
                    64,
                    512,
                )
            },
            S_OK
        );

        let lines = recent_xg_calls();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("XGCreateTextureComputer("));
        assert!(lines[0].contains("dim=3, fmt=28, 16x8x1, mips=2, samples=2, tile_mode=0x100"));
        assert!(lines[1].contains("IXGTextureAddressComputer::CopyIntoSubresource("));
        assert!(
            lines[1].contains("plane=0, subresource=0, sample=0, row_pitch=64, slice_pitch=512")
        );
        assert!(lines[2].contains("IXGTextureAddressComputer::CopyFromSubresource("));
        assert!(
            lines[2].contains("plane=0, subresource=0, sample=1, row_pitch=64, slice_pitch=512")
        );

        let ptr_needles = [
            format!("{:x}", comp2 as usize),
            format!("{:x}", backing.as_ptr() as usize),
            format!("{:x}", src.as_ptr() as usize),
            format!("{:x}", dst.as_ptr() as usize),
        ];
        for line in &lines {
            for needle in &ptr_needles {
                assert!(
                    !line.contains(needle),
                    "trace line must not leak raw pointer {needle}: {line}"
                );
            }
        }

        // Cap enforcement at HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT (16).
        for _ in 0..(HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT + 10) {
            assert_eq!(
                unsafe {
                    xg_copy_from_subresource(
                        comp2,
                        dst.as_mut_ptr().cast(),
                        0,
                        0,
                        0,
                        backing.as_ptr().cast(),
                        64,
                        0,
                    )
                },
                S_OK
            );
        }
        let capped = recent_xg_calls();
        assert_eq!(capped.len(), HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT);

        assert_eq!(unsafe { xg_release(comp2) }, 0);
    }
}
