//! Xbox inline texture resolution and guest-memory backing.

use crate::resource::{XboxTextureGuestBacking, compute_xbox_texture_layout};
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, dxgi_to_format, is_linear_texture_layout,
};
use gantry_host_api::resource::MemoryClass;
use std::sync::Arc;

use super::super::{DeviceState, InlineTextureKey, TextureVaEntry};
use super::{GantryResourceDesc, d3d12_resource_desc_to_gantry};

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

pub(in crate::device) fn resolve_or_create_xbox_texture(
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
        Arc::new(
            XboxTextureGuestBacking::new_with_reaper(
                base_addr,
                layout,
                query,
                gantry_rd.format,
                format,
                tex_id,
                tex_desc.initial_state,
                Arc::clone(state.upload_tracker.staging_reaper()),
            )
            .with_memory_pinner(state.memory_pinner.clone()),
        )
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
