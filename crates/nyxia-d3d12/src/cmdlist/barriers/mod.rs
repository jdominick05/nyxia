//! Legacy resource barriers, `DualDepthUav` plane sync, Enhanced Barriers, and bottom-of-pipe slots.

mod dual_plane;
mod resource_barrier;
mod xbox_enhanced;

use crate::resource::{ResourceInner, XboxTextureGuestBacking};
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
};
use gantry_host_api::command::{Barrier, Extent3, Offset3, TextureSubresource};
use gantry_host_api::resource::{Format, ResourceState, SubresourceRange, TextureAspect};
use gantry_host_api::{CommandListId, HostGpu, TextureId};
use std::sync::{Arc, Weak};

use super::recording::{Recording, ReplayOp};

pub(super) use dual_plane::{
    mark_dual_plane_dirty, mark_dual_range_dirty, sync_dual_plane_depth_to_storage,
    sync_dual_plane_storage_to_depth, sync_dual_range_storage_to_depth,
    transition_dual_backing_range,
};
pub(super) use resource_barrier::cmd_resource_barrier;
pub(super) use xbox_enhanced::{
    xbox_cmdlist_ext_slot_71, xbox_cmdlist_ext_slot_72, xbox_cmdlist_ext_slot_73,
    xbox_cmdlist_ext_slot_74, xbox_cmdlist_ext_slot_146,
};

pub(super) fn decode_d3d12_subresource(
    subresource: u32,
    mip_levels: u32,
    array_layers: u32,
) -> (u32, u32) {
    let mips = mip_levels.max(1);
    let layers = array_layers.max(1);
    let mip = subresource % mips;
    let layer = (subresource / mips) % layers;
    (mip, layer)
}

pub(super) fn decode_d3d12_plane(subresource: u32, mip_levels: u32, array_layers: u32) -> u32 {
    let plane_size = u64::from(mip_levels.max(1)).saturating_mul(u64::from(array_layers.max(1)));
    (u64::from(subresource) / plane_size) as u32
}

pub(super) fn single_texture_subresource(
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

pub(super) fn default_subresource_extent(rd: &D3D12_RESOURCE_DESC, mip: u32) -> Extent3 {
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
