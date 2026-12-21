//! Legacy resource barriers, `DualDepthUav` plane sync, Enhanced Barriers, and bottom-of-pipe slots.

use crate::com::{E_INVALIDARG, HRESULT, S_OK};
use crate::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE, barrier_access_to_buffer_state,
    barrier_layout_to_resource_state, decode_barrier_subresource_range,
};
use crate::resource::{
    DirtyState, DualDepthUavState, ID3D12Resource, ResourceHandle, ResourceInner,
    XboxTextureGuestBacking,
};
use crate::trace::{
    DepthUavSyncDiag, classify_depth_uav_sync_dir, d3d12_trace_enabled, is_depth_uav_sync_target,
    resource_state_name, should_trace_depth_uav_transition, trace_cmdlist_barrier_tex,
    trace_depth_uav_sync_op,
};
use crate::types::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D, d3d12_state_to_gantry,
};
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, Extent3, Offset3, TextureCopy, TextureSubresource,
};
use gantry_host_api::resource::{Format, ResourceState, SubresourceRange, TextureAspect};
use gantry_host_api::{BufferId, CommandListId, HostGpu, TextureId};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use super::recording::{PendingBottomOfPipeWrite, Recording, ReplayOp};
use super::roots::ffi_array;
use super::{ID3D12GraphicsCommandList, is_active_cmdlist};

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
pub(super) fn sync_dual_plane_depth_to_storage(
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
pub(super) fn sync_dual_plane_storage_to_depth(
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
pub(super) fn sync_dual_range_storage_to_depth(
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
pub(super) fn mark_dual_plane_dirty(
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
pub(super) fn mark_dual_range_dirty(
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
pub(super) fn transition_dual_backing_range(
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
pub(super) unsafe extern "win64" fn cmd_resource_barrier(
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
/// Xbox-origin `ID3D12GraphicsCommandList::Write32BitValueBottomOfPipeX` handler (slot 71).
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_71(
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
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_72(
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
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_73(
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
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_74(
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
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_146(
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
