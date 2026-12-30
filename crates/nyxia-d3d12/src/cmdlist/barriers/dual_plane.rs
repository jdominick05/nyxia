//! `DualDepthUav` plane and subresource-range sync, dirty tracking, and backing transitions.

use crate::resource::{DirtyState, DualDepthUavState};
use crate::trace::{
    DepthUavSyncDiag, classify_depth_uav_sync_dir, resource_state_name,
    should_trace_depth_uav_transition, trace_depth_uav_sync_op,
};
use crate::types::{D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC};
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, Offset3, TextureCopy, TextureSubresource,
};
use gantry_host_api::resource::{Format, ResourceState, SubresourceRange, TextureAspect};
use gantry_host_api::{BufferId, CommandListId, HostGpu, TextureId};
use std::sync::atomic::Ordering;

use super::super::recording::{Recording, ReplayOpRef};
use super::{decode_d3d12_subresource, emit_barriers_op, emit_barriers_slice};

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
        emit_barriers_slice(
            host,
            rec,
            cmd,
            &[Barrier::buffer(
                staging_id,
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        );
        let r = host.copy_texture_to_buffer(cmd, &copy.to_buf);
        rec.record_op(r, ReplayOpRef::CopyTextureToBuffer(&copy.to_buf));
        emit_barriers_slice(
            host,
            rec,
            cmd,
            &[Barrier::buffer(
                staging_id,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )],
        );
        let r = host.copy_buffer_to_texture(cmd, &copy.to_tex);
        rec.record_op(r, ReplayOpRef::CopyBufferToTexture(&copy.to_tex));
        emit_barriers_slice(
            host,
            rec,
            cmd,
            &[Barrier::buffer(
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
pub(in crate::cmdlist) fn sync_dual_plane_depth_to_storage(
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
            rec.record_op(r, ReplayOpRef::CopyTexture(&copy));
        }
    }
    emit_barriers_op(host, rec, cmd, post);
    for diag in traces {
        trace_depth_uav_sync_op(&diag);
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn sync_dual_plane_storage_to_depth(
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
            rec.record_op(r, ReplayOpRef::CopyTexture(&copy));
        }
    }
    emit_barriers_op(host, rec, cmd, post);
    for diag in traces {
        trace_depth_uav_sync_op(&diag);
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn sync_dual_range_storage_to_depth(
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
pub(in crate::cmdlist) fn mark_dual_plane_dirty(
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
pub(in crate::cmdlist) fn mark_dual_range_dirty(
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
pub(in crate::cmdlist) fn transition_dual_backing_range(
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
pub(super) fn apply_dual_transition(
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
pub(super) fn apply_dual_transition_range(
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
