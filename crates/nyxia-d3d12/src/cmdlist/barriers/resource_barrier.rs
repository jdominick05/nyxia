//! Legacy `ID3D12GraphicsCommandList::ResourceBarrier` handler.

use crate::resource::{ID3D12Resource, ResourceHandle, ResourceInner, XboxTextureGuestBacking};
use crate::trace::{
    DepthUavSyncDiag, classify_depth_uav_sync_dir, is_depth_uav_sync_target, resource_state_name,
    should_trace_depth_uav_transition, trace_cmdlist_barrier_tex, trace_depth_uav_sync_op,
};
use crate::types::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_TYPE_ALIASING, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, d3d12_state_to_gantry,
};
use gantry_host_api::command::Barrier;
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::resource::{ResourceState, SubresourceRange};
use std::ffi::c_void;
use std::sync::{Arc, Weak};

use super::super::ID3D12GraphicsCommandList;
use super::super::epoch_pin::EpochForLookup;
use super::super::roots::ffi_array;
use super::dual_plane::{apply_dual_transition, sync_dual_plane_depth_to_storage};
use super::{
    BarrierBufferStep, PendingBarrierQueue, decode_d3d12_subresource, emit_barriers_op,
    emit_barriers_with_tex_transitions, emit_global_barriers_op, push_buffer_barrier_with_shadow,
    resolve_evicted_barrier_buffer_slow,
};

nyxia_guest_fn! {
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_resource_barrier(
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
    let needs_locked_path = slice.iter().any(|b| match b.ty {
        D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
            // SAFETY: `b.ty == TRANSITION`.
            let t = unsafe { b.u.transition };
            unsafe { ID3D12Resource::from_raw(t.resource) }.is_some_and(|r| {
                r.state.inner.dual_depth_uav.is_some()
                    || (r.state.inner.has_dynamic_import()
                        && d3d12_state_to_gantry(t.state_before)
                            != d3d12_state_to_gantry(t.state_after))
            })
        }
        D3D12_RESOURCE_BARRIER_TYPE_UAV => {
            // SAFETY: `b.ty == UAV`.
            let u = unsafe { b.u.uav };
            unsafe { ID3D12Resource::from_raw(u.resource) }.is_some_and(|r| {
                r.state.inner.dual_depth_uav.is_some() || r.state.inner.has_dynamic_import()
            })
        }
        _ => false,
    });

    let shadow_arena = obj.state.shadow_arena().map(Arc::as_ref);
    if !needs_locked_path {
        let mut queue = PendingBarrierQueue::default();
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
                    if let Some(buf_res) = res.state.inner.try_buffer_handle_fast() {
                        if let Ok(resolved) = buf_res {
                            queue.push_buffer_with_shadow(
                                shadow_arena,
                                resolved.buf_id,
                                before,
                                after,
                            );
                        }
                    } else if let ResourceHandle::Texture { id: tex_id, format } =
                        res.state.inner.handle
                    {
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
                            queue.push_tex_transition(Arc::clone(backing), sub_opt, after);
                        }
                        if t.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                            || t.subresource == 0
                        {
                            queue.push_state_transition(
                                Arc::downgrade(&res.state.inner),
                                after,
                            );
                        }
                        trace_cmdlist_barrier_tex("ResourceBarrier", tex_id, before, after);
                        queue.push_resource(Barrier::texture(tex_id, range, before, after));
                    }
                }
                D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                    // SAFETY: `b.ty == UAV`.
                    let u = unsafe { b.u.uav };
                    if u.resource.is_null() {
                        queue.push_global(GlobalBarrier::FULL);
                    } else if let Some(res) = unsafe { ID3D12Resource::from_raw(u.resource) } {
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
                        if let Some(buf_res) = res.state.inner.try_buffer_handle_fast() {
                            if let Ok(resolved) = buf_res {
                                queue.push_buffer_with_shadow(
                                    shadow_arena,
                                    resolved.buf_id,
                                    ResourceState::UnorderedAccess,
                                    ResourceState::UnorderedAccess,
                                );
                            }
                        } else if let ResourceHandle::Texture { id: tex_id, format } =
                            res.state.inner.handle
                        {
                            let range = SubresourceRange::whole(
                                format.aspect(),
                                u32::from(res.state.inner.desc.mip_levels).max(1),
                                u32::from(res.state.inner.desc.depth_or_array_size).max(1),
                            );
                            queue.push_resource(Barrier::texture(
                                tex_id,
                                range,
                                ResourceState::UnorderedAccess,
                                ResourceState::UnorderedAccess,
                            ));
                        }
                    }
                }
                D3D12_RESOURCE_BARRIER_TYPE_ALIASING => {
                    // SAFETY: `b.ty == ALIASING`. Resource pointers are never dereferenced;
                    // aliasing barriers lower conservatively to a device-wide global barrier.
                    let _a = unsafe { b.u.aliasing };
                    queue.push_global(GlobalBarrier::FULL);
                }
                _ => {}
            }
        }

        if queue.is_empty() {
            return;
        }

        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.end_pass_if_active(&*obj.state.host);
        if let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) {
            queue.emit_all(&*obj.state.host, &mut rec, cmd);
        }
        return;
    }

    // Grow only as barriers translate; never pre-size from an unvalidated guest count.
    let mut translated = Vec::new();
    let mut pending_tex_transitions: Vec<(
        Arc<XboxTextureGuestBacking>,
        Option<u32>,
        ResourceState,
    )> = Vec::new();
    let mut pending_state_transitions: Vec<(Weak<ResourceInner>, ResourceState)> = Vec::new();

    // Kept only when a barrier was recorded.
    let Some(epoch) = EpochForLookup::take_if_open(obj) else {
        return;
    };
    let mut recorded = false;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(mut cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
        return;
    };
    let ops_before = rec.replay_op_len();
    let mut pending_globals: Vec<GlobalBarrier> = Vec::new();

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
                    let globals = std::mem::take(&mut pending_globals);
                    emit_global_barriers_op(&*obj.state.host, &mut rec, cmd, globals);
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
                let globals = std::mem::take(&mut pending_globals);
                emit_global_barriers_op(&*obj.state.host, &mut rec, cmd, globals);
                if let Some(buf_res) = res.state.inner.try_buffer_handle_fast() {
                    let buf_id = match buf_res {
                        Ok(resolved) => resolved.buf_id,
                        Err(()) => {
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
                            recorded |= rec.replay_op_len() != ops_before;
                            match resolve_evicted_barrier_buffer_slow(
                                obj,
                                rec,
                                &res.state.inner,
                                "ResourceBarrier",
                            ) {
                                BarrierBufferStep::Ready {
                                    rec: next_rec,
                                    cmd: next_cmd,
                                    buf_id,
                                } => {
                                    rec = next_rec;
                                    cmd = next_cmd;
                                    buf_id
                                }
                                BarrierBufferStep::GlobalFallback {
                                    rec: next_rec,
                                    cmd: next_cmd,
                                } => {
                                    rec = next_rec;
                                    cmd = next_cmd;
                                    recorded = true;
                                    pending_globals.push(GlobalBarrier::FULL);
                                    continue;
                                }
                                BarrierBufferStep::Refused {
                                    rec: next_rec,
                                    cmd: next_cmd,
                                } => {
                                    rec = next_rec;
                                    cmd = next_cmd;
                                    continue;
                                }
                                BarrierBufferStep::CmdListClosed => {
                                    if recorded {
                                        epoch.keep();
                                    }
                                    return;
                                }
                            }
                        }
                    };
                    recorded = true;
                    push_buffer_barrier_with_shadow(
                        &mut translated,
                        shadow_arena,
                        buf_id,
                        before,
                        after,
                    );
                } else if let ResourceHandle::Texture { id: tex_id, format } =
                    res.state.inner.handle
                {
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
                        let sub_opt = (t.subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)
                            .then_some(t.subresource);
                        pending_tex_transitions.push((Arc::clone(backing), sub_opt, after));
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
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                // SAFETY: `b.ty == UAV`.
                let u = unsafe { b.u.uav };
                if u.resource.is_null() {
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
                    pending_globals.push(GlobalBarrier::FULL);
                } else if let Some(res) = unsafe { ID3D12Resource::from_raw(u.resource) } {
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
                        let globals = std::mem::take(&mut pending_globals);
                        emit_global_barriers_op(&*obj.state.host, &mut rec, cmd, globals);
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
                    let globals = std::mem::take(&mut pending_globals);
                    emit_global_barriers_op(&*obj.state.host, &mut rec, cmd, globals);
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
                    if let Some(buf_res) = res.state.inner.try_buffer_handle_fast() {
                        let buf_id = match buf_res {
                            Ok(resolved) => resolved.buf_id,
                            Err(()) => {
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
                                recorded |= rec.replay_op_len() != ops_before;
                                match resolve_evicted_barrier_buffer_slow(
                                    obj,
                                    rec,
                                    &res.state.inner,
                                    "ResourceBarrier",
                                ) {
                                    BarrierBufferStep::Ready {
                                        rec: next_rec,
                                        cmd: next_cmd,
                                        buf_id,
                                    } => {
                                        rec = next_rec;
                                        cmd = next_cmd;
                                        buf_id
                                    }
                                    BarrierBufferStep::GlobalFallback {
                                        rec: next_rec,
                                        cmd: next_cmd,
                                    } => {
                                        rec = next_rec;
                                        cmd = next_cmd;
                                        recorded = true;
                                        pending_globals.push(GlobalBarrier::FULL);
                                        continue;
                                    }
                                    BarrierBufferStep::Refused {
                                        rec: next_rec,
                                        cmd: next_cmd,
                                    } => {
                                        rec = next_rec;
                                        cmd = next_cmd;
                                        continue;
                                    }
                                    BarrierBufferStep::CmdListClosed => {
                                        if recorded {
                                            epoch.keep();
                                        }
                                        return;
                                    }
                                }
                            }
                        };
                        recorded = true;
                        push_buffer_barrier_with_shadow(
                            &mut translated,
                            shadow_arena,
                            buf_id,
                            ResourceState::UnorderedAccess,
                            ResourceState::UnorderedAccess,
                        );
                    } else if let ResourceHandle::Texture { id: tex_id, format } =
                        res.state.inner.handle
                    {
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
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => {
                // SAFETY: `b.ty == ALIASING`. Resource pointers are never dereferenced;
                // aliasing barriers lower conservatively to a device-wide global barrier.
                let _a = unsafe { b.u.aliasing };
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
                pending_globals.push(GlobalBarrier::FULL);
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
    emit_global_barriers_op(&*obj.state.host, &mut rec, cmd, pending_globals);
    if recorded || rec.replay_op_len() != ops_before {
        epoch.keep();
    }
}
}
