//! Xbox bottom-of-pipe write/wait slots (71-74) and Enhanced Barriers handler (slot 146).

use crate::com::{E_INVALIDARG, HRESULT, S_OK};
use crate::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER,
    barrier_access_to_buffer_state, barrier_layout_to_resource_state,
    decode_barrier_subresource_range, translate_global_barrier,
};
use crate::resource::{ID3D12Resource, ResourceHandle, ResourceInner, XboxTextureGuestBacking};
use crate::trace::{
    DepthUavSyncDiag, classify_depth_uav_sync_dir, d3d12_trace_enabled, resource_state_name,
    should_trace_depth_uav_transition, trace_cmdlist_barrier_tex, trace_depth_uav_sync_op,
};
use crate::types::{D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DIMENSION_TEXTURE3D};
use gantry_host_api::command::Barrier;
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::resource::{ResourceState, SubresourceRange};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use super::super::epoch_pin::EpochForLookup;
use super::super::recording::{PendingBottomOfPipeWrite, PendingValueWait};
use super::super::roots::ffi_array;
use super::super::{ID3D12GraphicsCommandList, is_active_cmdlist};
use super::dual_plane::{apply_dual_transition_range, sync_dual_plane_depth_to_storage};
use super::{
    BarrierBufferStep, PendingBarrierQueue, emit_barriers_op, emit_barriers_with_tex_transitions,
    emit_global_barriers_op, push_buffer_barrier_with_shadow, resolve_evicted_barrier_buffer_slow,
};

/// The states a buffer barrier goes between, or `None` when it changes nothing and orders no
/// unordered access writes.
fn buffer_barrier_states(barrier: &D3D12_BUFFER_BARRIER) -> Option<(ResourceState, ResourceState)> {
    let before = barrier_access_to_buffer_state(barrier.access_before);
    let after = barrier_access_to_buffer_state(barrier.access_after);
    let writes =
        barrier.access_before & barrier.access_after & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS != 0
            || (before == ResourceState::UnorderedAccess
                && after == ResourceState::UnorderedAccess);
    (before != after || writes).then_some((before, after))
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::Write32BitValueBottomOfPipeX` handler (slot 71).
pub(crate) unsafe extern "win64" fn xbox_cmdlist_ext_slot_71(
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
pub(crate) unsafe extern "win64" fn xbox_cmdlist_ext_slot_72(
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
///
/// Win64 ABI: `(this, address, compare_op, value)` where `compare_op` is a standard
/// `D3D12_COMPARISON_FUNC` (`1..=8`).
pub(crate) unsafe extern "win64" fn xbox_cmdlist_ext_slot_73(
    this: *mut c_void,
    address: usize,
    compare_op: usize,
    value: usize,
) -> HRESULT {
    record_xbox_value_wait(
        73,
        this,
        address as u64,
        compare_op as u32,
        value as u64,
        false,
    )
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::Wait64BitValueX` handler (slot 74).
///
/// Win64 ABI: `(this, address, compare_op, value)` where `compare_op` is a standard
/// `D3D12_COMPARISON_FUNC` (`1..=8`).
pub(crate) unsafe extern "win64" fn xbox_cmdlist_ext_slot_74(
    this: *mut c_void,
    address: usize,
    compare_op: usize,
    value: usize,
) -> HRESULT {
    record_xbox_value_wait(
        74,
        this,
        address as u64,
        compare_op as u32,
        value as u64,
        true,
    )
}
}

/// `detail` runs only when a line is printed: these calls sit on the per-barrier path.
fn trace_xbox_ext_slot_status(
    slot: u32,
    this_label: &'static str,
    detail: impl FnOnce() -> String,
    hr: HRESULT,
) {
    trace_xbox_ext_slot_status_with(d3d12_trace_enabled(), slot, this_label, detail, hr);
}

fn trace_xbox_ext_slot_status_with(
    enabled: bool,
    slot: u32,
    this_label: &'static str,
    detail: impl FnOnce() -> String,
    hr: HRESULT,
) {
    static FIRST_HIT_MASK: AtomicU64 = AtomicU64::new(0);
    static REFUSAL_COUNTS: [AtomicU64; 5] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    if !enabled {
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
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[{slot}] (this={this_label}{}) -> hr={}",
        detail(),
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
        trace_xbox_ext_slot_status(slot, label, String::new, E_INVALIDARG);
        return E_INVALIDARG;
    }
    let align = if is_64 { 8u64 } else { 4u64 };
    if address == 0 || !address.is_multiple_of(align) || usize::try_from(address).is_err() {
        trace_xbox_ext_slot_status(
            slot,
            "live",
            || format!(", addr=invalid, flags={flags:#010x}"),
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
                || format!(", state=closed, flags={flags:#010x}"),
                E_INVALIDARG,
            );
            return E_INVALIDARG;
        }
        if let Some(seg_idx) = rec.ensure_segment_index_for_bop_write(&*obj.state.host)
            && let Some(seg) = rec.segments.get_mut(seg_idx)
        {
            seg.bop_writes.push(write);
        }
        rec.pending_bop_writes.push(write);
        rec.seal_segment_before_next_work = true;
        rec.has_value_sync = true;
    }
    trace_xbox_ext_slot_status(
        slot,
        "live",
        || format!(", width={}, flags={flags:#010x}", align * 8),
        S_OK,
    );
    S_OK
}

const MAX_UNKNOWN_COMPARE_OP_WARNINGS: u64 = 8;

fn record_xbox_value_wait(
    slot: u32,
    this: *mut c_void,
    address: u64,
    compare_op: u32,
    value: u64,
    is_64: bool,
) -> HRESULT {
    static UNKNOWN_OP_WARNINGS: AtomicU64 = AtomicU64::new(0);
    if !is_active_cmdlist(this) {
        let label = if this.is_null() {
            "null"
        } else {
            "unregistered"
        };
        trace_xbox_ext_slot_status(slot, label, String::new, E_INVALIDARG);
        return E_INVALIDARG;
    }
    let align = if is_64 { 8u64 } else { 4u64 };
    if address == 0 || !address.is_multiple_of(align) || usize::try_from(address).is_err() {
        trace_xbox_ext_slot_status(
            slot,
            "live",
            || format!(", addr=invalid, op={compare_op}"),
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let cmp_value = if is_64 {
        value
    } else {
        u64::from(value as u32)
    };
    if !(1..=8).contains(&compare_op) {
        if UNKNOWN_OP_WARNINGS.fetch_add(1, Ordering::Relaxed) < MAX_UNKNOWN_COMPARE_OP_WARNINGS {
            eprintln!(
                "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[{slot}] unrecognized compare_op={compare_op}; skipping wait (fail-open)"
            );
        }
        trace_xbox_ext_slot_status(
            slot,
            "live",
            || format!(", width={}, op={compare_op}, skipped=unknown_op", align * 8),
            S_OK,
        );
        return S_OK;
    }
    let wait = PendingValueWait {
        address,
        compare_op,
        value: cmp_value,
        is_64,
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
                || format!(", state=closed, op={compare_op}"),
                E_INVALIDARG,
            );
            return E_INVALIDARG;
        }
        if let Some(seg_idx) = rec.ensure_segment_index_for_value_wait(&*obj.state.host)
            && let Some(seg) = rec.segments.get_mut(seg_idx)
        {
            seg.value_waits.push(wait);
            rec.has_value_sync = true;
        }
    }
    trace_xbox_ext_slot_status(
        slot,
        "live",
        || format!(", width={}, op={compare_op}, order=value_sync", align * 8),
        S_OK,
    );
    S_OK
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList7::Barrier` Enhanced Barriers handler (slot 146).
///
/// Byte offset `0x490`. On Win64 `rcx = this`, `rdx = num_barrier_groups` (`u32`, upper bits
/// ignored), `r8 = p_barrier_groups` (`*const D3D12_BARRIER_GROUP`). Lowers global, texture, and
/// buffer barriers onto Gantry while driving `DualDepthUavState` companion sync and
/// `pending_xbox_texture_transitions` identically to legacy `ResourceBarrier`.
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_146(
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
        trace_xbox_ext_slot_status(146, label, String::new, E_INVALIDARG);
        return E_INVALIDARG;
    }
    let group_count = num_barrier_groups as u32;
    if group_count == 0 {
        return S_OK;
    }
    // SAFETY: Caller passes `group_count` valid `D3D12_BARRIER_GROUP` entries when accepted.
    let Some(groups) = (unsafe { ffi_array(p_barrier_groups as *const D3D12_BARRIER_GROUP, group_count, u32::MAX) }) else {
        trace_xbox_ext_slot_status(146, "live", || ", groups=invalid".into(), E_INVALIDARG);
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
    let mut has_dynamic_buffer = false;

    for g in groups {
        match g.ty {
            D3D12_BARRIER_TYPE_GLOBAL => {
                // SAFETY: `g.ty == GLOBAL`.
                let ptr = unsafe { g.u.p_global_barriers };
                if g.num_barriers > 0 {
                    // SAFETY: Caller supplies `g.num_barriers` global barriers.
                    let Some(gs) = (unsafe { ffi_array(ptr, g.num_barriers, u32::MAX) }) else {
                        trace_xbox_ext_slot_status(146, "live", || ", global=invalid".into(), E_INVALIDARG);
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
                        trace_xbox_ext_slot_status(146, "live", || ", texture=invalid".into(), E_INVALIDARG);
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
                        trace_xbox_ext_slot_status(146, "live", || ", buffer=invalid".into(), E_INVALIDARG);
                        return E_INVALIDARG;
                    };
                    if bs.iter().any(|bb| {
                        // One that changes nothing must not end a pass or pin the list's epoch.
                        if buffer_barrier_states(bb).is_none() {
                            return false;
                        }
                        // SAFETY: `from_raw` validates live object or returns `None`.
                        unsafe { ID3D12Resource::from_raw(bb.p_resource) }
                            .is_some_and(|r| r.state.inner.has_dynamic_import())
                    }) {
                        has_dynamic_buffer = true;
                    }
                    buffer_count = buffer_count.saturating_add(bs.len() as u32);
                }
            }
            _ => {
                skipped_count = skipped_count.saturating_add(1);
            }
        }
    }

    if global_count == 0 && texture_count == 0 && buffer_count == 0 {
        trace_xbox_ext_slot_status(
            146,
            "live",
            || format!(", groups={group_count}, global={global_count}, skipped={skipped_count}"),
            S_OK,
        );
        return S_OK;
    }

    let shadow_arena = obj.state.shadow_arena().map(Arc::as_ref);
    if !has_dual && !has_dynamic_buffer {
        let mut queue = PendingBarrierQueue::default();
        for g in groups {
            match g.ty {
                D3D12_BARRIER_TYPE_GLOBAL if g.num_barriers > 0 => {
                    // SAFETY: Validated above.
                    let Some(gs) = (unsafe { ffi_array(g.u.p_global_barriers, g.num_barriers, u32::MAX) }) else {
                        continue;
                    };
                    let globals = gs.iter().map(|gb| translate_global_barrier(*gb)).collect();
                    queue.push_globals(globals);
                }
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
                                queue.push_tex_transition(Arc::clone(backing), None, after);
                            } else if let Some(idx) = decoded.single_subresource {
                                queue.push_tex_transition(Arc::clone(backing), Some(idx), after);
                            } else {
                                for layer in
                                    decoded.base_layer..decoded.base_layer + decoded.layer_count
                                {
                                    for mip in
                                        decoded.base_mip..decoded.base_mip + decoded.mip_count
                                    {
                                        queue.push_tex_transition(
                                            Arc::clone(backing),
                                            Some(layer * mip_levels + mip),
                                            after,
                                        );
                                    }
                                }
                            }
                        }
                        if before != after
                            && (decoded.is_whole || (decoded.base_mip == 0 && decoded.base_layer == 0))
                        {
                            queue.push_state_transition(Arc::downgrade(&res.state.inner), after);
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
                        queue.push_resource(Barrier::texture(tex_id, range, before, after));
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
                        let Some(Ok(resolved)) = res.state.inner.try_buffer_handle_fast() else {
                            continue;
                        };
                        let Some((before, after)) = buffer_barrier_states(bb) else {
                            continue;
                        };
                        queue.push_buffer_with_shadow(shadow_arena, resolved.buf_id, before, after);
                    }
                }
                _ => {}
            }
        }
        if !queue.is_empty() {
            let mut rec = obj
                .state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            rec.end_pass_if_active(&*obj.state.host);
            if let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) {
                queue.emit_all(&*obj.state.host, &mut rec, cmd);
            }
        }
        trace_xbox_ext_slot_status(
            146,
            "live",
            || format!(
                ", groups={group_count}, global={global_count}, tex={texture_count}, buf={buffer_count}, skipped={skipped_count}"
            ),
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

    // Kept only when a barrier was recorded.
    let Some(epoch) = EpochForLookup::take_if_open(obj) else {
        return S_OK;
    };
    let mut recorded = false;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(mut cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
        return S_OK;
    };
    let ops_before = rec.replay_op_len();

    for g in groups {
        match g.ty {
            D3D12_BARRIER_TYPE_GLOBAL if g.num_barriers > 0 => {
                // SAFETY: Validated above.
                let Some(gs) = (unsafe { ffi_array(g.u.p_global_barriers, g.num_barriers, u32::MAX) }) else {
                    continue;
                };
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
                let globals = gs.iter().map(|gb| translate_global_barrier(*gb)).collect();
                emit_global_barriers_op(&*obj.state.host, &mut rec, cmd, globals);
            }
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
                    let Some(buf_res) = res.state.inner.try_buffer_handle_fast() else {
                        continue;
                    };
                    let Some((before, after)) = buffer_barrier_states(bb) else {
                        continue;
                    };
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
                                "EnhancedBarrier",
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
                                    emit_global_barriers_op(
                                        &*obj.state.host,
                                        &mut rec,
                                        cmd,
                                        vec![GlobalBarrier::FULL],
                                    );
                                    continue;
                                }
                                BarrierBufferStep::Refused {
                                    rec: next_rec,
                                    cmd: next_cmd,
                                } => {
                                    rec = next_rec;
                                    cmd = next_cmd;
                                    skipped_count = skipped_count.saturating_add(1);
                                    continue;
                                }
                                BarrierBufferStep::CmdListClosed => {
                                    if recorded {
                                        epoch.keep();
                                    }
                                    return S_OK;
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
    if recorded || rec.replay_op_len() != ops_before {
        epoch.keep();
    }
    trace_xbox_ext_slot_status(
        146,
        "live",
        || format!(
            ", groups={group_count}, global={global_count}, tex={texture_count}, buf={buffer_count}, skipped={skipped_count}"
        ),
        S_OK,
    );
    S_OK
}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xbox_ext_slot_trace_builds_text_only_for_a_printed_line() {
        let unused = || -> String { panic!("detail built for a line that is not printed") };
        trace_xbox_ext_slot_status_with(false, 146, "live", unused, S_OK);
        trace_xbox_ext_slot_status_with(false, 71, "live", unused, E_INVALIDARG);
        // After a slot's first line, later successes print nothing.
        trace_xbox_ext_slot_status_with(true, 71, "live", String::new, S_OK);
        trace_xbox_ext_slot_status_with(true, 71, "live", unused, S_OK);
        // A slot without a line never builds one.
        trace_xbox_ext_slot_status_with(true, 999, "live", unused, S_OK);
    }
}
