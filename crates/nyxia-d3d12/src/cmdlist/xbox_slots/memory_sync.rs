//! Xbox-origin command-list memory and resource copy handlers (slots 62, 85, and 86).

use crate::com::{E_FAIL, E_INVALIDARG, HRESULT, S_OK};
use crate::trace::trace_xbox_copymem;
use crate::types::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use std::ffi::c_void;
use std::sync::Arc;

use super::super::copy::{cmd_copy_resource, cmd_copy_texture_region};
use super::super::epoch_pin::EpochForLookup;
use super::super::recording::{PendingGuestUmaCopy, ReplayOpRef};
use super::super::{ID3D12GraphicsCommandList, is_active_cmdlist};

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::CopyMemoryToMemoryX` handler (slot 62, offset `0x1f0`).
///
/// Copies `size` bytes from `src_gpu_va` to `dst_gpu_va`.
/// - Validates live `this` via [`is_active_cmdlist`] and rejects closed lists.
/// - Treats `size == 0` as a validated no-op returning `S_OK`.
/// - When both ranges resolve inside live host buffers in `BufferAddressRegistry`, records a host
///   `copy_buffer` operation (plus `ReplayOp::CopyBuffer`) in command-list order, bouncing through
///   a timeline-retired scratch buffer if both ranges overlap inside the same `BufferId`.
/// - Otherwise records a deferred guest-UMA memory copy in `Recording` (preserved across
///   `ClearState` and resubmissions, cleared on `Reset`/`Drop`), which executes on submission only
///   after verifying and pinning `[src..src+size)` (committed readable) and `[dst..dst+size)`
///   (committed writable) using overlap-safe `std::ptr::copy`.
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_62(
    this: *mut c_void,
    dst_gpu_va: u64,
    src_gpu_va: u64,
    size: u64,
    flags: u32,
) -> HRESULT {
    if !is_active_cmdlist(this) {
        let mode = if this.is_null() {
            "null_this"
        } else {
            "unregistered_this"
        };
        trace_xbox_copymem(mode, size, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        trace_xbox_copymem("unregistered_this", size, flags, E_INVALIDARG);
        return E_INVALIDARG;
    };
    // Before the lookups: what is found has to outlast them until it is recorded.
    let epoch = EpochForLookup::take(obj);
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        trace_xbox_copymem("closed_cmdlist", size, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    if size == 0 {
        trace_xbox_copymem("noop", 0, flags, S_OK);
        return S_OK;
    }
    if src_gpu_va.checked_add(size).is_none() || dst_gpu_va.checked_add(size).is_none() {
        trace_xbox_copymem("overflow", size, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    let host_src = obj.state.buffer_addrs.resolve_covering(src_gpu_va, size);
    let host_dst = obj.state.buffer_addrs.resolve_covering(dst_gpu_va, size);
    if let (Some((src_buf, src_off, _)), Some((dst_buf, dst_off, _))) = (host_src, host_dst) {
        if src_buf == dst_buf && src_off == dst_off {
            trace_xbox_copymem("host_same_noop", size, flags, S_OK);
            return S_OK;
        }
        rec.end_pass_if_active(&*obj.state.host);
        let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
            trace_xbox_copymem("no_segment", size, flags, E_FAIL);
            return E_FAIL;
        };
        epoch.keep();
        let shadow_mode = obj.state.rt_control.diag_psb_uma_mode()
            == crate::rt_control::DiagPsbUmaMode::ShadowArena;
        let active_shadow = shadow_mode
            .then(|| obj.state.shadow_arena().map(Arc::as_ref))
            .flatten();
        let cmd_kind = rec
            .active_segment()
            .map_or(CommandListKind::Graphics, |s| s.kind);
        if cmd_kind != CommandListKind::Copy
            && let Err(e) = rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, cmd)
        {
            rec.record_err(Err(e));
            trace_xbox_copymem("shadow_restore_err", size, flags, E_FAIL);
            return E_FAIL;
        }
        let anchors_enabled = obj.state.rt_control.diag_shadow_anchors_enabled();
        let same_buf_overlap = src_buf == dst_buf
            && src_off < dst_off.saturating_add(size)
            && dst_off < src_off.saturating_add(size);
        if same_buf_overlap {
            let usage = BufferUsage {
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::default()
            };
            let scratch_desc = BufferDesc::new(size, usage).in_memory(MemoryClass::Device);
            let scratch = match obj.state.host.create_buffer(&scratch_desc) {
                Ok(id) => id,
                Err(e) => {
                    rec.record_err(Err(e));
                    trace_xbox_copymem("host_bounce_alloc_err", size, flags, E_FAIL);
                    return E_FAIL;
                }
            };
            rec.scratch_buffers.push(scratch);
            let copy_in = BufferCopy::new(BufferRange::new(src_buf, src_off, size), scratch, 0);
            let r_in = super::super::shadow_arena::emit_shadow_aware_buffer_copy(
                &*obj.state.host,
                cmd,
                cmd_kind,
                copy_in,
                active_shadow,
                anchors_enabled,
            );
            let ok_in = r_in.is_ok();
            rec.record_op(r_in, ReplayOpRef::CopyBuffer(&copy_in));
            if !ok_in {
                trace_xbox_copymem("host_bounce_err", size, flags, E_FAIL);
                return E_FAIL;
            }
            let barrier = [Barrier::buffer(
                scratch,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )];
            let r_bar = obj.state.host.barriers(cmd, &barrier);
            let ok_bar = r_bar.is_ok();
            rec.record_op(r_bar, ReplayOpRef::Barriers(&barrier));
            if !ok_bar {
                trace_xbox_copymem("host_bounce_err", size, flags, E_FAIL);
                return E_FAIL;
            }
            let copy_out = BufferCopy::new(BufferRange::new(scratch, 0, size), dst_buf, dst_off);
            let r_out = super::super::shadow_arena::emit_shadow_aware_buffer_copy(
                &*obj.state.host,
                cmd,
                cmd_kind,
                copy_out,
                active_shadow,
                anchors_enabled,
            );
            let hr = if r_out.is_ok() { S_OK } else { E_FAIL };
            rec.record_op(r_out, ReplayOpRef::CopyBuffer(&copy_out));
            trace_xbox_copymem("host_bounce_copy", size, flags, hr);
            return hr;
        }
        let copy = BufferCopy::new(BufferRange::new(src_buf, src_off, size), dst_buf, dst_off);
        let r = super::super::shadow_arena::emit_shadow_aware_buffer_copy(
            &*obj.state.host,
            cmd,
            cmd_kind,
            copy,
            active_shadow,
            anchors_enabled,
        );
        let hr = if r.is_ok() { S_OK } else { E_FAIL };
        rec.record_op(r, ReplayOpRef::CopyBuffer(&copy));
        trace_xbox_copymem("host_copy", size, flags, hr);
        return hr;
    }

    if src_gpu_va == 0
        || dst_gpu_va == 0
        || size > (isize::MAX as u64)
        || usize::try_from(size).is_err()
        || usize::try_from(src_gpu_va).is_err()
        || usize::try_from(dst_gpu_va).is_err()
        || usize::try_from(src_gpu_va + size).is_err()
        || usize::try_from(dst_gpu_va + size).is_err()
    {
        trace_xbox_copymem("invalid_va", size, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    rec.pending_uma_copies.push(PendingGuestUmaCopy {
        dst_va: dst_gpu_va,
        src_va: src_gpu_va,
        size,
        flags,
    });
    trace_xbox_copymem("deferred_uma", size, flags, S_OK);
    S_OK
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::CopyTextureRegionX` handler (slot 85, offset `0x2a8`).
///
/// Exact 8-argument Win64 ABI matching `CopyTextureRegion` plus trailing `UINT Flags` (ignored).
/// Validates live `this` via [`is_active_cmdlist`] and forwards directly to
/// [`cmd_copy_texture_region`].
#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_85(
    this: *mut c_void,
    dst: *const D3D12_TEXTURE_COPY_LOCATION,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const D3D12_TEXTURE_COPY_LOCATION,
    src_box: *const D3D12_BOX,
    _flags: u32,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer;
    // `cmd_copy_texture_region` null-checks `dst`, `src`, their resource pointers, and `src_box`.
    unsafe { cmd_copy_texture_region(this, dst, dst_x, dst_y, dst_z, src, src_box) };
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::CopyResourceX` handler (slot 86, offset `0x2b0`).
///
/// Exact 4-argument Win64 ABI matching `CopyResource` plus trailing `UINT Flags` (ignored).
/// Validates live `this` via [`is_active_cmdlist`] and forwards directly to [`cmd_copy_resource`].
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_86(
    this: *mut c_void,
    dst: *mut c_void,
    src: *mut c_void,
    _flags: u32,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer;
    // `cmd_copy_resource` null-checks `dst` and `src`.
    unsafe { cmd_copy_resource(this, dst, src) };
}
}
