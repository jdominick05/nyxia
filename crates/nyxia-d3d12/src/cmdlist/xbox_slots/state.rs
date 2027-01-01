//! Xbox-origin command-list state, depth-bounds, state-hint, and reset handlers.

use crate::com::{E_INVALIDARG, HRESULT, S_OK};
use gantry_host_api::command::CommandListKind;
use gantry_host_api::pipeline::check_depth_bounds_range;
use std::ffi::c_void;

use super::super::recording::ReplayOpRef;
use super::super::{ID3D12GraphicsCommandList, cmd_reset_inner, is_active_cmdlist};
use super::discovery::{
    XboxCmdlistExtThisClass, XboxCmdlistExtTraceArgs, XboxExtSlotTraceKind,
    trace_xbox_cmdlist_ext_handler, trace_xbox_cmdlist_ext_slot_kind,
};

nyxia_guest_fn! {
/// Console-origin observed extension handler for command-list vtable slot 131.
///
/// Discovery index 71, byte offset 1048. On Win64 `rcx = this`, and only `rdx` (a1) and `r8`
/// (a2) are proven consumed register arguments: two bounded 32-bit scalar flag-shaped words with
/// zero upper 32 bits observed. `r9` (a3) and every stack word were invariant caller/bridge
/// residue across live hits and are ignored. The words varied with direct vs compute list setup,
/// but the live guest advanced identically (same call counts, next boundary, zero faults) when the
/// call returned `E_NOTIMPL`, `S_OK`, or `E_FAIL`; return-value observation is therefore
/// inconclusive and no public metadata method name or official slot order is claimed.
///
/// Semantic category: opaque/ambiguous scalar flag pair. Accepted live calls store the last
/// validated pair and increment an accepted counter in `Recording` (cleared on creation, `Reset`,
/// and `ClearState`) and return `S_OK`. Null/unregistered `this` or words wider than 32 bits
/// return `E_INVALIDARG` before any state mutation. Gantry has no proven `HostGpu` mapping for
/// these opaque flag words, so no Vulkan command is emitted; this residual limitation is reported
/// honestly rather than fabricating a host effect.
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_131(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    _a3: usize,
) -> i32 {
    if !is_active_cmdlist(this) {
        let this_class = if this.is_null() {
            XboxCmdlistExtThisClass::Null
        } else {
            XboxCmdlistExtThisClass::Unregistered
        };
        trace_xbox_cmdlist_ext_handler(
            131,
            this_class,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    let parsed_a1 = u32::try_from(a1).ok();
    let parsed_a2 = u32::try_from(a2).ok();
    let (Some(v1), Some(v2)) = (parsed_a1, parsed_a2) else {
        trace_xbox_cmdlist_ext_handler(
            131,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot131 {
                a1: parsed_a1,
                a2: parsed_a2,
            },
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.ext_slot_131 = Some((v1, v2));
        rec.ext_slot_131_accepted = rec.ext_slot_131_accepted.saturating_add(1);
    }
    trace_xbox_cmdlist_ext_handler(
        131,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot131 {
            a1: Some(v1),
            a2: Some(v2),
        },
        S_OK,
    );
    S_OK
}
}

nyxia_guest_fn! {
/// Console-origin observed extension handler for command-list vtable slot 132.
///
/// Discovery index 72, byte offset 1056. Invoked immediately before slot 131 on live console
/// command-list objects. On Win64 `rcx = this`, and only `rdx` (a1) is a proven consumed register
/// argument: one bounded 32-bit scalar flag-shaped word with zero upper 32 bits observed. `r8`
/// (a2), `r9` (a3), and every stack word were zero or invariant caller/bridge residue across live
/// hits and are ignored. The word varied with direct vs compute list setup, but the live guest
/// advanced identically (same call counts, next boundary, zero faults) when the call returned
/// `E_NOTIMPL`, `S_OK`, or `E_FAIL`; return-value observation is therefore inconclusive and no
/// public metadata method name or official slot order is claimed.
///
/// Semantic category: opaque/ambiguous scalar flag word. Accepted live calls store the last
/// validated word and increment an accepted counter in `Recording` (cleared on creation, `Reset`,
/// and `ClearState`) and return `S_OK`. Null/unregistered `this` or a word wider than 32 bits
/// returns `E_INVALIDARG` before any state mutation. Gantry has no proven `HostGpu` mapping for
/// this opaque flag word, so no Vulkan command is emitted; this residual limitation is reported
/// honestly rather than fabricating a host effect.
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_132(
    this: *mut c_void,
    a1: usize,
    _a2: usize,
    _a3: usize,
) -> i32 {
    if !is_active_cmdlist(this) {
        let this_class = if this.is_null() {
            XboxCmdlistExtThisClass::Null
        } else {
            XboxCmdlistExtThisClass::Unregistered
        };
        trace_xbox_cmdlist_ext_handler(
            132,
            this_class,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    let parsed_a1 = u32::try_from(a1).ok();
    let Some(v1) = parsed_a1 else {
        trace_xbox_cmdlist_ext_handler(
            132,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: None },
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.ext_slot_132 = Some(v1);
        rec.ext_slot_132_accepted = rec.ext_slot_132_accepted.saturating_add(1);
    }
    trace_xbox_cmdlist_ext_handler(
        132,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot132 { a1: Some(v1) },
        S_OK,
    );
    S_OK
}
}

nyxia_guest_fn! {
/// Console-origin `ID3D12GraphicsCommandList::ResetX` handler for vtable slot 139.
///
/// Discovery index 79, byte offset 1112 (`0x458`). On Win64 `rcx = this`, `rdx = pAllocator`,
/// `r8 = pInitialState`, and `r9 = flags` (low 32-bit `UINT`; upper 32 bits may contain caller
/// residue and are ignored). Validates that `this` is a live registered command list and that
/// `allocator` is non-null before delegating to [`cmd_reset_inner`]. Emits a capped,
/// address-free trace line under `NYXIA_TRACE_D3D12`.
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_139(
    this: *mut c_void,
    allocator: usize,
    initial_state: usize,
    flags: usize,
) -> HRESULT {
    if !is_active_cmdlist(this) {
        let this_class = if this.is_null() {
            XboxCmdlistExtThisClass::Null
        } else {
            XboxCmdlistExtThisClass::Unregistered
        };
        trace_xbox_cmdlist_ext_handler(
            139,
            this_class,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    let reset_flags = flags as u32;
    let initial_state_present = initial_state != 0;
    if allocator == 0 {
        trace_xbox_cmdlist_ext_handler(
            139,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot139 {
                allocator_present: false,
                initial_state_present,
                flags: reset_flags,
            },
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    // `allocator` is confirmed non-null (and is not dereferenced by `cmd_reset_inner`), and
    // `initial_state` is either null or a caller-supplied `ID3D12PipelineState`.
    let hr =
        unsafe { cmd_reset_inner(this, allocator as *mut c_void, initial_state as *mut c_void) };
    trace_xbox_cmdlist_ext_handler(
        139,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot139 {
            allocator_present: true,
            initial_state_present,
            flags: reset_flags,
        },
        hr,
    );
    hr
}
}

macro_rules! xbox_cmdlist_state_hint_stub {
    ($name:ident, $slot:expr) => {
        nyxia_guest_fn! {
        /// Observed console-origin void/no-op state hint for Xbox command-list slot `$slot`.
        ///
        /// Never dereferences `this` or any argument word, and keeps recording into the
        /// lock-free always-on slot counters and bounded first-hit trace.
        #[inline(never)]
        pub(in crate::cmdlist) unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) {
            trace_xbox_cmdlist_ext_slot_kind(
                $slot,
                this,
                arg1,
                arg2,
                arg3,
                XboxExtSlotTraceKind::StateHint,
            );
        }
        }
    };
}

xbox_cmdlist_state_hint_stub!(xbox_cmdlist_ext_slot_75, 75);
xbox_cmdlist_state_hint_stub!(xbox_cmdlist_ext_slot_101, 101);
xbox_cmdlist_state_hint_stub!(xbox_cmdlist_ext_slot_126, 126);
xbox_cmdlist_state_hint_stub!(xbox_cmdlist_ext_slot_142, 142);

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList1::OMSetDepthBounds` handler (slot 70, offset `0x230`).
///
/// Exact Win64 ABI `(this, min_depth: f32, max_depth: f32)` where `min_depth`/`max_depth` arrive
/// in `xmm1`/`xmm2`. Input mapping follows public D3D12 semantics above Gantry's narrower
/// [`check_depth_bounds_range`] contract:
/// - `NaN` values silently convert to `0.0` for both `min_depth` and `max_depth` before range
///   validation (so `(NaN, 1.0)` becomes `(0.0, 1.0)` and `(NaN, NaN)` becomes `(0.0, 0.0)`).
/// - Non-`NaN` out-of-range bounds (`< 0.0`, `> 1.0`, or `±inf`) are ignored cleanly without
///   mutating `Recording::depth_bounds`, calling `HostGpu`, or latching `rec.last_error`.
/// - Valid ranges (`0.0 <= min_depth <= max_depth <= 1.0`) persist on `Recording::depth_bounds`,
///   forward immediately to `HostGpu::set_depth_bounds` when on an active graphics segment and
///   `host.features().depth_bounds` is enabled, and replay across graphics-segment switches and
///   render-pass opens (`Recording::replay_dynamic_om_state`), clearing on `Reset`/`ClearState`.
/// - Inverted post-conversion ranges (`min_depth > max_depth`, including `(min > 0.0, NaN)` ->
///   `(min, 0.0)`) cannot be forwarded through Gantry (`check_depth_bounds_range` refuses
///   `min > max`); as an interim policy, they clear `Recording::depth_bounds = None` (preventing
///   stale previously-persisted bounds from being retained or replayed) without calling `HostGpu`
///   or latching `rec.last_error`.
///
/// Graphics PSO streams whose `DEPTH_STENCIL1` subobject sets `depth_bounds_test_enable != 0`
/// enable `DepthState::depth_bounds_test` when `host.features().depth_bounds` is enabled and a
/// valid depth format is attached; otherwise stream creation fails closed with `E_NOTIMPL`.
///
/// Residual limitation: inverted post-conversion ranges (`min > max`) still clear
/// `Recording::depth_bounds = None` rather than performing fail-all draw blanking, because Gantry
/// refuses `min > max`.
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_70(
    this: *mut c_void,
    min_depth: f32,
    max_depth: f32,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // Public D3D12 `OMSetDepthBounds` converts `NaN` bounds to `0.0` for both parameters.
    let min_depth = if min_depth.is_nan() { 0.0 } else { min_depth };
    let max_depth = if max_depth.is_nan() { 0.0 } else { max_depth };
    // Ignore finite/infinite out-of-range bounds cleanly without mutating state or latching errors.
    if !(0.0..=1.0).contains(&min_depth) || !(0.0..=1.0).contains(&max_depth) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        return;
    }
    // After NaN->0 conversion and `[0.0, 1.0]` check, `check_depth_bounds_range` fails strictly
    // for inverted ranges (`min_depth > max_depth`). Clear any stale persisted bounds rather than
    // retaining the previous range across segments/passes.
    if check_depth_bounds_range(min_depth, max_depth).is_err() {
        rec.depth_bounds = None;
        return;
    }
    rec.depth_bounds = Some((min_depth, max_depth));
    if let Some(seg) = rec.active_segment()
        && !seg.ended
        && seg.kind == CommandListKind::Graphics
        && obj.state.host.features().depth_bounds
        && let Some(cmd) = seg.id
    {
        rec.ensure_recording_epoch();
        if obj
            .state
            .host
            .set_depth_bounds(cmd, min_depth, max_depth)
            .is_ok()
        {
            rec.push_replay_op(ReplayOpRef::SetDepthBounds(min_depth, max_depth));
        }
    }
}
}
