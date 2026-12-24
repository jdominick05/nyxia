//! Xbox-origin extended command-list discovery slots and tracing helpers.

use crate::com::{E_FAIL, E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK};
use crate::exports::{
    GuestAllocationOutcome, GuestVirtualAllocation, VirtualAllocationQueryCallback,
};
use crate::resource::{
    GuestVaSync, new_guest_va_sync_buffer_inner, range_touches_physical_allocation,
};
use crate::trace::{d3d12_trace_enabled, trace_xbox_copymem};
use crate::types::{
    D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION, d3d12_guest_committed_resource_attributes,
};
use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind};
use gantry_host_api::pipeline::check_depth_bounds_range;
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use super::barriers::{
    xbox_cmdlist_ext_slot_71, xbox_cmdlist_ext_slot_72, xbox_cmdlist_ext_slot_73,
    xbox_cmdlist_ext_slot_74, xbox_cmdlist_ext_slot_146,
};
use super::copy::{align_up_u64, cmd_copy_resource, cmd_copy_texture_region};
use super::draws::cmd_dispatch_with_flags;
use super::recording::{
    AlignedHeapBlock, InlineUploadBacking, InlineUploadBlock, InlineUploadCpuBacking,
    PendingGuestUmaCopy, ReplayOp,
};
use super::vtable::{
    XBOX_CMDLIST_EXT_BASE_SLOT, XBOX_CMDLIST_EXT_SLOT_COUNT, XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT,
    XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT, XboxCmdlistTailVtbl, XboxGraphicsCommandListExtensionFn,
};
use super::{ID3D12GraphicsCommandList, cmd_reset_inner, is_active_cmdlist};

/// Classification of the observed `this` pointer for slot 131/132/139 handler tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum XboxCmdlistExtThisClass {
    /// Registered live command-list pointer.
    Live,
    /// Null `this` pointer.
    Null,
    /// Non-null pointer not present in the live-command-list registry (fabricated or stale).
    Unregistered,
}

/// Parsed bounded argument view used only by the slot 131/132/139 trace formatter.
///
/// Out-of-width consumed words are represented as `None` so raw pointer-shaped values are never
/// formatted; pointer parameters are recorded only as presence booleans and unconsumed trailing
/// registers are not represented at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum XboxCmdlistExtTraceArgs {
    /// Refusal before any consumed scalar argument was decoded (null/unregistered `this`).
    NotDecoded,
    /// Slot 131 consumed words; `None` means the raw register did not fit in `u32`.
    Slot131 { a1: Option<u32>, a2: Option<u32> },
    /// Slot 132 consumed word; `None` means the raw register did not fit in `u32`.
    Slot132 { a1: Option<u32> },
    /// Slot 139 (`ResetX`) argument presence and low 32-bit `UINT` flags (never logs raw pointers).
    Slot139 {
        allocator_present: bool,
        initial_state_present: bool,
        flags: u32,
    },
}

/// Format one bounded slot 131/132/139 handler trace line from parsed, privacy-safe fields.
///
/// Pure and allocation-bounded to the returned `String`: no environment read, no atomic access,
/// no stderr write, no pointer dereference, and no raw pointer/address formatting. Returns
/// `None` for slots outside `{131, 132, 139}` or when the argument variant does not match the slot.
#[must_use]
pub(super) fn format_xbox_cmdlist_ext_handler_trace(
    slot: u32,
    this: XboxCmdlistExtThisClass,
    args: XboxCmdlistExtTraceArgs,
    hr: HRESULT,
) -> Option<String> {
    match (slot, args) {
        (131 | 132 | 139, XboxCmdlistExtTraceArgs::NotDecoded)
        | (131, XboxCmdlistExtTraceArgs::Slot131 { .. })
        | (132, XboxCmdlistExtTraceArgs::Slot132 { .. })
        | (139, XboxCmdlistExtTraceArgs::Slot139 { .. }) => {}
        _ => return None,
    }
    let this_label = match this {
        XboxCmdlistExtThisClass::Live => "live",
        XboxCmdlistExtThisClass::Null => "null",
        XboxCmdlistExtThisClass::Unregistered => "unregistered",
    };
    let fields = match args {
        XboxCmdlistExtTraceArgs::NotDecoded => String::new(),
        XboxCmdlistExtTraceArgs::Slot131 { a1, a2 } => {
            let a1_desc = match a1 {
                Some(v) => format!(", a1={v:#010x}"),
                None => ", a1=invalid".to_string(),
            };
            let a2_desc = match a2 {
                Some(v) => format!(", a2={v:#010x}"),
                None => ", a2=invalid".to_string(),
            };
            format!("{a1_desc}{a2_desc}")
        }
        XboxCmdlistExtTraceArgs::Slot132 { a1 } => match a1 {
            Some(v) => format!(", a1={v:#010x}"),
            None => ", a1=invalid".to_string(),
        },
        XboxCmdlistExtTraceArgs::Slot139 {
            allocator_present,
            initial_state_present,
            flags,
        } => {
            let alloc_label = if allocator_present { "present" } else { "null" };
            let state_label = if initial_state_present {
                "present"
            } else {
                "null"
            };
            format!(", allocator={alloc_label}, initial_state={state_label}, flags={flags:#010x}")
        }
    };
    Some(format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[{slot}] (this={this_label}{fields}) -> hr={}",
        crate::trace::format_hr(hr)
    ))
}

/// Dependency-injected capped trace helper used by the slot 131/132/139 handlers and unit tests.
///
/// When `enabled` is `false`, returns `None` before any atomic RMW or formatting. When enabled,
/// the first call per slot always produces a line via the per-slot bit in `first_hit_mask`;
/// repeated successful calls are suppressed. Refusal/error lines (`hr < 0`) use per-slot counters
/// in `refusal_counts` and stop after 16 lines per slot, bounding total output. Out-of-range slots
/// return `None` without touching the mask or counters.
pub(super) fn trace_xbox_cmdlist_ext_handler_with(
    slot: u32,
    this: XboxCmdlistExtThisClass,
    args: XboxCmdlistExtTraceArgs,
    hr: HRESULT,
    enabled: bool,
    first_hit_mask: &AtomicU64,
    refusal_counts: &[AtomicU64; 3],
) -> Option<String> {
    if !enabled {
        return None;
    }
    let index = match slot {
        131 => 0usize,
        132 => 1usize,
        139 => 2usize,
        _ => return None,
    };
    let bit = 1u64 << index;
    let first = first_hit_mask.fetch_or(bit, Ordering::Relaxed) & bit == 0;
    if !first && hr >= 0 {
        return None;
    }
    if hr < 0 {
        let count = refusal_counts[index].fetch_add(1, Ordering::Relaxed);
        if count >= 16 {
            return None;
        }
    }
    format_xbox_cmdlist_ext_handler_trace(slot, this, args, hr)
}

/// Emit a bounded trace line for observed extension slots 131/132/139.
///
/// The disabled fast path returns after one cached gate check with no formatting, atomic RMW, or
/// stderr write. At most one first-hit line per slot is emitted, and refusal/error lines are
/// capped at 16 per slot (including a refusal first hit).
fn trace_xbox_cmdlist_ext_handler(
    slot: u32,
    this: XboxCmdlistExtThisClass,
    args: XboxCmdlistExtTraceArgs,
    hr: HRESULT,
) {
    static FIRST_HIT_MASK: AtomicU64 = AtomicU64::new(0);
    static REFUSAL_COUNTS: [AtomicU64; 3] =
        [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if let Some(line) = trace_xbox_cmdlist_ext_handler_with(
        slot,
        this,
        args,
        hr,
        true,
        &FIRST_HIT_MASK,
        &REFUSAL_COUNTS,
    ) {
        eprintln!("{line}");
    }
}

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
unsafe extern "win64" fn xbox_cmdlist_ext_slot_131(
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
unsafe extern "win64" fn xbox_cmdlist_ext_slot_132(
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
unsafe extern "win64" fn xbox_cmdlist_ext_slot_139(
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

macro_rules! xbox_cmdlist_discovery_stub {
    ($name:ident, $index:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` discovery stub that never dereferences its arguments.
        #[inline(never)]
        pub(super) unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) -> i32 {
            trace_xbox_cmdlist_ext_slot_kind(
                XBOX_CMDLIST_EXT_BASE_SLOT + $index,
                this,
                arg1,
                arg2,
                arg3,
                XboxExtSlotTraceKind::DiscoveryStub,
            );
            E_NOTIMPL
        }
        }
    };
}

macro_rules! xbox_cmdlist_state_hint_stub {
    ($name:ident, $slot:expr) => {
        nyxia_guest_fn! {
        /// Observed console-origin void/no-op state hint for Xbox command-list slot `$slot`.
        ///
        /// Never dereferences `this` or any argument word, and keeps recording into the
        /// lock-free always-on slot counters and bounded first-hit trace.
        #[inline(never)]
        pub(super) unsafe extern "win64" fn $name(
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

macro_rules! xbox_cmdlist_pre_heaps_stub {
    ($name:ident, $slot:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` Xbox pre-`SetDescriptorHeaps` discovery stub that never
        /// dereferences its arguments.
        pub(super) unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) -> i32 {
            trace_xbox_cmdlist_pre_heaps_slot($slot, this, arg1, arg2, arg3);
            E_NOTIMPL
        }
        }
    };
}

xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_27, 27);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_28, 28);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_29, 29);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_30, 30);
xbox_cmdlist_pre_heaps_stub!(xbox_pre_heaps_slot_31, 31);

/// Format one bounded Xbox pre-`SetDescriptorHeaps` discovery slot trace line (`27..=31`).
#[must_use]
pub fn format_xbox_cmdlist_pre_heaps_slot_trace(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> Option<String> {
    let index = slot.checked_sub(XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT)?;
    if index as usize >= XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT {
        return None;
    }
    Some(format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    ))
}

/// Emit a once-per-slot trace line for Xbox pre-`SetDescriptorHeaps` slots (`27..=31`).
///
/// Uses a 256-entry `AtomicBool` table so every slot index `0..256` is bounds-safe without
/// underflow or out-of-bounds indexing.
fn trace_xbox_cmdlist_pre_heaps_slot(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static HIT_FLAGS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
    let Some(flag) = HIT_FLAGS.get(slot as usize) else {
        return;
    };
    if flag.swap(true, Ordering::Relaxed) {
        return;
    }
    if let Some(line) = format_xbox_cmdlist_pre_heaps_slot_trace(slot, this, arg1, arg2, arg3) {
        eprintln!("{line}");
    }
}

xbox_cmdlist_discovery_stub!(xbox_ext_slot_00, 0);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_01, 1);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_02, 2);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_03, 3);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_04, 4);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_05, 5);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_06, 6);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_07, 7);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_08, 8);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_09, 9);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_10, 10);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_11, 11);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_12, 12);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_13, 13);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_14, 14);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_15, 15);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_16, 16);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_17, 17);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_18, 18);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_19, 19);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_20, 20);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_21, 21);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_22, 22);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_23, 23);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_24, 24);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_25, 25);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_26, 26);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_27, 27);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_28, 28);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_29, 29);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_30, 30);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_31, 31);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_32, 32);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_33, 33);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_34, 34);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_35, 35);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_36, 36);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_37, 37);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_38, 38);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_39, 39);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_40, 40);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_41, 41);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_42, 42);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_43, 43);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_44, 44);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_45, 45);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_46, 46);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_47, 47);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_48, 48);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_49, 49);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_50, 50);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_51, 51);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_52, 52);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_53, 53);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_54, 54);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_55, 55);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_56, 56);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_57, 57);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_58, 58);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_59, 59);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_60, 60);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_61, 61);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_62, 62);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_63, 63);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_64, 64);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_65, 65);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_66, 66);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_67, 67);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_68, 68);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_69, 69);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_70, 70);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_73, 73);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_74, 74);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_75, 75);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_76, 76);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_77, 77);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_78, 78);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_80, 80);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_81, 81);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_82, 82);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_83, 83);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_84, 84);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_85, 85);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_86, 86);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_87, 87);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_88, 88);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_89, 89);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_90, 90);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_91, 91);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_92, 92);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_93, 93);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_94, 94);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_95, 95);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_96, 96);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_97, 97);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_98, 98);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_99, 99);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_100, 100);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_101, 101);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_102, 102);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_103, 103);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_104, 104);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_105, 105);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_106, 106);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_107, 107);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_108, 108);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_109, 109);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_110, 110);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_111, 111);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_112, 112);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_113, 113);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_114, 114);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_115, 115);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_116, 116);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_117, 117);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_118, 118);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_119, 119);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_120, 120);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_121, 121);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_122, 122);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_123, 123);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_124, 124);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_125, 125);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_126, 126);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_127, 127);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_128, 128);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_129, 129);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_130, 130);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_131, 131);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_132, 132);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_133, 133);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_134, 134);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_135, 135);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_136, 136);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_137, 137);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_138, 138);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_139, 139);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_140, 140);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_141, 141);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_142, 142);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_143, 143);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_144, 144);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_145, 145);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_146, 146);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_147, 147);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_148, 148);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_149, 149);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_150, 150);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_151, 151);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_152, 152);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_153, 153);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_154, 154);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_155, 155);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_156, 156);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_157, 157);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_158, 158);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_159, 159);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_160, 160);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_161, 161);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_162, 162);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_163, 163);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_164, 164);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_165, 165);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_166, 166);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_167, 167);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_168, 168);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_169, 169);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_170, 170);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_171, 171);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_172, 172);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_173, 173);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_174, 174);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_175, 175);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_176, 176);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_177, 177);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_178, 178);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_179, 179);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_180, 180);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_181, 181);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_182, 182);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_183, 183);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_184, 184);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_185, 185);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_186, 186);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_187, 187);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_188, 188);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_189, 189);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_190, 190);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_191, 191);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_192, 192);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_193, 193);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_194, 194);
xbox_cmdlist_discovery_stub!(xbox_ext_slot_195, 195);

/// Build the nyxia-owned tail for slots `60..=255`.
///
/// Discovery indices `0..=70`, `73..=78`, and `80..=195` point at distinct traced `E_NOTIMPL`
/// stubs; indices `71`, `72`, and `79` (slots `131`, `132`, and `139`) point at the observed
/// console-origin handlers. The value initializes the trailing `xbox_discovery` field of the static
/// `CMDLIST_VTBL`.
pub(super) const fn xbox_discovery_slots()
-> [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT] {
    [
        xbox_ext_slot_00,
        xbox_ext_slot_01,
        xbox_ext_slot_02,
        xbox_ext_slot_03,
        xbox_ext_slot_04,
        xbox_ext_slot_05,
        xbox_ext_slot_06,
        xbox_ext_slot_07,
        xbox_ext_slot_08,
        xbox_ext_slot_09,
        xbox_ext_slot_10,
        xbox_ext_slot_11,
        xbox_ext_slot_12,
        xbox_ext_slot_13,
        xbox_ext_slot_14,
        xbox_ext_slot_15,
        xbox_ext_slot_16,
        xbox_ext_slot_17,
        xbox_ext_slot_18,
        xbox_ext_slot_19,
        xbox_ext_slot_20,
        xbox_ext_slot_21,
        xbox_ext_slot_22,
        xbox_ext_slot_23,
        xbox_ext_slot_24,
        xbox_ext_slot_25,
        xbox_ext_slot_26,
        xbox_ext_slot_27,
        xbox_ext_slot_28,
        xbox_ext_slot_29,
        xbox_ext_slot_30,
        xbox_ext_slot_31,
        xbox_ext_slot_32,
        xbox_ext_slot_33,
        xbox_ext_slot_34,
        xbox_ext_slot_35,
        xbox_ext_slot_36,
        xbox_ext_slot_37,
        xbox_ext_slot_38,
        xbox_ext_slot_39,
        xbox_ext_slot_40,
        xbox_ext_slot_41,
        xbox_ext_slot_42,
        xbox_ext_slot_43,
        xbox_ext_slot_44,
        xbox_ext_slot_45,
        xbox_ext_slot_46,
        xbox_ext_slot_47,
        xbox_ext_slot_48,
        xbox_ext_slot_49,
        xbox_ext_slot_50,
        xbox_ext_slot_51,
        xbox_ext_slot_52,
        xbox_ext_slot_53,
        xbox_ext_slot_54,
        xbox_ext_slot_55,
        xbox_ext_slot_56,
        xbox_ext_slot_57,
        xbox_ext_slot_58,
        xbox_ext_slot_59,
        xbox_ext_slot_60,
        xbox_ext_slot_61,
        xbox_ext_slot_62,
        xbox_ext_slot_63,
        xbox_ext_slot_64,
        xbox_ext_slot_65,
        xbox_ext_slot_66,
        xbox_ext_slot_67,
        xbox_ext_slot_68,
        xbox_ext_slot_69,
        xbox_ext_slot_70,
        xbox_cmdlist_ext_slot_131,
        xbox_cmdlist_ext_slot_132,
        xbox_ext_slot_73,
        xbox_ext_slot_74,
        xbox_ext_slot_75,
        xbox_ext_slot_76,
        xbox_ext_slot_77,
        xbox_ext_slot_78,
        xbox_cmdlist_ext_slot_139,
        xbox_ext_slot_80,
        xbox_ext_slot_81,
        xbox_ext_slot_82,
        xbox_ext_slot_83,
        xbox_ext_slot_84,
        xbox_ext_slot_85,
        xbox_ext_slot_86,
        xbox_ext_slot_87,
        xbox_ext_slot_88,
        xbox_ext_slot_89,
        xbox_ext_slot_90,
        xbox_ext_slot_91,
        xbox_ext_slot_92,
        xbox_ext_slot_93,
        xbox_ext_slot_94,
        xbox_ext_slot_95,
        xbox_ext_slot_96,
        xbox_ext_slot_97,
        xbox_ext_slot_98,
        xbox_ext_slot_99,
        xbox_ext_slot_100,
        xbox_ext_slot_101,
        xbox_ext_slot_102,
        xbox_ext_slot_103,
        xbox_ext_slot_104,
        xbox_ext_slot_105,
        xbox_ext_slot_106,
        xbox_ext_slot_107,
        xbox_ext_slot_108,
        xbox_ext_slot_109,
        xbox_ext_slot_110,
        xbox_ext_slot_111,
        xbox_ext_slot_112,
        xbox_ext_slot_113,
        xbox_ext_slot_114,
        xbox_ext_slot_115,
        xbox_ext_slot_116,
        xbox_ext_slot_117,
        xbox_ext_slot_118,
        xbox_ext_slot_119,
        xbox_ext_slot_120,
        xbox_ext_slot_121,
        xbox_ext_slot_122,
        xbox_ext_slot_123,
        xbox_ext_slot_124,
        xbox_ext_slot_125,
        xbox_ext_slot_126,
        xbox_ext_slot_127,
        xbox_ext_slot_128,
        xbox_ext_slot_129,
        xbox_ext_slot_130,
        xbox_ext_slot_131,
        xbox_ext_slot_132,
        xbox_ext_slot_133,
        xbox_ext_slot_134,
        xbox_ext_slot_135,
        xbox_ext_slot_136,
        xbox_ext_slot_137,
        xbox_ext_slot_138,
        xbox_ext_slot_139,
        xbox_ext_slot_140,
        xbox_ext_slot_141,
        xbox_ext_slot_142,
        xbox_ext_slot_143,
        xbox_ext_slot_144,
        xbox_ext_slot_145,
        xbox_ext_slot_146,
        xbox_ext_slot_147,
        xbox_ext_slot_148,
        xbox_ext_slot_149,
        xbox_ext_slot_150,
        xbox_ext_slot_151,
        xbox_ext_slot_152,
        xbox_ext_slot_153,
        xbox_ext_slot_154,
        xbox_ext_slot_155,
        xbox_ext_slot_156,
        xbox_ext_slot_157,
        xbox_ext_slot_158,
        xbox_ext_slot_159,
        xbox_ext_slot_160,
        xbox_ext_slot_161,
        xbox_ext_slot_162,
        xbox_ext_slot_163,
        xbox_ext_slot_164,
        xbox_ext_slot_165,
        xbox_ext_slot_166,
        xbox_ext_slot_167,
        xbox_ext_slot_168,
        xbox_ext_slot_169,
        xbox_ext_slot_170,
        xbox_ext_slot_171,
        xbox_ext_slot_172,
        xbox_ext_slot_173,
        xbox_ext_slot_174,
        xbox_ext_slot_175,
        xbox_ext_slot_176,
        xbox_ext_slot_177,
        xbox_ext_slot_178,
        xbox_ext_slot_179,
        xbox_ext_slot_180,
        xbox_ext_slot_181,
        xbox_ext_slot_182,
        xbox_ext_slot_183,
        xbox_ext_slot_184,
        xbox_ext_slot_185,
        xbox_ext_slot_186,
        xbox_ext_slot_187,
        xbox_ext_slot_188,
        xbox_ext_slot_189,
        xbox_ext_slot_190,
        xbox_ext_slot_191,
        xbox_ext_slot_192,
        xbox_ext_slot_193,
        xbox_ext_slot_194,
        xbox_ext_slot_195,
    ]
}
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
///   resubmissions, cleared on `Reset`/`ClearState`/`Drop`), which executes on submission only
///   after verifying and pinning `[src..src+size)` (committed readable) and `[dst..dst+size)`
///   (committed writable) using overlap-safe `std::ptr::copy`.
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_62(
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
        let Some(cmd) = rec.active_segment_id_pinned() else {
            trace_xbox_copymem("no_segment", size, flags, E_FAIL);
            return E_FAIL;
        };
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
            let r_in = obj.state.host.copy_buffer(cmd, &copy_in);
            let ok_in = r_in.is_ok();
            rec.record_op(r_in, ReplayOp::CopyBuffer(copy_in));
            if !ok_in {
                trace_xbox_copymem("host_bounce_err", size, flags, E_FAIL);
                return E_FAIL;
            }
            let barrier = vec![Barrier::buffer(
                scratch,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            )];
            let r_bar = obj.state.host.barriers(cmd, &barrier);
            let ok_bar = r_bar.is_ok();
            rec.record_op(r_bar, ReplayOp::Barriers(barrier));
            if !ok_bar {
                trace_xbox_copymem("host_bounce_err", size, flags, E_FAIL);
                return E_FAIL;
            }
            let copy_out = BufferCopy::new(BufferRange::new(scratch, 0, size), dst_buf, dst_off);
            let r_out = obj.state.host.copy_buffer(cmd, &copy_out);
            let hr = if r_out.is_ok() { S_OK } else { E_FAIL };
            rec.record_op(r_out, ReplayOp::CopyBuffer(copy_out));
            trace_xbox_copymem("host_bounce_copy", size, flags, hr);
            return hr;
        }
        let copy = BufferCopy::new(BufferRange::new(src_buf, src_off, size), dst_buf, dst_off);
        let r = obj.state.host.copy_buffer(cmd, &copy);
        let hr = if r.is_ok() { S_OK } else { E_FAIL };
        rec.record_op(r, ReplayOp::CopyBuffer(copy));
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
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_70(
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
    {
        let cmd = seg.id;
        rec.ensure_recording_epoch();
        if obj
            .state
            .host
            .set_depth_bounds(cmd, min_depth, max_depth)
            .is_ok()
        {
            rec.push_replay_op(ReplayOp::SetDepthBounds(min_depth, max_depth));
        }
    }
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::DispatchX` handler (slot 80, offset `0x280`).
///
/// Exact 5-argument Win64 ABI matching `Dispatch(x, y, z)` plus trailing `UINT Flags` on the
/// stack. When `flags & 0x20 != 0` (`THREAD_DIMENSIONS`), `(x, y, z)` are thread dimensions and
/// are divided by the active compute pipeline's SPIR-V `LocalSize` via `div_ceil` (preserving `0`
/// as `0`). Otherwise `(x, y, z)` are forwarded as threadgroup dimensions. Validates live `this`
/// via [`is_active_cmdlist`] and delegates to [`cmd_dispatch_with_flags`], preserving closed-list
/// rejection, `PipelineKind::Unavailable` skip, no-PSO rejection, inline-upload raw-VA guarding,
/// compute-segment switching, and compute root flushing.
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_80(
    this: *mut c_void,
    x: u32,
    y: u32,
    z: u32,
    flags: u32,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    unsafe { cmd_dispatch_with_flags(this, x, y, z, flags) };
}
}

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::CopyTextureRegionX` handler (slot 85, offset `0x2a8`).
///
/// Exact 8-argument Win64 ABI matching `CopyTextureRegion` plus trailing `UINT Flags` (ignored).
/// Validates live `this` via [`is_active_cmdlist`] and forwards directly to
/// [`cmd_copy_texture_region`].
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_85(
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
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_86(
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

/// Default chunk size for Xbox slot-148 inline command-buffer upload allocations (256 KiB).
///
/// Always `>= 64 KiB` so `XMemAllocDefault` routes guest chunks through `WindowsMemory::reserve`
/// (`< 40-bit` GPU VA space on Windows) while amortizing buffer creation across small inline
/// constant and shader-parameter allocations.
pub(super) const DEFAULT_INLINE_UPLOAD_CHUNK_BYTES: u64 = 256 * 1024;

/// Maximum single allocation size accepted by Xbox slot-148 inline upload allocation (64 MiB).
pub(super) const MAX_INLINE_UPLOAD_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum explicit power-of-two alignment accepted by Xbox slot-148 inline upload allocation
/// (64 KiB).
pub(super) const MAX_INLINE_UPLOAD_ALIGNMENT: u64 = 64 * 1024;

/// Minimum remaining buffer span guaranteed past any slot-148 pointer so `record_root_descriptor`
/// resolves on its `ROOT_DESC_MIN_SPAN` (256 B) fast path.
const INLINE_UPLOAD_ROOT_DESC_MIN_SPAN: u64 = 256;

/// Minimum 64 KiB chunk granularity for guest-allocator / virtual-memory backing.
const INLINE_UPLOAD_CHUNK_GRANULARITY: u64 = 64 * 1024;

/// Build an owned-range query callback confirming `[base .. base + size)` is committed and
/// CPU-readable for slot-148 `GuestVaSync` fallback blocks.
fn owned_inline_upload_allocation_query(
    base: usize,
    size: usize,
) -> VirtualAllocationQueryCallback {
    const PAGE_READWRITE: u32 = 0x04;
    let end = base.checked_add(size);
    Arc::new(move |addr: usize| {
        let end = end?;
        if base == 0 || size == 0 || addr < base || addr >= end {
            return None;
        }
        Some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: size,
            region_base: base,
            region_size: size,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    })
}

nyxia_guest_fn! {
/// Xbox-origin inline command-buffer upload allocation handler (slot 148, offset `0x4a0`).
///
/// Exact 3-argument Win64 ABI `(this, size: u64, alignment: u64) -> *mut u8`.
/// - Returns null fail-closed when `this` is invalid/unregistered, the command list is closed,
///   `size == 0` or exceeds [`MAX_INLINE_UPLOAD_ALLOC_BYTES`] / `max_buffer_bytes`, or `alignment`
///   is non-zero and not a power of two `<= 64 KiB`.
/// - Normalizes `alignment == 0` to `16` and enforces a minimum 4-byte alignment so every returned
///   pointer satisfies Gantry root-descriptor alignment requirements.
/// - Bump-allocates zero-initialized slices from per-command-list chunks backed by a GPU-visible
///   host buffer registered in `BufferAddressRegistry` (zero-copy `import_host_buffer` preferred,
///   falling back cleanly to `MemoryClass::Upload` + `GuestVaSync` / `Close()` upload flush).
pub(super) unsafe extern "win64" fn xbox_cmdlist_ext_slot_148(
    this: *mut c_void,
    size: u64,
    alignment: u64,
) -> *mut u8 {
    if !is_active_cmdlist(this) {
        return std::ptr::null_mut();
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return std::ptr::null_mut();
    };
    if size == 0
        || size > MAX_INLINE_UPLOAD_ALLOC_BYTES
        || size > isize::MAX as u64
        || usize::try_from(size).is_err()
    {
        return std::ptr::null_mut();
    }
    if alignment != 0 && (!alignment.is_power_of_two() || alignment > MAX_INLINE_UPLOAD_ALIGNMENT) {
        return std::ptr::null_mut();
    }
    let effective_align = (if alignment == 0 { 16 } else { alignment }).max(4);
    let host_max_buffer_bytes = obj.state.host.features().max_buffer_bytes;
    if host_max_buffer_bytes != 0 && size > host_max_buffer_bytes {
        return std::ptr::null_mut();
    }
    let min_tail = if host_max_buffer_bytes != 0 {
        INLINE_UPLOAD_ROOT_DESC_MIN_SPAN.min(host_max_buffer_bytes)
    } else {
        INLINE_UPLOAD_ROOT_DESC_MIN_SPAN
    };

    // Fast path: bump-allocate from an existing chunk on this command list.
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            return std::ptr::null_mut();
        }
        for block in rec.inline_upload_blocks.iter_mut().rev() {
            if let Some(ptr) = block.try_bump_alloc(size, effective_align, min_tail) {
                return ptr;
            }
        }
    }

    // Slow path (outside the `Recording` lock): allocate a new backing chunk and host buffer.
    let import_align_opt = obj
        .state
        .host
        .host_memory_import_alignment()
        .filter(|&a| a != 0 && a.is_power_of_two());
    let min_needed = size.max(min_tail);
    let mut target_usable = DEFAULT_INLINE_UPLOAD_CHUNK_BYTES.max(min_needed);
    if host_max_buffer_bytes != 0 {
        target_usable = target_usable.min(host_max_buffer_bytes).max(min_needed);
    }
    let chunk_gran = match import_align_opt {
        Some(ia) if ia <= MAX_INLINE_UPLOAD_ALLOC_BYTES => INLINE_UPLOAD_CHUNK_GRANULARITY.max(ia),
        _ => INLINE_UPLOAD_CHUNK_GRANULARITY,
    };
    let usable_size = if let Some(aligned) = align_up_u64(target_usable, chunk_gran)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else if let Some(ia) = import_align_opt
        && let Some(aligned) = align_up_u64(min_needed, ia)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else if let Some(aligned) = align_up_u64(target_usable, 4)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else if let Some(aligned) = align_up_u64(min_needed, 4)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else {
        min_needed
    };
    let Ok(usable_size_usize) = usize::try_from(usable_size) else {
        return std::ptr::null_mut();
    };
    let block_align = match import_align_opt {
        Some(ia) if ia <= MAX_INLINE_UPLOAD_ALLOC_BYTES => effective_align.max(ia).max(4096),
        _ => effective_align.max(4096),
    };
    let Ok(block_align_usize) = usize::try_from(block_align) else {
        return std::ptr::null_mut();
    };

    let (usable_base, cpu_backing, is_guest_alloc) =
        if let Some(allocator) = obj.state.resource_allocator() {
            let slack = block_align.saturating_sub(1);
            let Some(raw_req_u64) = usable_size.checked_add(slack) else {
                return std::ptr::null_mut();
            };
            // Keep `alloc_size >= 64 KiB` so `XMemAllocDefault` routes through
            // `WindowsMemory::reserve` (`< 40-bit` GPU VA space on Windows).
            let Some(alloc_size_u64) = align_up_u64(
                raw_req_u64.max(INLINE_UPLOAD_CHUNK_GRANULARITY),
                INLINE_UPLOAD_CHUNK_GRANULARITY,
            ) else {
                return std::ptr::null_mut();
            };
            let Ok(alloc_size) = usize::try_from(alloc_size_u64) else {
                return std::ptr::null_mut();
            };
            if alloc_size > isize::MAX as usize {
                return std::ptr::null_mut();
            }
            let attributes = d3d12_guest_committed_resource_attributes(alloc_size_u64);
            match allocator.allocate(alloc_size, attributes) {
                GuestAllocationOutcome::Allocated(raw_addr) if raw_addr != 0 => {
                    let Some(raw_end) = raw_addr.checked_add(alloc_size) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    let Some(aligned_base_u64) = align_up_u64(raw_addr as u64, block_align) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    let Ok(aligned_base) = usize::try_from(aligned_base_u64) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    let Some(usable_end) = aligned_base.checked_add(usable_size_usize) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    if aligned_base == 0 || usable_end > raw_end {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    }
                    (
                        aligned_base,
                        InlineUploadCpuBacking::Guest {
                            allocator,
                            raw_addr,
                            attributes,
                        },
                        true,
                    )
                }
                GuestAllocationOutcome::Allocated(_) | GuestAllocationOutcome::Failed => {
                    return std::ptr::null_mut();
                }
                GuestAllocationOutcome::Skipped => {
                    let heap_align = block_align_usize.max(4096);
                    let Some(heap) = AlignedHeapBlock::new_zeroed(usable_size_usize, heap_align)
                    else {
                        return std::ptr::null_mut();
                    };
                    (heap.base_addr(), InlineUploadCpuBacking::Heap(heap), false)
                }
            }
        } else {
            let heap_align = block_align_usize.max(4096);
            let Some(heap) = AlignedHeapBlock::new_zeroed(usable_size_usize, heap_align) else {
                return std::ptr::null_mut();
            };
            (heap.base_addr(), InlineUploadCpuBacking::Heap(heap), false)
        };

    let usage = BufferUsage {
        copy_source: true,
        copy_dest: true,
        vertex: true,
        index: true,
        constant: true,
        shader_read: true,
        unordered_access: true,
        indirect: true,
    };
    let buf_desc = BufferDesc::new(usable_size, usage).in_memory(MemoryClass::Upload);
    let touches_physical = is_guest_alloc
        && obj.state.virtual_allocation_query().is_some_and(|q| {
            range_touches_physical_allocation(&q, usable_base as u64, usable_size)
        });
    let import_eligible = !touches_physical
        && import_align_opt.is_some_and(|ia| {
            (usable_base as u64).is_multiple_of(ia) && usable_size.is_multiple_of(ia)
        });

    let mut imported_buf = None;
    if import_eligible {
        let reserve_result = match obj.state.uma_importer.as_ref() {
            Some(uma) => uma
                .active_host_imports
                .try_reserve(usable_base, usable_size_usize)
                .map(Some),
            None => Some(None),
        };
        if let Some(range_guard) = reserve_result {
            // SAFETY: `[usable_base .. usable_base + usable_size_usize)` is owned by
            // `cpu_backing` (which remains committed and CPU-accessible until after GPU completion
            // and `destroy_buffer`, or leaked on quiesce failure), non-physical, reserved in
            // `active_host_imports` against overlapping imports, and aligned to
            // `host_memory_import_alignment()`.
            match unsafe { obj.state.host.import_host_buffer(&buf_desc, usable_base) } {
                Ok(buf_id) => imported_buf = Some((buf_id, range_guard)),
                Err(_) => drop(range_guard),
            }
        }
    }

    let mut block = if let Some((buf_id, import_range)) = imported_buf {
        InlineUploadBlock {
            buf_id,
            usable_base,
            usable_size,
            cursor: 0,
            backing: InlineUploadBacking::Imported {
                import_range,
                cpu_backing,
            },
        }
    } else {
        // Zero guest-allocated fallback chunks once so `GuestVaSync` diffs and `Close()` uploads
        // never read stale bytes in inter-slice alignment padding.
        if is_guest_alloc {
            // SAFETY: `[usable_base .. usable_base + usable_size_usize)` lies strictly inside our
            // newly allocated `Guest` backing.
            unsafe { (usable_base as *mut u8).write_bytes(0, usable_size_usize) };
        }
        let Ok(buf_id) = obj.state.host.create_buffer(&buf_desc) else {
            drop(cpu_backing);
            return std::ptr::null_mut();
        };
        let backing = if let Some(upload_tracker) = obj
            .state
            .uma_importer
            .as_ref()
            .and_then(|u| u.upload_tracker.as_ref())
        {
            let owned_query = owned_inline_upload_allocation_query(usable_base, usable_size_usize);
            let pin: Box<dyn crate::exports::GuestMemoryPin> = Box::new(cpu_backing);
            let guest_va_sync = GuestVaSync::with_initial_and_pin(
                usable_base,
                usable_size_usize,
                owned_query,
                Vec::new(),
                pin,
            );
            let resource_inner = new_guest_va_sync_buffer_inner(
                Arc::clone(&obj.state.host),
                buf_id,
                usable_size,
                usable_base as u64,
                upload_tracker,
                guest_va_sync,
            );
            InlineUploadBacking::GuestVaSync { resource_inner }
        } else {
            InlineUploadBacking::HostUploadFallback { cpu_backing }
        };
        InlineUploadBlock {
            buf_id,
            usable_base,
            usable_size,
            cursor: 0,
            backing,
        }
    };

    let Some(ptr) = block.try_bump_alloc(size, effective_align, min_tail) else {
        block.destroy_after_quiesce(&*obj.state.host);
        return std::ptr::null_mut();
    };

    let buf_id = block.buf_id;
    obj.state
        .buffer_addrs
        .insert(usable_base as u64, usable_size, buf_id);
    crate::frame_inspect::register_buffer_if_enabled(&obj.state.host, buf_id);
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        drop(rec);
        obj.state.buffer_addrs.remove_by_id(buf_id);
        block.destroy_after_quiesce(&*obj.state.host);
        return std::ptr::null_mut();
    }
    rec.inline_upload_blocks.push(block);
    ptr
}
}

/// Copy `N` consecutive entries from `xbox_discovery_slots()` starting at vtable slot
/// `start_vtable_slot` (`>= XBOX_CMDLIST_EXT_BASE_SLOT`).
const fn copy_discovery_range<const N: usize>(
    full: &[XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT],
    start_vtable_slot: usize,
) -> [XboxGraphicsCommandListExtensionFn; N] {
    let base = start_vtable_slot - XBOX_CMDLIST_EXT_BASE_SLOT as usize;
    let mut out = [xbox_ext_slot_00 as XboxGraphicsCommandListExtensionFn; N];
    let mut i = 0;
    while i < N {
        out[i] = full[base + i];
        i += 1;
    }
    out
}

/// Build the Xbox-origin command-list tail for slots `62..=255`.
///
/// Wires typed Xbox handlers at slots `62` (`CopyMemoryToMemoryX`), `70` (`OMSetDepthBounds`),
/// `80` (`DispatchX`), `85` (`CopyTextureRegionX`), `86` (`CopyResourceX`), `148` (inline
/// command-buffer upload allocation), void counting state hints at `75`, `101`, `126`, and `142`,
/// and overrides Xbox-specific slots `71` (`Write32BitValueBottomOfPipeX`), `72`
/// (`Write64BitValueBottomOfPipeX`), `73` (`Wait32BitValueX`), `74` (`Wait64BitValueX`), and
/// `146` (Enhanced Barriers `Barrier`), while preserving `131`/`132`/`139` and all remaining
/// traced discovery stubs from [`xbox_discovery_slots`].
pub(super) const fn xbox_cmdlist_tail_slots() -> XboxCmdlistTailVtbl {
    let full = xbox_discovery_slots();
    let mut slots_143_147 = copy_discovery_range::<5>(&full, 143);
    slots_143_147[146 - 143] = xbox_cmdlist_ext_slot_146;
    XboxCmdlistTailVtbl {
        copy_memory_to_memory_x: xbox_cmdlist_ext_slot_62,
        slots_63_69: copy_discovery_range::<7>(&full, 63),
        om_set_depth_bounds: xbox_cmdlist_ext_slot_70,
        slots_71_74: [
            xbox_cmdlist_ext_slot_71,
            xbox_cmdlist_ext_slot_72,
            xbox_cmdlist_ext_slot_73,
            xbox_cmdlist_ext_slot_74,
        ],
        state_hint_75: xbox_cmdlist_ext_slot_75,
        slots_76_79: copy_discovery_range::<4>(&full, 76),
        dispatch_x: xbox_cmdlist_ext_slot_80,
        slots_81_84: copy_discovery_range::<4>(&full, 81),
        copy_texture_region_x: xbox_cmdlist_ext_slot_85,
        copy_resource_x: xbox_cmdlist_ext_slot_86,
        slots_87_100: copy_discovery_range::<14>(&full, 87),
        state_hint_101: xbox_cmdlist_ext_slot_101,
        slots_102_125: copy_discovery_range::<24>(&full, 102),
        state_hint_126: xbox_cmdlist_ext_slot_126,
        slots_127_141: copy_discovery_range::<15>(&full, 127),
        state_hint_142: xbox_cmdlist_ext_slot_142,
        slots_143_147,
        inline_upload_alloc: xbox_cmdlist_ext_slot_148,
        slots_149_255: copy_discovery_range::<107>(&full, 149),
    }
}

/// Minimum per-slot call count before emitting power-of-two periodic aggregate summaries.
const XBOX_EXT_SLOT_SUMMARY_MIN_CALLS: u64 = 64;

/// Maximum number of per-slot entries included in one formatted summary line.
const XBOX_EXT_SLOT_SUMMARY_MAX_ENTRIES: usize = 24;

/// Stack frames skipped by `RtlCaptureStackBackTrace` inside [`capture_caller_address`] when
/// invoked from `trace_xbox_cmdlist_ext_slot_kind` inside a discovery or state-hint stub so the
/// captured frames start at the caller outside the stub:
/// `0` = `capture_caller_address`, `1` = `trace_xbox_cmdlist_ext_slot_kind`,
/// `2` = `xbox_ext_slot_*` / `xbox_cmdlist_ext_slot_*`, `3` = immediate caller.
#[cfg(windows)]
const STUB_CALLER_FRAMES_TO_SKIP: u32 = 3;

/// Maximum number of stack return-address frames captured per first-hit caller walk.
#[cfg(windows)]
const MAX_CALLER_CAPTURE_FRAMES: usize = 8;

/// Trace disposition for a counted Xbox command-list extension slot (`60..=255`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum XboxExtSlotTraceKind {
    /// Generic traced discovery stub returning `E_NOTIMPL`.
    DiscoveryStub,
    /// Observed console-origin void/no-op state hint.
    StateHint,
}

/// Point-in-time invocation statistics for one Xbox graphics command-list discovery slot
/// (`60..=255`).
///
/// # Privacy
///
/// `first_caller` and `first_args` carry raw in-process address and register values intended for
/// local stderr diagnostics only. Never persist raw addresses into external compatibility reports
/// or boot-summary JSON without sanitization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XboxExtSlotStat {
    /// Vtable slot index in `60..=255`.
    pub slot: u32,
    /// Total number of discovery stub invocations recorded for this slot.
    pub calls: u64,
    /// First caller return address captured outside the discovery stub on Windows, or `0` on
    /// non-Windows targets (or when stack capture fails).
    pub first_caller: usize,
    /// First three raw register arguments (`arg1`, `arg2`, `arg3`) observed on the first call.
    pub first_args: [usize; 3],
}

/// Lock-free per-slot counters and first-hit metadata for discovery slots `60..=255`.
pub(super) struct XboxExtSlotTable {
    hit_mask: [AtomicU64; 4],
    call_counts: [AtomicU64; XBOX_CMDLIST_EXT_SLOT_COUNT],
    first_callers: [AtomicUsize; XBOX_CMDLIST_EXT_SLOT_COUNT],
    first_args: [[AtomicUsize; 3]; XBOX_CMDLIST_EXT_SLOT_COUNT],
}

impl XboxExtSlotTable {
    const fn new() -> Self {
        Self {
            hit_mask: [const { AtomicU64::new(0) }; 4],
            call_counts: [const { AtomicU64::new(0) }; XBOX_CMDLIST_EXT_SLOT_COUNT],
            first_callers: [const { AtomicUsize::new(0) }; XBOX_CMDLIST_EXT_SLOT_COUNT],
            first_args: [const {
                [
                    AtomicUsize::new(0),
                    AtomicUsize::new(0),
                    AtomicUsize::new(0),
                ]
            }; XBOX_CMDLIST_EXT_SLOT_COUNT],
        }
    }
}

/// Process-wide lock-free counters and first-hit metadata for discovery slots `60..=255`.
static XBOX_EXT_SLOT_TABLE: XboxExtSlotTable = XboxExtSlotTable::new();

/// Trace lines produced by one discovery stub recording step (empty when tracing is disabled).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct XboxExtSlotTraceOutput {
    pub(super) first_hit_line: Option<String>,
    pub(super) summary_line: Option<String>,
}

/// Convert a discovery slot index (`60..=255`) into a bounded `0..196` table index.
fn xbox_cmdlist_ext_slot_index(slot: u32) -> Option<usize> {
    let index = slot.checked_sub(XBOX_CMDLIST_EXT_BASE_SLOT)? as usize;
    (index < XBOX_CMDLIST_EXT_SLOT_COUNT).then_some(index)
}

/// Return `true` when `new_count` should trigger a periodic aggregate summary under
/// `NYXIA_TRACE_D3D12` (powers of two starting at `64`: `64`, `128`, `256`, ...).
pub(super) fn should_emit_periodic_summary(new_count: u64) -> bool {
    new_count >= XBOX_EXT_SLOT_SUMMARY_MIN_CALLS && new_count.is_power_of_two()
}

/// Select the preferred caller return address from a captured backtrace slice.
///
/// Picks the first non-null frame strictly outside the current host module image
/// `[module_base .. module_base + module_size)` so calls routed through host COM/TLS bridge
/// thunks report the calling guest address. If every captured non-null frame falls inside the
/// host image (or if `module_base == 0 || module_size == 0`), falls back to the first non-null
/// frame, returning `0` only when no non-null frame was captured.
///
/// # Privacy
///
/// Returned raw addresses are for local stderr diagnostics only; never persist them into
/// external compatibility reports or boot-summary JSON without sanitization.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn select_external_caller_frame(
    frames: &[usize],
    module_base: usize,
    module_size: usize,
) -> usize {
    let has_host_range = module_base != 0 && module_size != 0;
    let mut first_non_null = 0usize;
    for &frame in frames {
        if frame == 0 {
            continue;
        }
        if first_non_null == 0 {
            first_non_null = frame;
        }
        if has_host_range {
            let in_host = frame
                .checked_sub(module_base)
                .is_some_and(|offset| offset < module_size);
            if !in_host {
                return frame;
            }
        } else {
            return frame;
        }
    }
    first_non_null
}

/// Resolve and cache `(module_base, size_of_image)` for the current host module image
/// containing [`capture_caller_address`]. Returns `(0, 0)` if module lookup fails.
#[cfg(windows)]
fn current_host_module_bounds() -> (usize, usize) {
    use std::sync::OnceLock;
    static BOUNDS: OnceLock<(usize, usize)> = OnceLock::new();
    *BOUNDS.get_or_init(|| {
        const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
        const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;

        #[repr(C)]
        struct ModuleInfo {
            lp_base_of_dll: *mut c_void,
            size_of_image: u32,
            entry_point: *mut c_void,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn GetModuleHandleExW(
                dw_flags: u32,
                lp_module_name: *const c_void,
                ph_module: *mut *mut c_void,
            ) -> i32;
            fn K32GetModuleInformation(
                h_process: *mut c_void,
                h_module: *mut c_void,
                lpmodinfo: *mut ModuleInfo,
                cb: u32,
            ) -> i32;
        }

        let mut module: *mut c_void = std::ptr::null_mut();
        // SAFETY: `capture_caller_address` is a valid code pointer inside the current host module;
        // `FROM_ADDRESS | UNCHANGED_REFCOUNT` resolves its `HMODULE` without incrementing refcount.
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                capture_caller_address as *const () as *const c_void,
                &mut module,
            )
        };
        if ok == 0 || module.is_null() {
            return (0, 0);
        }
        let mut info = ModuleInfo {
            lp_base_of_dll: std::ptr::null_mut(),
            size_of_image: 0,
            entry_point: std::ptr::null_mut(),
        };
        // SAFETY: `module` is a live module handle in the current process and `info` is a valid
        // writable `MODULEINFO` out-buffer matching `cb`.
        let info_ok = unsafe {
            K32GetModuleInformation(
                GetCurrentProcess(),
                module,
                &mut info,
                std::mem::size_of::<ModuleInfo>() as u32,
            )
        };
        if info_ok == 0 || info.lp_base_of_dll.is_null() || info.size_of_image == 0 {
            return (0, 0);
        }
        (info.lp_base_of_dll as usize, info.size_of_image as usize)
    })
}

/// Capture the return address of the caller outside an Xbox command-list discovery/hint stub.
///
/// Walks up to [`MAX_CALLER_CAPTURE_FRAMES`] frames and prefers the first frame outside the
/// current host module image (falling back to the first non-null frame if none is external).
/// Called at most once per slot (gated behind the winning `HIT_MASK` claim), so hot-path calls
/// `2..N` never walk the stack. Returns `0` on non-Windows targets or when capture fails.
#[cfg(windows)]
#[inline(never)]
fn capture_caller_address() -> usize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlCaptureStackBackTrace(
            frames_to_skip: u32,
            frames_to_capture: u32,
            back_trace: *mut *mut c_void,
            back_trace_hash: *mut u32,
        ) -> u16;
    }

    let mut raw_frames: [*mut c_void; MAX_CALLER_CAPTURE_FRAMES] =
        [std::ptr::null_mut(); MAX_CALLER_CAPTURE_FRAMES];
    // SAFETY: `raw_frames` is a valid, aligned out-buffer of `MAX_CALLER_CAPTURE_FRAMES`
    // elements matching `frames_to_capture`, and `back_trace_hash` is optional (NULL).
    let captured = unsafe {
        RtlCaptureStackBackTrace(
            STUB_CALLER_FRAMES_TO_SKIP,
            MAX_CALLER_CAPTURE_FRAMES as u32,
            raw_frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    } as usize;
    let count = captured.min(MAX_CALLER_CAPTURE_FRAMES);
    let mut frames = [0usize; MAX_CALLER_CAPTURE_FRAMES];
    for i in 0..count {
        frames[i] = raw_frames[i] as usize;
    }
    let (module_base, module_size) = current_host_module_bounds();
    select_external_caller_frame(&frames[..count], module_base, module_size)
}

/// Cross-platform fallback returning `0` on non-Windows targets.
#[cfg(not(windows))]
#[inline(never)]
fn capture_caller_address() -> usize {
    0
}

/// Format one bounded graphics-command-list discovery slot trace line.
///
/// Pure and allocation-bounded to the returned `String`: performs no environment read, no
/// atomic access, no stderr write, and no pointer dereference. Returns `None` when `slot` is
/// outside the bounded region `60..=255`. Emitted labels use only the nyxia-owned
/// `ID3D12GraphicsCommandList.ext_slot[<slot>]` form and never claim a real method name.
#[must_use]
pub fn format_xbox_cmdlist_ext_slot_trace(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> Option<String> {
    format_xbox_cmdlist_ext_slot_trace_with_kind(
        slot,
        this,
        arg1,
        arg2,
        arg3,
        XboxExtSlotTraceKind::DiscoveryStub,
    )
}

/// Format one bounded trace line for a counted Xbox command-list slot (`60..=255`) according to
/// its [`XboxExtSlotTraceKind`].
#[must_use]
pub(super) fn format_xbox_cmdlist_ext_slot_trace_with_kind(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
    kind: XboxExtSlotTraceKind,
) -> Option<String> {
    let _index = xbox_cmdlist_ext_slot_index(slot)?;
    match kind {
        XboxExtSlotTraceKind::DiscoveryStub => Some(format!(
            "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
            crate::trace::format_hr(E_NOTIMPL)
        )),
        XboxExtSlotTraceKind::StateHint => Some(format!(
            "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> noop (state_hint)"
        )),
    }
}

/// Return a point-in-time snapshot of all invoked Xbox command-list discovery slots (`60..=255`).
///
/// Only slots with `calls > 0` are included. Results are sorted descending by
/// [`XboxExtSlotStat::calls`], breaking ties ascending by [`XboxExtSlotStat::slot`].
///
/// # Privacy
///
/// Returned entries contain raw in-process `first_caller` and `first_args` values intended for
/// local diagnostics only; do **not** persist raw addresses into external reports or boot-summary
/// JSON without sanitization.
#[must_use]
pub fn snapshot_xbox_cmdlist_ext_slot_stats() -> Vec<XboxExtSlotStat> {
    snapshot_xbox_cmdlist_ext_slot_stats_from(&XBOX_EXT_SLOT_TABLE)
}

/// Dependency-injected snapshot helper operating on `table` (used by unit tests and
/// [`snapshot_xbox_cmdlist_ext_slot_stats`]).
pub(super) fn snapshot_xbox_cmdlist_ext_slot_stats_from(
    table: &XboxExtSlotTable,
) -> Vec<XboxExtSlotStat> {
    let mut stats = Vec::new();
    for index in 0..XBOX_CMDLIST_EXT_SLOT_COUNT {
        let calls = table.call_counts[index].load(Ordering::Relaxed);
        if calls == 0 {
            continue;
        }
        // Acquire pairs with the Release store written after `first_args` on first hit.
        let first_caller = table.first_callers[index].load(Ordering::Acquire);
        let first_args = [
            table.first_args[index][0].load(Ordering::Relaxed),
            table.first_args[index][1].load(Ordering::Relaxed),
            table.first_args[index][2].load(Ordering::Relaxed),
        ];
        stats.push(XboxExtSlotStat {
            slot: XBOX_CMDLIST_EXT_BASE_SLOT + index as u32,
            calls,
            first_caller,
            first_args,
        });
    }
    stats.sort_unstable_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.slot.cmp(&b.slot)));
    stats
}

/// Format a concise, bounded single-line stderr diagnostic summary of discovery slot usage.
///
/// Pure and allocation-bounded: performs no environment read, atomic access, or I/O. Displays
/// entries in the order provided by `stats` (typically sorted by
/// [`snapshot_xbox_cmdlist_ext_slot_stats`]) up to a fixed display cap.
///
/// # Privacy
///
/// Output includes raw in-process caller and argument hex values for local stderr tracing only;
/// do **not** persist this string into external compatibility reports or boot-summary JSON
/// without sanitization.
#[must_use]
pub fn format_xbox_cmdlist_ext_slot_summary(stats: &[XboxExtSlotStat]) -> String {
    let total_calls = stats
        .iter()
        .fold(0u64, |acc, stat| acc.saturating_add(stat.calls));
    if stats.is_empty() {
        return "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot_summary total_calls=0 slots=0"
            .to_string();
    }
    let mut out = format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot_summary total_calls={total_calls} slots={} top=[",
        stats.len()
    );
    let shown = stats.len().min(XBOX_EXT_SLOT_SUMMARY_MAX_ENTRIES);
    for (i, stat) in stats.iter().take(shown).enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(
            out,
            "slot[{}]={}(caller={:#x},a1={:#x},a2={:#x},a3={:#x})",
            stat.slot,
            stat.calls,
            stat.first_caller,
            stat.first_args[0],
            stat.first_args[1],
            stat.first_args[2],
        );
    }
    let remaining = stats.len().saturating_sub(shown);
    if remaining > 0 {
        let _ = write!(out, ", (+{remaining} more)");
    }
    out.push(']');
    out
}

/// Claim the per-slot first-hit bit in `mask`, bounds-checked before shifting.
///
/// Returns `true` only for an in-range discovery slot (`60..=255`) whose bit was previously
/// clear; returns `false` for out-of-range slots without touching `mask`. `mask` holds four
/// 64-bit words (256 bits), covering all 196 tail slots.
pub(super) fn claim_xbox_cmdlist_ext_slot_once(mask: &[AtomicU64; 4], slot: u32) -> bool {
    let Some(index) = xbox_cmdlist_ext_slot_index(slot) else {
        return false;
    };
    if index >= mask.len() * 64 {
        return false;
    }
    let word = index / (u64::BITS as usize);
    let bit = 1u64 << (index % (u64::BITS as usize));
    if mask[word].load(Ordering::Relaxed) & bit != 0 {
        return false;
    }
    mask[word].fetch_or(bit, Ordering::Relaxed) & bit == 0
}

/// Legacy first-hit trace helper retained for existing mask-only unit tests in `cmdlist::tests`.
#[cfg(test)]
pub(super) fn trace_xbox_cmdlist_ext_slot_with(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
    enabled: bool,
    mask: &[AtomicU64; 4],
) -> Option<String> {
    if !enabled {
        return None;
    }
    if !claim_xbox_cmdlist_ext_slot_once(mask, slot) {
        return None;
    }
    format_xbox_cmdlist_ext_slot_trace(slot, this, arg1, arg2, arg3)
}

/// Step 1 of recording a discovery slot call: bounds-check, increment the per-slot counter, claim
/// the first-hit bit, and persist `first_args` if this call won first-hit ownership.
fn record_xbox_cmdlist_ext_slot_count_and_claim(
    slot: u32,
    args: [usize; 3],
    table: &XboxExtSlotTable,
) -> Option<(usize, u64, bool)> {
    let index = xbox_cmdlist_ext_slot_index(slot)?;
    let prev = table.call_counts[index].fetch_add(1, Ordering::Relaxed);
    let new_count = prev.saturating_add(1);
    let first_hit = claim_xbox_cmdlist_ext_slot_once(&table.hit_mask, slot);
    if first_hit {
        table.first_args[index][0].store(args[0], Ordering::Relaxed);
        table.first_args[index][1].store(args[1], Ordering::Relaxed);
        table.first_args[index][2].store(args[2], Ordering::Relaxed);
    }
    Some((index, new_count, first_hit))
}

/// Step 2 of recording a discovery/state-hint slot call: format trace/summary lines when tracing
/// is enabled.
fn finish_xbox_cmdlist_ext_slot_trace(
    slot: u32,
    this: *mut c_void,
    args: [usize; 3],
    hit: (u64, bool, usize),
    trace_enabled: bool,
    table: &XboxExtSlotTable,
    kind: XboxExtSlotTraceKind,
) -> XboxExtSlotTraceOutput {
    if !trace_enabled {
        return XboxExtSlotTraceOutput::default();
    }
    let (new_count, first_hit, first_caller) = hit;
    let first_hit_line = if first_hit {
        format_xbox_cmdlist_ext_slot_trace_with_kind(slot, this, args[0], args[1], args[2], kind)
            .map(|mut line| {
                if first_caller != 0 {
                    let _ = write!(line, " caller={first_caller:#x}");
                }
                line
            })
    } else {
        None
    };
    let summary_line = should_emit_periodic_summary(new_count).then(|| {
        format_xbox_cmdlist_ext_slot_summary(&snapshot_xbox_cmdlist_ext_slot_stats_from(table))
    });
    XboxExtSlotTraceOutput {
        first_hit_line,
        summary_line,
    }
}

/// Dependency-injected discovery/state-hint slot counter, first-caller capture, and trace helper.
///
/// Always increments per-slot counters and captures first-caller/first-args on the winning
/// `hit_mask` claim even when `trace_enabled` is `false`. Invokes `capture_caller` at most once
/// per slot (never on calls `2..N`, even if `capture_caller` returns `0`). Out-of-range slots
/// (`< 60` or `>= 256`) are ignored without invoking `capture_caller` or mutating `table`.
#[cfg(test)]
pub(super) fn record_xbox_cmdlist_ext_slot_kind_with(
    slot: u32,
    this: *mut c_void,
    args: [usize; 3],
    trace_enabled: bool,
    table: &XboxExtSlotTable,
    kind: XboxExtSlotTraceKind,
    capture_caller: impl FnOnce() -> usize,
) -> XboxExtSlotTraceOutput {
    let Some((index, new_count, first_hit)) =
        record_xbox_cmdlist_ext_slot_count_and_claim(slot, args, table)
    else {
        return XboxExtSlotTraceOutput::default();
    };
    let first_caller = if first_hit {
        let caller = capture_caller();
        table.first_callers[index].store(caller, Ordering::Release);
        caller
    } else {
        0
    };
    finish_xbox_cmdlist_ext_slot_trace(
        slot,
        this,
        args,
        (new_count, first_hit, first_caller),
        trace_enabled,
        table,
        kind,
    )
}

/// Convenience wrapper for discovery-stub counting tests.
#[cfg(test)]
pub(super) fn record_xbox_cmdlist_ext_slot_with(
    slot: u32,
    this: *mut c_void,
    args: [usize; 3],
    trace_enabled: bool,
    table: &XboxExtSlotTable,
    capture_caller: impl FnOnce() -> usize,
) -> XboxExtSlotTraceOutput {
    record_xbox_cmdlist_ext_slot_kind_with(
        slot,
        this,
        args,
        trace_enabled,
        table,
        XboxExtSlotTraceKind::DiscoveryStub,
        capture_caller,
    )
}

/// Record a bounded graphics-command-list discovery or state-hint slot invocation and emit opt-in
/// trace output.
///
/// Always increments the lock-free per-slot counter and captures first arguments + first caller
/// return address once per slot (even when `NYXIA_TRACE_D3D12` is disabled). Calls `2..N` never
/// walk the stack. When `NYXIA_TRACE_D3D12` is enabled, emits the first-hit trace line once per
/// slot and a bounded aggregate summary on power-of-two call thresholds (`64`, `128`, `256`, ...).
#[inline(never)]
fn trace_xbox_cmdlist_ext_slot_kind(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
    kind: XboxExtSlotTraceKind,
) {
    let args = [arg1, arg2, arg3];
    let Some((index, new_count, first_hit)) =
        record_xbox_cmdlist_ext_slot_count_and_claim(slot, args, &XBOX_EXT_SLOT_TABLE)
    else {
        return;
    };
    let first_caller = if first_hit {
        let caller = capture_caller_address();
        XBOX_EXT_SLOT_TABLE.first_callers[index].store(caller, Ordering::Release);
        caller
    } else {
        0
    };
    let out = finish_xbox_cmdlist_ext_slot_trace(
        slot,
        this,
        args,
        (new_count, first_hit, first_caller),
        d3d12_trace_enabled(),
        &XBOX_EXT_SLOT_TABLE,
        kind,
    );
    if let Some(line) = out.first_hit_line {
        eprintln!("{line}");
    }
    if let Some(line) = out.summary_line {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ext_slot_counting_with_tracing_disabled_and_enabled() {
        let table = XboxExtSlotTable::new();
        let this = 0xDEAD_BEEFusize as *mut c_void;

        // Tracing disabled: counters and first-hit metadata still record, zero trace lines emitted.
        for call in 0..70usize {
            let out = record_xbox_cmdlist_ext_slot_with(
                70,
                this,
                [0x10 + call, 0x20 + call, 0x30 + call],
                false,
                &table,
                || 0x1111 + call,
            );
            assert_eq!(out, XboxExtSlotTraceOutput::default());
        }

        // Tracing enabled with non-zero caller: first hit emits trace with `caller=0x2222`,
        // call 64 emits periodic summary, intermediate calls emit nothing.
        let mut summary_calls = Vec::new();
        for call in 1..=65usize {
            let out = record_xbox_cmdlist_ext_slot_with(
                75,
                this,
                [0xA0 + call, 0xB0 + call, 0xC0 + call],
                true,
                &table,
                || 0x2222 + call,
            );
            if call == 1 {
                let line = out.first_hit_line.expect("first hit trace line");
                assert!(line.contains("ID3D12GraphicsCommandList.ext_slot[75]"));
                assert!(line.contains("(this=0xdeadbeef, a1=0xa1, a2=0xb1, a3=0xc1)"));
                assert!(line.contains("hr=0x80004001 (E_NOTIMPL)"));
                assert!(line.ends_with(" caller=0x2223"));
            } else {
                assert!(out.first_hit_line.is_none());
            }
            if let Some(summary) = out.summary_line {
                assert!(summary.contains("ID3D12GraphicsCommandList.ext_slot_summary"));
                assert!(summary.contains("slot[70]=70"));
                assert!(summary.contains("slot[75]=64"));
                summary_calls.push(call);
            }
        }
        assert_eq!(summary_calls, vec![64]);

        // Tracing enabled with caller == 0 preserves exact `format_xbox_cmdlist_ext_slot_trace` text.
        let zero_caller =
            record_xbox_cmdlist_ext_slot_with(85, this, [1, 2, 3], true, &table, || 0);
        assert_eq!(
            zero_caller.first_hit_line,
            format_xbox_cmdlist_ext_slot_trace(85, this, 1, 2, 3)
        );
        assert!(zero_caller.summary_line.is_none());

        let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
        assert_eq!(
            stats,
            vec![
                XboxExtSlotStat {
                    slot: 70,
                    calls: 70,
                    first_caller: 0x1111,
                    first_args: [0x10, 0x20, 0x30],
                },
                XboxExtSlotStat {
                    slot: 75,
                    calls: 65,
                    first_caller: 0x2223,
                    first_args: [0xA1, 0xB1, 0xC1],
                },
                XboxExtSlotStat {
                    slot: 85,
                    calls: 1,
                    first_caller: 0,
                    first_args: [1, 2, 3],
                },
            ]
        );
    }

    #[test]
    fn ext_slot_first_caller_and_args_captured_once_even_when_zero() {
        let table = XboxExtSlotTable::new();
        let this = 0x1000usize as *mut c_void;

        // Non-zero first caller: capture closure runs once and later calls never overwrite it.
        let non_zero_captures = AtomicUsize::new(0);
        for i in 0..10usize {
            let _ = record_xbox_cmdlist_ext_slot_with(
                85,
                this,
                [0x100 + i, 0x200 + i, 0x300 + i],
                false,
                &table,
                || {
                    non_zero_captures.fetch_add(1, Ordering::Relaxed);
                    0xABCD_1234 + i
                },
            );
        }
        assert_eq!(non_zero_captures.load(Ordering::Relaxed), 1);

        // Zero first caller (non-Windows behavior): HIT_MASK still gates capture so calls 2..N
        // never re-invoke the capture closure or overwrite first_args.
        let zero_captures = AtomicUsize::new(0);
        for i in 0..10usize {
            let _ = record_xbox_cmdlist_ext_slot_with(
                101,
                this,
                [0xAA + i, 0xBB + i, 0xCC + i],
                false,
                &table,
                || {
                    let n = zero_captures.fetch_add(1, Ordering::Relaxed);
                    if n == 0 { 0 } else { 0x9999_9999 }
                },
            );
        }
        assert_eq!(zero_captures.load(Ordering::Relaxed), 1);

        let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
        assert_eq!(
            stats,
            vec![
                XboxExtSlotStat {
                    slot: 85,
                    calls: 10,
                    first_caller: 0xABCD_1234,
                    first_args: [0x100, 0x200, 0x300],
                },
                XboxExtSlotStat {
                    slot: 101,
                    calls: 10,
                    first_caller: 0,
                    first_args: [0xAA, 0xBB, 0xCC],
                },
            ]
        );
    }

    #[test]
    fn ext_slot_periodic_summary_trigger_is_power_of_two_from_64() {
        for count in [
            0u64,
            1,
            2,
            4,
            8,
            16,
            32,
            63,
            65,
            127,
            129,
            255,
            257,
            u64::MAX,
        ] {
            assert!(
                !should_emit_periodic_summary(count),
                "count {count} must not trigger periodic summary"
            );
        }
        for count in [64u64, 128, 256, 512, 1024, 1 << 20, 1 << 63] {
            assert!(
                should_emit_periodic_summary(count),
                "count {count} must trigger periodic summary"
            );
        }

        let table = XboxExtSlotTable::new();
        let this = 0x2000usize as *mut c_void;
        let mut emitted_at = Vec::new();
        for call in 1..=130u64 {
            let out = record_xbox_cmdlist_ext_slot_with(126, this, [1, 2, 3], true, &table, || 0);
            if out.summary_line.is_some() {
                emitted_at.push(call);
            }
        }
        assert_eq!(emitted_at, vec![64, 128]);
    }

    #[test]
    fn ext_slot_snapshot_sorting_and_summary_formatting() {
        let table = XboxExtSlotTable::new();
        let this = 0x3000usize as *mut c_void;

        assert!(snapshot_xbox_cmdlist_ext_slot_stats_from(&table).is_empty());
        assert_eq!(
            format_xbox_cmdlist_ext_slot_summary(&[]),
            "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot_summary total_calls=0 slots=0"
        );

        for (slot, count, caller, args) in [
            (142u32, 5usize, 0x4000usize, [0x4, 0x5, 0x6]),
            (255u32, 10, 0x2000, [0x7, 0x8, 0x9]),
            (70u32, 10, 0x1000, [0x1, 0x2, 0x3]),
            (101u32, 5, 0x3000, [0xA, 0xB, 0xC]),
            (60u32, 1, 0x5000, [0xD, 0xE, 0xF]),
        ] {
            for _ in 0..count {
                let _ =
                    record_xbox_cmdlist_ext_slot_with(slot, this, args, false, &table, || caller);
            }
        }

        let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
        let order: Vec<(u32, u64)> = stats.iter().map(|s| (s.slot, s.calls)).collect();
        assert_eq!(
            order,
            vec![(70, 10), (255, 10), (101, 5), (142, 5), (60, 1)]
        );

        let summary = format_xbox_cmdlist_ext_slot_summary(&stats);
        assert!(summary.starts_with(
            "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot_summary total_calls=31 slots=5 top=["
        ));
        let idx_70 = summary
            .find("slot[70]=10(caller=0x1000,a1=0x1,a2=0x2,a3=0x3)")
            .expect("slot 70 entry");
        let idx_255 = summary
            .find("slot[255]=10(caller=0x2000,a1=0x7,a2=0x8,a3=0x9)")
            .expect("slot 255 entry");
        let idx_101 = summary
            .find("slot[101]=5(caller=0x3000,a1=0xa,a2=0xb,a3=0xc)")
            .expect("slot 101 entry");
        let idx_142 = summary
            .find("slot[142]=5(caller=0x4000,a1=0x4,a2=0x5,a3=0x6)")
            .expect("slot 142 entry");
        let idx_60 = summary
            .find("slot[60]=1(caller=0x5000,a1=0xd,a2=0xe,a3=0xf)")
            .expect("slot 60 entry");
        assert!(idx_70 < idx_255 && idx_255 < idx_101 && idx_101 < idx_142 && idx_142 < idx_60);

        // Verify summary display cap bounds long snapshots cleanly.
        let many: Vec<XboxExtSlotStat> = (0..30u32)
            .map(|i| XboxExtSlotStat {
                slot: 60 + i,
                calls: u64::from(30 - i),
                first_caller: 0x1000 + i as usize,
                first_args: [i as usize, 0, 0],
            })
            .collect();
        let bounded = format_xbox_cmdlist_ext_slot_summary(&many);
        assert!(bounded.contains("slots=30"));
        assert!(bounded.ends_with(", (+6 more)]"));
        assert!(!bounded.contains("slot[84]="));
    }

    #[test]
    fn ext_slot_out_of_range_slots_safely_ignored() {
        let table = XboxExtSlotTable::new();
        let this = 0x4000usize as *mut c_void;
        let captures = AtomicUsize::new(0);

        for slot in [0u32, 1, 59, 256, 257, u32::MAX] {
            let out =
                record_xbox_cmdlist_ext_slot_with(slot, this, [1, 2, 3], true, &table, || {
                    captures.fetch_add(1, Ordering::Relaxed);
                    0xBEEF
                });
            assert_eq!(out, XboxExtSlotTraceOutput::default());
        }

        assert_eq!(captures.load(Ordering::Relaxed), 0);
        assert!(snapshot_xbox_cmdlist_ext_slot_stats_from(&table).is_empty());
        for word in &table.hit_mask {
            assert_eq!(word.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn select_external_caller_frame_skips_host_image_and_falls_back_cleanly() {
        let base = 0x0000_7FF6_1000_0000usize;
        let size = 0x0020_0000usize;
        let end = base + size;

        // Skips frames inside `[base .. base + size)` and picks the first external frame.
        assert_eq!(
            select_external_caller_frame(
                &[
                    base + 0x100,
                    base + 0x2000,
                    0x0000_0001_4000_1234,
                    0x0000_0001_4000_5678
                ],
                base,
                size,
            ),
            0x0000_0001_4000_1234
        );

        // Inclusive start (`base`) and last byte (`end - 1`) are inside the host image;
        // `base - 1` and `end` are outside.
        assert_eq!(
            select_external_caller_frame(&[base, end - 1, end], base, size),
            end
        );
        assert_eq!(
            select_external_caller_frame(&[base + 0x42, base - 1, end + 0x10], base, size),
            base - 1
        );

        // Skips leading nulls before external or fallback frames.
        assert_eq!(
            select_external_caller_frame(&[0, base + 0x10, 0, 0x0000_0001_5000_0000], base, size),
            0x0000_0001_5000_0000
        );

        // Falls back to the first non-null frame when all captured frames are inside host image.
        assert_eq!(
            select_external_caller_frame(&[0, base + 0x100, base + 0x200, end - 1], base, size),
            base + 0x100
        );

        // Empty or all-zero slices return 0.
        assert_eq!(select_external_caller_frame(&[], base, size), 0);
        assert_eq!(select_external_caller_frame(&[0, 0, 0], base, size), 0);

        // Unknown host module bounds (`base == 0` or `size == 0`) return first non-null frame.
        assert_eq!(
            select_external_caller_frame(&[0, base + 0x100, 0x5000], 0, size),
            base + 0x100
        );
        assert_eq!(
            select_external_caller_frame(&[0, base + 0x100, 0x5000], base, 0),
            base + 0x100
        );

        // Overflow-safe upper bound near `usize::MAX`.
        let near_max = usize::MAX - 0x10;
        assert_eq!(
            select_external_caller_frame(&[near_max, usize::MAX, 0x4000], near_max, 0x100),
            0x4000
        );
        assert_eq!(
            select_external_caller_frame(&[near_max, usize::MAX], near_max, 0x100),
            near_max
        );
    }

    #[test]
    fn ext_slot_state_hint_trace_uses_hint_label_and_counts_always() {
        let table = XboxExtSlotTable::new();
        let this = 0xDEAD_BEEFusize as *mut c_void;

        let out = record_xbox_cmdlist_ext_slot_kind_with(
            75,
            this,
            [0x11, 0x22, 0x33],
            true,
            &table,
            XboxExtSlotTraceKind::StateHint,
            || 0x0000_0001_4000_2000,
        );
        let line = out.first_hit_line.expect("first-hit state-hint trace line");
        assert!(line.contains("ID3D12GraphicsCommandList.ext_slot[75]"));
        assert!(line.contains("(this=0xdeadbeef, a1=0x11, a2=0x22, a3=0x33)"));
        assert!(line.contains("-> noop (state_hint)"));
        assert!(!line.contains("E_NOTIMPL"));
        assert!(line.ends_with(" caller=0x140002000"));
        assert!(out.summary_line.is_none());

        // Subsequent calls suppress first-hit line while still incrementing counters.
        for _ in 0..5 {
            let next = record_xbox_cmdlist_ext_slot_kind_with(
                75,
                this,
                [0x99, 0x88, 0x77],
                true,
                &table,
                XboxExtSlotTraceKind::StateHint,
                || 0x9999,
            );
            assert!(next.first_hit_line.is_none());
            assert!(next.summary_line.is_none());
        }
        let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
        assert_eq!(
            stats,
            vec![XboxExtSlotStat {
                slot: 75,
                calls: 6,
                first_caller: 0x0000_0001_4000_2000,
                first_args: [0x11, 0x22, 0x33],
            }]
        );
    }

    #[cfg(windows)]
    #[test]
    fn ext_slot_windows_capture_caller_address_reaches_stub_caller() {
        #[inline(never)]
        fn capture_immediate_caller() -> usize {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn RtlCaptureStackBackTrace(
                    frames_to_skip: u32,
                    frames_to_capture: u32,
                    back_trace: *mut *mut c_void,
                    back_trace_hash: *mut u32,
                ) -> u16;
            }
            let mut frame: *mut c_void = std::ptr::null_mut();
            // SAFETY: Single-element stack out-buffer matching `frames_to_capture = 1`.
            let n = unsafe { RtlCaptureStackBackTrace(1, 1, &mut frame, std::ptr::null_mut()) };
            if n == 1 { frame as usize } else { 0 }
        }

        #[inline(never)]
        fn probe_stub_caller() -> (usize, usize, usize) {
            let baseline_before = std::hint::black_box(capture_immediate_caller());
            // SAFETY: Discovery stub `xbox_ext_slot_194` (slot 254) never dereferences arguments.
            let hr1 = unsafe { xbox_ext_slot_194(std::ptr::null_mut(), 0x1111, 0x2222, 0x3333) };
            let baseline_after = std::hint::black_box(capture_immediate_caller());
            let hr2 = unsafe { xbox_ext_slot_194(std::ptr::null_mut(), 0x4444, 0x5555, 0x6666) };
            assert_eq!(hr1, E_NOTIMPL);
            assert_eq!(hr2, E_NOTIMPL);
            let direct = std::hint::black_box(capture_caller_address());
            (baseline_before, baseline_after, direct)
        }

        // Pad the host stack by `MAX_CALLER_CAPTURE_FRAMES` frames inside this host image so all
        // 8 captured frames are deterministically in-host across debug and release builds,
        // verifying both `current_host_module_bounds()` and the first-non-null fallback path.
        #[inline(never)]
        fn pad_host_frames(depth: usize) -> (usize, usize, usize) {
            if depth == 0 {
                std::hint::black_box(probe_stub_caller())
            } else {
                let res = std::hint::black_box(pad_host_frames(depth - 1));
                std::hint::black_box(res)
            }
        }

        let (host_base, host_size) = current_host_module_bounds();
        assert_ne!(
            host_base, 0,
            "current_host_module_bounds base must be non-zero"
        );
        assert_ne!(
            host_size, 0,
            "current_host_module_bounds size must be non-zero"
        );

        let (baseline_before, baseline_after, direct) = pad_host_frames(MAX_CALLER_CAPTURE_FRAMES);
        assert_ne!(
            direct, 0,
            "capture_caller_address() must return non-zero on Windows"
        );
        assert_ne!(baseline_before, 0, "baseline_before capture must succeed");
        assert!(
            baseline_before
                .checked_sub(host_base)
                .is_some_and(|off| off < host_size),
            "baseline_before {baseline_before:#x} must lie inside host module [{host_base:#x}..{:#x})",
            host_base.saturating_add(host_size)
        );
        assert!(
            baseline_before < baseline_after,
            "two sequential captures in probe_stub_caller must yield distinct ascending IPs ({baseline_before:#x} vs {baseline_after:#x})"
        );

        let stat = snapshot_xbox_cmdlist_ext_slot_stats()
            .into_iter()
            .find(|s| s.slot == 254)
            .expect("slot 254 must appear in global snapshot after stub invocation");
        assert!(stat.calls >= 2);
        assert_eq!(stat.first_args, [0x1111, 0x2222, 0x3333]);
        assert_ne!(
            stat.first_caller, 0,
            "captured first_caller must be non-zero on Windows"
        );
        // Proves `STUB_CALLER_FRAMES_TO_SKIP` skips `capture_caller_address`,
        // `trace_xbox_cmdlist_ext_slot_kind`, and `xbox_ext_slot_194` exactly, falling back to
        // frame 0 inside `probe_stub_caller` when all 8 captured frames reside in the host image.
        assert!(
            baseline_before < stat.first_caller && stat.first_caller < baseline_after,
            "captured first_caller {:#x} must lie strictly between probe_stub_caller IPs ({baseline_before:#x}..{baseline_after:#x})",
            stat.first_caller
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn ext_slot_non_windows_capture_caller_address_returns_zero() {
        assert_eq!(capture_caller_address(), 0);
    }
}
