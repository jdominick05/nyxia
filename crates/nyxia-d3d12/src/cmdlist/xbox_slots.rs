//! Xbox-origin extended command-list discovery slots and tracing helpers.

use crate::com::{E_FAIL, E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK};
use crate::trace::{d3d12_trace_enabled, trace_xbox_copymem};
use gantry_host_api::command::{Barrier, BufferCopy, BufferRange};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::barriers::{
    xbox_cmdlist_ext_slot_71, xbox_cmdlist_ext_slot_72, xbox_cmdlist_ext_slot_73,
    xbox_cmdlist_ext_slot_74, xbox_cmdlist_ext_slot_146,
};
use super::recording::PendingGuestUmaCopy;
use super::recording::ReplayOp;
use super::vtable::{
    XBOX_CMDLIST_EXT_BASE_SLOT, XBOX_CMDLIST_EXT_SLOT_COUNT, XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT,
    XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT, XBOX_CMDLIST_TAIL_BASE_SLOT, XBOX_CMDLIST_TAIL_SLOT_COUNT,
    XboxCmdlistTailVtbl, XboxGraphicsCommandListExtensionFn,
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
        pub(super) unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) -> i32 {
            trace_xbox_cmdlist_ext_slot(
                XBOX_CMDLIST_EXT_BASE_SLOT + $index,
                this,
                arg1,
                arg2,
                arg3,
            );
            E_NOTIMPL
        }
        }
    };
}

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
        let Some(cmd) = rec.active_segment().map(|s| s.id) else {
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

/// Build the Xbox-origin command-list tail for slots `62..=255`.
///
/// Places the typed 5-argument [`xbox_cmdlist_ext_slot_62`] (`CopyMemoryToMemoryX`) at slot `62`
/// (`0x1f0`), copies indices `3..` of [`xbox_discovery_slots`] verbatim for slots `63..=255`, and
/// overrides Xbox-specific slots `71` (`Write32BitValueBottomOfPipeX`), `72`
/// (`Write64BitValueBottomOfPipeX`), `73` (`Wait32BitValueX`), `74` (`Wait64BitValueX`), and `146`
/// (Enhanced Barriers `Barrier`).
pub(super) const fn xbox_cmdlist_tail_slots() -> XboxCmdlistTailVtbl {
    const TAIL_ARRAY_LEN: usize = XBOX_CMDLIST_TAIL_SLOT_COUNT - 1;
    let full = xbox_discovery_slots();
    let mut slots = [xbox_ext_slot_03 as XboxGraphicsCommandListExtensionFn; TAIL_ARRAY_LEN];
    let mut i = 0;
    while i < TAIL_ARRAY_LEN {
        slots[i] = full[i + 3];
        i += 1;
    }
    let tail_slots_base = XBOX_CMDLIST_TAIL_BASE_SLOT as usize + 1;
    slots[71 - tail_slots_base] = xbox_cmdlist_ext_slot_71;
    slots[72 - tail_slots_base] = xbox_cmdlist_ext_slot_72;
    slots[73 - tail_slots_base] = xbox_cmdlist_ext_slot_73;
    slots[74 - tail_slots_base] = xbox_cmdlist_ext_slot_74;
    slots[146 - tail_slots_base] = xbox_cmdlist_ext_slot_146;
    XboxCmdlistTailVtbl {
        copy_memory_to_memory_x: xbox_cmdlist_ext_slot_62,
        slots,
    }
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
    let index = slot.checked_sub(XBOX_CMDLIST_EXT_BASE_SLOT)?;
    if index as usize >= XBOX_CMDLIST_EXT_SLOT_COUNT {
        return None;
    }
    Some(format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    ))
}

/// Claim the per-slot first-hit bit in `mask`, bounds-checked before shifting.
///
/// Returns `true` only for an in-range discovery slot (`60..=255`) whose bit was previously
/// clear; returns `false` for out-of-range slots without touching `mask`. `mask` holds four
/// 64-bit words (256 bits), covering all 196 tail slots.
pub(super) fn claim_xbox_cmdlist_ext_slot_once(mask: &[AtomicU64; 4], slot: u32) -> bool {
    let Some(index) = slot.checked_sub(XBOX_CMDLIST_EXT_BASE_SLOT) else {
        return false;
    };
    if index as usize >= XBOX_CMDLIST_EXT_SLOT_COUNT || (index as usize) >= mask.len() * 64 {
        return false;
    }
    let word = (index / u64::BITS) as usize;
    let bit = 1u64 << (index % u64::BITS);
    mask[word].fetch_or(bit, Ordering::Relaxed) & bit == 0
}

/// Dependency-injected first-hit trace helper used by the stubs and by unit tests.
///
/// When `enabled` is `false`, returns `None` before any atomic RMW or formatting. When
/// enabled, returns the formatted line only on the first hit for an in-range slot (claiming
/// its bit in `mask`), and `None` for out-of-range slots or repeated hits.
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

/// Emit a first-hit trace line for a bounded graphics-command-list discovery slot.
///
/// The disabled fast path returns after one cached gate check with no formatting, atomic RMW,
/// or stderr write. At most 196 lines can be emitted per process (one bit per slot).
fn trace_xbox_cmdlist_ext_slot(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) {
    static HIT_MASK: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    if let Some(line) = trace_xbox_cmdlist_ext_slot_with(
        slot,
        this,
        arg1,
        arg2,
        arg3,
        crate::trace::d3d12_trace_enabled(),
        &HIT_MASK,
    ) {
        eprintln!("{line}");
    }
}
