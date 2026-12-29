//! Xbox-origin command-list discovery stubs, counters, caller capture, and tracing helpers.

use crate::com::{E_NOTIMPL, HRESULT};
use crate::trace::d3d12_trace_enabled;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use super::arg_probe::argument_shape;

use super::super::vtable::{
    XBOX_CMDLIST_EXT_BASE_SLOT, XBOX_CMDLIST_EXT_SLOT_COUNT, XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT,
    XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT,
};

/// Classification of the observed `this` pointer for slot 131/132/139 handler tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cmdlist) enum XboxCmdlistExtThisClass {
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
pub(in crate::cmdlist) enum XboxCmdlistExtTraceArgs {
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
pub(in crate::cmdlist) fn format_xbox_cmdlist_ext_handler_trace(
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
pub(in crate::cmdlist) fn trace_xbox_cmdlist_ext_handler_with(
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
pub(super) fn trace_xbox_cmdlist_ext_handler(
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

macro_rules! xbox_cmdlist_discovery_stub {
    ($name:ident, $index:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` discovery stub that never dereferences its arguments.
        #[inline(never)]
        pub(in crate::cmdlist) unsafe extern "win64" fn $name(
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

macro_rules! xbox_cmdlist_pre_heaps_stub {
    ($name:ident, $slot:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` Xbox pre-`SetDescriptorHeaps` discovery stub that never
        /// dereferences its arguments.
        pub(in crate::cmdlist) unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) -> i32 {
            note_xbox_pre_heaps_call($slot, [arg1, arg2, arg3]);
            trace_xbox_cmdlist_pre_heaps_slot($slot, this, arg1, arg2, arg3);
            E_NOTIMPL
        }
        }
    };
}

/// Count the call, whatever the trace settings, and describe the first one of each slot by the
/// shape of its arguments. No address is printed.
fn note_xbox_pre_heaps_call(slot: u32, args: [usize; 3]) {
    let index = (slot - XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT) as usize;
    if crate::trace::record_xbox_pre_heaps_slot_call(index) {
        let [a1, a2, a3] = args.map(argument_shape);
        eprintln!(
            "[nyxia-d3d12] xbox_pre_heaps_slot_first_call slot={slot} a1={a1} a2={a2} a3={a3}"
        );
    }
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
pub(super) const MAX_CALLER_CAPTURE_FRAMES: usize = 8;

/// Trace disposition for a counted Xbox command-list extension slot (`60..=255`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cmdlist) enum XboxExtSlotTraceKind {
    /// Generic traced discovery stub returning `E_NOTIMPL`.
    DiscoveryStub,
    /// Observed console-origin void/no-op state hint.
    StateHint,
    /// The slot records a direct mesh draw.
    DirectMeshDraw,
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
pub(in crate::cmdlist) struct XboxExtSlotTable {
    pub(super) hit_mask: [AtomicU64; 4],
    call_counts: [AtomicU64; XBOX_CMDLIST_EXT_SLOT_COUNT],
    first_callers: [AtomicUsize; XBOX_CMDLIST_EXT_SLOT_COUNT],
    first_args: [[AtomicUsize; 3]; XBOX_CMDLIST_EXT_SLOT_COUNT],
}

impl XboxExtSlotTable {
    pub(super) const fn new() -> Self {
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
pub(in crate::cmdlist) struct XboxExtSlotTraceOutput {
    pub(in crate::cmdlist) first_hit_line: Option<String>,
    pub(in crate::cmdlist) summary_line: Option<String>,
}

/// Convert a discovery slot index (`60..=255`) into a bounded `0..196` table index.
fn xbox_cmdlist_ext_slot_index(slot: u32) -> Option<usize> {
    let index = slot.checked_sub(XBOX_CMDLIST_EXT_BASE_SLOT)? as usize;
    (index < XBOX_CMDLIST_EXT_SLOT_COUNT).then_some(index)
}

/// Return `true` when `new_count` should trigger a periodic aggregate summary under
/// `NYXIA_TRACE_D3D12` (powers of two starting at `64`: `64`, `128`, `256`, ...).
pub(in crate::cmdlist) fn should_emit_periodic_summary(new_count: u64) -> bool {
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
pub(in crate::cmdlist) fn select_external_caller_frame(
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
pub(super) fn current_host_module_bounds() -> (usize, usize) {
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
pub(super) fn capture_caller_address() -> usize {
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
pub(super) fn capture_caller_address() -> usize {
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
pub(in crate::cmdlist) fn format_xbox_cmdlist_ext_slot_trace_with_kind(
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
        XboxExtSlotTraceKind::DirectMeshDraw => Some(format!(
            "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> dispatch_mesh"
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
pub(in crate::cmdlist) fn snapshot_xbox_cmdlist_ext_slot_stats_from(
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
pub(in crate::cmdlist) fn claim_xbox_cmdlist_ext_slot_once(
    mask: &[AtomicU64; 4],
    slot: u32,
) -> bool {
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
pub(in crate::cmdlist) fn trace_xbox_cmdlist_ext_slot_with(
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
pub(in crate::cmdlist) fn record_xbox_cmdlist_ext_slot_kind_with(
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
pub(in crate::cmdlist) fn record_xbox_cmdlist_ext_slot_with(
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
pub(super) fn trace_xbox_cmdlist_ext_slot_kind(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
    kind: XboxExtSlotTraceKind,
) {
    let args = [arg1, arg2, arg3];
    super::arg_probe::on_slot_call(slot, this, args);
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
