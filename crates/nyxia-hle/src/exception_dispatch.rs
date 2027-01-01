//! Documented Windows x64 unhandled-exception / vectored-exception dispatch bridge.
//!
//! This module bridges guest exceptions to the documented Win32 x64 dispatch contracts:
//!
//! - A lock-free, fixed-capacity guest vectored exception handler (VEH) registry with
//!   documented `First` ordering (`First != 0` newest-first, then `First == 0` oldest-first),
//!   snapshot dispatch semantics, and no allocation or locks on the dispatch path.
//! - A shared vectored-handler invocation helper used by both the synthetic HLE
//!   `RaiseException` path and the Windows x64 host VEH shim.
//! - A host Windows x64 VEH shim that delivers real OS exceptions whose `ContextRecord.Rip`
//!   lies inside a registered guest module span to guest VEH handlers, passing the OS
//!   `EXCEPTION_POINTERS*` through unchanged.
//! - A host Windows x64 top-level unhandled-exception filter shim, installed with
//!   `SetUnhandledExceptionFilter`, that runs at the documented post-SEH interception point,
//!   dispatches to the active guest context's stored filter, chains the previous host filter
//!   for host/non-guest faults, and restores the previous host filter on teardown.
//! - [`HostExceptionDispatchGuard`] for reference-counted process-wide installation and
//!   teardown (a no-op on non-Windows-x86_64 targets).
//!
//! Synthetic `RaiseException` intentionally has no OS frame-based SEH or unhandled-filter
//! dispatch: it builds a stack `EXCEPTION_RECORD` with `ContextRecord = null` and
//! `ExceptionAddress = 0`, delivers only to guest VEH handlers, and never claims context
//! resumption or restoration. `AddVectoredContinueHandler` / `RemoveVectoredContinueHandler`
//! and post-SEH vectored-continue dispatch are deferred and not exported.
//!
//! Handler ordering (real OS exceptions):
//! 1. Host diagnostic VEH (app `DiagnosticVehGuard`, registered `First`).
//! 2. This module's host VEH shim (registered tail) -> guest VEH handlers in documented order.
//! 3. Guest frame-based SEH through OS `.pdata` tables.
//! 4. This module's host top-level unhandled-exception filter shim -> active guest context's
//!    stored filter for guest RIP, or chained previous host filter for host/non-guest RIP.
//! 5. OS default handling.

use crate::tls_bridge::call_guest;
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// `EXCEPTION_CONTINUE_SEARCH`: continue searching handlers.
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// `EXCEPTION_CONTINUE_EXECUTION`: resume execution from the exception point.
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
/// `EXCEPTION_EXECUTE_HANDLER`: execute the associated handler (usually termination).
pub const EXCEPTION_EXECUTE_HANDLER: i32 = 1;
/// `EXCEPTION_MAXIMUM_PARAMETERS`: documented maximum number of exception parameters.
pub const EXCEPTION_MAXIMUM_PARAMETERS: usize = 15;
/// `EXCEPTION_NONCONTINUABLE`: exception flag marking a non-continuable exception.
pub const EXCEPTION_NONCONTINUABLE: u32 = 0x0000_0001;
/// `EXCEPTION_ACCESS_VIOLATION`.
pub const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
/// `EXCEPTION_ILLEGAL_INSTRUCTION`.
pub const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
/// `EXCEPTION_INT_DIVIDE_BY_ZERO`.
pub const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
/// `EXCEPTION_PRIV_INSTRUCTION`.
pub const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
/// `EXCEPTION_STACK_OVERFLOW`.
pub const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;
/// `EXCEPTION_BREAKPOINT`.
pub const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
/// `EXCEPTION_SINGLE_STEP`.
pub const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;

/// Maximum number of guest VEH registrations retained in the fixed registry table.
///
/// Sized independently of guest input for lock-free dispatch. When full, registration returns
/// `0` (NULL), matching documented `AddVectoredExceptionHandler` failure behavior.
pub const MAX_VEH_HANDLERS: usize = 64;

/// Documented Win64 `EXCEPTION_RECORD` layout (152 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExceptionRecord {
    /// Exception code (`ExceptionCode`).
    pub exception_code: u32,
    /// Exception flags (`ExceptionFlags`).
    pub exception_flags: u32,
    /// Nested exception record pointer (`ExceptionRecord`).
    pub exception_record: *mut ExceptionRecord,
    /// Address where the exception occurred (`ExceptionAddress`).
    pub exception_address: *mut c_void,
    /// Number of valid parameters in `exception_information` (`NumberParameters`).
    pub number_parameters: u32,
    /// Documented alignment padding (`__unusedAlignment`).
    pub unused_alignment: u32,
    /// Exception information parameters (`ExceptionInformation[EXCEPTION_MAXIMUM_PARAMETERS]`).
    pub exception_information: [usize; EXCEPTION_MAXIMUM_PARAMETERS],
}

/// Documented Win64 `EXCEPTION_POINTERS` layout (two pointers).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExceptionPointers {
    /// Pointer to the exception record.
    pub exception_record: *mut ExceptionRecord,
    /// Pointer to the processor context record.
    pub context_record: *mut c_void,
}

/// Documented prefix of the Win64 `CONTEXT` structure through `Rip`.
///
/// Only documented integer register fields are described. The `Rip` field is at offset `0xF8`
/// in the public Win64 `CONTEXT` layout; the OS-provided `CONTEXT*` passes through unchanged to
/// guest handlers/filters, and this prefix is never used to allocate a full `CONTEXT` or to
/// access vector/debug state beyond `Rip`.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Win64ContextPrefix {
    /// `P1Home`.
    pub p1_home: u64,
    /// `P2Home`.
    pub p2_home: u64,
    /// `P3Home`.
    pub p3_home: u64,
    /// `P4Home`.
    pub p4_home: u64,
    /// `P5Home`.
    pub p5_home: u64,
    /// `P6Home`.
    pub p6_home: u64,
    /// `ContextFlags`.
    pub context_flags: u32,
    /// `MxCsr`.
    pub mx_csr: u32,
    /// `SegCs`.
    pub seg_cs: u16,
    /// `SegDs`.
    pub seg_ds: u16,
    /// `SegEs`.
    pub seg_es: u16,
    /// `SegFs`.
    pub seg_fs: u16,
    /// `SegGs`.
    pub seg_gs: u16,
    /// `SegSs`.
    pub seg_ss: u16,
    /// `EFlags`.
    pub eflags: u32,
    /// `Dr0`.
    pub dr0: u64,
    /// `Dr1`.
    pub dr1: u64,
    /// `Dr2`.
    pub dr2: u64,
    /// `Dr3`.
    pub dr3: u64,
    /// `Dr6`.
    pub dr6: u64,
    /// `Dr7`.
    pub dr7: u64,
    /// `Rax`.
    pub rax: u64,
    /// `Rcx`.
    pub rcx: u64,
    /// `Rdx`.
    pub rdx: u64,
    /// `Rbx`.
    pub rbx: u64,
    /// `Rsp`.
    pub rsp: u64,
    /// `Rbp`.
    pub rbp: u64,
    /// `Rsi`.
    pub rsi: u64,
    /// `Rdi`.
    pub rdi: u64,
    /// `R8`.
    pub r8: u64,
    /// `R9`.
    pub r9: u64,
    /// `R10`.
    pub r10: u64,
    /// `R11`.
    pub r11: u64,
    /// `R12`.
    pub r12: u64,
    /// `R13`.
    pub r13: u64,
    /// `R14`.
    pub r14: u64,
    /// `R15`.
    pub r15: u64,
    /// `Rip`.
    pub rip: u64,
}

/// `CONTEXT_AMD64`: Win64 x64 architecture flag in `CONTEXT.ContextFlags`.
pub(crate) const CONTEXT_AMD64: u32 = 0x0010_0000;
/// `CONTEXT_CONTROL`: Win64 `CONTEXT.ContextFlags` bit covering `Rip`, `Rsp`, `SegCs`, `SegSs`, `EFlags`.
pub(crate) const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0001;
/// `CONTEXT_INTEGER`: Win64 `CONTEXT.ContextFlags` bit covering `Rax..R15`.
pub(crate) const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x0002;
/// `CONTEXT_FLOATING_POINT`: Win64 `CONTEXT.ContextFlags` bit covering `MxCsr` and `FltSave` / `Xmm0..Xmm15`.
pub(crate) const CONTEXT_FLOATING_POINT: u32 = CONTEXT_AMD64 | 0x0008;
const EFLAGS_TF: u32 = 0x0100;
const EFLAGS_DF: u32 = 0x0400;

/// Public Win64 `CONTEXT` layout through `Xmm15` for opt-in fault recovery.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Win64RecoveryContext {
    pub(crate) prefix: Win64ContextPrefix, // 0x000..0x100
    pub(crate) _flt_header: [u8; 0x18],    // 0x100..0x118 (XSAVE_FORMAT header)
    pub(crate) flt_mx_csr: u32,            // 0x118..0x11C (XSAVE_FORMAT.MxCsr)
    pub(crate) _flt_mid: [u8; 0xE4],       // 0x11C..0x200 (ST/MM + Xmm0..Xmm5)
    pub(crate) xmm6_to_15: [[u8; 16]; 10], // 0x200..0x2A0 (Xmm6..Xmm15)
}

impl Default for Win64RecoveryContext {
    fn default() -> Self {
        Self {
            prefix: Win64ContextPrefix::default(),
            _flt_header: [0u8; 0x18],
            flt_mx_csr: 0,
            _flt_mid: [0u8; 0xE4],
            xmm6_to_15: [[0u8; 16]; 10],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<ExceptionRecord>() == 0x98);
    assert!(std::mem::offset_of!(ExceptionRecord, exception_code) == 0x00);
    assert!(std::mem::offset_of!(ExceptionRecord, exception_flags) == 0x04);
    assert!(std::mem::offset_of!(ExceptionRecord, exception_record) == 0x08);
    assert!(std::mem::offset_of!(ExceptionRecord, exception_address) == 0x10);
    assert!(std::mem::offset_of!(ExceptionRecord, number_parameters) == 0x18);
    assert!(std::mem::offset_of!(ExceptionRecord, exception_information) == 0x20);
    assert!(std::mem::size_of::<ExceptionPointers>() == 0x10);
    assert!(std::mem::offset_of!(ExceptionPointers, exception_record) == 0x00);
    assert!(std::mem::offset_of!(ExceptionPointers, context_record) == 0x08);
    assert!(std::mem::size_of::<Win64ContextPrefix>() == 0x100);
    assert!(std::mem::align_of::<Win64ContextPrefix>() == 16);
    assert!(std::mem::offset_of!(Win64ContextPrefix, context_flags) == 0x30);
    assert!(std::mem::offset_of!(Win64ContextPrefix, mx_csr) == 0x34);
    assert!(std::mem::offset_of!(Win64ContextPrefix, eflags) == 0x44);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rax) == 0x78);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rbx) == 0x90);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rsp) == 0x98);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rbp) == 0xA0);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rsi) == 0xA8);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rdi) == 0xB0);
    assert!(std::mem::offset_of!(Win64ContextPrefix, r8) == 0xB8);
    assert!(std::mem::offset_of!(Win64ContextPrefix, r12) == 0xD8);
    assert!(std::mem::offset_of!(Win64ContextPrefix, r13) == 0xE0);
    assert!(std::mem::offset_of!(Win64ContextPrefix, r14) == 0xE8);
    assert!(std::mem::offset_of!(Win64ContextPrefix, r15) == 0xF0);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rip) == 0xF8);
    assert!(std::mem::size_of::<Win64RecoveryContext>() == 0x2A0);
    assert!(std::mem::align_of::<Win64RecoveryContext>() == 16);
    assert!(std::mem::offset_of!(Win64RecoveryContext, flt_mx_csr) == 0x118);
    assert!(std::mem::offset_of!(Win64RecoveryContext, xmm6_to_15) == 0x200);
};

// ============================================================================
// Lock-free guest VEH registry
// ============================================================================

struct VehSlot {
    seq: AtomicU32,
    handle: AtomicUsize,
    handler: AtomicUsize,
    order: AtomicU64,
    first: AtomicBool,
    active: AtomicBool,
}

impl VehSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            handle: AtomicUsize::new(0),
            handler: AtomicUsize::new(0),
            order: AtomicU64::new(0),
            first: AtomicBool::new(false),
            active: AtomicBool::new(false),
        }
    }
}

static VEH_SLOTS: [VehSlot; MAX_VEH_HANDLERS] = [const { VehSlot::new() }; MAX_VEH_HANDLERS];
static VEH_WRITE_LOCK: Mutex<()> = Mutex::new(());
static NEXT_VEH_HANDLE: AtomicUsize = AtomicUsize::new(0x5645_0001);
static NEXT_VEH_ORDER: AtomicU64 = AtomicU64::new(1);

const VEH_SLOT_READ_RETRIES: usize = 4;

fn publish_veh_slot(slot: &VehSlot, handle: usize, handler: usize, order: u64, first: bool) {
    let start = slot.seq.load(Ordering::Relaxed);
    let odd = if start & 1 == 0 {
        start.wrapping_add(1)
    } else {
        start
    };
    let even = odd.wrapping_add(1);
    slot.seq.store(odd, Ordering::SeqCst);
    slot.handle.store(handle, Ordering::SeqCst);
    slot.handler.store(handler, Ordering::SeqCst);
    slot.order.store(order, Ordering::SeqCst);
    slot.first.store(first, Ordering::SeqCst);
    slot.active.store(true, Ordering::SeqCst);
    slot.seq.store(even, Ordering::SeqCst);
}

fn clear_veh_slot(slot: &VehSlot) {
    let start = slot.seq.load(Ordering::Relaxed);
    let odd = if start & 1 == 0 {
        start.wrapping_add(1)
    } else {
        start
    };
    let even = odd.wrapping_add(1);
    slot.seq.store(odd, Ordering::SeqCst);
    slot.active.store(false, Ordering::SeqCst);
    slot.handle.store(0, Ordering::SeqCst);
    slot.handler.store(0, Ordering::SeqCst);
    slot.order.store(0, Ordering::SeqCst);
    slot.first.store(false, Ordering::SeqCst);
    slot.seq.store(even, Ordering::SeqCst);
}

/// Register a guest vectored exception handler in the lock-free fixed table.
///
/// `first` non-zero places the handler ahead of existing `First` handlers (newest first);
/// `first` zero places it after existing non-`First` handlers (oldest first). Returns a unique
/// non-zero handle on success, or `0` for a zero handler address or a full table.
pub fn register_vectored_exception_handler(first: bool, handler: usize) -> usize {
    if handler == 0 {
        return 0;
    }
    let _lock = VEH_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(slot) = VEH_SLOTS
        .iter()
        .find(|slot| !slot.active.load(Ordering::Relaxed))
    else {
        return 0;
    };
    let handle = loop {
        let candidate = NEXT_VEH_HANDLE.fetch_add(1, Ordering::Relaxed);
        if candidate != 0 {
            break candidate;
        }
    };
    let order = NEXT_VEH_ORDER.fetch_add(1, Ordering::Relaxed);
    publish_veh_slot(slot, handle, handler, order, first);
    handle
}

/// Remove a guest vectored exception handler by handle.
///
/// Returns `true` when a matching active handler was cleared, `false` for zero or unknown
/// handles. After this returns `true`, no new dispatch snapshot includes the removed handler.
pub fn unregister_vectored_exception_handler(handle: usize) -> bool {
    if handle == 0 {
        return false;
    }
    let _lock = VEH_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for slot in &VEH_SLOTS {
        if slot.active.load(Ordering::Relaxed) && slot.handle.load(Ordering::Relaxed) == handle {
            clear_veh_slot(slot);
            return true;
        }
    }
    false
}

/// Clear all active guest vectored exception handler slots.
///
/// Invoked when the last [`HostExceptionDispatchGuard`] tears down host exception shims so
/// stale guest handler pointers never outlive a session.
pub fn clear_all_veh_slots() {
    let _lock = VEH_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for slot in &VEH_SLOTS {
        if slot.active.load(Ordering::Relaxed) {
            clear_veh_slot(slot);
        }
    }
}

/// Clear all active guest vectored exception handlers whose entry point lies within
/// `[base, base + image_size)`.
///
/// Returns the number of cleared slots. Called on module unload after detach callbacks run
/// and before the module image is unmapped.
pub fn clear_veh_handlers_in_range(base: usize, image_size: usize) -> usize {
    if base == 0 || image_size == 0 {
        return 0;
    }
    let _lock = VEH_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut cleared = 0usize;
    for slot in &VEH_SLOTS {
        if slot.active.load(Ordering::Relaxed) {
            let handler = slot.handler.load(Ordering::Relaxed);
            if handler
                .checked_sub(base)
                .is_some_and(|offset| offset < image_size)
            {
                clear_veh_slot(slot);
                cleared += 1;
            }
        }
    }
    cleared
}

#[derive(Clone, Copy)]
struct VehEntry {
    handler: usize,
    order: u64,
    first: bool,
}

fn veh_entry_after(a: VehEntry, b: VehEntry) -> bool {
    if a.first != b.first {
        return !a.first;
    }
    if a.first {
        // `First` handlers run newest registration first.
        a.order < b.order
    } else {
        // Tail handlers run oldest registration first.
        a.order > b.order
    }
}

fn snapshot_veh_handlers() -> ([VehEntry; MAX_VEH_HANDLERS], usize) {
    let empty = VehEntry {
        handler: 0,
        order: 0,
        first: false,
    };
    let mut entries = [empty; MAX_VEH_HANDLERS];
    let mut count = 0usize;
    for slot in &VEH_SLOTS {
        for _ in 0..VEH_SLOT_READ_RETRIES {
            let seq1 = slot.seq.load(Ordering::SeqCst);
            if seq1 & 1 != 0 {
                continue;
            }
            let active = slot.active.load(Ordering::SeqCst);
            let handler = slot.handler.load(Ordering::SeqCst);
            let order = slot.order.load(Ordering::SeqCst);
            let first = slot.first.load(Ordering::SeqCst);
            let seq2 = slot.seq.load(Ordering::SeqCst);
            if seq1 != seq2 {
                continue;
            }
            if active && handler != 0 && count < MAX_VEH_HANDLERS {
                if let Some(dst) = entries.get_mut(count) {
                    *dst = VehEntry {
                        handler,
                        order,
                        first,
                    };
                    count += 1;
                }
            }
            break;
        }
        // Bounded retry exhaustion skips the unstable slot fail-safe.
    }
    for i in 1..count {
        let mut j = i;
        while j > 0 {
            let prev = entries[j - 1];
            let cur = entries[j];
            if veh_entry_after(prev, cur) {
                entries.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }
    (entries, count)
}

// ============================================================================
// Per-thread reentrancy guard and shared dispatch helpers
// ============================================================================

thread_local! {
    static GUEST_EXCEPTION_DISPATCH_DEPTH: Cell<u32> = const { Cell::new(0) };
}

struct GuestDispatchGuard {
    active: bool,
}

impl GuestDispatchGuard {
    fn try_enter() -> Option<Self> {
        GUEST_EXCEPTION_DISPATCH_DEPTH
            .try_with(|cell| {
                if cell.get() != 0 {
                    return None;
                }
                cell.set(1);
                Some(Self { active: true })
            })
            .ok()
            .flatten()
    }
}

impl Drop for GuestDispatchGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = GUEST_EXCEPTION_DISPATCH_DEPTH.try_with(|cell| {
                let depth = cell.get();
                cell.set(depth.saturating_sub(1));
            });
        }
    }
}

type VectoredExceptionHandlerFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut ExceptionPointers) -> i32);
type UnhandledExceptionFilterFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut ExceptionPointers) -> i32);

struct ExceptionView {
    code: u32,
    flags: u32,
    rip: usize,
    context_ptr: *mut c_void,
}

/// Validate `EXCEPTION_POINTERS` and read the documented record code/flags/parameter count and
/// `CONTEXT.Rip` fields without dereferencing any pointer stored inside the record or context.
unsafe fn read_exception_view(exception_info: *mut ExceptionPointers) -> Option<ExceptionView> {
    if exception_info.is_null() {
        return None;
    }
    // SAFETY: Caller passes an OS-provided `EXCEPTION_POINTERS` or a fabricated stack value.
    let (record_ptr, context_ptr) = unsafe {
        (
            (*exception_info).exception_record,
            (*exception_info).context_record,
        )
    };
    if record_ptr.is_null()
        || context_ptr.is_null()
        || (context_ptr as usize) & (std::mem::align_of::<Win64ContextPrefix>() - 1) != 0
    {
        return None;
    }
    // SAFETY: Non-null record/context point to documented `EXCEPTION_RECORD` and `CONTEXT`
    // structures; only documented scalar fields are read.
    let code = unsafe { (*record_ptr).exception_code };
    let flags = unsafe { (*record_ptr).exception_flags };
    let number_parameters =
        unsafe { ((*record_ptr).number_parameters as usize).min(EXCEPTION_MAXIMUM_PARAMETERS) };
    let _ = number_parameters;
    // SAFETY: `context_ptr` points to a Win64 `CONTEXT` (or documented prefix) with `Rip` at
    // published offset `0xF8`.
    let rip = unsafe { (*(context_ptr.cast::<Win64ContextPrefix>())).rip as usize };
    Some(ExceptionView {
        code,
        flags,
        rip,
        context_ptr,
    })
}

unsafe fn invoke_guest_veh_chain(exception_info: *mut ExceptionPointers) -> i32 {
    let (entries, count) = snapshot_veh_handlers();
    if count == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let Some(_reentrancy) = GuestDispatchGuard::try_enter() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let snapshot = entries.get(..count).unwrap_or(&[]);
    for entry in snapshot {
        if entry.handler == 0
            || !crate::error::may_invoke_guest_callback(entry.handler)
            || crate::seh::lookup_module_base_for_pc_for_exception(entry.handler).is_none()
        {
            continue;
        }
        // SAFETY: Registered guest VEH handlers follow `LONG (*)(PEXCEPTION_POINTERS)`.
        let handler: VectoredExceptionHandlerFn = unsafe { std::mem::transmute(entry.handler) };
        // SAFETY: Handler address came from the guest registry; caller contract applies.
        let disposition = call_guest(|| unsafe { handler(exception_info) });
        if disposition == EXCEPTION_CONTINUE_EXECUTION {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // `EXCEPTION_CONTINUE_SEARCH` and any non-VEH disposition continue to the next
        // handler per the documented VEH contract.
    }
    EXCEPTION_CONTINUE_SEARCH
}

unsafe fn call_previous_host_filter(
    previous_filter: usize,
    exception_info: *mut ExceptionPointers,
) -> i32 {
    if previous_filter == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Non-null previous host filter was returned by `SetUnhandledExceptionFilter` (or
    // supplied by a synthetic test) and follows the documented top-level filter ABI.
    let filter: UnhandledExceptionFilterFn = unsafe { std::mem::transmute(previous_filter) };
    // SAFETY: `exception_info` is passed through unchanged.
    unsafe { filter(exception_info) }
}

unsafe fn call_previous_host_filter_guarded(
    previous_filter: usize,
    exception_info: *mut ExceptionPointers,
) -> i32 {
    if previous_filter == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let Some(_reentrancy) = GuestDispatchGuard::try_enter() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    // SAFETY: `previous_filter` contract is documented on `dispatch_unhandled_exception_filter`.
    unsafe { call_previous_host_filter(previous_filter, exception_info) }
}

/// Dispatch an `EXCEPTION_POINTERS` through the guest VEH handler chain when the exception
/// `ContextRecord.Rip` lies inside a registered guest module span.
///
/// Host/unknown RIP, null or incomplete pointers, stack overflow, and reentrant dispatch return
/// [`EXCEPTION_CONTINUE_SEARCH`] without calling guest handlers. Handlers receive the original
/// `EXCEPTION_POINTERS*` unchanged; only documented `EXCEPTION_CONTINUE_EXECUTION` (`-1`) stops
/// the chain, while `EXCEPTION_CONTINUE_SEARCH` and any other value continue searching.
///
/// # Safety
///
/// `exception_info` must be null or point to a valid `EXCEPTION_POINTERS` whose non-null
/// record/context pointers follow documented Win64 layouts.
pub unsafe fn dispatch_vectored_exception(exception_info: *mut ExceptionPointers) -> i32 {
    let Some(view) = (unsafe { read_exception_view(exception_info) }) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    if view.code == EXCEPTION_STACK_OVERFLOW {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if crate::seh::lookup_module_base_for_pc_for_exception(view.rip).is_none() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Validated above; handler dispatch preserves the original pointer.
    unsafe { invoke_guest_veh_chain(exception_info) }
}

/// Dispatch a real or fabricated `EXCEPTION_POINTERS` through the host top-level
/// unhandled-exception filter contract using `previous_filter` as the saved previous host
/// filter.
///
/// - Host/unknown RIP chains `previous_filter` (or returns `EXCEPTION_CONTINUE_SEARCH`).
/// - Guest RIP with no active context or an unconfigured context chains `previous_filter`.
/// - Guest RIP with a configured cleared filter (`0`) returns `EXCEPTION_CONTINUE_SEARCH`
///   without calling the guest filter or the previous host filter.
/// - Guest RIP with a configured non-zero filter invokes the guest filter with the original
///   `EXCEPTION_POINTERS*` and maps `-1`/`0`/`1` to themselves; unknown values fail safe to
///   `0`. Stack overflow, reentrancy, or invalid pointers return `0` without dispatch.
/// - Previous-host-filter chaining also uses the per-thread reentrancy guard and stack-overflow
///   fail-safe, so a faulting previous filter cannot recursively re-enter the shim.
///
/// # Safety
///
/// `exception_info` must be null or point to a valid `EXCEPTION_POINTERS` whose non-null
/// record/context pointers follow documented Win64 layouts. `previous_filter`, when non-zero,
/// must be a valid top-level filter function pointer.
pub unsafe fn dispatch_unhandled_exception_filter(
    exception_info: *mut ExceptionPointers,
    previous_filter: usize,
) -> i32 {
    let Some(view) = (unsafe { read_exception_view(exception_info) }) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    if view.code == EXCEPTION_STACK_OVERFLOW {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let guest_rip = crate::seh::lookup_module_base_for_pc_for_exception(view.rip).is_some();
    if !guest_rip {
        // SAFETY: `previous_filter` contract documented above; pointer passes through.
        return unsafe { call_previous_host_filter_guarded(previous_filter, exception_info) };
    }
    let can_recover = (view.flags & EXCEPTION_NONCONTINUABLE) == 0;
    let state = crate::kernel::active_unhandled_exception_filter_state();
    match state {
        Some(state)
            if state.configured
                && state.filter != 0
                && crate::error::may_invoke_guest_callback(state.filter) =>
        {
            let Some(_reentrancy) = GuestDispatchGuard::try_enter() else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            // SAFETY: Non-zero stored guest filter follows the documented top-level filter ABI.
            let filter: UnhandledExceptionFilterFn = unsafe { std::mem::transmute(state.filter) };
            // SAFETY: Original OS/fabricated `EXCEPTION_POINTERS*` passes through unchanged.
            let disposition = call_guest(|| unsafe { filter(exception_info) });
            if disposition == EXCEPTION_CONTINUE_EXECUTION {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if can_recover
                // SAFETY: `view.context_ptr` was validated non-null in `read_exception_view`;
                // `try_recover_unhandled_guest_fault` validates alignment, writability, and flags.
                && unsafe {
                    crate::kernel::try_recover_unhandled_guest_fault(
                        view.code,
                        view.rip,
                        view.context_ptr,
                    )
                }
            {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            match disposition {
                EXCEPTION_CONTINUE_SEARCH => EXCEPTION_CONTINUE_SEARCH,
                EXCEPTION_EXECUTE_HANDLER => EXCEPTION_EXECUTE_HANDLER,
                _ => EXCEPTION_CONTINUE_SEARCH,
            }
        }
        Some(state) if state.configured => {
            if can_recover
                // SAFETY: `view.context_ptr` is validated inside `try_recover_unhandled_guest_fault`.
                && unsafe {
                    crate::kernel::try_recover_unhandled_guest_fault(
                        view.code,
                        view.rip,
                        view.context_ptr,
                    )
                }
            {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
        _ => {
            if can_recover
                // SAFETY: `view.context_ptr` is validated inside `try_recover_unhandled_guest_fault`.
                && unsafe {
                    crate::kernel::try_recover_unhandled_guest_fault(
                        view.code,
                        view.rip,
                        view.context_ptr,
                    )
                }
            {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // SAFETY: No active/configured guest filter; chain the previous host filter.
            unsafe { call_previous_host_filter_guarded(previous_filter, exception_info) }
        }
    }
}

/// Write a `GuestJumpBuf` landing-pad register snapshot into a validated Win64 `CONTEXT`.
///
/// Validates non-null, 16-byte alignment, writability, `CONTEXT_AMD64 | CONTEXT_CONTROL |
/// CONTEXT_INTEGER`, and (when `CONTEXT_FLOATING_POINT` is set) writability of the full
/// `Win64RecoveryContext` before mutating any byte. Clears `EFLAGS_TF | EFLAGS_DF`, sets
/// `rax = 1`, and preserves `ContextFlags`, segment selectors, and debug registers.
///
/// # Safety
///
/// On non-Windows targets, `context_ptr` must be valid for writes matching its `ContextFlags`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn write_guest_exit_context(
    context_ptr: *mut c_void,
    rbx: u64,
    rbp: u64,
    rdi: u64,
    rsi: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    rsp: u64,
    rip: u64,
    mxcsr: u32,
    xmm6_to_15: [[u8; 16]; 10],
) -> bool {
    if context_ptr.is_null() || (context_ptr as usize) & 0xF != 0 {
        return false;
    }
    let prefix_size = std::mem::size_of::<Win64ContextPrefix>();
    if !is_writable_argument_range(context_ptr as usize, prefix_size) {
        return false;
    }
    let prefix_ptr = context_ptr.cast::<Win64ContextPrefix>();
    // SAFETY: Non-null, aligned, and verified writable for at least `0x100` bytes above.
    let flags = unsafe { (*prefix_ptr).context_flags };
    let required = CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER;
    if (flags & required) != required {
        return false;
    }
    let has_fp = (flags & CONTEXT_FLOATING_POINT) == CONTEXT_FLOATING_POINT;
    if has_fp {
        let full_size = std::mem::size_of::<Win64RecoveryContext>();
        if !is_writable_argument_range(context_ptr as usize, full_size) {
            return false;
        }
    }
    // SAFETY: All bounds, alignment, writability, and flag checks passed above.
    unsafe {
        let prefix = &mut *prefix_ptr;
        prefix.rax = 1;
        prefix.rbx = rbx;
        prefix.rbp = rbp;
        prefix.rdi = rdi;
        prefix.rsi = rsi;
        prefix.r12 = r12;
        prefix.r13 = r13;
        prefix.r14 = r14;
        prefix.r15 = r15;
        prefix.rsp = rsp;
        prefix.rip = rip;
        prefix.mx_csr = mxcsr;
        prefix.eflags &= !(EFLAGS_TF | EFLAGS_DF);
        if has_fp {
            let full = &mut *(context_ptr.cast::<Win64RecoveryContext>());
            full.flt_mx_csr = mxcsr;
            full.xmm6_to_15 = xmm6_to_15;
        }
    }
    true
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn is_memory_range_accessible(addr: usize, len: usize, protect_mask: u32) -> bool {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;

    if len == 0 {
        return true;
    }
    if addr == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut cursor = addr;
    while cursor < end {
        let Some((base_address, region_size, state, mut protect)) =
            crate::tls::query_memory_region(cursor)
        else {
            return false;
        };
        let mut tracked_end = usize::MAX;
        // A page made read only to learn of writes to it is still writable to its owner.
        if protect == PAGE_READONLY
            && let Some(end) = nyxia_os::write_track::tracked_until(cursor)
        {
            protect = PAGE_READWRITE;
            tracked_end = end;
        }
        if state != MEM_COMMIT
            || (protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
            || (protect & protect_mask) == 0
        {
            return false;
        }
        let Some(region_end) = base_address.checked_add(region_size) else {
            return false;
        };
        let region_end = region_end.min(tracked_end);
        if cursor < base_address || region_end <= cursor {
            return false;
        }
        if region_end >= end {
            return true;
        }
        cursor = region_end;
    }
    true
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) fn is_readable_argument_range(addr: usize, len: usize) -> bool {
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_WRITECOPY: u32 = 0x08;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    const READABLE_PROTECT_MASK: u32 = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;

    is_memory_range_accessible(addr, len, READABLE_PROTECT_MASK)
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) fn is_writable_argument_range(addr: usize, len: usize) -> bool {
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_WRITECOPY: u32 = 0x08;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    const WRITABLE_PROTECT_MASK: u32 =
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;

    is_memory_range_accessible(addr, len, WRITABLE_PROTECT_MASK)
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn is_readable_argument_range(_addr: usize, _len: usize) -> bool {
    // Non-Windows targets cannot fault-safely probe arbitrary pointers without an OS query;
    // callers follow the documented argument-pointer contract and the copy is bounded.
    true
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub(crate) fn is_writable_argument_range(_addr: usize, _len: usize) -> bool {
    true
}

/// Build a synthetic stack `EXCEPTION_RECORD`/`EXCEPTION_POINTERS` and dispatch it to guest VEH
/// handlers via the shared chain helper.
///
/// Phase 1 documented limitations: `ContextRecord = null`, `ExceptionAddress = 0`,
/// `ExceptionRecord = null`, VEH-only dispatch (no OS frame SEH or unhandled-filter dispatch),
/// and no resume/context-restoration/non-continuable emulation. `n_number_of_arguments` is
/// clamped to [`EXCEPTION_MAXIMUM_PARAMETERS`]; arguments are copied only when `lp_arguments`
/// is non-null and readable (validated via public `VirtualQuery` on Windows x86-64). Returns the
/// VEH chain disposition (`-1` when a handler returned `EXCEPTION_CONTINUE_EXECUTION`, otherwise
/// `0`).
///
/// # Safety
///
/// On non-Windows targets, `lp_arguments` must be null or readable for
/// `min(n_number_of_arguments, EXCEPTION_MAXIMUM_PARAMETERS)` `usize` elements.
pub unsafe fn dispatch_synthetic_raise_exception(
    dw_exception_code: u32,
    dw_exception_flags: u32,
    n_number_of_arguments: u32,
    lp_arguments: *const usize,
) -> i32 {
    let mut information = [0usize; EXCEPTION_MAXIMUM_PARAMETERS];
    let num_params = if lp_arguments.is_null() {
        0
    } else {
        let count = (n_number_of_arguments as usize).min(EXCEPTION_MAXIMUM_PARAMETERS);
        let byte_len = count.saturating_mul(std::mem::size_of::<usize>());
        if count == 0 || !is_readable_argument_range(lp_arguments as usize, byte_len) {
            0
        } else {
            for (index, slot) in information.iter_mut().take(count).enumerate() {
                // SAFETY: Readability validated above on Windows x86-64; non-Windows callers
                // must uphold the documented pointer-contract precondition.
                *slot = unsafe { std::ptr::read_unaligned(lp_arguments.add(index)) };
            }
            count as u32
        }
    };
    let mut record = ExceptionRecord {
        exception_code: dw_exception_code,
        exception_flags: dw_exception_flags,
        exception_record: std::ptr::null_mut(),
        exception_address: std::ptr::null_mut(),
        number_parameters: num_params,
        unused_alignment: 0,
        exception_information: information,
    };
    let mut pointers = ExceptionPointers {
        exception_record: &raw mut record,
        context_record: std::ptr::null_mut(),
    };
    // SAFETY: `pointers` points to a stack record with null context; the synthetic chain only
    // passes this pointer to guest handlers.
    unsafe { invoke_guest_veh_chain(&raw mut pointers) }
}

// ============================================================================
// Windows x64 host VEH / unhandled-filter shims and guard
// ============================================================================

#[cfg(all(windows, target_arch = "x86_64"))]
type HostVehCallback = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;
#[cfg(all(windows, target_arch = "x86_64"))]
type HostUnhandledFilterCallback = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;

#[cfg(all(windows, target_arch = "x86_64"))]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn AddVectoredExceptionHandler(first: u32, handler: HostVehCallback) -> *mut c_void;
    fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
    fn SetUnhandledExceptionFilter(
        filter: Option<HostUnhandledFilterCallback>,
    ) -> Option<HostUnhandledFilterCallback>;
    fn GetCurrentThreadId() -> u32;
    fn SetThreadStackGuarantee(stack_size_in_bytes: *mut u32) -> i32;
}

/// Reserve at least 20 KiB of stack headroom on the calling thread for
/// vectored exception handling (Windows x86-64 only; no-op elsewhere).
pub(crate) fn ensure_thread_stack_guarantee() {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        const STACK_GUARANTEE_BYTES: u32 = 20_480;
        let mut guarantee = STACK_GUARANTEE_BYTES;
        // SAFETY: `guarantee` is a valid mutable `u32` (`PULONG`) out-parameter.
        unsafe {
            let _ = SetThreadStackGuarantee(&mut guarantee);
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
struct InstalledHostShims {
    refs: usize,
    veh_handle: usize,
    previous_filter: usize,
    uef_installed: bool,
}

#[cfg(all(windows, target_arch = "x86_64"))]
const UEF_PHASE_INACTIVE: u8 = 0;
#[cfg(all(windows, target_arch = "x86_64"))]
const UEF_PHASE_INSTALLING: u8 = 1;
#[cfg(all(windows, target_arch = "x86_64"))]
const UEF_PHASE_ACTIVE: u8 = 2;

#[cfg(all(windows, target_arch = "x86_64"))]
static UEF_PREVIOUS_FILTER: AtomicUsize = AtomicUsize::new(0);
#[cfg(all(windows, target_arch = "x86_64"))]
static UEF_PHASE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(UEF_PHASE_INACTIVE);
#[cfg(all(windows, target_arch = "x86_64"))]
static UEF_INSTALLER_THREAD_ID: AtomicU32 = AtomicU32::new(0);
#[cfg(all(windows, target_arch = "x86_64"))]
static HOST_SHIM_STATE: Mutex<Option<InstalledHostShims>> = Mutex::new(None);

#[cfg(all(windows, target_arch = "x86_64"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviousFilterResolution {
    Ready,
    Wait,
    FailSafe,
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn resolve_previous_filter_state(
    phase: u8,
    installer_thread_id: u32,
    current_thread_id: u32,
) -> PreviousFilterResolution {
    if phase == UEF_PHASE_INSTALLING {
        if installer_thread_id == current_thread_id {
            // Same-thread recursive fault during installation: previous filter is not known
            // yet; fail safe to continue-search instead of spinning on ourselves.
            PreviousFilterResolution::FailSafe
        } else {
            PreviousFilterResolution::Wait
        }
    } else {
        // Active or Inactive (late in-flight call after restore); previous remains published.
        PreviousFilterResolution::Ready
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn published_previous_filter_for_shim() -> usize {
    loop {
        let phase = UEF_PHASE.load(Ordering::Acquire);
        let installer_thread_id = UEF_INSTALLER_THREAD_ID.load(Ordering::Acquire);
        let current_thread_id = if phase == UEF_PHASE_INSTALLING {
            // SAFETY: `GetCurrentThreadId` has no preconditions and cannot fail.
            unsafe { GetCurrentThreadId() }
        } else {
            0
        };
        match resolve_previous_filter_state(phase, installer_thread_id, current_thread_id) {
            PreviousFilterResolution::Ready => {
                return UEF_PREVIOUS_FILTER.load(Ordering::Acquire);
            }
            PreviousFilterResolution::FailSafe => return 0,
            PreviousFilterResolution::Wait => std::hint::spin_loop(),
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" fn host_vectored_exception_shim(
    exception_info: *mut ExceptionPointers,
) -> i32 {
    let guard = crate::tls_bridge::HostTlsEntryGuard::enter_for_host();
    if !guard.host_tls_usable() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: OS supplies the `EXCEPTION_POINTERS*`; host TLS has been activated above.
    let disposition = unsafe { dispatch_vectored_exception(exception_info) };
    drop(guard);
    disposition
}

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" fn host_unhandled_exception_filter_shim(
    exception_info: *mut ExceptionPointers,
) -> i32 {
    let guard = crate::tls_bridge::HostTlsEntryGuard::enter_for_host();
    if !guard.host_tls_usable() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let previous_filter = published_previous_filter_for_shim();
    // SAFETY: OS supplies the `EXCEPTION_POINTERS*`; host TLS has been activated above.
    let disposition =
        unsafe { dispatch_unhandled_exception_filter(exception_info, previous_filter) };
    drop(guard);
    disposition
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn install_host_shims() {
    let mut state = HOST_SHIM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(installed) = state.as_mut() {
        installed.refs = installed.refs.saturating_add(1);
        return;
    }
    // Publish the pending phase and installer identity before making the OS filter active.
    // A concurrent fault on another thread spins briefly until the previous filter is
    // published; a same-thread recursive fault during installation fails safe to search.
    // SAFETY: `GetCurrentThreadId` has no preconditions and cannot fail.
    let installer_thread_id = unsafe { GetCurrentThreadId() };
    UEF_INSTALLER_THREAD_ID.store(installer_thread_id, Ordering::Release);
    UEF_PHASE.store(UEF_PHASE_INSTALLING, Ordering::Release);
    // SAFETY: `host_vectored_exception_shim` has `extern "system"` ABI and never unwinds.
    let veh_handle =
        unsafe { AddVectoredExceptionHandler(0, host_vectored_exception_shim) } as usize;
    // SAFETY: `host_unhandled_exception_filter_shim` has `extern "system"` ABI and never unwinds.
    let previous_filter =
        unsafe { SetUnhandledExceptionFilter(Some(host_unhandled_exception_filter_shim)) }
            .map_or(0, |filter| filter as usize);
    UEF_PREVIOUS_FILTER.store(previous_filter, Ordering::Release);
    UEF_PHASE.store(UEF_PHASE_ACTIVE, Ordering::Release);
    *state = Some(InstalledHostShims {
        refs: 1,
        veh_handle,
        previous_filter,
        uef_installed: true,
    });
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn uninstall_host_shims() {
    let mut state = HOST_SHIM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(installed) = state.as_mut() else {
        return;
    };
    if installed.refs > 1 {
        installed.refs -= 1;
        return;
    }
    let installed = state.take();
    let Some(installed) = installed else {
        return;
    };
    if installed.veh_handle != 0 {
        // SAFETY: Handle was returned by `AddVectoredExceptionHandler` and not yet removed.
        unsafe {
            let _ = RemoveVectoredExceptionHandler(installed.veh_handle as *mut c_void);
        }
    }
    if installed.uef_installed {
        let previous_filter = if installed.previous_filter == 0 {
            None
        } else {
            Some(unsafe {
                std::mem::transmute::<usize, HostUnhandledFilterCallback>(installed.previous_filter)
            })
        };
        // SAFETY: Previous filter was returned by `SetUnhandledExceptionFilter`.
        unsafe {
            let _ = SetUnhandledExceptionFilter(previous_filter);
        }
    }
    // Keep `UEF_PREVIOUS_FILTER` published after restore so an in-flight shim that was
    // entered just before the OS filter swap still chains the real previous host filter.
    // The next installation overwrites it with the newly captured previous filter.
    UEF_PHASE.store(UEF_PHASE_INACTIVE, Ordering::Release);
    clear_all_veh_slots();
}

/// Reference-counted process-wide guard installing the Windows x64 host VEH and top-level
/// unhandled-exception filter shims.
///
/// On Windows x86-64, [`install`](Self::install) registers the tail VEH shim with
/// `AddVectoredExceptionHandler(0, ...)` (so an app diagnostic `First` VEH remains ahead of it)
/// and installs the host unhandled-exception filter shim with `SetUnhandledExceptionFilter`,
/// saving the previous host filter. Overlapping guards share one OS installation; only the
/// last drop removes the VEH handle and restores the previous host filter. During the 0->1
/// installation window the shim state is published as installing (other threads wait briefly
/// for the previous filter publication; a same-thread recursive fault fails safe to search),
/// and the published previous filter is retained across restore so an in-flight shim still
/// chains the real previous host filter until the next installation overwrites it. On all
/// other targets installation and drop are no-ops with no OS FFI reference.
pub struct HostExceptionDispatchGuard {
    _private: (),
}

impl HostExceptionDispatchGuard {
    /// Install (or retain an existing) host exception-dispatch shim installation.
    #[must_use]
    pub fn install() -> Self {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            install_host_shims();
        }
        Self { _private: () }
    }
}

impl Drop for HostExceptionDispatchGuard {
    fn drop(&mut self) {
        #[cfg(all(windows, target_arch = "x86_64"))]
        uninstall_host_shims();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    fn veh_writer_mutex_recovers_after_poison() {
        let poisoned = catch_unwind(AssertUnwindSafe(|| {
            let _guard = VEH_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            panic!("intentional test panic to poison writer mutex");
        }));
        assert!(poisoned.is_err());
        let handle = register_vectored_exception_handler(false, 0x1000);
        assert_ne!(handle, 0);
        assert!(unregister_vectored_exception_handler(handle));
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn uef_lifecycle_state_chains_published_previous_after_restore() {
        assert_eq!(
            resolve_previous_filter_state(UEF_PHASE_ACTIVE, 10, 20),
            PreviousFilterResolution::Ready
        );
        assert_eq!(
            resolve_previous_filter_state(UEF_PHASE_INACTIVE, 10, 20),
            PreviousFilterResolution::Ready
        );
        assert_eq!(
            resolve_previous_filter_state(UEF_PHASE_INSTALLING, 10, 20),
            PreviousFilterResolution::Wait
        );
        assert_eq!(
            resolve_previous_filter_state(UEF_PHASE_INSTALLING, 10, 10),
            PreviousFilterResolution::FailSafe
        );
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn host_shims_fail_closed_when_swap_frame_host_tls_is_null() {
        assert!(crate::tls_bridge::slot0_bridge_available());
        let before_gs = unsafe { crate::tls::read_gs_tls_pointer() };
        let mut guest_slot0 = 0x1234_5678_9ABC_DEF0u64;
        let mut guest_table = [(&raw mut guest_slot0).cast::<u8>()];
        let mut frame = Box::new(crate::tls_bridge::win64::ThreadTlsSwapFrame::new(
            std::ptr::null_mut(),
            guest_table.as_mut_ptr(),
        ));
        frame.in_guest = 1;
        crate::tls_bridge::win64::set_thread_swap_frame(&mut *frame);

        let veh_disposition = unsafe { host_vectored_exception_shim(std::ptr::null_mut()) };
        assert_eq!(veh_disposition, EXCEPTION_CONTINUE_SEARCH);
        let uef_disposition = unsafe { host_unhandled_exception_filter_shim(std::ptr::null_mut()) };
        assert_eq!(uef_disposition, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before_gs);
        assert_eq!(frame.in_guest, 1);

        crate::tls_bridge::win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    mod recovery_tests {
        use super::*;
        use std::sync::MutexGuard;

        static RECOVERY_TEST_LOCK: Mutex<()> = Mutex::new(());

        fn recovery_lock() -> MutexGuard<'static, ()> {
            RECOVERY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
        }

        fn make_recovery_context(rip: u64, flags: u32) -> Win64RecoveryContext {
            let mut ctx = Win64RecoveryContext::default();
            ctx.prefix.context_flags = flags;
            ctx.prefix.seg_cs = 0x33;
            ctx.prefix.seg_ds = 0x2B;
            ctx.prefix.seg_ss = 0x2B;
            ctx.prefix.dr0 = 0x1111_2222;
            ctx.prefix.dr7 = 0x0000_0401;
            ctx.prefix.eflags = 0x0000_0202 | EFLAGS_TF | EFLAGS_DF;
            ctx.prefix.rip = rip;
            ctx
        }

        fn make_record(code: u32, flags: u32, rip: usize) -> ExceptionRecord {
            ExceptionRecord {
                exception_code: code,
                exception_flags: flags,
                exception_record: std::ptr::null_mut(),
                exception_address: rip as *mut c_void,
                number_parameters: 0,
                unused_alignment: 0,
                exception_information: [0; EXCEPTION_MAXIMUM_PARAMETERS],
            }
        }

        nyxia_guest_fn! {
        unsafe extern "win64" fn guest_filter_continue(_ptrs: *mut ExceptionPointers) -> i32 {
                    EXCEPTION_CONTINUE_EXECUTION
                }
        }

        nyxia_guest_fn! {
        unsafe extern "win64" fn guest_filter_search(_ptrs: *mut ExceptionPointers) -> i32 {
                    EXCEPTION_CONTINUE_SEARCH
                }
        }

        nyxia_guest_fn! {
        unsafe extern "win64" fn guest_filter_execute(_ptrs: *mut ExceptionPointers) -> i32 {
                    EXCEPTION_EXECUTE_HANDLER
                }
        }

        static PREV_FILTER_CALLS: AtomicU32 = AtomicU32::new(0);

        nyxia_guest_fn! {
        unsafe extern "win64" fn prev_filter_exec(_ptrs: *mut ExceptionPointers) -> i32 {
                    PREV_FILTER_CALLS.fetch_add(1, Ordering::AcqRel);
                    EXCEPTION_EXECUTE_HANDLER
                }
        }

        fn make_test_ctx() -> std::sync::Arc<crate::kernel::KernelContext> {
            let dir =
                std::env::temp_dir().join(format!("nyxia-hle-exc-recovery-{}", std::process::id()));
            let _ = std::fs::create_dir_all(&dir);
            let vfs = std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).unwrap());
            crate::kernel::KernelContext::new(
                vfs,
                nyxia_os::default_memory().into(),
                nyxia_os::default_clock().into(),
            )
        }

        #[test]
        fn armed_recovery_skips_host_stack_overflow_and_noncontinuable() {
            let _lock = recovery_lock();
            let base = 0x2_8100_0000usize;
            let guest_rip = base + 0x20;
            let host_rip = prev_filter_exec as *const () as usize;
            let _span = crate::seh::register_module_span(base, 0x1000);
            let full_flags = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;

            let outcome = crate::kernel::run_guest_entry_catching_faults(|| {
                // Host RIP chains previous filter and does NOT recover.
                PREV_FILTER_CALLS.store(0, Ordering::SeqCst);
                let mut rec = make_record(EXCEPTION_BREAKPOINT, 0, host_rip);
                let mut ctx = make_recovery_context(host_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe {
                    dispatch_unhandled_exception_filter(
                        &raw mut ptrs,
                        prev_filter_exec as *const () as usize,
                    )
                };
                assert_eq!(disp, EXCEPTION_EXECUTE_HANDLER);
                assert_eq!(PREV_FILTER_CALLS.load(Ordering::SeqCst), 1);
                assert_eq!(crate::kernel::active_guest_fault_info(), None);

                // Stack overflow never recovers.
                let mut rec = make_record(EXCEPTION_STACK_OVERFLOW, 0, guest_rip);
                let mut ctx = make_recovery_context(guest_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe {
                    dispatch_unhandled_exception_filter(
                        &raw mut ptrs,
                        prev_filter_exec as *const () as usize,
                    )
                };
                assert_eq!(disp, EXCEPTION_CONTINUE_SEARCH);
                assert_eq!(crate::kernel::active_guest_fault_info(), None);

                // Non-continuable guest fault refuses recovery and chains previous filter.
                PREV_FILTER_CALLS.store(0, Ordering::SeqCst);
                let mut rec = make_record(
                    EXCEPTION_ACCESS_VIOLATION,
                    EXCEPTION_NONCONTINUABLE,
                    guest_rip,
                );
                let mut ctx = make_recovery_context(guest_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe {
                    dispatch_unhandled_exception_filter(
                        &raw mut ptrs,
                        prev_filter_exec as *const () as usize,
                    )
                };
                assert_eq!(disp, EXCEPTION_EXECUTE_HANDLER);
                assert_eq!(PREV_FILTER_CALLS.load(Ordering::SeqCst), 1);
                assert_eq!(crate::kernel::active_guest_fault_info(), None);
                77
            });
            assert_eq!(outcome, crate::kernel::GuestEntryOutcome::Exited(77));
        }

        #[test]
        fn armed_recovery_respects_guest_filter_order_and_rewrites_context() {
            let _lock = recovery_lock();
            let base = 0x2_8200_0000usize;
            let guest_rip = base + 0x40;
            let _span = crate::seh::register_module_span(base, 0x1000);
            let kctx = make_test_ctx();
            let _kg = crate::kernel::KernelContext::enter(&kctx);
            let full_flags = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;

            let outcome = crate::kernel::run_guest_entry_catching_faults(|| {
                // Case A1: Guest filter returns EXCEPTION_CONTINUE_EXECUTION (-1) -> honored, no recovery.
                let _ = crate::kernel::abi::win64_set_unhandled_exception_filter(
                    guest_filter_continue as *const () as usize,
                );
                let mut rec = make_record(EXCEPTION_BREAKPOINT, 0, guest_rip);
                let mut ctx = make_recovery_context(guest_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) };
                assert_eq!(disp, EXCEPTION_CONTINUE_EXECUTION);
                assert_eq!(crate::kernel::active_guest_fault_info(), None);
                assert_eq!(ctx.prefix.rax, 0);

                // Case A2: Guest filter returns EXCEPTION_CONTINUE_SEARCH (0) -> recovers.
                let _ = crate::kernel::abi::win64_set_unhandled_exception_filter(
                    guest_filter_search as *const () as usize,
                );
                let mut ctx = make_recovery_context(guest_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) };
                assert_eq!(disp, EXCEPTION_CONTINUE_EXECUTION);
                assert_eq!(
                    crate::kernel::active_guest_fault_info(),
                    Some((EXCEPTION_BREAKPOINT, guest_rip))
                );
                assert_eq!(ctx.prefix.rax, 1);
                assert_eq!(ctx.prefix.context_flags, full_flags);
                assert_eq!(ctx.prefix.seg_cs, 0x33);
                assert_eq!(ctx.prefix.seg_ds, 0x2B);
                assert_eq!(ctx.prefix.seg_ss, 0x2B);
                assert_eq!(ctx.prefix.dr0, 0x1111_2222);
                assert_eq!(ctx.prefix.dr7, 0x0000_0401);
                assert_eq!(ctx.prefix.eflags & (EFLAGS_TF | EFLAGS_DF), 0);
                assert_eq!(ctx.prefix.mx_csr, ctx.flt_mx_csr);
                assert_ne!(ctx.prefix.rip, guest_rip as u64);

                // Case A3: Guest filter returns EXCEPTION_EXECUTE_HANDLER (1) -> recovers.
                let _ = crate::kernel::abi::win64_set_unhandled_exception_filter(
                    guest_filter_execute as *const () as usize,
                );
                let mut ctx = make_recovery_context(guest_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) };
                assert_eq!(disp, EXCEPTION_CONTINUE_EXECUTION);
                assert_eq!(ctx.prefix.rax, 1);

                // Case B: Configured cleared filter (0) -> recovers without chaining previous.
                PREV_FILTER_CALLS.store(0, Ordering::SeqCst);
                let _ = crate::kernel::abi::win64_set_unhandled_exception_filter(0);
                let mut ctx = make_recovery_context(guest_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe {
                    dispatch_unhandled_exception_filter(
                        &raw mut ptrs,
                        prev_filter_exec as *const () as usize,
                    )
                };
                assert_eq!(disp, EXCEPTION_CONTINUE_EXECUTION);
                assert_eq!(PREV_FILTER_CALLS.load(Ordering::SeqCst), 0);
                assert_eq!(ctx.prefix.rax, 1);

                0
            });
            assert_eq!(outcome, crate::kernel::GuestEntryOutcome::Exited(0));

            // Case C: Unconfigured context still recovers when armed.
            let fresh_ctx = make_test_ctx();
            let _fresh_kg = crate::kernel::KernelContext::enter(&fresh_ctx);
            let outcome = crate::kernel::run_guest_entry_catching_faults(|| {
                PREV_FILTER_CALLS.store(0, Ordering::SeqCst);
                let mut rec = make_record(EXCEPTION_ACCESS_VIOLATION, 0, guest_rip);
                let mut ctx = make_recovery_context(guest_rip as u64, full_flags);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                let disp = unsafe {
                    dispatch_unhandled_exception_filter(
                        &raw mut ptrs,
                        prev_filter_exec as *const () as usize,
                    )
                };
                assert_eq!(disp, EXCEPTION_CONTINUE_EXECUTION);
                assert_eq!(PREV_FILTER_CALLS.load(Ordering::SeqCst), 0);
                assert_eq!(
                    crate::kernel::active_guest_fault_info(),
                    Some((EXCEPTION_ACCESS_VIOLATION, guest_rip))
                );
                0
            });
            assert_eq!(outcome, crate::kernel::GuestEntryOutcome::Exited(0));
        }

        #[test]
        fn armed_recovery_rejects_bad_context_flags_alignment_and_readonly_page() {
            let _lock = recovery_lock();
            let base = 0x2_8300_0000usize;
            let guest_rip = base + 0x10;
            let _span = crate::seh::register_module_span(base, 0x1000);

            let outcome = crate::kernel::run_guest_entry_catching_faults(|| {
                // Missing CONTEXT_INTEGER flag -> fail safe.
                let mut rec = make_record(EXCEPTION_BREAKPOINT, 0, guest_rip);
                let mut ctx = make_recovery_context(guest_rip as u64, CONTEXT_CONTROL);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: (&raw mut ctx).cast(),
                };
                assert_eq!(
                    unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) },
                    EXCEPTION_CONTINUE_SEARCH
                );
                assert_eq!(crate::kernel::active_guest_fault_info(), None);
                assert_eq!(ctx.prefix.rax, 0);

                // Misaligned context pointer -> fail safe (guaranteed 8 mod 16).
                #[repr(C, align(16))]
                struct AlignedBuf([u8; std::mem::size_of::<Win64RecoveryContext>() + 16]);
                let mut buf = AlignedBuf([0u8; std::mem::size_of::<Win64RecoveryContext>() + 16]);
                let misaligned = unsafe { buf.0.as_mut_ptr().add(8) };
                assert_ne!((misaligned as usize) & 0xF, 0);
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: misaligned.cast(),
                };
                assert_eq!(
                    unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) },
                    EXCEPTION_CONTINUE_SEARCH
                );
                assert!(!unsafe {
                    crate::kernel::try_recover_unhandled_guest_fault(
                        EXCEPTION_BREAKPOINT,
                        guest_rip,
                        misaligned.cast(),
                    )
                });
                assert_eq!(crate::kernel::active_guest_fault_info(), None);

                // Read-only context page -> fail safe without writing.
                let page_size = 0x1000usize;
                let mem = nyxia_os::default_memory();
                let region = mem.reserve(0x1_0000, 0).unwrap();
                mem.commit(&region, 0, page_size, nyxia_os::MemoryProtection::ReadWrite)
                    .unwrap();
                let ro_ctx = region.base() as *mut Win64RecoveryContext;
                unsafe {
                    *ro_ctx = make_recovery_context(
                        guest_rip as u64,
                        CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT,
                    );
                }
                mem.protect(&region, 0, page_size, nyxia_os::MemoryProtection::ReadOnly)
                    .unwrap();
                let mut ptrs = ExceptionPointers {
                    exception_record: &raw mut rec,
                    context_record: ro_ctx.cast(),
                };
                assert_eq!(
                    unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) },
                    EXCEPTION_CONTINUE_SEARCH
                );
                assert_eq!(crate::kernel::active_guest_fault_info(), None);
                mem.free(region).unwrap();

                // Default (unarmed) behavior unchanged.
                0
            });
            assert_eq!(outcome, crate::kernel::GuestEntryOutcome::Exited(0));
            assert!(!is_writable_argument_range(0, 16));
        }

        #[test]
        fn write_guest_exit_context_copies_nonvolatile_xmm_when_fp_flag_set() {
            let mut ctx = make_recovery_context(0x1234, CONTEXT_CONTROL | CONTEXT_INTEGER);
            let mut xmm = [[0u8; 16]; 10];
            for (i, slot) in xmm.iter_mut().enumerate() {
                slot[0] = (0xA0 + i) as u8;
                slot[15] = (0x50 + i) as u8;
            }
            let wrote = unsafe {
                write_guest_exit_context(
                    (&raw mut ctx).cast(),
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    0x7000,
                    0x8000,
                    0x1F80,
                    xmm,
                )
            };
            assert!(wrote);
            assert_eq!(ctx.prefix.rax, 1);
            assert_eq!(ctx.prefix.rbx, 1);
            assert_eq!(ctx.prefix.rbp, 2);
            assert_eq!(ctx.prefix.rdi, 3);
            assert_eq!(ctx.prefix.rsi, 4);
            assert_eq!(ctx.prefix.r12, 5);
            assert_eq!(ctx.prefix.r13, 6);
            assert_eq!(ctx.prefix.r14, 7);
            assert_eq!(ctx.prefix.r15, 8);
            assert_eq!(ctx.prefix.rsp, 0x7000);
            assert_eq!(ctx.prefix.rip, 0x8000);
            assert_eq!(ctx.prefix.mx_csr, 0x1F80);
            // Without CONTEXT_FLOATING_POINT, FltSave/Xmm6..15 remain untouched.
            assert_eq!(ctx.flt_mx_csr, 0);
            assert_eq!(ctx.xmm6_to_15, [[0u8; 16]; 10]);

            // With CONTEXT_FLOATING_POINT, FltSave.MxCsr and Xmm6..15 are written.
            ctx.prefix.context_flags = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;
            let wrote = unsafe {
                write_guest_exit_context(
                    (&raw mut ctx).cast(),
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    0x7000,
                    0x8000,
                    0x1F80,
                    xmm,
                )
            };
            assert!(wrote);
            assert_eq!(ctx.flt_mx_csr, 0x1F80);
            assert_eq!(ctx.xmm6_to_15, xmm);
        }

        fn build_minimal_pe64(is_dll: bool, image_base: u64, code: &[u8]) -> Vec<u8> {
            assert!(code.len() <= 0x200);
            let mut pe = vec![0u8; 0x400];
            pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
            pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
            pe[0x80..0x84].copy_from_slice(b"PE\0\0");
            pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
            pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
            pe[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes());
            let chars: u16 = if is_dll { 0x2022 } else { 0x0022 };
            pe[0x96..0x98].copy_from_slice(&chars.to_le_bytes());
            let opt = 0x98;
            pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
            pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
            pe[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes());
            pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
            pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
            pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
            pe[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes());
            pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
            pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
            pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
            let sec = 0x188;
            pe[sec..sec + 8].copy_from_slice(b".text\0\0\0");
            pe[sec + 8..sec + 12].copy_from_slice(&0x0200u32.to_le_bytes());
            pe[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
            pe[sec + 16..sec + 20].copy_from_slice(&0x0200u32.to_le_bytes());
            pe[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes());
            pe[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
            pe[0x200..0x200 + code.len()].copy_from_slice(code);
            pe
        }

        #[test]
        fn live_win64_pe_int3_and_av_recover_and_restore_tls_balance() {
            let _lock = recovery_lock();
            let _dispatch_guard = HostExceptionDispatchGuard::install();
            let dir = std::env::temp_dir()
                .join(format!("nyxia-hle-live-fault-rec-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let int3_pe = build_minimal_pe64(false, 0x0000_0002_1000_0000, &[0xCC, 0xC3]);
            std::fs::write(dir.join("int3.exe"), &int3_pe).unwrap();
            let av_pe = build_minimal_pe64(
                false,
                0x0000_0002_1010_0000,
                &[0x31, 0xC0, 0x8B, 0x00, 0xC3],
            );
            std::fs::write(dir.join("av.exe"), &av_pe).unwrap();

            let vfs = std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).unwrap());
            let ctx = crate::kernel::KernelContext::new(
                vfs,
                nyxia_os::default_memory().into(),
                nyxia_os::default_clock().into(),
            );
            let _kg = crate::kernel::KernelContext::enter(&ctx);
            let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

            let host_tls_before = unsafe { crate::tls::read_gs_tls_pointer() };
            let frame_ptr = crate::tls_bridge::win64::current_thread_swap_frame();
            assert!(!frame_ptr.is_null());
            assert_eq!(unsafe { (*frame_ptr).in_guest }, 0);

            // 1. INT 3 (0xCC)
            let img =
                unsafe { ctx.load_module("int3.exe", Some(crate::loader::LoadOptions::default())) }
                    .unwrap();
            let entry_va = img.entry_point_ptr();
            let outcome = unsafe { img.call_entry_u64_catching_faults(img.base() as u64) }.unwrap();
            assert_eq!(
                outcome,
                crate::kernel::GuestEntryOutcome::Faulted {
                    exception_code: EXCEPTION_BREAKPOINT,
                    rip: entry_va,
                }
            );
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                host_tls_before
            );
            assert_eq!(unsafe { (*frame_ptr).in_guest }, 0);
            ctx.unload_without_detach();
            assert_eq!(ctx.modules().loaded_count(), 0);
            assert_eq!(crate::seh::lookup_module_base_for_pc(entry_va), None);

            // 2. ACCESS_VIOLATION (mov eax, [rax] at entry_va + 2)
            let img =
                unsafe { ctx.load_module("av.exe", Some(crate::loader::LoadOptions::default())) }
                    .unwrap();
            let entry_va = img.entry_point_ptr();
            let outcome = unsafe { img.call_entry_u64_catching_faults(img.base() as u64) }.unwrap();
            assert_eq!(
                outcome,
                crate::kernel::GuestEntryOutcome::Faulted {
                    exception_code: EXCEPTION_ACCESS_VIOLATION,
                    rip: entry_va + 2,
                }
            );
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                host_tls_before
            );
            assert_eq!(unsafe { (*frame_ptr).in_guest }, 0);
            ctx.unload_without_detach();
            assert_eq!(ctx.modules().loaded_count(), 0);
            assert_eq!(crate::seh::lookup_module_base_for_pc(entry_va), None);

            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
