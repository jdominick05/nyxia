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
    assert!(std::mem::offset_of!(Win64ContextPrefix, eflags) == 0x44);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rax) == 0x78);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rsp) == 0x98);
    assert!(std::mem::offset_of!(Win64ContextPrefix, r8) == 0xB8);
    assert!(std::mem::offset_of!(Win64ContextPrefix, r15) == 0xF0);
    assert!(std::mem::offset_of!(Win64ContextPrefix, rip) == 0xF8);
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

type VectoredExceptionHandlerFn = unsafe extern "win64" fn(*mut ExceptionPointers) -> i32;
type UnhandledExceptionFilterFn = unsafe extern "win64" fn(*mut ExceptionPointers) -> i32;

struct ExceptionView {
    code: u32,
    rip: usize,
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
    if record_ptr.is_null() || context_ptr.is_null() {
        return None;
    }
    // SAFETY: Non-null record/context point to documented `EXCEPTION_RECORD` and `CONTEXT`
    // structures; only documented scalar fields are read.
    let code = unsafe { (*record_ptr).exception_code };
    let flags = unsafe { (*record_ptr).exception_flags };
    let number_parameters =
        unsafe { ((*record_ptr).number_parameters as usize).min(EXCEPTION_MAXIMUM_PARAMETERS) };
    let _ = (flags, number_parameters);
    // SAFETY: `context_ptr` points to a Win64 `CONTEXT` (or documented prefix) with `Rip` at
    // published offset `0xF8`.
    let rip = unsafe { (*(context_ptr.cast::<Win64ContextPrefix>())).rip as usize };
    Some(ExceptionView { code, rip })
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
        if entry.handler == 0 {
            continue;
        }
        // SAFETY: Registered guest VEH handlers follow `LONG (*)(PEXCEPTION_POINTERS)`.
        let handler: VectoredExceptionHandlerFn = unsafe { std::mem::transmute(entry.handler) };
        let disposition = {
            let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
            // SAFETY: Handler address came from the guest registry; caller contract applies.
            unsafe { handler(exception_info) }
        };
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
    let Some(state) = crate::kernel::active_unhandled_exception_filter_state() else {
        // SAFETY: No active guest context on this thread; chain the previous host filter.
        return unsafe { call_previous_host_filter_guarded(previous_filter, exception_info) };
    };
    if !state.configured {
        // SAFETY: Guest never replaced the top-level filter; chain the previous host filter.
        return unsafe { call_previous_host_filter_guarded(previous_filter, exception_info) };
    }
    if state.filter == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let Some(_reentrancy) = GuestDispatchGuard::try_enter() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    // SAFETY: Non-zero stored guest filter follows the documented top-level filter ABI.
    let filter: UnhandledExceptionFilterFn = unsafe { std::mem::transmute(state.filter) };
    let disposition = {
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        // SAFETY: Original OS/fabricated `EXCEPTION_POINTERS*` passes through unchanged.
        unsafe { filter(exception_info) }
    };
    match disposition {
        EXCEPTION_CONTINUE_EXECUTION => EXCEPTION_CONTINUE_EXECUTION,
        EXCEPTION_CONTINUE_SEARCH => EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_EXECUTE_HANDLER => EXCEPTION_EXECUTE_HANDLER,
        _ => EXCEPTION_CONTINUE_SEARCH,
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn is_readable_argument_range(addr: usize, len: usize) -> bool {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_WRITECOPY: u32 = 0x08;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    const PAGE_GUARD: u32 = 0x100;
    const READABLE_PROTECT_MASK: u32 = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;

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
        let Some((base_address, region_size, state, protect)) =
            crate::tls::query_memory_region(cursor)
        else {
            return false;
        };
        if state != MEM_COMMIT
            || (protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
            || (protect & READABLE_PROTECT_MASK) == 0
        {
            return false;
        }
        let Some(region_end) = base_address.checked_add(region_size) else {
            return false;
        };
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

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn is_readable_argument_range(_addr: usize, _len: usize) -> bool {
    // Non-Windows targets cannot fault-safely probe arbitrary pointers without an OS query;
    // callers follow the documented argument-pointer contract and the copy is bounded.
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
}
