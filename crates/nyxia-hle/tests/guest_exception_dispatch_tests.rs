//! Cross-platform synthetic tests for documented Windows x64 guest exception dispatch.

use nyxia_hle::nyxia_guest_fn;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;

use nyxia_hle::kernel::abi;
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, EXCEPTION_EXECUTE_HANDLER, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_MAXIMUM_PARAMETERS, EXCEPTION_NONCONTINUABLE,
    EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_SINGLE_STEP, EXCEPTION_STACK_OVERFLOW, ExceptionPointers,
    ExceptionRecord, ExportRegistry, HostExceptionDispatchGuard, KernelContext,
    MAX_LOCK_FREE_MODULE_SPANS, MAX_VEH_HANDLERS, SehRegistrationGuard,
    UnhandledExceptionFilterState, Win64ContextPrefix, active_unhandled_exception_filter_state,
    clear_all_veh_slots, clear_veh_handlers_in_range, dispatch_synthetic_raise_exception,
    dispatch_unhandled_exception_filter, dispatch_vectored_exception, register_kernel_exports,
    register_vectored_exception_handler, unregister_vectored_exception_handler,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn test_lock() -> MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::AtomicU64;
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-dispatch-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_ctx(dir: &Path) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(dir).unwrap());
    KernelContext::new(vfs, default_memory().into(), default_clock().into())
}

const EMPTY_CAPTURED: CapturedRecord = CapturedRecord {
    ptrs_null: true,
    record_null: true,
    context_null: true,
    nested_record_null: true,
    exception_address_null: true,
    code: 0,
    flags: 0,
    number_parameters: 0,
    info: [0; EXCEPTION_MAXIMUM_PARAMETERS],
};

thread_local! {
    static EVENTS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static CAPTURED: RefCell<CapturedRecord> = const { RefCell::new(EMPTY_CAPTURED) };
    static NESTED_RESULT: Cell<i32> = const { Cell::new(i32::MIN) };
    static FILTER_CALLS: Cell<u32> = const { Cell::new(0) };
    static FILTER_LAST_PTRS: Cell<usize> = const { Cell::new(0) };
    static NESTED_FILTER_PREVIOUS: Cell<usize> = const { Cell::new(0) };
    static NESTED_FILTER_RESULT: Cell<i32> = const { Cell::new(i32::MIN) };
    static NESTED_PREVIOUS_FILTER_RESULT: Cell<i32> = const { Cell::new(i32::MIN) };
    static VEH_CALLS: Cell<u32> = const { Cell::new(0) };
    static VEH_LAST_PTRS: Cell<usize> = const { Cell::new(0) };
    static VEH_LAST_NONNULL: Cell<bool> = const { Cell::new(false) };
    static NESTED_VEH_RESULT: Cell<i32> = const { Cell::new(i32::MIN) };
}

fn clear_events() {
    EVENTS.with(|events| events.borrow_mut().clear());
}

fn take_events() -> Vec<u32> {
    EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
}

fn push_event(id: u32) {
    EVENTS.with(|events| events.borrow_mut().push(id));
}

#[derive(Clone, Copy)]
struct CapturedRecord {
    ptrs_null: bool,
    record_null: bool,
    context_null: bool,
    nested_record_null: bool,
    exception_address_null: bool,
    code: u32,
    flags: u32,
    number_parameters: u32,
    info: [usize; EXCEPTION_MAXIMUM_PARAMETERS],
}

impl Default for CapturedRecord {
    fn default() -> Self {
        EMPTY_CAPTURED
    }
}

impl CapturedRecord {
    fn reset() {
        CAPTURED.with(|captured| *captured.borrow_mut() = EMPTY_CAPTURED);
    }

    fn get() -> Self {
        CAPTURED.with(|captured| *captured.borrow())
    }
}

struct RemoveGuard(Vec<usize>);

impl RemoveGuard {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn add(&mut self, handle: usize) -> usize {
        if handle != 0 {
            self.0.push(handle);
        }
        handle
    }

    fn forget(&mut self, handle: usize) {
        self.0.retain(|&h| h != handle);
    }
}

impl Drop for RemoveGuard {
    fn drop(&mut self) {
        for &handle in &self.0 {
            unregister_vectored_exception_handler(handle);
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn record_1(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(1);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn record_2(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(2);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn record_3(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(3);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn record_4(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(4);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn record_continue_execution(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(10);
    EXCEPTION_CONTINUE_EXECUTION
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn record_execute_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(11);
    EXCEPTION_EXECUTE_HANDLER
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn record_unknown_disposition(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(12);
    42
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn capture_and_continue(ptrs: *mut ExceptionPointers) -> i32 {
    let mut captured = CapturedRecord {
        ptrs_null: true,
        record_null: true,
        context_null: true,
        nested_record_null: true,
        exception_address_null: true,
        code: 0,
        flags: 0,
        number_parameters: 0,
        info: [0; EXCEPTION_MAXIMUM_PARAMETERS],
    };
    if !ptrs.is_null() {
        // SAFETY: Synthetic tests pass a valid stack EXCEPTION_POINTERS pointer.
        let pointers = unsafe { &*ptrs };
        captured.ptrs_null = false;
        captured.context_null = pointers.context_record.is_null();
        if !pointers.exception_record.is_null() {
            // SAFETY: Synthetic tests pass a valid stack EXCEPTION_RECORD pointer.
            let record = unsafe { &*pointers.exception_record };
            captured.record_null = false;
            captured.code = record.exception_code;
            captured.flags = record.exception_flags;
            captured.number_parameters = record.number_parameters;
            captured.nested_record_null = record.exception_record.is_null();
            captured.exception_address_null = record.exception_address.is_null();
            captured.info = record.exception_information;
        }
    }
    CAPTURED.with(|cell| *cell.borrow_mut() = captured);
    push_event(5);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn nested_veh_handler(ptrs: *mut ExceptionPointers) -> i32 {
    push_event(20);
    let _ = ptrs;
    // SAFETY: Synthetic nested dispatch uses null arguments.
    let nested = unsafe { dispatch_synthetic_raise_exception(0xE000_0164, 0, 0, std::ptr::null()) };
    NESTED_RESULT.with(|cell| cell.set(nested));
    EXCEPTION_CONTINUE_SEARCH
}
}

static SELF_MUTATE_HANDLE: AtomicUsize = AtomicUsize::new(0);
static LATE_REGISTER_HANDLE: AtomicUsize = AtomicUsize::new(0);
static SELF_MUTATE_REMOVED_OK: AtomicBool = AtomicBool::new(false);

nyxia_guest_fn! {
unsafe extern "win64" fn self_mutating_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    push_event(30);
    let late = register_vectored_exception_handler(false, record_4 as *const () as usize);
    LATE_REGISTER_HANDLE.store(late, Ordering::SeqCst);
    let self_handle = SELF_MUTATE_HANDLE.load(Ordering::SeqCst);
    let removed = unregister_vectored_exception_handler(self_handle);
    SELF_MUTATE_REMOVED_OK.store(removed, Ordering::SeqCst);
    push_event(31);
    EXCEPTION_CONTINUE_SEARCH
}
}

static CONCURRENT_BASE_CALLS: AtomicU32 = AtomicU32::new(0);
static CONCURRENT_TRANSIENT_A_CALLS: AtomicU32 = AtomicU32::new(0);
static CONCURRENT_TRANSIENT_B_CALLS: AtomicU32 = AtomicU32::new(0);
static CONCURRENT_REGISTER_FAILURES: AtomicU32 = AtomicU32::new(0);

nyxia_guest_fn! {
unsafe extern "win64" fn concurrent_base_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    CONCURRENT_BASE_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn concurrent_transient_a_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    CONCURRENT_TRANSIENT_A_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn concurrent_transient_b_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    CONCURRENT_TRANSIENT_B_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn capacity_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    CONCURRENT_BASE_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn veh_record_1(ptrs: *mut ExceptionPointers) -> i32 {
    VEH_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    VEH_LAST_PTRS.with(|cell| cell.set(ptrs as usize));
    let nonnull = if ptrs.is_null() {
        false
    } else {
        // SAFETY: Synthetic tests pass a valid stack/fabricated pointer.
        let pointers = unsafe { &*ptrs };
        !pointers.exception_record.is_null() && !pointers.context_record.is_null()
    };
    VEH_LAST_NONNULL.with(|cell| cell.set(nonnull));
    push_event(1);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn veh_nested_handler(ptrs: *mut ExceptionPointers) -> i32 {
    VEH_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    // SAFETY: Reentrant dispatch with the same fabricated OS pointers.
    let nested = unsafe { dispatch_vectored_exception(ptrs) };
    NESTED_VEH_RESULT.with(|cell| cell.set(nested));
    push_event(99);
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn filter_search(ptrs: *mut ExceptionPointers) -> i32 {
    FILTER_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    FILTER_LAST_PTRS.with(|cell| cell.set(ptrs as usize));
    EXCEPTION_CONTINUE_SEARCH
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn filter_continue_execution(ptrs: *mut ExceptionPointers) -> i32 {
    FILTER_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    FILTER_LAST_PTRS.with(|cell| cell.set(ptrs as usize));
    EXCEPTION_CONTINUE_EXECUTION
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn filter_execute_handler(ptrs: *mut ExceptionPointers) -> i32 {
    FILTER_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    FILTER_LAST_PTRS.with(|cell| cell.set(ptrs as usize));
    EXCEPTION_EXECUTE_HANDLER
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn filter_unknown(ptrs: *mut ExceptionPointers) -> i32 {
    FILTER_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    FILTER_LAST_PTRS.with(|cell| cell.set(ptrs as usize));
    42
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn filter_edit_context(ptrs: *mut ExceptionPointers) -> i32 {
    FILTER_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    FILTER_LAST_PTRS.with(|cell| cell.set(ptrs as usize));
    if !ptrs.is_null() {
        // SAFETY: Fabricated exception pointers provide a valid mutable context prefix.
        let context_ptr = unsafe { (*ptrs).context_record };
        if !context_ptr.is_null() {
            // SAFETY: Test fabricates a Win64ContextPrefix at context_record.
            let context = unsafe { &mut *context_ptr.cast::<Win64ContextPrefix>() };
            context.rax = 0x1640_CAFE;
            context.rip = 0x1640_BEEF;
        }
    }
    EXCEPTION_CONTINUE_EXECUTION
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn filter_nested(ptrs: *mut ExceptionPointers) -> i32 {
    FILTER_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    let previous = NESTED_FILTER_PREVIOUS.with(Cell::get);
    // SAFETY: Reentrant call with the same fabricated pointer.
    let nested = unsafe { dispatch_unhandled_exception_filter(ptrs, previous) };
    NESTED_FILTER_RESULT.with(|cell| cell.set(nested));
    EXCEPTION_CONTINUE_SEARCH
}
}

static PREVIOUS_CALLS: AtomicU32 = AtomicU32::new(0);
static CROSS_THREAD_GUEST_CALLS: AtomicU32 = AtomicU32::new(0);

nyxia_guest_fn! {
unsafe extern "win64" fn previous_filter_execute_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    PREVIOUS_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_EXECUTE_HANDLER
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn previous_filter_continue_execution(_ptrs: *mut ExceptionPointers) -> i32 {
    PREVIOUS_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_CONTINUE_EXECUTION
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn previous_filter_reentrant(ptrs: *mut ExceptionPointers) -> i32 {
    PREVIOUS_CALLS.fetch_add(1, Ordering::AcqRel);
    // Re-enter the top-level dispatch from inside the previous host filter with itself as
    // the previous filter; the reentrancy guard must skip recursive invocation.
    let nested = unsafe {
        dispatch_unhandled_exception_filter(ptrs, previous_filter_reentrant as *const () as usize)
    };
    NESTED_PREVIOUS_FILTER_RESULT.with(|cell| cell.set(nested));
    EXCEPTION_EXECUTE_HANDLER
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cross_thread_filter(_ptrs: *mut ExceptionPointers) -> i32 {
    CROSS_THREAD_GUEST_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_CONTINUE_EXECUTION
}
}

static SPAN_CALLS: AtomicU32 = AtomicU32::new(0);

nyxia_guest_fn! {
unsafe extern "win64" fn span_handler(_ptrs: *mut ExceptionPointers) -> i32 {
    SPAN_CALLS.fetch_add(1, Ordering::AcqRel);
    EXCEPTION_CONTINUE_SEARCH
}
}

fn register_handler_spans(addrs: &[usize]) -> Vec<SehRegistrationGuard> {
    addrs
        .iter()
        .map(|&addr| nyxia_hle::seh::register_module_span(addr, 0x100))
        .collect()
}

fn new_record(code: u32, rip: usize) -> ExceptionRecord {
    ExceptionRecord {
        exception_code: code,
        exception_flags: 0,
        exception_record: std::ptr::null_mut(),
        exception_address: rip as *mut c_void,
        number_parameters: 0,
        unused_alignment: 0,
        exception_information: [0; EXCEPTION_MAXIMUM_PARAMETERS],
    }
}

fn new_context(rip: usize) -> Win64ContextPrefix {
    let mut context = Win64ContextPrefix::default();
    context.rip = rip as u64;
    context
}

unsafe fn synthetic_with_handler(
    code: u32,
    flags: u32,
    args: *const usize,
    argc: u32,
) -> (i32, Vec<u32>) {
    clear_events();
    // SAFETY: Synthetic test helper with bounded/valid arguments per test.
    let result = unsafe { dispatch_synthetic_raise_exception(code, flags, argc, args) };
    (result, take_events())
}

#[test]
fn abi_layout_and_disposition_constants() {
    assert_eq!(EXCEPTION_CONTINUE_SEARCH, 0);
    assert_eq!(EXCEPTION_CONTINUE_EXECUTION, -1);
    assert_eq!(EXCEPTION_EXECUTE_HANDLER, 1);
    assert_eq!(EXCEPTION_MAXIMUM_PARAMETERS, 15);
    assert_eq!(EXCEPTION_NONCONTINUABLE, 0x0000_0001);
    assert_eq!(EXCEPTION_ACCESS_VIOLATION, 0xC000_0005);
    assert_eq!(EXCEPTION_ILLEGAL_INSTRUCTION, 0xC000_001D);
    assert_eq!(EXCEPTION_INT_DIVIDE_BY_ZERO, 0xC000_0094);
    assert_eq!(EXCEPTION_PRIV_INSTRUCTION, 0xC000_0096);
    assert_eq!(EXCEPTION_STACK_OVERFLOW, 0xC000_00FD);
    assert_eq!(EXCEPTION_BREAKPOINT, 0x8000_0003);
    assert_eq!(EXCEPTION_SINGLE_STEP, 0x8000_0004);

    assert_eq!(std::mem::size_of::<ExceptionRecord>(), 0x98);
    assert_eq!(std::mem::offset_of!(ExceptionRecord, exception_code), 0x00);
    assert_eq!(std::mem::offset_of!(ExceptionRecord, exception_flags), 0x04);
    assert_eq!(
        std::mem::offset_of!(ExceptionRecord, exception_record),
        0x08
    );
    assert_eq!(
        std::mem::offset_of!(ExceptionRecord, exception_address),
        0x10
    );
    assert_eq!(
        std::mem::offset_of!(ExceptionRecord, number_parameters),
        0x18
    );
    assert_eq!(
        std::mem::offset_of!(ExceptionRecord, exception_information),
        0x20
    );
    assert_eq!(std::mem::size_of::<ExceptionPointers>(), 0x10);
    assert_eq!(
        std::mem::offset_of!(ExceptionPointers, exception_record),
        0x00
    );
    assert_eq!(
        std::mem::offset_of!(ExceptionPointers, context_record),
        0x08
    );
    assert_eq!(std::mem::size_of::<Win64ContextPrefix>(), 0x100);
    assert_eq!(std::mem::align_of::<Win64ContextPrefix>(), 16);
    assert_eq!(
        std::mem::offset_of!(Win64ContextPrefix, context_flags),
        0x30
    );
    assert_eq!(std::mem::offset_of!(Win64ContextPrefix, eflags), 0x44);
    assert_eq!(std::mem::offset_of!(Win64ContextPrefix, rax), 0x78);
    assert_eq!(std::mem::offset_of!(Win64ContextPrefix, rsp), 0x98);
    assert_eq!(std::mem::offset_of!(Win64ContextPrefix, r8), 0xB8);
    assert_eq!(std::mem::offset_of!(Win64ContextPrefix, r15), 0xF0);
    assert_eq!(std::mem::offset_of!(Win64ContextPrefix, rip), 0xF8);
}

#[test]
fn veh_registry_ordering_removal_and_capacity() {
    let _lock = test_lock();
    clear_events();
    let _handler_spans = register_handler_spans(&[
        record_1 as *const () as usize,
        record_2 as *const () as usize,
        record_3 as *const () as usize,
        record_4 as *const () as usize,
        capacity_handler as *const () as usize,
    ]);
    let mut handles = RemoveGuard::new();

    let handle_a = handles.add(register_vectored_exception_handler(
        true,
        record_1 as *const () as usize,
    ));
    let handle_b = handles.add(register_vectored_exception_handler(
        false,
        record_2 as *const () as usize,
    ));
    let handle_c = handles.add(register_vectored_exception_handler(
        true,
        record_3 as *const () as usize,
    ));
    let handle_d = handles.add(register_vectored_exception_handler(
        false,
        record_4 as *const () as usize,
    ));
    assert_ne!(handle_a, 0);
    assert_ne!(handle_b, 0);
    assert_ne!(handle_c, 0);
    assert_ne!(handle_d, 0);
    assert_ne!(handle_a, handle_b);
    assert_ne!(handle_a, handle_c);
    assert_ne!(handle_b, handle_d);
    assert_eq!(
        register_vectored_exception_handler(true, 0),
        0,
        "zero handler must be rejected"
    );

    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(
        events,
        vec![3, 1, 2, 4],
        "First handlers newest-first, then non-First oldest-first"
    );

    assert!(unregister_vectored_exception_handler(handle_c));
    handles.forget(handle_c);
    assert!(!unregister_vectored_exception_handler(handle_c));
    assert!(!unregister_vectored_exception_handler(0));
    assert!(!unregister_vectored_exception_handler(0xDEAD_BEEF));

    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(events, vec![1, 2, 4]);

    let handle_e = handles.add(register_vectored_exception_handler(
        false,
        record_3 as *const () as usize,
    ));
    assert_ne!(handle_e, 0);
    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(events, vec![1, 2, 4, 3]);

    for handle in [handle_a, handle_b, handle_d, handle_e] {
        assert!(unregister_vectored_exception_handler(handle));
        handles.forget(handle);
    }

    // Fill the fixed table to capacity.
    CONCURRENT_BASE_CALLS.store(0, Ordering::SeqCst);
    for _ in 0..MAX_VEH_HANDLERS {
        let handle = handles.add(register_vectored_exception_handler(
            false,
            capacity_handler as *const () as usize,
        ));
        assert_ne!(handle, 0, "capacity slot should register");
    }
    assert_eq!(
        register_vectored_exception_handler(false, capacity_handler as *const () as usize),
        0,
        "full table must return NULL handle without corrupting entries"
    );
    clear_events();
    let result = unsafe { dispatch_synthetic_raise_exception(0xE000_0164, 0, 0, std::ptr::null()) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(
        CONCURRENT_BASE_CALLS.load(Ordering::SeqCst),
        MAX_VEH_HANDLERS as u32
    );

    let freed = handles.0.pop().unwrap();
    assert!(unregister_vectored_exception_handler(freed));
    let replacement = handles.add(register_vectored_exception_handler(
        false,
        capacity_handler as *const () as usize,
    ));
    assert_ne!(replacement, 0, "freed slot should allow registration");
    clear_events();
    let result = unsafe { dispatch_synthetic_raise_exception(0xE000_0164, 0, 0, std::ptr::null()) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(
        CONCURRENT_BASE_CALLS.load(Ordering::SeqCst),
        (MAX_VEH_HANDLERS * 2) as u32
    );
}

#[test]
fn veh_registry_concurrent_snapshot_and_self_mutation() {
    let _lock = test_lock();
    clear_events();
    let _handler_spans = register_handler_spans(&[
        record_1 as *const () as usize,
        record_4 as *const () as usize,
        self_mutating_handler as *const () as usize,
        concurrent_base_handler as *const () as usize,
        concurrent_transient_a_handler as *const () as usize,
        concurrent_transient_b_handler as *const () as usize,
    ]);

    // Snapshot semantics: a handler can register/remove handlers without deadlock; newly
    // registered handlers do not appear until the next dispatch and removal is one-shot.
    let mut handles = RemoveGuard::new();
    let handle_one = handles.add(register_vectored_exception_handler(
        false,
        record_1 as *const () as usize,
    ));
    let handle_self = handles.add(register_vectored_exception_handler(
        false,
        self_mutating_handler as *const () as usize,
    ));
    SELF_MUTATE_HANDLE.store(handle_self, Ordering::SeqCst);
    LATE_REGISTER_HANDLE.store(0, Ordering::SeqCst);
    SELF_MUTATE_REMOVED_OK.store(false, Ordering::SeqCst);

    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(events, vec![1, 30, 31]);
    assert!(SELF_MUTATE_REMOVED_OK.load(Ordering::SeqCst));
    let late = LATE_REGISTER_HANDLE.load(Ordering::SeqCst);
    assert_ne!(late, 0);
    handles.add(late);
    assert!(!unregister_vectored_exception_handler(handle_self));
    handles.forget(handle_self);

    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(events, vec![1, 4]);
    assert!(unregister_vectored_exception_handler(handle_one));
    handles.forget(handle_one);
    assert!(unregister_vectored_exception_handler(late));
    handles.forget(late);

    // Concurrent register/remove churn during dispatch never invokes a zero/torn handler.
    CONCURRENT_BASE_CALLS.store(0, Ordering::SeqCst);
    CONCURRENT_TRANSIENT_A_CALLS.store(0, Ordering::SeqCst);
    CONCURRENT_TRANSIENT_B_CALLS.store(0, Ordering::SeqCst);
    CONCURRENT_REGISTER_FAILURES.store(0, Ordering::SeqCst);
    let base_handle =
        register_vectored_exception_handler(false, concurrent_base_handler as *const () as usize);
    assert_ne!(base_handle, 0);
    clear_events();

    let writer_a = thread::spawn(|| {
        for _ in 0..250 {
            let handle = register_vectored_exception_handler(
                false,
                concurrent_transient_a_handler as *const () as usize,
            );
            if handle == 0 {
                CONCURRENT_REGISTER_FAILURES.fetch_add(1, Ordering::AcqRel);
            } else {
                assert!(unregister_vectored_exception_handler(handle));
            }
        }
    });
    let writer_b = thread::spawn(|| {
        for _ in 0..250 {
            let handle = register_vectored_exception_handler(
                true,
                concurrent_transient_b_handler as *const () as usize,
            );
            if handle == 0 {
                CONCURRENT_REGISTER_FAILURES.fetch_add(1, Ordering::AcqRel);
            } else {
                assert!(unregister_vectored_exception_handler(handle));
            }
        }
    });
    for _ in 0..400 {
        let result =
            unsafe { dispatch_synthetic_raise_exception(0xE000_0164, 0, 0, std::ptr::null()) };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    }
    writer_a.join().expect("writer A join");
    writer_b.join().expect("writer B join");
    assert_eq!(CONCURRENT_REGISTER_FAILURES.load(Ordering::SeqCst), 0);
    assert_eq!(CONCURRENT_BASE_CALLS.load(Ordering::SeqCst), 400);
    assert!(unregister_vectored_exception_handler(base_handle));

    clear_events();
    let result = unsafe { dispatch_synthetic_raise_exception(0xE000_0164, 0, 0, std::ptr::null()) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(CONCURRENT_BASE_CALLS.load(Ordering::SeqCst), 400);
}

#[test]
#[allow(unused_assignments)]
fn synthetic_raise_exception_args_dispositions_and_reentrancy() {
    let _lock = test_lock();
    let _handler_spans = register_handler_spans(&[
        capture_and_continue as *const () as usize,
        record_1 as *const () as usize,
        record_2 as *const () as usize,
        record_3 as *const () as usize,
        record_continue_execution as *const () as usize,
        record_execute_handler as *const () as usize,
        record_unknown_disposition as *const () as usize,
        nested_veh_handler as *const () as usize,
    ]);
    let mut handles = RemoveGuard::new();
    CapturedRecord::reset();
    clear_events();

    let capture = handles.add(register_vectored_exception_handler(
        false,
        capture_and_continue as *const () as usize,
    ));
    assert_ne!(capture, 0);

    let args = [0x1111_2222_3333_4444usize, 0x5555_6666_7777_8888usize];
    let (result, events) = unsafe {
        synthetic_with_handler(
            0xE000_0164,
            EXCEPTION_NONCONTINUABLE,
            args.as_ptr(),
            args.len() as u32,
        )
    };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(events, vec![5]);
    let captured = CapturedRecord::get();
    assert!(!captured.ptrs_null);
    assert!(!captured.record_null);
    assert!(
        captured.context_null,
        "synthetic RaiseException has null context"
    );
    assert!(captured.nested_record_null);
    assert!(
        captured.exception_address_null,
        "synthetic RaiseException has zero exception address"
    );
    assert_eq!(captured.code, 0xE000_0164);
    assert_eq!(captured.flags, EXCEPTION_NONCONTINUABLE);
    assert_eq!(captured.number_parameters, 2);
    assert_eq!(captured.info[0], args[0]);
    assert_eq!(captured.info[1], args[1]);
    assert_eq!(captured.info[2], 0);

    // Null argument pointer ignores the argument count.
    CapturedRecord::reset();
    let (_, _) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 5) };
    let captured = CapturedRecord::get();
    assert_eq!(captured.number_parameters, 0);

    // Parameter count clamps to EXCEPTION_MAXIMUM_PARAMETERS.
    let mut many = [0usize; 20];
    for (index, slot) in many.iter_mut().enumerate() {
        *slot = 0x1000 + index;
    }
    CapturedRecord::reset();
    let (_, _) = unsafe { synthetic_with_handler(0xE000_0164, 0, many.as_ptr(), 20) };
    let captured = CapturedRecord::get();
    assert_eq!(
        captured.number_parameters,
        EXCEPTION_MAXIMUM_PARAMETERS as u32
    );
    for index in 0..EXCEPTION_MAXIMUM_PARAMETERS {
        assert_eq!(captured.info[index], 0x1000 + index);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        CapturedRecord::reset();
        let invalid = 0x1usize as *const usize;
        let _ = unsafe { synthetic_with_handler(0xE000_0164, 0, invalid, 2) };
        let captured = CapturedRecord::get();
        assert_eq!(
            captured.number_parameters, 0,
            "unreadable argument pointer must fail safe to zero parameters"
        );
    }

    assert!(unregister_vectored_exception_handler(capture));
    handles.forget(capture);

    // CONTINUE_SEARCH continues; EXCEPTION_CONTINUE_EXECUTION stops the chain.
    let search_1 = handles.add(register_vectored_exception_handler(
        false,
        record_1 as *const () as usize,
    ));
    let search_2 = handles.add(register_vectored_exception_handler(
        false,
        record_2 as *const () as usize,
    ));
    let stop = handles.add(register_vectored_exception_handler(
        false,
        record_continue_execution as *const () as usize,
    ));
    let trailing = handles.add(register_vectored_exception_handler(
        false,
        record_3 as *const () as usize,
    ));
    assert_ne!(search_1, 0);
    assert_ne!(search_2, 0);
    assert_ne!(stop, 0);
    assert_ne!(trailing, 0);
    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_EXECUTION);
    assert_eq!(events, vec![1, 2, 10]);

    for handle in [search_1, search_2, stop, trailing] {
        assert!(unregister_vectored_exception_handler(handle));
        handles.forget(handle);
    }

    // EXCEPTION_EXECUTE_HANDLER and unknown dispositions are treated as continue search.
    let execute_one = handles.add(register_vectored_exception_handler(
        false,
        record_execute_handler as *const () as usize,
    ));
    let unknown = handles.add(register_vectored_exception_handler(
        false,
        record_unknown_disposition as *const () as usize,
    ));
    let search = handles.add(register_vectored_exception_handler(
        false,
        record_1 as *const () as usize,
    ));
    assert_ne!(execute_one, 0);
    assert_ne!(unknown, 0);
    assert_ne!(search, 0);
    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(events, vec![11, 12, 1]);

    for handle in [execute_one, unknown, search] {
        assert!(unregister_vectored_exception_handler(handle));
        handles.forget(handle);
    }

    // Reentrant synthetic RaiseException inside a handler skips nested dispatch fail-safe.
    let nested = handles.add(register_vectored_exception_handler(
        false,
        nested_veh_handler as *const () as usize,
    ));
    assert_ne!(nested, 0);
    NESTED_RESULT.with(|cell| cell.set(i32::MIN));
    let (result, events) = unsafe { synthetic_with_handler(0xE000_0164, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(events, vec![20]);
    assert_eq!(NESTED_RESULT.with(Cell::get), EXCEPTION_CONTINUE_SEARCH);
    assert!(unregister_vectored_exception_handler(nested));
    handles.forget(nested);
}

#[test]
#[allow(unused_assignments)]
fn vectored_dispatch_gating_mapping_and_reentrancy() {
    let _lock = test_lock();
    let _handler_spans = register_handler_spans(&[
        veh_record_1 as *const () as usize,
        record_2 as *const () as usize,
        record_3 as *const () as usize,
        record_continue_execution as *const () as usize,
        record_execute_handler as *const () as usize,
        record_unknown_disposition as *const () as usize,
        veh_nested_handler as *const () as usize,
    ]);
    let span_base = 0x2_1000_0000usize;
    let span_size = 0x1000usize;
    let span = nyxia_hle::seh::register_module_span(span_base, span_size);
    let guest_rip = span_base + 0x40;
    let host_rip = 0x2_2000_0000usize;

    let mut record = new_record(EXCEPTION_BREAKPOINT, guest_rip);
    let mut context = new_context(guest_rip);
    let mut ptrs = ExceptionPointers {
        exception_record: &raw mut record,
        context_record: &raw mut context as *mut c_void,
    };

    let mut handles = RemoveGuard::new();
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert!(
        take_events().is_empty(),
        "empty registry must return search without calls"
    );

    // Host/unknown RIP never dispatches guest handlers.
    context.rip = host_rip as u64;
    record.exception_address = host_rip as *mut c_void;
    let handle = handles.add(register_vectored_exception_handler(
        false,
        veh_record_1 as *const () as usize,
    ));
    assert_ne!(handle, 0);
    VEH_CALLS.with(|cell| cell.set(0));
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(VEH_CALLS.with(Cell::get), 0);
    assert!(take_events().is_empty());

    // Guest RIP dispatches with identical pointers and non-null record/context.
    context.rip = guest_rip as u64;
    record.exception_address = guest_rip as *mut c_void;
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(VEH_CALLS.with(Cell::get), 1);
    assert_eq!(
        VEH_LAST_PTRS.with(Cell::get),
        (&raw mut ptrs) as usize,
        "handler must receive the original EXCEPTION_POINTERS pointer"
    );
    assert!(VEH_LAST_NONNULL.with(Cell::get));
    assert_eq!(take_events(), vec![1]);

    // Null/invalid pointers and stack overflow fail safe without handler calls.
    let null_result = unsafe { dispatch_vectored_exception(std::ptr::null_mut()) };
    assert_eq!(null_result, EXCEPTION_CONTINUE_SEARCH);
    let mut null_record_ptrs = ExceptionPointers {
        exception_record: std::ptr::null_mut(),
        context_record: &raw mut context as *mut c_void,
    };
    assert_eq!(
        unsafe { dispatch_vectored_exception(&raw mut null_record_ptrs) },
        EXCEPTION_CONTINUE_SEARCH
    );
    let mut null_context_ptrs = ExceptionPointers {
        exception_record: &raw mut record,
        context_record: std::ptr::null_mut(),
    };
    assert_eq!(
        unsafe { dispatch_vectored_exception(&raw mut null_context_ptrs) },
        EXCEPTION_CONTINUE_SEARCH
    );
    record.exception_code = EXCEPTION_STACK_OVERFLOW;
    assert_eq!(
        unsafe { dispatch_vectored_exception(&raw mut ptrs) },
        EXCEPTION_CONTINUE_SEARCH
    );
    assert_eq!(VEH_CALLS.with(Cell::get), 1);
    assert_eq!(take_events(), Vec::<u32>::new());

    // Multiple handlers search to next; -1 stops; 1/unknown continue.
    record.exception_code = EXCEPTION_BREAKPOINT;
    let search_2 = handles.add(register_vectored_exception_handler(
        false,
        record_2 as *const () as usize,
    ));
    let stop = handles.add(register_vectored_exception_handler(
        false,
        record_continue_execution as *const () as usize,
    ));
    let trailing = handles.add(register_vectored_exception_handler(
        false,
        record_3 as *const () as usize,
    ));
    assert_ne!(search_2, 0);
    assert_ne!(stop, 0);
    assert_ne!(trailing, 0);
    clear_events();
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_EXECUTION);
    assert_eq!(take_events(), vec![1, 2, 10]);
    assert!(unregister_vectored_exception_handler(stop));
    handles.forget(stop);
    assert!(unregister_vectored_exception_handler(trailing));
    handles.forget(trailing);

    let execute_one = handles.add(register_vectored_exception_handler(
        false,
        record_execute_handler as *const () as usize,
    ));
    let unknown = handles.add(register_vectored_exception_handler(
        false,
        record_unknown_disposition as *const () as usize,
    ));
    assert_ne!(execute_one, 0);
    assert_ne!(unknown, 0);
    clear_events();
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(take_events(), vec![1, 2, 11, 12]);

    for handle in [handle, search_2, execute_one, unknown] {
        assert!(unregister_vectored_exception_handler(handle));
        handles.forget(handle);
    }

    // Reentrant dispatch from inside a handler skips nested guest handler invocation.
    let nested = handles.add(register_vectored_exception_handler(
        false,
        veh_nested_handler as *const () as usize,
    ));
    assert_ne!(nested, 0);
    VEH_CALLS.with(|cell| cell.set(0));
    NESTED_VEH_RESULT.with(|cell| cell.set(i32::MIN));
    clear_events();
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(VEH_CALLS.with(Cell::get), 1);
    assert_eq!(NESTED_VEH_RESULT.with(Cell::get), EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(take_events(), vec![99]);
    assert!(unregister_vectored_exception_handler(nested));
    handles.forget(nested);
    drop(span);
}

#[test]
#[allow(unused_assignments)]
fn filter_state_and_unhandled_filter_dispatch_mapping() {
    let _lock = test_lock();
    let tmp = TempDir::new("filter");
    let ctx = make_ctx(tmp.path());
    let span_base = 0x2_1800_0000usize;
    let span = nyxia_hle::seh::register_module_span(span_base, 0x1000);
    let guest_rip = span_base + 0x80;
    let host_rip = 0x2_2800_0000usize;

    let mut record = new_record(EXCEPTION_BREAKPOINT, guest_rip);
    let mut context = new_context(guest_rip);
    let mut ptrs = ExceptionPointers {
        exception_record: &raw mut record,
        context_record: &raw mut context as *mut c_void,
    };

    FILTER_CALLS.with(|cell| cell.set(0));
    FILTER_LAST_PTRS.with(|cell| cell.set(0));
    PREVIOUS_CALLS.store(0, Ordering::SeqCst);
    CROSS_THREAD_GUEST_CALLS.store(0, Ordering::SeqCst);

    assert_eq!(active_unhandled_exception_filter_state(), None);
    // No active context: guest RIP chains previous host filter (or default search).
    let result = unsafe {
        dispatch_unhandled_exception_filter(
            &raw mut ptrs,
            previous_filter_execute_handler as *const () as usize,
        )
    };
    assert_eq!(result, EXCEPTION_EXECUTE_HANDLER);
    assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(
        unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) },
        EXCEPTION_CONTINUE_SEARCH
    );
    assert_eq!(FILTER_CALLS.with(Cell::get), 0);

    {
        let _kernel_guard = KernelContext::enter(&ctx);
        assert_eq!(
            active_unhandled_exception_filter_state(),
            Some(UnhandledExceptionFilterState {
                filter: 0,
                configured: false,
            })
        );

        // Unconfigured active context chains previous host filter.
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_continue_execution as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);

        // Set returns previous and marks configured.
        assert_eq!(abi::win64_set_unhandled_exception_filter(0x1111), 0);
        assert_eq!(
            active_unhandled_exception_filter_state(),
            Some(UnhandledExceptionFilterState {
                filter: 0x1111,
                configured: true,
            })
        );
        assert_eq!(abi::win64_set_unhandled_exception_filter(0), 0x1111);
        assert_eq!(
            active_unhandled_exception_filter_state(),
            Some(UnhandledExceptionFilterState {
                filter: 0,
                configured: true,
            })
        );

        // Configured cleared filter: no guest filter and no previous filter chain call.
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        FILTER_CALLS.with(|cell| cell.set(0));
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_execute_handler as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);

        // Documented filter dispositions and pointer identity.
        for (handler, expected) in [
            (
                filter_continue_execution as *const () as usize,
                EXCEPTION_CONTINUE_EXECUTION,
            ),
            (
                filter_search as *const () as usize,
                EXCEPTION_CONTINUE_SEARCH,
            ),
            (
                filter_execute_handler as *const () as usize,
                EXCEPTION_EXECUTE_HANDLER,
            ),
            (
                filter_unknown as *const () as usize,
                EXCEPTION_CONTINUE_SEARCH,
            ),
        ] {
            let _ = abi::win64_set_unhandled_exception_filter(handler);
            FILTER_CALLS.with(|cell| cell.set(0));
            PREVIOUS_CALLS.store(0, Ordering::SeqCst);
            let result = unsafe {
                dispatch_unhandled_exception_filter(
                    &raw mut ptrs,
                    previous_filter_execute_handler as *const () as usize,
                )
            };
            assert_eq!(result, expected);
            assert_eq!(FILTER_CALLS.with(Cell::get), 1);
            assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 0);
            assert_eq!(
                FILTER_LAST_PTRS.with(Cell::get),
                (&raw mut ptrs) as usize,
                "guest filter must receive original EXCEPTION_POINTERS pointer"
            );
        }

        // Context edits through the original pointer are visible to the caller.
        let _ =
            abi::win64_set_unhandled_exception_filter(filter_edit_context as *const () as usize);
        let result = unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) };
        assert_eq!(result, EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!(context.rax, 0x1640_CAFE);
        assert_eq!(context.rip, 0x1640_BEEF);
        context.rip = guest_rip as u64;

        // Host/non-guest RIP chains previous host filter and propagates its result.
        context.rip = host_rip as u64;
        record.exception_address = host_rip as *mut c_void;
        FILTER_CALLS.with(|cell| cell.set(0));
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_execute_handler as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_EXECUTE_HANDLER);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_continue_execution as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);
        assert_eq!(
            unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) },
            EXCEPTION_CONTINUE_SEARCH
        );

        // A faulting previous host filter cannot recursively re-enter itself.
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        NESTED_PREVIOUS_FILTER_RESULT.with(|cell| cell.set(i32::MIN));
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_reentrant as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_EXECUTE_HANDLER);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(
            NESTED_PREVIOUS_FILTER_RESULT.with(Cell::get),
            EXCEPTION_CONTINUE_SEARCH
        );

        // Host/non-guest stack overflow fails safe without chaining the previous filter.
        record.exception_code = EXCEPTION_STACK_OVERFLOW;
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        FILTER_CALLS.with(|cell| cell.set(0));
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_execute_handler as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);
        record.exception_code = EXCEPTION_BREAKPOINT;
        context.rip = guest_rip as u64;
        record.exception_address = guest_rip as *mut c_void;

        // Stack overflow, null/invalid pointers, and reentrancy fail safe to search.
        let _ = abi::win64_set_unhandled_exception_filter(filter_search as *const () as usize);
        record.exception_code = EXCEPTION_STACK_OVERFLOW;
        FILTER_CALLS.with(|cell| cell.set(0));
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_execute_handler as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 0);
        record.exception_code = EXCEPTION_BREAKPOINT;

        assert_eq!(
            unsafe { dispatch_unhandled_exception_filter(std::ptr::null_mut(), 0) },
            EXCEPTION_CONTINUE_SEARCH
        );
        let mut null_record_ptrs = ExceptionPointers {
            exception_record: std::ptr::null_mut(),
            context_record: &raw mut context as *mut c_void,
        };
        assert_eq!(
            unsafe { dispatch_unhandled_exception_filter(&raw mut null_record_ptrs, 0) },
            EXCEPTION_CONTINUE_SEARCH
        );
        let mut null_context_ptrs = ExceptionPointers {
            exception_record: &raw mut record,
            context_record: std::ptr::null_mut(),
        };
        assert_eq!(
            unsafe { dispatch_unhandled_exception_filter(&raw mut null_context_ptrs, 0) },
            EXCEPTION_CONTINUE_SEARCH
        );
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);

        let _ = abi::win64_set_unhandled_exception_filter(filter_nested as *const () as usize);
        NESTED_FILTER_PREVIOUS.with(|cell| {
            cell.set(previous_filter_execute_handler as *const () as usize);
        });
        NESTED_FILTER_RESULT.with(|cell| cell.set(i32::MIN));
        FILTER_CALLS.with(|cell| cell.set(0));
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_execute_handler as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(FILTER_CALLS.with(Cell::get), 1);
        assert_eq!(
            NESTED_FILTER_RESULT.with(Cell::get),
            EXCEPTION_CONTINUE_SEARCH
        );
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 0);

        // Clearing the filter excludes future guest calls.
        let _ = abi::win64_set_unhandled_exception_filter(filter_search as *const () as usize);
        FILTER_CALLS.with(|cell| cell.set(0));
        assert_eq!(
            unsafe { dispatch_unhandled_exception_filter(&raw mut ptrs, 0) },
            EXCEPTION_CONTINUE_SEARCH
        );
        assert_eq!(FILTER_CALLS.with(Cell::get), 1);
        let _ = abi::win64_set_unhandled_exception_filter(0);
        FILTER_CALLS.with(|cell| cell.set(0));
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        let result = unsafe {
            dispatch_unhandled_exception_filter(
                &raw mut ptrs,
                previous_filter_execute_handler as *const () as usize,
            )
        };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(FILTER_CALLS.with(Cell::get), 0);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 0);

        // Context scope is per-thread: another thread with no active context never uses
        // this thread's configured guest filter.
        let _ =
            abi::win64_set_unhandled_exception_filter(cross_thread_filter as *const () as usize);
        CROSS_THREAD_GUEST_CALLS.store(0, Ordering::SeqCst);
        PREVIOUS_CALLS.store(0, Ordering::SeqCst);
        let handle = thread::spawn(move || {
            let mut local_record = new_record(EXCEPTION_BREAKPOINT, guest_rip);
            let mut local_context = new_context(guest_rip);
            let mut local_ptrs = ExceptionPointers {
                exception_record: &raw mut local_record,
                context_record: &raw mut local_context as *mut c_void,
            };
            assert_eq!(active_unhandled_exception_filter_state(), None);
            // SAFETY: Fabricated local exception pointers on this thread.
            let result = unsafe {
                dispatch_unhandled_exception_filter(
                    &raw mut local_ptrs,
                    previous_filter_execute_handler as *const () as usize,
                )
            };
            assert_eq!(result, EXCEPTION_EXECUTE_HANDLER);
        });
        handle.join().expect("cross-thread filter join");
        assert_eq!(CROSS_THREAD_GUEST_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(PREVIOUS_CALLS.load(Ordering::SeqCst), 1);
    }

    assert_eq!(active_unhandled_exception_filter_state(), None);
    drop(span);
}

#[test]
#[allow(unused_assignments)]
fn span_lookup_overflow_and_concurrent_dispatch() {
    let _lock = test_lock();
    SPAN_CALLS.store(0, Ordering::SeqCst);
    let _handler_span =
        nyxia_hle::seh::register_module_span(span_handler as *const () as usize, 0x100);
    let stable_base = 0x2_5000_0000usize;
    let stable_rip = stable_base + 0x40;
    let stable_span = nyxia_hle::seh::register_module_span(stable_base, 0x2000);
    let mut record = new_record(EXCEPTION_BREAKPOINT, stable_rip);
    let mut context = new_context(stable_rip);
    let mut ptrs = ExceptionPointers {
        exception_record: &raw mut record,
        context_record: &raw mut context as *mut c_void,
    };
    let mut handles = RemoveGuard::new();
    let handle = handles.add(register_vectored_exception_handler(
        false,
        span_handler as *const () as usize,
    ));
    assert_ne!(handle, 0);

    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(SPAN_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(
        nyxia_hle::lookup_module_base_for_pc(stable_rip),
        Some(stable_base)
    );

    // Overflowing the fixed lock-free span table fails closed for exception dispatch while
    // the public lookup still falls back to the locked authoritative registry.
    // Two spans (`_handler_span` + `stable_span`) are already active, so adding
    // `MAX_LOCK_FREE_MODULE_SPANS` more brings total to `MAX_LOCK_FREE_MODULE_SPANS + 2`.
    let mut extra = Vec::with_capacity(MAX_LOCK_FREE_MODULE_SPANS);
    for index in 0..MAX_LOCK_FREE_MODULE_SPANS {
        let base = 0x2_4000_0000usize + index * 0x1_0000;
        extra.push(nyxia_hle::seh::register_module_span(base, 0x1000));
    }
    assert_eq!(
        nyxia_hle::lookup_module_base_for_pc(stable_rip),
        Some(stable_base)
    );
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(
        SPAN_CALLS.load(Ordering::SeqCst),
        1,
        "overflow must fail closed on exception dispatch"
    );

    // Dropping down to capacity rebuilds and clears the overflow conservatively.
    extra.pop();
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(
        SPAN_CALLS.load(Ordering::SeqCst),
        1,
        "still over capacity after one drop"
    );
    extra.pop();
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(SPAN_CALLS.load(Ordering::SeqCst), 2);
    drop(extra);

    // Concurrent span registration/removal never disturbs lookups of a stable span.
    let before = SPAN_CALLS.load(Ordering::SeqCst);
    let thread_a = thread::spawn(|| {
        for index in 0..200usize {
            let base = 0x2_6000_0000usize + index * 0x1000;
            let _guard = nyxia_hle::seh::register_module_span(base, 0x800);
        }
    });
    let thread_b = thread::spawn(|| {
        for index in 0..200usize {
            let base = 0x2_7000_0000usize + index * 0x1000;
            let _guard = nyxia_hle::seh::register_module_span(base, 0x800);
        }
    });
    for index in 0..300usize {
        context.rip = (stable_rip + (index & 0x3F)) as u64;
        let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    }
    thread_a.join().expect("span thread A join");
    thread_b.join().expect("span thread B join");
    assert_eq!(SPAN_CALLS.load(Ordering::SeqCst), before + 300);
    assert_eq!(
        nyxia_hle::lookup_module_base_for_pc(stable_rip),
        Some(stable_base)
    );

    drop(stable_span);
    context.rip = stable_rip as u64;
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(SPAN_CALLS.load(Ordering::SeqCst), before + 300);
    assert_eq!(nyxia_hle::lookup_module_base_for_pc(stable_rip), None);
}

#[test]
#[allow(unused_assignments)]
fn span_lookup_higher_slot_survives_lower_slot_churn() {
    let _lock = test_lock();
    SPAN_CALLS.store(0, Ordering::SeqCst);
    let _handler_span =
        nyxia_hle::seh::register_module_span(span_handler as *const () as usize, 0x100);

    // Occupy lower slots first so `stable_span` lands at a higher slot index,
    // then drop the fillers so concurrent churn repeatedly mutates lower slots
    // scanned before `stable_span`.
    let fillers: Vec<_> = (0..16usize)
        .map(|index| nyxia_hle::seh::register_module_span(0x2_8000_0000 + index * 0x1000, 0x800))
        .collect();
    let stable_base = 0x2_9000_0000usize;
    let stable_rip = stable_base + 0x40;
    let stable_span = nyxia_hle::seh::register_module_span(stable_base, 0x2000);
    drop(fillers);

    let mut record = new_record(EXCEPTION_BREAKPOINT, stable_rip);
    let mut context = new_context(stable_rip);
    let mut ptrs = ExceptionPointers {
        exception_record: &raw mut record,
        context_record: &raw mut context as *mut c_void,
    };
    let mut handles = RemoveGuard::new();
    let handle = handles.add(register_vectored_exception_handler(
        false,
        span_handler as *const () as usize,
    ));
    assert_ne!(handle, 0);

    let start_barrier = Arc::new(std::sync::Barrier::new(5));
    let stop = Arc::new(AtomicBool::new(false));
    let churn_threads: Vec<_> = (0..4usize)
        .map(|tid| {
            let barrier = Arc::clone(&start_barrier);
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                let base = 0x2_A000_0000usize + tid * 0x10_0000;
                barrier.wait();
                let mut iter = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let _guard =
                        nyxia_hle::seh::register_module_span(base + (iter & 0xF) * 0x1000, 0x800);
                    iter = iter.wrapping_add(1);
                }
            })
        })
        .collect();

    start_barrier.wait();
    let dispatches = 500usize;
    for index in 0..dispatches {
        context.rip = (stable_rip + (index & 0x3F)) as u64;
        let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
        assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    }
    stop.store(true, Ordering::Release);
    for thread in churn_threads {
        thread.join().expect("lower-slot churn thread join");
    }

    assert_eq!(
        SPAN_CALLS.load(Ordering::SeqCst),
        dispatches as u32,
        "unrelated lower-slot churn must not cause false-negative drops"
    );
    assert_eq!(
        nyxia_hle::lookup_module_base_for_pc(stable_rip),
        Some(stable_base)
    );

    drop(stable_span);
    context.rip = stable_rip as u64;
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(SPAN_CALLS.load(Ordering::SeqCst), dispatches as u32);
    assert_eq!(nyxia_hle::lookup_module_base_for_pc(stable_rip), None);
}

#[test]
fn host_exception_dispatch_guard_install_drop_and_deferred_exports() {
    let _lock = test_lock();
    let first = HostExceptionDispatchGuard::install();
    let second = HostExceptionDispatchGuard::install();
    drop(first);
    drop(second);

    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    let resolve = |name: &str| {
        reg.resolve(
            "kernelbase",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
    };
    assert!(resolve("AddVectoredExceptionHandler").is_some());
    assert!(resolve("RemoveVectoredExceptionHandler").is_some());
    assert!(
        resolve("AddVectoredContinueHandler").is_none(),
        "vectored continue exports are intentionally deferred"
    );
    assert!(
        resolve("RemoveVectoredContinueHandler").is_none(),
        "vectored continue exports are intentionally deferred"
    );
}

fn build_minimal_dll_pe64(image_base: u64) -> Vec<u8> {
    // Minimal PE32+ DLL whose entry point returns TRUE (`mov eax, 1; ret`).
    let code: &[u8] = &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3];
    let mut pe = vec![0u8; 0x400];
    pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");
    pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
    pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
    pe[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes());
    pe[0x96..0x98].copy_from_slice(&0x2022u16.to_le_bytes()); // IMAGE_FILE_DLL | EXECUTABLE_IMAGE
    let opt = 0x98;
    pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
    pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    pe[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes()); // BaseOfCode
    pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    // DataDirectory[5] = IMAGE_DIRECTORY_ENTRY_BASERELOC (empty 8-byte block at RVA 0x1100)
    // so the DLL can relocate to any host address cleanly on Windows and Linux.
    pe[opt + 152..opt + 156].copy_from_slice(&0x1100u32.to_le_bytes());
    pe[opt + 156..opt + 160].copy_from_slice(&8u32.to_le_bytes());
    let sec = 0x188;
    pe[sec..sec + 8].copy_from_slice(b".text\0\0\0");
    pe[sec + 8..sec + 12].copy_from_slice(&0x0200u32.to_le_bytes());
    pe[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[sec + 16..sec + 20].copy_from_slice(&0x0200u32.to_le_bytes());
    pe[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes());
    pe[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
    pe[0x200..0x200 + code.len()].copy_from_slice(code);
    // Empty IMAGE_BASE_RELOCATION block (VirtualAddress = 0x1000, SizeOfBlock = 8) at RVA 0x1100.
    pe[0x300..0x304].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[0x304..0x308].copy_from_slice(&8u32.to_le_bytes());
    pe
}

#[test]
fn veh_skips_unmapped_handlers_and_scrubs_on_range_unload_and_teardown() {
    let _lock = test_lock();
    clear_all_veh_slots();
    clear_events();

    let mut handles = RemoveGuard::new();

    // 1. Unmapped / unregistered handler addresses are skipped safely by both synthetic
    //    RaiseException and vectored dispatch while valid registered-span handlers still run.
    //    Use a 1-byte span at `record_1` so adjacent function `record_2` stays outside the span.
    let valid_span = nyxia_hle::seh::register_module_span(record_1 as *const () as usize, 1);
    let fault_span_base = 0x2_3100_0000usize;
    let fault_span = nyxia_hle::seh::register_module_span(fault_span_base, 0x1000);
    let unmapped_bogus = handles.add(register_vectored_exception_handler(
        true,
        0x0000_0000_DEAD_0000usize,
    ));
    let unregistered_fn = handles.add(register_vectored_exception_handler(
        false,
        record_2 as *const () as usize,
    ));
    let valid_handle = handles.add(register_vectored_exception_handler(
        false,
        record_1 as *const () as usize,
    ));
    assert_ne!(unmapped_bogus, 0);
    assert_ne!(unregistered_fn, 0);
    assert_ne!(valid_handle, 0);

    let (result, events) = unsafe { synthetic_with_handler(0xE000_0830, 0, std::ptr::null(), 0) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(
        events,
        vec![1],
        "unmapped and unregistered-span handlers must be skipped safely"
    );

    let mut record = new_record(EXCEPTION_BREAKPOINT, fault_span_base + 0x20);
    let mut context = new_context(fault_span_base + 0x20);
    let mut ptrs = ExceptionPointers {
        exception_record: &raw mut record,
        context_record: (&raw mut context).cast(),
    };
    clear_events();
    let result = unsafe { dispatch_vectored_exception(&raw mut ptrs) };
    assert_eq!(result, EXCEPTION_CONTINUE_SEARCH);
    assert_eq!(take_events(), vec![1]);
    drop(valid_span);
    drop(fault_span);
    clear_all_veh_slots();
    handles.0.clear();

    // 2. `clear_veh_handlers_in_range` boundary semantics and `clear_all_veh_slots`.
    let range_base = 0x3_0000_1000usize;
    let range_size = 0x2000usize;
    let h_before = handles.add(register_vectored_exception_handler(false, range_base - 1));
    let h_start = handles.add(register_vectored_exception_handler(false, range_base));
    let h_end = handles.add(register_vectored_exception_handler(
        false,
        range_base + range_size - 1,
    ));
    let h_after = handles.add(register_vectored_exception_handler(
        false,
        range_base + range_size,
    ));

    assert_eq!(clear_veh_handlers_in_range(0, range_size), 0);
    assert_eq!(clear_veh_handlers_in_range(range_base, 0), 0);
    assert_eq!(clear_veh_handlers_in_range(usize::MAX - 8, 64), 0);
    assert_eq!(clear_veh_handlers_in_range(range_base, range_size), 2);

    assert!(!unregister_vectored_exception_handler(h_start));
    assert!(!unregister_vectored_exception_handler(h_end));
    assert!(unregister_vectored_exception_handler(h_before));
    assert!(unregister_vectored_exception_handler(h_after));
    handles.0.clear();

    let h_keep = handles.add(register_vectored_exception_handler(false, 0x3_1000_0000));
    assert_ne!(h_keep, 0);
    clear_all_veh_slots();
    assert!(!unregister_vectored_exception_handler(h_keep));
    handles.0.clear();

    // 3. Overlapping `HostExceptionDispatchGuard`s scrub `VEH_SLOTS` only on last-ref drop.
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let g1 = HostExceptionDispatchGuard::install();
        let g2 = HostExceptionDispatchGuard::install();
        let h_session = register_vectored_exception_handler(false, 0x3_2000_0000);
        assert_ne!(h_session, 0);
        drop(g1);
        // First drop must NOT clear slots while `g2` is still live.
        let h_extra = register_vectored_exception_handler(false, 0x3_2000_0100);
        assert_ne!(h_extra, 0);
        assert!(unregister_vectored_exception_handler(h_extra));
        drop(g2);
        // Last drop must scrub remaining VEH slots.
        assert!(
            !unregister_vectored_exception_handler(h_session),
            "last HostExceptionDispatchGuard drop must clear VEH_SLOTS"
        );
    }

    // 4. `ModuleManager::free_library` and `unload_without_detach` scrub handlers in module span.
    let tmp = TempDir::new("veh-module-unload");
    let dll_bytes = build_minimal_dll_pe64(0x0000_0002_1800_0000);
    fs::write(tmp.path().join("veh_mod.dll"), &dll_bytes).unwrap();
    let ctx = make_ctx(tmp.path());
    let _kernel_guard = KernelContext::enter(&ctx);

    let img = unsafe { ctx.load_module("veh_mod.dll", None) }.unwrap();
    let mod_base = img.base();
    let mod_size = img.image_size();
    let h_inside = register_vectored_exception_handler(false, mod_base + 0x1000);
    let h_outside = handles.add(register_vectored_exception_handler(
        false,
        mod_base + mod_size + 0x1000,
    ));
    assert_ne!(h_inside, 0);
    assert_ne!(h_outside, 0);

    assert!(unsafe { ctx.modules().free_library(mod_base) }.unwrap());
    assert!(
        !unregister_vectored_exception_handler(h_inside),
        "free_library must scrub VEH handlers inside the unloaded module range"
    );
    assert!(
        unregister_vectored_exception_handler(h_outside),
        "free_library must preserve VEH handlers outside the unloaded module range"
    );
    handles.forget(h_outside);

    let img2 = unsafe { ctx.load_module("veh_mod.dll", None) }.unwrap();
    let h_inside2 = register_vectored_exception_handler(false, img2.base() + 0x1000);
    let h_outside2 = handles.add(register_vectored_exception_handler(
        false,
        img2.base() + img2.image_size() + 0x2000,
    ));
    ctx.modules().unload_without_detach();
    assert!(
        !unregister_vectored_exception_handler(h_inside2),
        "unload_without_detach must scrub VEH handlers inside unloaded modules"
    );
    assert!(
        unregister_vectored_exception_handler(h_outside2),
        "unload_without_detach must preserve unrelated VEH handlers"
    );
    handles.forget(h_outside2);
}
