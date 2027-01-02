//! Core clean-room Win64 kernel HLE context (`KernelContext`) and `extern "win64"` ABI thunks.

mod exports;
mod fs;
mod memory;
mod sync;
mod threads;

pub mod abi;

pub use self::exports::register_kernel_exports;
pub use self::fs::translate_guest_path;
pub(crate) use self::fs::{
    GuestPathRoute, StorageRoot, io_err_to_win32, is_symlink_or_reparse, missing_path_win32_error,
    parse_guest_path_route,
};
pub use self::memory::{
    BackingAlias, GUEST_VA_LIMIT_40BIT, GpuHeapAllocation, GuestGpuHeapAllocator,
    PhysicalPageMappingOp, PhysicalPageMappingOutcome, RebarEligibilityMode, VirtualAllocationInfo,
    VirtualAllocationOrigin, VirtualMemoryBusy, VirtualRangePin, VirtualRangePinBatch,
};
pub(crate) use self::memory::{Check, GuestCharge, PhysicalChange, detached_ledger};
pub use self::memory::{
    GuestMemoryLedger, GuestMemoryLedgerSnapshot, detached_guest_memory_snapshot,
};
pub use self::memory::{
    GuestPinReleaser, GuestSparseAliasClearer, PinReleaseScope, WeakGuestPinReleaser,
    WeakGuestSparseAliasClearer,
};
pub(crate) use self::sync::{GuestWaitGuard, observe_guest_wait};
pub use self::sync::{GuestWaitObserver, set_guest_wait_observer};
#[cfg(test)]
pub(crate) use self::threads::worker_tls_probe;
pub(crate) use self::threads::{DetachedWorkerTls, WorkerContextGuard};
#[cfg(test)]
use self::threads::{MIN_GUEST_THREAD_STACK_BYTES, effective_guest_thread_stack_size};

use self::memory::VirtualMemoryState;
use self::sync::{CondVarState, SrwLockState};

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use nyxia_os::{
    AddressWaitTable, HostClock, HostMemory, HostMutex, HostThread, RingBufferAudio, VirtualInput,
    current_thread_id, default_thread,
};
use nyxia_vfs::TitleVfs;

use crate::error::HleResult;
use crate::exports::ExportRegistry;
use crate::handles::{HandleTable, HleHandle, INVALID_HANDLE_VALUE};
use crate::heap::HeapManager;
use crate::loader::{LoadOptions, LoadedImage};
use crate::modules::ModuleManager;
use crate::pe::ImportSymbol;
use crate::tls::{TLS_OUT_OF_INDEXES, TlsManager};

/// Win32 `ERROR_SUCCESS`.
pub const ERROR_SUCCESS: u32 = 0;
/// Win32 `ERROR_FILE_NOT_FOUND`.
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
/// Win32 `ERROR_PATH_NOT_FOUND`.
pub const ERROR_PATH_NOT_FOUND: u32 = 3;
/// Win32 `ERROR_ACCESS_DENIED`.
pub const ERROR_ACCESS_DENIED: u32 = 5;
/// Win32 `ERROR_INVALID_HANDLE`.
pub const ERROR_INVALID_HANDLE: u32 = 6;
/// Win32 `ERROR_NOT_ENOUGH_MEMORY`.
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// Win32 `ERROR_NOT_SAME_DEVICE`.
pub const ERROR_NOT_SAME_DEVICE: u32 = 17;
/// Win32 `ERROR_FILE_EXISTS`.
pub const ERROR_FILE_EXISTS: u32 = 80;
/// Win32 `ERROR_INVALID_PARAMETER`.
pub const ERROR_INVALID_PARAMETER: u32 = 87;
/// Win32 `ERROR_HANDLE_EOF`.
pub const ERROR_HANDLE_EOF: u32 = 38;
/// Win32 `ERROR_NEGATIVE_SEEK`.
pub const ERROR_NEGATIVE_SEEK: u32 = 131;
/// Win32 `ERROR_DIR_NOT_EMPTY`.
pub const ERROR_DIR_NOT_EMPTY: u32 = 145;
/// Win32 `ERROR_ALREADY_EXISTS`.
pub const ERROR_ALREADY_EXISTS: u32 = 183;
/// Win32 `ERROR_DIRECTORY`.
pub const ERROR_DIRECTORY: u32 = 267;
/// Win32 `ERROR_INVALID_ADDRESS`.
pub const ERROR_INVALID_ADDRESS: u32 = 487;
/// Win32 `ERROR_MOD_NOT_FOUND`.
pub const ERROR_MOD_NOT_FOUND: u32 = 126;
/// Win32 `ERROR_PROC_NOT_FOUND`.
pub const ERROR_PROC_NOT_FOUND: u32 = 127;
/// Win32 `ERROR_DEVICE_NOT_CONNECTED`.
pub const ERROR_DEVICE_NOT_CONNECTED: u32 = 1167;
/// Win32 `ERROR_TIMEOUT`.
pub const ERROR_TIMEOUT: u32 = 1460;

/// NTSTATUS `STATUS_END_OF_FILE` (`0xC0000011`).
pub const STATUS_END_OF_FILE: usize = 0xC000_0011;
/// NTSTATUS `STATUS_INVALID_HANDLE` (`0xC0000008`).
pub const STATUS_INVALID_HANDLE: usize = 0xC000_0008;
/// NTSTATUS `STATUS_ACCESS_DENIED` (`0xC0000022`).
pub const STATUS_ACCESS_DENIED: usize = 0xC000_0022;

/// Win32 `OVERLAPPED` structure for asynchronous/positioned file I/O.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Overlapped {
    /// Status code for the I/O request (`STATUS_SUCCESS = 0`, `STATUS_END_OF_FILE = 0xC0000011`).
    pub internal: usize,
    /// Number of bytes transferred for the I/O request.
    pub internal_high: usize,
    /// Low-order 32 bits of the file offset at which to start the I/O transfer.
    pub offset: u32,
    /// High-order 32 bits of the file offset at which to start the I/O transfer.
    pub offset_high: u32,
    /// Handle to an event to be set to the signaled state when the operation completes.
    /// The low-order bit (`h_event & 1`) is ignored when signaling.
    pub h_event: u64,
}

/// Win32 `STILL_ACTIVE` thread exit code (`259`).
pub const STILL_ACTIVE: u32 = 259;
/// Win32 `CREATE_SUSPENDED` thread creation flag (`0x4`).
pub const CREATE_SUSPENDED: u32 = 0x0000_0004;
/// Win32 `CONDITION_VARIABLE_LOCKMODE_SHARED` flag (`0x1`).
pub const CONDITION_VARIABLE_LOCKMODE_SHARED: u32 = 0x0000_0001;
/// Win32 `MAXIMUM_WAIT_OBJECTS` (`64`).
pub const MAXIMUM_WAIT_OBJECTS: usize = 64;

/// Win32 `GENERIC_READ` access flag.
pub const GENERIC_READ: u32 = 0x8000_0000;
/// Win32 `GENERIC_WRITE` access flag.
pub const GENERIC_WRITE: u32 = 0x4000_0000;

/// Win32 `CREATE_NEW`.
pub const CREATE_NEW: u32 = 1;
/// Win32 `CREATE_ALWAYS`.
pub const CREATE_ALWAYS: u32 = 2;
/// Win32 `OPEN_EXISTING`.
pub const OPEN_EXISTING: u32 = 3;
/// Win32 `OPEN_ALWAYS`.
pub const OPEN_ALWAYS: u32 = 4;
/// Win32 `TRUNCATE_EXISTING`.
pub const TRUNCATE_EXISTING: u32 = 5;

/// Win32 `FILE_BEGIN`.
pub const FILE_BEGIN: u32 = 0;
/// Win32 `FILE_CURRENT`.
pub const FILE_CURRENT: u32 = 1;
/// Win32 `FILE_END`.
pub const FILE_END: u32 = 2;

/// Win32 `MEM_COMMIT`.
pub const MEM_COMMIT: u32 = 0x1000;
/// Win32 `MEM_RESERVE`.
pub const MEM_RESERVE: u32 = 0x2000;
/// Win32 `MEM_DECOMMIT`.
pub const MEM_DECOMMIT: u32 = 0x4000;
/// Win32 `MEM_REPLACE_PLACEHOLDER`.
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
/// Win32 `MEM_RELEASE`.
pub const MEM_RELEASE: u32 = 0x8000;
/// Win32 `MEM_RESERVE_PLACEHOLDER`.
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
/// Win32 `MEM_PHYSICAL`.
pub const MEM_PHYSICAL: u32 = 0x0040_0000;
/// Win32 `MEM_LARGE_PAGES`.
pub const MEM_LARGE_PAGES: u32 = 0x2000_0000;
/// Win32 `MEM_64K_PAGES` (`MEM_LARGE_PAGES | MEM_PHYSICAL`).
pub const MEM_64K_PAGES: u32 = MEM_LARGE_PAGES | MEM_PHYSICAL;
/// Win32 `MEM_COALESCE_PLACEHOLDERS` modifier for `VirtualFree(MEM_RELEASE)`.
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
/// Win32 `MEM_PRESERVE_PLACEHOLDER` modifier for `VirtualFree(MEM_RELEASE)`.
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;

/// Win32 `PAGE_NOACCESS`.
pub const PAGE_NOACCESS: u32 = 0x01;
/// Win32 `PAGE_READONLY`.
pub const PAGE_READONLY: u32 = 0x02;
/// Win32 `PAGE_READWRITE`.
pub const PAGE_READWRITE: u32 = 0x04;
/// Win32 `PAGE_WRITECOPY`.
pub const PAGE_WRITECOPY: u32 = 0x08;
/// Win32 `PAGE_EXECUTE`.
pub const PAGE_EXECUTE: u32 = 0x10;
/// Win32 `PAGE_EXECUTE_READ`.
pub const PAGE_EXECUTE_READ: u32 = 0x20;
/// Win32 `PAGE_EXECUTE_READWRITE`.
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
/// Win32 `PAGE_EXECUTE_WRITECOPY`.
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
/// Win32 `PAGE_GUARD` protection modifier.
pub const PAGE_GUARD: u32 = 0x100;
/// Win32 `PAGE_NOCACHE` protection modifier.
pub const PAGE_NOCACHE: u32 = 0x200;
/// Win32 `PAGE_WRITECOMBINE` protection modifier.
pub const PAGE_WRITECOMBINE: u32 = 0x400;

/// Win32 `WAIT_OBJECT_0`.
pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
/// Win32 `WAIT_TIMEOUT`.
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
/// Win32 `WAIT_FAILED`.
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
/// Win32 `INFINITE` wait timeout.
pub const INFINITE: u32 = 0xFFFF_FFFF;

thread_local! {
    static LAST_ERROR: Cell<u32> = const { Cell::new(ERROR_SUCCESS) };
    static ACTIVE_KERNEL: RefCell<Vec<Arc<KernelContext>>> = const { RefCell::new(Vec::new()) };
}

/// Set the calling thread's Win32 last-error code.
pub fn set_last_error(code: u32) {
    LAST_ERROR.with(|c| c.set(code));
}

/// Get the calling thread's Win32 last-error code.
#[must_use]
pub fn get_last_error() -> u32 {
    LAST_ERROR.with(Cell::get)
}

/// Scoped RAII guard binding a [`KernelContext`] to the calling thread while guest
/// machine code executes Win64 HLE thunks.
#[derive(Debug)]
pub struct KernelGuard {
    _private: (),
}

impl Drop for KernelGuard {
    fn drop(&mut self) {
        ACTIVE_KERNEL.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

/// Clean-room `XINPUT_GAMEPAD` ABI layout (`12` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XInputGamepad {
    /// Digital button bitmask.
    pub w_buttons: u16,
    /// Left analog trigger (`0..=255`).
    pub b_left_trigger: u8,
    /// Right analog trigger (`0..=255`).
    pub b_right_trigger: u8,
    /// Left thumbstick X axis.
    pub s_thumb_lx: i16,
    /// Left thumbstick Y axis.
    pub s_thumb_ly: i16,
    /// Right thumbstick X axis.
    pub s_thumb_rx: i16,
    /// Right thumbstick Y axis.
    pub s_thumb_ry: i16,
}

/// Clean-room `XINPUT_STATE` ABI layout (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XInputState {
    /// State change packet counter.
    pub dw_packet_number: u32,
    /// Current controller state.
    pub gamepad: XInputGamepad,
}

/// Clean-room `XINPUT_VIBRATION` ABI layout (`4` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XInputVibration {
    /// Low-frequency motor speed (`0..=65535`).
    pub w_left_motor_speed: u16,
    /// High-frequency motor speed (`0..=65535`).
    pub w_right_motor_speed: u16,
}

/// Clean-room `XINPUT_CAPABILITIES` ABI layout (`20` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XInputCapabilities {
    /// Device type (`0x01` for gamepad).
    pub dev_type: u8,
    /// Device subtype (`0x01` for standard gamepad).
    pub sub_type: u8,
    /// Capability flags.
    pub flags: u16,
    /// Supported gamepad fields.
    pub gamepad: XInputGamepad,
    /// Supported vibration fields.
    pub vibration: XInputVibration,
}

/// Clean-room kernel HLE runtime context bridging [`TitleVfs`], [`HostMemory`],
/// [`HostClock`], [`HostThread`], [`VirtualInput`], and `nyxia-os` sync primitives.
/// Internal listener invoked before [`KernelContext`] detaches or unmaps guest modules.
pub(crate) trait KernelShutdownListener: Send + Sync {
    fn on_kernel_shutdown(&self);
}

/// Core runtime state shared across guest threads and Win64 HLE thunks.
pub struct KernelContext {
    vfs: Arc<dyn TitleVfs>,
    storage: StorageRoot,
    gamesave_root: Option<PathBuf>,
    memory: Arc<dyn HostMemory>,
    clock: Arc<dyn HostClock>,
    threads: Arc<dyn HostThread>,
    input: Arc<VirtualInput>,
    audio: Arc<RingBufferAudio>,
    handles: HandleTable,
    virtual_memory: RwLock<VirtualMemoryState>,
    /// Shared handle to `virtual_memory.ledger` for lock-free [`Self::guest_memory_ledger`].
    guest_ledger: Arc<GuestMemoryLedger>,
    gpu_heap_allocator: OnceLock<Arc<dyn GuestGpuHeapAllocator>>,
    rebar_eligibility_mode: AtomicU8,
    modules: ModuleManager,
    tls: TlsManager,
    heap: HeapManager,
    critical_sections: Mutex<HashMap<usize, Arc<HostMutex>>>,
    srw_locks: Mutex<HashMap<usize, Arc<SrwLockState>>>,
    cond_vars: Mutex<HashMap<usize, Arc<CondVarState>>>,
    address_wait_table: AddressWaitTable,
    user32: crate::user32::VirtualWindowManager,
    exit_code: Mutex<Option<u32>>,
    stdout_log: Mutex<Vec<u8>>,
    stderr_log: Mutex<Vec<u8>>,
    debug_strings: Mutex<Vec<String>>,
    command_line_a: Box<[u8]>,
    command_line_w: Box<[u16]>,
    env_strings_w: Box<[u16]>,
    fls_callbacks: Mutex<Vec<Option<usize>>>,
    fls_values: Mutex<HashMap<(std::thread::ThreadId, u32), usize>>,
    unhandled_exception_filter: std::sync::atomic::AtomicUsize,
    unhandled_exception_filter_configured: AtomicBool,
    first_worker_fault: Mutex<Option<GuestFaultInfo>>,
    worker_fault_count: AtomicU64,
    worker_fault_recovery: AtomicBool,
    shutdown_listeners: Mutex<Vec<std::sync::Weak<dyn KernelShutdownListener>>>,
    /// Affinity masks and ideal processors the guest asked for.
    pub(crate) guest_affinity: crate::guest_cpu::Affinity,
    /// Console model reported to the title for this session (Release/Acquire).
    console_model: AtomicU8,
    /// Monotonic bitmask of console-model sources already logged for this session (Relaxed).
    console_model_asked: AtomicU8,
}

/// Snapshot of the active [`KernelContext`]'s top-level unhandled-exception filter state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnhandledExceptionFilterState {
    /// Stored guest top-level filter function address (`0` when cleared or never set).
    pub filter: usize,
    /// Whether the guest called `SetUnhandledExceptionFilter` on this context at least once.
    pub configured: bool,
}

/// Panic-free read of the active [`KernelContext`]'s top-level filter state for the
/// exception-dispatch path.
///
/// Uses `try_with`/`try_borrow` without cloning the context or taking a lock; returns
/// `None` when no context is active on the calling thread or TLS is unavailable.
#[must_use]
pub fn active_unhandled_exception_filter_state() -> Option<UnhandledExceptionFilterState> {
    ACTIVE_KERNEL
        .try_with(|stack| {
            let stack = stack.try_borrow().ok()?;
            let ctx = stack.last()?;
            Some(UnhandledExceptionFilterState {
                filter: ctx.unhandled_exception_filter.load(Ordering::Acquire),
                configured: ctx
                    .unhandled_exception_filter_configured
                    .load(Ordering::Acquire),
            })
        })
        .ok()
        .flatten()
}

/// Saved register state for non-unwinding `ExitProcess` transfer back to [`run_guest_entry`].
#[repr(C)]
#[derive(Default)]
struct GuestJumpBuf {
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
    xmm: [[u8; 16]; 10], // xmm6..xmm15 (nonvolatile in Win64 ABI)
    mxcsr: u32,
}

const _: () = {
    assert!(std::mem::offset_of!(GuestJumpBuf, rbx) == 0);
    assert!(std::mem::offset_of!(GuestJumpBuf, rbp) == 8);
    assert!(std::mem::offset_of!(GuestJumpBuf, rdi) == 16);
    assert!(std::mem::offset_of!(GuestJumpBuf, rsi) == 24);
    assert!(std::mem::offset_of!(GuestJumpBuf, r12) == 32);
    assert!(std::mem::offset_of!(GuestJumpBuf, r13) == 40);
    assert!(std::mem::offset_of!(GuestJumpBuf, r14) == 48);
    assert!(std::mem::offset_of!(GuestJumpBuf, r15) == 56);
    assert!(std::mem::offset_of!(GuestJumpBuf, rsp) == 64);
    assert!(std::mem::offset_of!(GuestJumpBuf, rip) == 72);
    assert!(std::mem::offset_of!(GuestJumpBuf, xmm) == 80);
    assert!(std::mem::offset_of!(GuestJumpBuf, mxcsr) == 240);
};

/// Outcome of executing a guest entry point with opt-in unhandled-fault recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestEntryOutcome {
    /// Guest returned normally or exited via `ExitProcess`.
    Exited(u64),
    /// Guest hit an unhandled OS exception on a guest RIP and recovered to the landing pad.
    Faulted {
        /// OS exception code (e.g. `EXCEPTION_BREAKPOINT` or `EXCEPTION_ACCESS_VIOLATION`).
        exception_code: u32,
        /// Faulting instruction pointer (`CONTEXT.Rip`).
        rip: usize,
    },
}

/// Metadata recorded when a guest worker thread recovers from an unhandled exception.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestFaultInfo {
    /// Thread ID where the unhandled exception occurred.
    pub thread_id: u32,
    /// OS exception code (e.g. `EXCEPTION_BREAKPOINT` or `EXCEPTION_ACCESS_VIOLATION`).
    pub exception_code: u32,
    /// Faulting instruction pointer (`CONTEXT.Rip`).
    pub rip: usize,
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_guest_jump_asm {
    ($setjmp:literal, $longjmp:literal) => {
        std::arch::global_asm!(
            concat!(".global ", $setjmp),
            concat!($setjmp, ":"),
            "mov [rcx + 0], rbx",
            "mov [rcx + 8], rbp",
            "mov [rcx + 16], rdi",
            "mov [rcx + 24], rsi",
            "mov [rcx + 32], r12",
            "mov [rcx + 40], r13",
            "mov [rcx + 48], r14",
            "mov [rcx + 56], r15",
            "lea rax, [rsp + 8]",
            "mov [rcx + 64], rax",
            "mov rax, [rsp]",
            "mov [rcx + 72], rax",
            "movups [rcx + 80], xmm6",
            "movups [rcx + 96], xmm7",
            "movups [rcx + 112], xmm8",
            "movups [rcx + 128], xmm9",
            "movups [rcx + 144], xmm10",
            "movups [rcx + 160], xmm11",
            "movups [rcx + 176], xmm12",
            "movups [rcx + 192], xmm13",
            "movups [rcx + 208], xmm14",
            "movups [rcx + 224], xmm15",
            "stmxcsr [rcx + 240]",
            "xor eax, eax",
            "ret",
            concat!(".global ", $longjmp),
            concat!($longjmp, ":"),
            "mov rbx, [rcx + 0]",
            "mov rbp, [rcx + 8]",
            "mov rdi, [rcx + 16]",
            "mov rsi, [rcx + 24]",
            "mov r12, [rcx + 32]",
            "mov r13, [rcx + 40]",
            "mov r14, [rcx + 48]",
            "mov r15, [rcx + 56]",
            "movups xmm6, [rcx + 80]",
            "movups xmm7, [rcx + 96]",
            "movups xmm8, [rcx + 112]",
            "movups xmm9, [rcx + 128]",
            "movups xmm10, [rcx + 144]",
            "movups xmm11, [rcx + 160]",
            "movups xmm12, [rcx + 176]",
            "movups xmm13, [rcx + 192]",
            "movups xmm14, [rcx + 208]",
            "movups xmm15, [rcx + 224]",
            "ldmxcsr [rcx + 240]",
            "mov rsp, [rcx + 64]",
            "mov eax, 1",
            "jmp qword ptr [rcx + 72]",
        );
    };
}

// Mach-O object symbols for C/asm entry points carry a leading underscore, and
// rustc emits `_nyxia_hle_*` references for the `extern "win64"` declarations
// below on x86_64 macOS. The assembler uses these label strings literally, so
// only the Mach-O expansion gets the prefix; ELF and COFF stay unprefixed.
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
define_guest_jump_asm!("_nyxia_hle_setjmp", "_nyxia_hle_longjmp");

#[cfg(all(target_arch = "x86_64", not(target_os = "macos")))]
define_guest_jump_asm!("nyxia_hle_setjmp", "nyxia_hle_longjmp");

#[cfg(target_arch = "x86_64")]
unsafe extern "win64" {
    fn nyxia_hle_setjmp(buf: *mut GuestJumpBuf) -> u32;
    fn nyxia_hle_longjmp(buf: *const GuestJumpBuf) -> !;
}

thread_local! {
    static GUEST_EXIT_ENV: std::cell::Cell<*mut GuestJumpBuf> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
    static GUEST_EXIT_CODE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static GUEST_FAULT_RECOVERY_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GUEST_FAULT_INFO: std::cell::Cell<Option<(u32, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Run a guest entry closure inside an `ExitProcess` non-unwinding landing pad.
///
/// Clears (and restores on exit) any enclosing opt-in unhandled-fault recovery scope
/// so nested `run_guest_entry` calls (for example `DllMain` invoked during a dynamic
/// `LoadLibrary`) never mis-recover into the inner landing pad as an `ExitProcess`.
pub fn run_guest_entry<F: FnOnce() -> u64>(f: F) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        struct ResetGuard {
            prev_env: *mut GuestJumpBuf,
            prev_armed: bool,
        }
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                GUEST_EXIT_ENV.with(|c| c.set(self.prev_env));
                GUEST_FAULT_RECOVERY_ARMED.with(|c| c.set(self.prev_armed));
            }
        }
        let mut buf = GuestJumpBuf::default();
        let prev_env = GUEST_EXIT_ENV.with(|c| c.replace(&mut buf as *mut GuestJumpBuf));
        let prev_armed = GUEST_FAULT_RECOVERY_ARMED.with(|c| c.replace(false));
        let _guard = ResetGuard {
            prev_env,
            prev_armed,
        };
        let res = {
            let _restore = crate::tls_bridge::GuestTlsExecScope::restore_on_drop();
            // SAFETY: `buf` is stack-pinned for the duration of `run_guest_entry` and
            // `nyxia_hle_setjmp` returns 0 on initial setup and 1 when jumped to by `ExitProcess`.
            if unsafe { nyxia_hle_setjmp(&mut buf) } == 0 {
                Some(f())
            } else {
                None
            }
        };
        res.unwrap_or_else(|| u64::from(GUEST_EXIT_CODE.with(|c| c.get())))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        f()
    }
}

/// Execute `f` inside an `ExitProcess` + opt-in unhandled-guest-fault landing pad.
///
/// When an unhandled continuable OS exception occurs on a registered guest RIP while
/// this scope is active (and not nested inside a default [`run_guest_entry`]),
/// [`crate::exception_dispatch::dispatch_unhandled_exception_filter`] redirects the
/// Win64 `CONTEXT` back to this landing pad, restores host TLS, and returns
/// [`GuestEntryOutcome::Faulted`].
pub fn run_guest_entry_catching_faults<F: FnOnce() -> u64>(f: F) -> GuestEntryOutcome {
    #[cfg(target_arch = "x86_64")]
    {
        struct ResetGuard {
            prev_env: *mut GuestJumpBuf,
            prev_armed: bool,
            prev_fault_info: Option<(u32, usize)>,
        }
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                GUEST_EXIT_ENV.with(|c| c.set(self.prev_env));
                GUEST_FAULT_RECOVERY_ARMED.with(|c| c.set(self.prev_armed));
                GUEST_FAULT_INFO.with(|c| c.set(self.prev_fault_info));
            }
        }
        let mut buf = GuestJumpBuf::default();
        let prev_env = GUEST_EXIT_ENV.with(|c| c.replace(&mut buf as *mut GuestJumpBuf));
        let prev_armed = GUEST_FAULT_RECOVERY_ARMED.with(|c| c.replace(true));
        let prev_fault_info = GUEST_FAULT_INFO.with(|c| c.replace(None));
        let _guard = ResetGuard {
            prev_env,
            prev_armed,
            prev_fault_info,
        };
        let res = {
            let _restore = crate::tls_bridge::GuestTlsExecScope::restore_on_drop();
            // SAFETY: `buf` is stack-pinned for the duration of `run_guest_entry_catching_faults`
            // and `nyxia_hle_setjmp` returns 0 on initial setup and 1 when resumed by `ExitProcess`
            // or `try_recover_unhandled_guest_fault`.
            if unsafe { nyxia_hle_setjmp(&mut buf) } == 0 {
                Some(f())
            } else {
                None
            }
        };
        // `_exec_scope` has dropped above, restoring host TLS before reading TLS state.
        match res {
            Some(code) => GuestEntryOutcome::Exited(code),
            None => match GUEST_FAULT_INFO.with(|c| c.get()) {
                Some((exception_code, rip)) => GuestEntryOutcome::Faulted {
                    exception_code,
                    rip,
                },
                None => GuestEntryOutcome::Exited(u64::from(GUEST_EXIT_CODE.with(|c| c.get()))),
            },
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        GuestEntryOutcome::Exited(f())
    }
}

/// Panic-free attempt to redirect an unhandled guest exception back to the active
/// [`run_guest_entry_catching_faults`] landing pad via `context_ptr`.
///
/// Returns `true` only when opt-in recovery is armed, a landing pad buffer is active,
/// and [`crate::exception_dispatch::write_guest_exit_context`] validated and wrote the
/// Win64 `CONTEXT`.
///
/// # Safety
///
/// On non-Windows targets, `context_ptr` must be null or writable for its declared
/// `ContextFlags` layout.
pub(crate) unsafe fn try_recover_unhandled_guest_fault(
    exception_code: u32,
    rip: usize,
    context_ptr: *mut std::ffi::c_void,
) -> bool {
    let armed = GUEST_FAULT_RECOVERY_ARMED
        .try_with(|c| c.get())
        .unwrap_or(false);
    if !armed {
        return false;
    }
    let env_ptr = GUEST_EXIT_ENV
        .try_with(|c| c.get())
        .unwrap_or(std::ptr::null_mut());
    if env_ptr.is_null() {
        return false;
    }
    // SAFETY: `env_ptr` points to a live stack-pinned `GuestJumpBuf` inside the enclosing
    // `run_guest_entry_catching_faults` call on this thread.
    let (rbx, rbp, rdi, rsi, r12, r13, r14, r15, rsp, saved_rip, mxcsr, xmm) = unsafe {
        let buf = &*env_ptr;
        (
            buf.rbx, buf.rbp, buf.rdi, buf.rsi, buf.r12, buf.r13, buf.r14, buf.r15, buf.rsp,
            buf.rip, buf.mxcsr, buf.xmm,
        )
    };
    // SAFETY: `write_guest_exit_context` validates alignment, writability, and flags on
    // Windows x86-64 before mutating any byte; caller upholds contract on other targets.
    let wrote = unsafe {
        crate::exception_dispatch::write_guest_exit_context(
            context_ptr,
            rbx,
            rbp,
            rdi,
            rsi,
            r12,
            r13,
            r14,
            r15,
            rsp,
            saved_rip,
            mxcsr,
            xmm,
        )
    };
    if !wrote {
        return false;
    }
    let _ = GUEST_FAULT_INFO.try_with(|c| c.set(Some((exception_code, rip))));
    true
}

#[cfg(test)]
pub(crate) fn active_guest_fault_info() -> Option<(u32, usize)> {
    GUEST_FAULT_INFO.with(|c| c.get())
}

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "tests/fault_recovery_isolation_tests.rs"]
mod fault_recovery_isolation_tests;

impl std::fmt::Debug for KernelContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelContext")
            .field("open_handles", &self.handles.len())
            .field(
                "guest_allocations",
                &self
                    .virtual_memory
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .allocations
                    .len(),
            )
            .field("loaded_modules", &self.modules.loaded_count())
            .field("heap_allocations", &self.heap.total_allocations())
            .finish()
    }
}

impl KernelContext {
    /// Create a new [`KernelContext`] over `vfs`, `memory`, and `clock` with an isolated
    /// ephemeral storage root directory for writable console virtual drives (`settings:`,
    /// `t:`, `p:`, `pls:`). The ephemeral directory is removed when the context is dropped.
    #[must_use]
    pub fn new(
        vfs: Arc<dyn TitleVfs>,
        memory: Arc<dyn HostMemory>,
        clock: Arc<dyn HostClock>,
    ) -> Arc<Self> {
        Self::new_inner(vfs, memory, clock, StorageRoot::ephemeral(), None)
    }

    /// Create a new [`KernelContext`] over `vfs`, `memory`, and `clock` backed by a caller-supplied
    /// persistent `storage_root` directory for writable console virtual drives (`settings:`, `t:`,
    /// `p:`, `pls:`). The directory is **not** removed when the context is dropped.
    #[must_use]
    pub fn with_storage_root(
        vfs: Arc<dyn TitleVfs>,
        memory: Arc<dyn HostMemory>,
        clock: Arc<dyn HostClock>,
        storage_root: PathBuf,
    ) -> Arc<Self> {
        Self::new_inner(
            vfs,
            memory,
            clock,
            StorageRoot::persistent(storage_root),
            None,
        )
    }

    /// Create a new [`KernelContext`] over `vfs`, `memory`, and `clock` backed by a caller-supplied
    /// persistent `storage_root` directory for writable console virtual drives and an optional
    /// session-scoped `gamesave_root` for `XGameSave` disk persistence.
    ///
    /// Neither directory is removed when the context is dropped. Scoping `gamesave_root` directly
    /// on the [`KernelContext`] isolates concurrent sessions from each other without relying on a
    /// process-global root guard.
    #[must_use]
    pub fn with_storage_roots(
        vfs: Arc<dyn TitleVfs>,
        memory: Arc<dyn HostMemory>,
        clock: Arc<dyn HostClock>,
        storage_root: PathBuf,
        gamesave_root: Option<PathBuf>,
    ) -> Arc<Self> {
        Self::new_inner(
            vfs,
            memory,
            clock,
            StorageRoot::persistent(storage_root),
            gamesave_root,
        )
    }

    /// Return the session-scoped `XGameSave` host persistence root for this context, if any.
    #[must_use]
    pub fn gamesave_root(&self) -> Option<&std::path::Path> {
        self.gamesave_root.as_deref()
    }

    fn new_inner(
        vfs: Arc<dyn TitleVfs>,
        memory: Arc<dyn HostMemory>,
        clock: Arc<dyn HostClock>,
        storage: StorageRoot,
        gamesave_root: Option<PathBuf>,
    ) -> Arc<Self> {
        crate::trace::init_diag_clock();
        let threads: Arc<dyn HostThread> = Arc::from(default_thread());
        let audio = Arc::new(
            RingBufferAudio::new(48_000, 2, 32_768).expect("valid 48kHz stereo ring buffer"),
        );
        let modules = ModuleManager::new(Self::default_exports(), LoadOptions::default());
        let virtual_memory = VirtualMemoryState::default();
        let guest_ledger = Arc::clone(&virtual_memory.ledger);
        Arc::new(Self {
            vfs,
            storage,
            gamesave_root,
            memory,
            clock,
            threads,
            input: Arc::new(VirtualInput::new()),
            audio,
            handles: HandleTable::new(),
            virtual_memory: RwLock::new(virtual_memory),
            guest_ledger,
            gpu_heap_allocator: OnceLock::new(),
            rebar_eligibility_mode: AtomicU8::new(RebarEligibilityMode::Graphics as u8),
            modules,
            tls: TlsManager::default(),
            heap: HeapManager::new(),
            critical_sections: Mutex::new(HashMap::new()),
            srw_locks: Mutex::new(HashMap::new()),
            cond_vars: Mutex::new(HashMap::new()),
            address_wait_table: AddressWaitTable::new(),
            user32: crate::user32::VirtualWindowManager::new(),
            exit_code: Mutex::new(None),
            stdout_log: Mutex::new(Vec::new()),
            stderr_log: Mutex::new(Vec::new()),
            debug_strings: Mutex::new(Vec::new()),
            command_line_a: b"nyxia-guest.exe\0".to_vec().into_boxed_slice(),
            command_line_w: "nyxia-guest.exe\0"
                .encode_utf16()
                .collect::<Vec<u16>>()
                .into_boxed_slice(),
            env_strings_w: "NYXIA=1\0\0"
                .encode_utf16()
                .collect::<Vec<u16>>()
                .into_boxed_slice(),
            fls_callbacks: Mutex::new(Vec::new()),
            fls_values: Mutex::new(HashMap::new()),
            unhandled_exception_filter: std::sync::atomic::AtomicUsize::new(0),
            unhandled_exception_filter_configured: AtomicBool::new(false),
            first_worker_fault: Mutex::new(None),
            worker_fault_count: AtomicU64::new(0),
            worker_fault_recovery: AtomicBool::new(false),
            shutdown_listeners: Mutex::new(Vec::new()),
            guest_affinity: crate::guest_cpu::Affinity::default(),
            console_model: AtomicU8::new(crate::console_model::default_console_model().as_u8()),
            console_model_asked: AtomicU8::new(0),
        })
    }

    /// Return the console model reported to the guest in this session.
    #[must_use]
    pub fn console_model(&self) -> crate::console_model::ConsoleModel {
        crate::console_model::ConsoleModel::from_u8(self.console_model.load(Ordering::Acquire))
    }

    /// Set the console model reported to the guest in this session (call before guest execution).
    pub fn set_console_model(&self, model: crate::console_model::ConsoleModel) {
        self.console_model.store(model.as_u8(), Ordering::Release);
    }

    /// Record that `source_bit` was queried in this session, returning `true` on the first query.
    pub(crate) fn mark_console_model_asked(&self, source_bit: u8) -> bool {
        self.console_model_asked
            .fetch_or(source_bit, Ordering::Relaxed)
            & source_bit
            == 0
    }

    /// Return the configured sandbox storage root path for writable console drives, if available.
    #[must_use]
    pub fn storage_root(&self) -> Option<&Path> {
        self.storage.root()
    }

    /// Access the virtual headless `user32.dll` window & message loop manager.
    #[must_use]
    pub const fn user32(&self) -> &crate::user32::VirtualWindowManager {
        &self.user32
    }

    /// Recorded guest exit code from `ExitProcess`, if called.
    #[must_use]
    pub fn exit_code(&self) -> Option<u32> {
        *self.exit_code.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Enable or disable context-level unhandled-fault recovery for newly spawned
    /// `CreateThread` worker threads.
    pub fn set_worker_fault_recovery(&self, enabled: bool) {
        self.worker_fault_recovery.store(enabled, Ordering::Release);
    }

    /// Whether context-level unhandled-fault recovery is enabled for newly spawned
    /// `CreateThread` worker threads.
    #[must_use]
    pub fn worker_fault_recovery(&self) -> bool {
        self.worker_fault_recovery.load(Ordering::Acquire)
    }

    /// Metadata for the first unhandled guest worker thread fault recorded on this context.
    #[must_use]
    pub fn first_worker_fault(&self) -> Option<GuestFaultInfo> {
        *self
            .first_worker_fault
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Total number of unhandled guest worker thread faults recovered on this context.
    #[must_use]
    pub fn worker_fault_count(&self) -> u64 {
        self.worker_fault_count.load(Ordering::Acquire)
    }

    pub(crate) fn should_catch_worker_faults(&self) -> bool {
        self.worker_fault_recovery.load(Ordering::Acquire)
            || GUEST_FAULT_RECOVERY_ARMED
                .try_with(|c| c.get())
                .unwrap_or(false)
    }

    pub(crate) fn record_worker_fault(&self, thread_id: u32, exception_code: u32, rip: usize) {
        let mut slot = self
            .first_worker_fault
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(GuestFaultInfo {
                thread_id,
                exception_code,
                rip,
            });
        }
        self.worker_fault_count.fetch_add(1, Ordering::Release);
    }

    /// Captured guest stdout bytes written via `WriteFile`/`WriteConsoleA`/`WriteConsoleW`.
    #[must_use]
    pub fn stdout_bytes(&self) -> Vec<u8> {
        self.stdout_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Captured guest stderr bytes written via `WriteFile`/`WriteConsoleA`/`WriteConsoleW`.
    #[must_use]
    pub fn stderr_bytes(&self) -> Vec<u8> {
        self.stderr_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Captured guest debug strings from `OutputDebugStringA`/`OutputDebugStringW`.
    #[must_use]
    pub fn debug_strings(&self) -> Vec<String> {
        self.debug_strings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Access the virtual gamepad/keyboard input backend.
    #[must_use]
    pub const fn input(&self) -> &Arc<VirtualInput> {
        &self.input
    }

    /// Access the shared host PCM audio ring buffer (`48 kHz`, stereo `f32`).
    #[must_use]
    pub const fn audio(&self) -> &Arc<RingBufferAudio> {
        &self.audio
    }

    /// Access the shared monotonic [`HostClock`].
    #[must_use]
    pub const fn clock(&self) -> &Arc<dyn HostClock> {
        &self.clock
    }

    /// Access the mounted [`TitleVfs`].
    #[must_use]
    pub const fn vfs(&self) -> &Arc<dyn TitleVfs> {
        &self.vfs
    }

    /// Access the multi-module PE32+ loader and runtime module registry.
    #[must_use]
    pub const fn modules(&self) -> &ModuleManager {
        &self.modules
    }

    /// Access the dynamic TLS slot manager.
    #[must_use]
    pub const fn tls(&self) -> &TlsManager {
        &self.tls
    }

    /// Access the guest process heap manager.
    #[must_use]
    pub const fn heap(&self) -> &HeapManager {
        &self.heap
    }

    /// Load a PE32+ executable or DLL (and its recursive guest DLL dependencies) from `vfs`,
    /// running static TLS callbacks and `DllMain(DLL_PROCESS_ATTACH)` in topological order.
    ///
    /// # Safety
    ///
    /// Mapped guest `DllMain` and TLS callback code must be valid `extern "win64"` machine code.
    pub unsafe fn load_module(
        &self,
        guest_path_or_name: &str,
        options: Option<LoadOptions>,
    ) -> HleResult<Arc<LoadedImage>> {
        // SAFETY: caller guarantees mapped guest initialization code is valid Win64 code.
        unsafe {
            self.modules
                .load_module(&*self.vfs, &self.memory, guest_path_or_name, options)
        }
    }

    /// Register a weak shutdown listener notified before guest modules are detached or unmapped.
    pub(crate) fn register_shutdown_listener(
        &self,
        listener: std::sync::Weak<dyn KernelShutdownListener>,
    ) {
        let mut guard = self
            .shutdown_listeners
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(listener);
    }

    /// Notify and drain all registered shutdown listeners.
    pub(crate) fn notify_shutdown_listeners(&self) {
        let listeners = {
            let mut guard = self
                .shutdown_listeners
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for weak in listeners {
            if let Some(listener) = weak.upgrade() {
                listener.on_kernel_shutdown();
            }
        }
    }

    /// Detach and unload all modules in reverse topological order (`DLL_PROCESS_DETACH`).
    ///
    /// # Safety
    ///
    /// Mapped guest `DllMain` and TLS callback code must be valid `extern "win64"` machine code.
    pub unsafe fn unload_modules(&self) {
        self.notify_shutdown_listeners();
        // SAFETY: caller guarantees mapped guest teardown code is valid Win64 code.
        unsafe { self.modules.detach_all() };
    }

    /// Unregister `.pdata` spans and unmap all loaded modules without invoking
    /// `DllMain(DLL_PROCESS_DETACH)` or static TLS detach callbacks.
    pub fn unload_without_detach(&self) {
        self.notify_shutdown_listeners();
        self.modules.unload_without_detach();
    }

    /// Bind `ctx` as the active thread-local context for `extern "win64"` HLE thunks
    /// until the returned [`KernelGuard`] is dropped.
    #[must_use]
    pub fn enter(ctx: &Arc<Self>) -> KernelGuard {
        ACTIVE_KERNEL.with(|stack| {
            stack.borrow_mut().push(Arc::clone(ctx));
        });
        KernelGuard { _private: () }
    }

    /// Access the thread-local active [`KernelContext`], if any.
    #[must_use]
    pub fn current() -> Option<Arc<Self>> {
        crate::tls_bridge::debug_check_host_tls("KernelContext::current");
        ACTIVE_KERNEL.with(|stack| stack.borrow().last().cloned())
    }

    /// Borrow the thread-local active [`KernelContext`] without cloning its [`Arc`].
    ///
    /// Callers must not call [`Self::enter`] or drop a [`KernelGuard`] inside `f`, since the
    /// thread-local context stack stays immutably borrowed for the duration of `f`.
    pub fn with_current<R>(f: impl FnOnce(&Self) -> R) -> Option<R> {
        crate::tls_bridge::debug_check_host_tls("KernelContext::with_current");
        ACTIVE_KERNEL.with(|stack| {
            let stack = stack.borrow();
            let ctx = stack.last()?;
            Some(f(ctx))
        })
    }

    /// Build an [`ExportRegistry`] populated with all clean-room Win64 kernel HLE thunks.
    #[must_use]
    pub fn default_exports() -> ExportRegistry {
        let mut reg = ExportRegistry::new();
        register_kernel_exports(&mut reg);
        reg
    }

    /// Access the underlying handle table.
    #[must_use]
    pub const fn handles(&self) -> &HandleTable {
        &self.handles
    }

    /// Number of active `VirtualAlloc` reservations tracked by this context.
    #[must_use]
    pub fn allocation_count(&self) -> usize {
        self.virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .allocations
            .len()
    }

    /// Guest `XInputGetState`.
    pub fn xinput_get_state(&self, user_index: u32) -> Result<XInputState, u32> {
        let Ok(slot) = u8::try_from(user_index) else {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        };
        let Ok(pad) = self.input.gamepad_state(slot) else {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        };
        if !pad.connected {
            return Err(ERROR_DEVICE_NOT_CONNECTED);
        }
        Ok(XInputState {
            dw_packet_number: pad.packet_number,
            gamepad: XInputGamepad {
                w_buttons: (pad.buttons & 0xFFFF) as u16,
                b_left_trigger: pad.left_trigger,
                b_right_trigger: pad.right_trigger,
                s_thumb_lx: pad.thumb_lx,
                s_thumb_ly: pad.thumb_ly,
                s_thumb_rx: pad.thumb_rx,
                s_thumb_ry: pad.thumb_ry,
            },
        })
    }

    /// Guest `XInputGetCapabilities`.
    pub fn xinput_get_capabilities(&self, user_index: u32) -> Result<XInputCapabilities, u32> {
        let state = self.xinput_get_state(user_index)?;
        Ok(XInputCapabilities {
            dev_type: 0x01,
            sub_type: 0x01,
            flags: 0,
            gamepad: state.gamepad,
            vibration: XInputVibration {
                w_left_motor_speed: 0xFFFF,
                w_right_motor_speed: 0xFFFF,
            },
        })
    }
}

impl Drop for KernelContext {
    fn drop(&mut self) {
        self.notify_shutdown_listeners();
        // SAFETY: `KernelContext` owns all loaded module images; detach remaining DLLs on teardown.
        unsafe { self.modules.detach_all() };
        let (reservations, external_retires) = {
            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let mut external = Vec::new();
            for (_, mut alloc) in std::mem::take(&mut guard.allocations) {
                if let Some(pair) = alloc.take_external_gpu_heap() {
                    external.push(pair);
                }
            }
            (std::mem::take(&mut guard.reservations), external)
        };
        for (_, reservation) in reservations {
            let _ = self.memory.free(reservation.region);
        }
        for (alloc, allocator) in external_retires {
            allocator.retire(alloc);
        }
    }
}

#[cfg(test)]
#[path = "tests/pin_tests.rs"]
mod pin_tests;

#[cfg(test)]
#[path = "tests/guest_allocation_runs_tests.rs"]
mod guest_allocation_runs_tests;

#[cfg(test)]
#[path = "tests/stack_floor_tests.rs"]
mod stack_floor_tests;

#[cfg(test)]
#[path = "tests/external_gpu_heap_tests.rs"]
mod external_gpu_heap_tests;

#[cfg(test)]
#[path = "tests/memory_ledger_tests.rs"]
mod memory_ledger_tests;
