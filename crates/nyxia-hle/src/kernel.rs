//! Core clean-room Win64 kernel HLE context (`KernelContext`) and `extern "win64"` ABI thunks.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use nyxia_os::{
    ALLOCATION_GRANULARITY, AddressWaitTable, EventResetMode, HostClock, HostEvent, HostMemory,
    HostMutex, HostSemaphore, HostThread, MemoryProtection, MultiWaitResult, RingBufferAudio,
    ThreadConfig, VirtualInput, VirtualRegion, WaitResult, Waitable, current_thread_id,
    default_thread, wait_multiple,
};
use nyxia_vfs::{TitleVfs, VfsError, normalize_path};

use crate::error::{HleError, HleResult};
use crate::exports::ExportRegistry;
use crate::handles::{
    FileHandleState, HandleTable, HleHandle, INVALID_HANDLE_VALUE, ThreadHandleState,
    WaitableHandle,
};
use crate::heap::HeapManager;
use crate::loader::{LoadOptions, LoadedImage};
use crate::modules::ModuleManager;
use crate::pe::ImportSymbol;
use crate::tls::{GuestStaticTlsGuard, TLS_OUT_OF_INDEXES, TlsManager};

/// Win32 `ERROR_SUCCESS`.
pub const ERROR_SUCCESS: u32 = 0;
/// Win32 `ERROR_FILE_NOT_FOUND`.
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
/// Win32 `ERROR_ACCESS_DENIED`.
pub const ERROR_ACCESS_DENIED: u32 = 5;
/// Win32 `ERROR_INVALID_HANDLE`.
pub const ERROR_INVALID_HANDLE: u32 = 6;
/// Win32 `ERROR_NOT_ENOUGH_MEMORY`.
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// Win32 `ERROR_INVALID_PARAMETER`.
pub const ERROR_INVALID_PARAMETER: u32 = 87;
/// Win32 `ERROR_HANDLE_EOF`.
pub const ERROR_HANDLE_EOF: u32 = 38;
/// Win32 `ERROR_NEGATIVE_SEEK`.
pub const ERROR_NEGATIVE_SEEK: u32 = 131;
/// Win32 `ERROR_ALREADY_EXISTS`.
pub const ERROR_ALREADY_EXISTS: u32 = 183;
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
/// Minimum host stack reservation enforced for guest threads spawned via `CreateThread`.
///
/// Unlike Win32/Xbox where `dwStackSize` is only an initial commit by default and OS/subsystem
/// calls switch to separate kernel stacks, Nyxia runs Rust HLE, host graphics calls, fault
/// handler stack guarantees, and zlib decompression directly on the guest thread's host stack.
/// `ThreadConfig::stack_size` caps the total host stack reservation, so honoring small guest
/// values (e.g. 64 KiB) causes immediate stack overflow inside deep HLE paths.
pub(crate) const MIN_GUEST_THREAD_STACK_BYTES: usize = 2 * 1024 * 1024;

/// Computes the effective host stack reservation for a guest-requested `dwStackSize`.
///
/// Clamps `0` (meaning "use default") and any smaller request up to
/// [`MIN_GUEST_THREAD_STACK_BYTES`], while preserving larger explicit requests.
#[must_use]
pub(crate) const fn effective_guest_thread_stack_size(requested: usize) -> usize {
    if requested < MIN_GUEST_THREAD_STACK_BYTES {
        MIN_GUEST_THREAD_STACK_BYTES
    } else {
        requested
    }
}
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

const SLOW_WAIT_THRESHOLD_US: u128 = 100_000; // 100 ms

/// Zero-overhead probe for instrumenting blocking synchronization waits.
///
/// When `stderr` tracing is disabled `start()` stores `None` and never calls `Instant::now()`.
struct WaitTraceProbe {
    started: Option<Instant>,
}

impl WaitTraceProbe {
    fn start() -> Self {
        Self {
            started: crate::trace::hle_trace_stderr_enabled().then(Instant::now),
        }
    }

    fn finish(&self) -> Option<u128> {
        self.started.map(|started| started.elapsed().as_micros())
    }
}

fn log_slow_wait_trace(
    waited_us: u128,
    timed_out: bool,
    failed: bool,
    timeout_ms: u32,
    render: impl FnOnce() -> String,
) {
    if (waited_us >= SLOW_WAIT_THRESHOLD_US || (timed_out && timeout_ms != 0) || failed)
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::SlowWait)
    {
        crate::trace::record_hle_call(render());
    }
}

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

/// Translate a guest Win32 path (e.g. `D:\data\hello.bin`, `G:/data/hello.bin`,
/// `\\?\D:\data\hello.bin`, or `data\hello.bin`) into a normalized [`TitleVfs`] path.
///
/// Rejects `..` traversal, NUL bytes, empty paths, and UNC network paths.
pub fn translate_guest_path(raw: &str) -> HleResult<String> {
    if raw.contains('\0') {
        return Err(HleError::InvalidArgument(
            "guest path contains NUL byte".into(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HleError::InvalidArgument("guest path is empty".into()));
    }

    let without_device_prefix = if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(r"\\.\") {
        rest
    } else if trimmed.starts_with(r"\\") || trimmed.starts_with("//") {
        return Err(HleError::InvalidArgument(format!(
            "unsupported UNC path: {raw}"
        )));
    } else {
        trimmed
    };

    let rel = if let Some(after_drive) = strip_drive_prefix(without_device_prefix) {
        after_drive
    } else {
        without_device_prefix
    };

    let norm = normalize_path(rel)?;
    if norm.is_empty() {
        return Err(HleError::InvalidArgument(format!(
            "guest path refers to VFS root rather than a file: {raw}"
        )));
    }
    Ok(norm)
}

fn strip_drive_prefix(path: &str) -> Option<&str> {
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let rest = &path[2..];
        Some(rest.trim_start_matches(['\\', '/']))
    } else {
        None
    }
}

#[derive(Debug)]
struct HostReservation {
    region: VirtualRegion,
    piece_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PageState {
    committed: bool,
    protection: u32,
}

impl PageState {
    const UNCOMMITTED: Self = Self {
        committed: false,
        protection: PAGE_NOACCESS,
    };
}

#[derive(Debug)]
struct GuestAllocation {
    region: VirtualRegion,
    reservation_base: usize,
    is_placeholder: bool,
    was_placeholder: bool,
    xmem_flags: u64,
    page_count: usize,
    /// Coalesced run-length map keyed by run start page index (`0 <= k < page_count`).
    ///
    /// Invariants:
    /// - When `page_count == 0`, `runs` is empty.
    /// - When `page_count > 0`, `0` is always a key, every key is `< page_count`,
    ///   and no two adjacent entries share the same [`PageState`].
    runs: BTreeMap<usize, PageState>,
    page_size: usize,
}

impl GuestAllocation {
    fn new_runs(page_count: usize, initial: PageState) -> BTreeMap<usize, PageState> {
        let mut runs = BTreeMap::new();
        if page_count > 0 {
            runs.insert(0, initial);
        }
        runs
    }

    fn placeholder(
        region: VirtualRegion,
        reservation_base: usize,
        page_size: usize,
        xmem_flags: u64,
    ) -> Self {
        let page_count = region.size() / page_size;
        Self {
            region,
            reservation_base,
            is_placeholder: true,
            was_placeholder: false,
            xmem_flags,
            page_count,
            runs: Self::new_runs(page_count, PageState::UNCOMMITTED),
            page_size,
        }
    }

    fn contains(&self, addr: usize, size: usize) -> bool {
        let base = self.region.base();
        let Some(end) = addr.checked_add(size) else {
            return false;
        };
        addr >= base && end <= base + self.region.size()
    }

    /// Return `(start_idx, end_idx, state)` for the coalesced run covering `page_idx` in O(log R).
    fn run_at(&self, page_idx: usize) -> (usize, usize, PageState) {
        debug_assert!(page_idx < self.page_count);
        let (&start, &state) = self
            .runs
            .range(..=page_idx)
            .next_back()
            .expect("non-empty GuestAllocation must contain a run covering page_idx");
        let end = self
            .runs
            .range((page_idx + 1)..)
            .next()
            .map_or(self.page_count, |(&next_start, _)| next_start);
        (start, end, state)
    }

    /// Set every page in `range` to `state`, maintaining run coalescing invariants.
    fn set_range_state(&mut self, range: std::ops::Range<usize>, state: PageState) {
        if range.start >= range.end {
            return;
        }
        debug_assert!(range.end <= self.page_count);
        if range.end < self.page_count {
            let trailing_state = self.run_at(range.end).2;
            self.runs.entry(range.end).or_insert(trailing_state);
        }
        let to_remove: Vec<usize> = self
            .runs
            .range(range.start..range.end)
            .map(|(&k, _)| k)
            .collect();
        for k in to_remove {
            self.runs.remove(&k);
        }
        let pred_matches = self
            .runs
            .range(..range.start)
            .next_back()
            .is_some_and(|(_, &s)| s == state);
        if !pred_matches {
            self.runs.insert(range.start, state);
        }
        if range.end < self.page_count && self.runs.get(&range.end).copied() == Some(state) {
            self.runs.remove(&range.end);
        }
    }

    /// Update `protection` for every page in `range` while preserving each run's `committed` flag,
    /// coalescing any newly identical adjacent runs, and returning the old protection at `range.start`.
    fn set_range_protection(&mut self, range: std::ops::Range<usize>, protection: u32) -> u32 {
        if range.start >= range.end {
            return if range.start < self.page_count {
                self.run_at(range.start).2.protection
            } else {
                PAGE_NOACCESS
            };
        }
        debug_assert!(range.end <= self.page_count);
        let old_start_state = self.run_at(range.start).2;
        let old_protection = old_start_state.protection;
        if range.end < self.page_count {
            let trailing_state = self.run_at(range.end).2;
            self.runs.entry(range.end).or_insert(trailing_state);
        }
        self.runs.entry(range.start).or_insert(old_start_state);

        let mut prev_state = self.runs.range(..range.start).next_back().map(|(_, &s)| s);
        let mut to_remove = Vec::new();
        for (&k, state) in self.runs.range_mut(range.start..range.end) {
            state.protection = protection;
            if prev_state == Some(*state) {
                to_remove.push(k);
            } else {
                prev_state = Some(*state);
            }
        }
        for k in to_remove {
            self.runs.remove(&k);
        }
        if range.end < self.page_count && prev_state == self.runs.get(&range.end).copied() {
            self.runs.remove(&range.end);
        }
        old_protection
    }

    /// Verify every run overlapping `range` is committed and CPU-readable in O(log R + touched runs).
    fn is_range_committed_and_readable(&self, range: std::ops::Range<usize>) -> bool {
        self.is_range_committed_with(range, is_readable_win32_protection)
    }

    /// Verify every run overlapping `range` is committed and CPU-writable in O(log R + touched runs).
    fn is_range_committed_and_writable(&self, range: std::ops::Range<usize>) -> bool {
        self.is_range_committed_with(range, is_writable_win32_protection)
    }

    fn is_range_committed_with(
        &self,
        range: std::ops::Range<usize>,
        pred: fn(u32) -> bool,
    ) -> bool {
        if range.start >= range.end {
            return true;
        }
        debug_assert!(range.end <= self.page_count);
        let Some((_, &first_state)) = self.runs.range(..=range.start).next_back() else {
            return false;
        };
        if !first_state.committed || !pred(first_state.protection) {
            return false;
        }
        self.runs
            .range((range.start + 1)..range.end)
            .all(|(_, &state)| state.committed && pred(state.protection))
    }

    /// Return `true` if any run overlapping `range` is committed in O(log R + touched runs).
    fn has_committed_in_range(&self, range: std::ops::Range<usize>) -> bool {
        if range.start >= range.end {
            return false;
        }
        debug_assert!(range.end <= self.page_count);
        if self
            .runs
            .range(..=range.start)
            .next_back()
            .is_some_and(|(_, &state)| state.committed)
        {
            return true;
        }
        self.runs
            .range((range.start + 1)..range.end)
            .any(|(_, &state)| state.committed)
    }

    fn has_committed_pages(&self) -> bool {
        self.runs.values().any(|s| s.committed)
    }

    fn reset_uncommitted(&mut self) {
        self.runs = Self::new_runs(self.page_count, PageState::UNCOMMITTED);
    }
}

fn is_readable_win32_protection(protect: u32) -> bool {
    let base = protect & 0xFF;
    base != 0 && base != PAGE_NOACCESS && base != PAGE_EXECUTE && (protect & PAGE_GUARD) == 0
}

fn is_writable_win32_protection(protect: u32) -> bool {
    matches!(
        protect & 0xFF,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    ) && (protect & PAGE_GUARD) == 0
}

#[derive(Debug, Clone, Copy)]
struct PinnedRange {
    id: u64,
    start: usize,
    end: usize,
    writable: bool,
}

#[derive(Debug, Default)]
struct VirtualMemoryState {
    allocations: BTreeMap<usize, GuestAllocation>,
    reservations: HashMap<usize, HostReservation>,
    pinned_ranges: Vec<PinnedRange>,
    next_pin_id: u64,
}

impl VirtualMemoryState {
    /// Locate the unique live allocation containing `[addr, addr + size)` in O(log N) time.
    ///
    /// Relies on the invariant that `allocations` is keyed by `alloc.region.base()` and all live
    /// allocation regions are pairwise disjoint.
    fn find_containing(&self, addr: usize, size: usize) -> Option<&GuestAllocation> {
        let (&base, alloc) = self.allocations.range(..=addr).next_back()?;
        debug_assert_eq!(base, alloc.region.base());
        alloc.contains(addr, size).then_some(alloc)
    }

    fn has_overlapping_pin(&self, start: usize, end: usize) -> bool {
        self.pinned_ranges
            .iter()
            .any(|pin| start < pin.end && pin.start < end)
    }

    fn has_overlapping_writable_pin(&self, start: usize, end: usize) -> bool {
        self.pinned_ranges
            .iter()
            .any(|pin| pin.writable && start < pin.end && pin.start < end)
    }

    fn insert_reservation_and_piece(&mut self, region: VirtualRegion, piece: GuestAllocation) {
        let host_base = region.base();
        self.reservations.insert(
            host_base,
            HostReservation {
                region,
                piece_count: 1,
            },
        );
        self.allocations.insert(piece.region.base(), piece);
    }

    fn remove_piece_and_release_if_last(
        &mut self,
        base: usize,
    ) -> Option<(GuestAllocation, Option<VirtualRegion>)> {
        let alloc = self.allocations.remove(&base)?;
        let reservation_base = alloc.reservation_base;
        let mut host_region_to_free = None;
        if let Some(reservation) = self.reservations.get_mut(&reservation_base) {
            reservation.piece_count = reservation.piece_count.saturating_sub(1);
            if reservation.piece_count == 0 {
                host_region_to_free = self
                    .reservations
                    .remove(&reservation_base)
                    .map(|reservation| reservation.region);
            }
        }
        Some((alloc, host_region_to_free))
    }
}

/// Lifetime guard pinning a committed, CPU-readable guest virtual-memory range against
/// `VirtualFree(MEM_DECOMMIT | MEM_RELEASE)` and `VirtualProtect` calls that revoke readability.
pub struct VirtualRangePin {
    state: Arc<RwLock<VirtualMemoryState>>,
    pin_id: u64,
}

impl Drop for VirtualRangePin {
    fn drop(&mut self) {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard
            .pinned_ranges
            .iter()
            .position(|pin| pin.id == self.pin_id)
        {
            guard.pinned_ranges.swap_remove(pos);
        }
    }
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

struct TlsExitNotifier {
    ctx: Arc<KernelContext>,
    notify_detach: bool,
}

impl Drop for TlsExitNotifier {
    fn drop(&mut self) {
        if !self.notify_detach {
            return;
        }
        self.ctx.modules().sync_active_guest_static_tls();
        // SAFETY: `notify_thread_tls(false)` runs while KernelContext and static TLS are active.
        unsafe { self.ctx.modules().notify_thread_tls(false) };
    }
}

/// Scoped worker-thread guard that enters [`KernelContext`], binds guest static TLS,
/// dispatches `DLL_THREAD_ATTACH`, and dispatches `DLL_THREAD_DETACH` on drop before
/// tearing down static TLS or the kernel context.
pub(crate) struct WorkerContextGuard {
    _tls_exit: TlsExitNotifier,
    _tls_guard: Option<GuestStaticTlsGuard>,
    _kernel_guard: KernelGuard,
}

impl WorkerContextGuard {
    pub(crate) fn enter(ctx: &Arc<KernelContext>) -> Self {
        let kernel_guard = KernelContext::enter(ctx);
        let tls_guard = ctx.modules().enter_guest_static_tls().ok();
        ctx.modules().sync_active_guest_static_tls();
        // SAFETY: `notify_thread_tls(true)` runs after entering KernelContext and static TLS.
        unsafe { ctx.modules().notify_thread_tls(true) };
        Self {
            _tls_exit: TlsExitNotifier {
                ctx: Arc::clone(ctx),
                notify_detach: true,
            },
            _tls_guard: tls_guard,
            _kernel_guard: kernel_guard,
        }
    }

    /// Enter [`KernelContext`] and bind guest static TLS without invoking `DLL_THREAD_ATTACH`.
    ///
    /// Callers that run `DLL_THREAD_ATTACH` inside a fault-catching landing pad should pair
    /// this with [`Self::skip_tls_detach`] if the guest callback faults.
    pub(crate) fn enter_without_tls_notify(ctx: &Arc<KernelContext>) -> Self {
        let kernel_guard = KernelContext::enter(ctx);
        let tls_guard = ctx.modules().enter_guest_static_tls().ok();
        ctx.modules().sync_active_guest_static_tls();
        Self {
            _tls_exit: TlsExitNotifier {
                ctx: Arc::clone(ctx),
                notify_detach: true,
            },
            _tls_guard: tls_guard,
            _kernel_guard: kernel_guard,
        }
    }

    /// Suppress `DLL_THREAD_DETACH` notification when this guard drops (e.g. after a recovered fault).
    pub(crate) fn skip_tls_detach(&mut self) {
        self._tls_exit.notify_detach = false;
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

#[derive(Debug, Default)]
struct SrwInner {
    readers: u32,
    writer: bool,
}

#[derive(Debug, Default)]
struct SrwLockState {
    inner: Mutex<SrwInner>,
    cv: Condvar,
}

impl SrwLockState {
    fn acquire_exclusive(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while g.writer || g.readers > 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.writer = true;
    }

    fn try_acquire_exclusive(&self) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.writer || g.readers > 0 {
            false
        } else {
            g.writer = true;
            true
        }
    }

    fn release_exclusive(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.writer = false;
        self.cv.notify_all();
    }

    fn acquire_shared(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while g.writer {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.readers = g.readers.saturating_add(1);
    }

    fn try_acquire_shared(&self) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.writer {
            false
        } else {
            g.readers = g.readers.saturating_add(1);
            true
        }
    }

    fn release_shared(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.readers = g.readers.saturating_sub(1);
        if g.readers == 0 {
            self.cv.notify_all();
        }
    }
}

#[derive(Debug)]
struct CondWaiter {
    woken: Mutex<bool>,
    cv: Condvar,
}

impl CondWaiter {
    fn new() -> Self {
        Self {
            woken: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn wake(&self) {
        let mut g = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        *g = true;
        self.cv.notify_one();
    }

    fn wait_timeout(&self, timeout: Option<Duration>) -> bool {
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut g = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        while !*g {
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    return false;
                }
                let (ng, res) = self
                    .cv
                    .wait_timeout(g, dl.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
                if *g {
                    return true;
                }
                if res.timed_out() {
                    return false;
                }
            } else {
                g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        true
    }
}

#[derive(Debug, Default)]
struct CondVarState {
    waiters: Mutex<VecDeque<Arc<CondWaiter>>>,
}

impl CondVarState {
    fn register_waiter(&self) -> Arc<CondWaiter> {
        let w = Arc::new(CondWaiter::new());
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(Arc::clone(&w));
        w
    }

    fn remove_waiter(&self, waiter: &Arc<CondWaiter>) {
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|entry| !Arc::ptr_eq(entry, waiter));
    }

    fn wake_one(&self) {
        let w = self
            .waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();
        if let Some(waiter) = w {
            waiter.wake();
        }
    }

    fn wake_all(&self) {
        let all: Vec<Arc<CondWaiter>> = self
            .waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        for waiter in all {
            waiter.wake();
        }
    }
}

/// Full geometry of the tracked guest `VirtualAlloc` allocation containing an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualAllocationInfo {
    /// Base address returned by the guest `VirtualAlloc` (64 KiB-aligned).
    pub allocation_base: usize,
    /// Full reserved size of that allocation in bytes (64 KiB-aligned).
    pub allocation_size: usize,
    /// Base address of the contiguous same-commit/same-protection run containing the queried address.
    pub region_base: usize,
    /// Size in bytes of that contiguous run.
    pub region_size: usize,
    /// Whether the page containing the queried address is committed.
    pub committed: bool,
    /// Win32 page protection bits of the page containing the queried address.
    pub protection: u32,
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
    memory: Arc<dyn HostMemory>,
    clock: Arc<dyn HostClock>,
    threads: Arc<dyn HostThread>,
    input: Arc<VirtualInput>,
    audio: Arc<RingBufferAudio>,
    handles: HandleTable,
    virtual_memory: Arc<RwLock<VirtualMemoryState>>,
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
            let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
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
            let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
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
mod fault_recovery_isolation_tests {
    use super::*;

    #[test]
    fn nested_run_guest_entry_disarms_and_restores_fault_recovery() {
        assert!(!GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
        let outcome = run_guest_entry_catching_faults(|| {
            assert!(GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
            let inner = run_guest_entry(|| {
                assert!(!GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
                123
            });
            assert_eq!(inner, 123);
            assert!(GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
            456
        });
        assert_eq!(outcome, GuestEntryOutcome::Exited(456));
        assert!(!GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
    }
}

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
    /// Create a new [`KernelContext`] over `vfs`, `memory`, and `clock`.
    #[must_use]
    pub fn new(
        vfs: Arc<dyn TitleVfs>,
        memory: Arc<dyn HostMemory>,
        clock: Arc<dyn HostClock>,
    ) -> Arc<Self> {
        let threads: Arc<dyn HostThread> = Arc::from(default_thread());
        let audio = Arc::new(
            RingBufferAudio::new(48_000, 2, 32_768).expect("valid 48kHz stereo ring buffer"),
        );
        let modules = ModuleManager::new(Self::default_exports(), LoadOptions::default());
        Arc::new(Self {
            vfs,
            memory,
            clock,
            threads,
            input: Arc::new(VirtualInput::new()),
            audio,
            handles: HandleTable::new(),
            virtual_memory: Arc::new(RwLock::new(VirtualMemoryState::default())),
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
        })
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

    /// Access the shared host virtual-memory backend used for large default allocations.
    #[must_use]
    pub(crate) fn host_memory(&self) -> Arc<dyn HostMemory> {
        Arc::clone(&self.memory)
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
        ACTIVE_KERNEL.with(|stack| stack.borrow().last().cloned())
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

    /// Open a read-only file from [`TitleVfs`] using guest path translation.
    ///
    /// Returns [`INVALID_HANDLE_VALUE`] on failure and updates `GetLastError`.
    pub fn create_file(
        &self,
        guest_path: &str,
        desired_access: u32,
        creation_disposition: u32,
    ) -> u64 {
        if (desired_access & GENERIC_WRITE) != 0
            || matches!(
                creation_disposition,
                CREATE_NEW | CREATE_ALWAYS | TRUNCATE_EXISTING
            )
        {
            set_last_error(ERROR_ACCESS_DENIED);
            return INVALID_HANDLE_VALUE;
        }
        if creation_disposition != 0
            && creation_disposition != OPEN_EXISTING
            && creation_disposition != OPEN_ALWAYS
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        }

        let norm = match translate_guest_path(guest_path) {
            Ok(p) => p,
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            }
        };

        match self.vfs.open(&norm) {
            Ok(vfs_handle) => {
                let handle = self
                    .handles
                    .insert_file(Arc::new(FileHandleState::new(vfs_handle, norm)));
                let err = if creation_disposition == OPEN_ALWAYS {
                    ERROR_ALREADY_EXISTS
                } else {
                    ERROR_SUCCESS
                };
                set_last_error(err);
                handle.raw()
            }
            Err(VfsError::NotFound(_)) => {
                set_last_error(ERROR_FILE_NOT_FOUND);
                INVALID_HANDLE_VALUE
            }
            Err(_) => {
                set_last_error(ERROR_ACCESS_DENIED);
                INVALID_HANDLE_VALUE
            }
        }
    }

    /// Read up to `buf.len()` bytes sequentially from file `handle`, advancing its cursor.
    pub fn read_file(&self, handle: u64, buf: &mut [u8]) -> HleResult<u32> {
        let h = HleHandle::from_raw(handle);
        let read = self.handles.get_file(h).and_then(|state| {
            state.with_cursor_mut(|cur| {
                if buf.is_empty() || *cur >= state.size {
                    return Ok(0u32);
                }
                let n = self.vfs.read_at(&state.vfs_handle, *cur, buf)?;
                let bytes_read = u32::try_from(n)
                    .map_err(|_| HleError::InvalidArgument("read size exceeds u32".into()))?;
                *cur = cur.saturating_add(n as u64);
                Ok(bytes_read)
            })
        });
        match &read {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        read
    }

    /// Read up to `buf.len()` bytes from file `handle` at explicit byte `offset`
    /// without mutating the sequential read cursor.
    ///
    /// Returns `(bytes_read, is_eof)` where `is_eof` is `true` when `offset >= size`
    /// and `!buf.is_empty()`.
    pub fn read_file_at(&self, handle: u64, offset: u64, buf: &mut [u8]) -> HleResult<(u32, bool)> {
        let h = HleHandle::from_raw(handle);
        let read = self.handles.get_file(h).and_then(|state| {
            if buf.is_empty() {
                return Ok((0u32, false));
            }
            if offset >= state.size {
                return Ok((0u32, true));
            }
            let n = self.vfs.read_at(&state.vfs_handle, offset, buf)?;
            let bytes_read = u32::try_from(n)
                .map_err(|_| HleError::InvalidArgument("read size exceeds u32".into()))?;
            Ok((bytes_read, false))
        });
        match &read {
            Ok((_, true)) => set_last_error(ERROR_HANDLE_EOF),
            Ok((_, false)) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        read
    }

    /// Reposition the sequential read cursor of file `handle`.
    pub fn set_file_pointer_ex(
        &self,
        handle: u64,
        distance: i64,
        move_method: u32,
    ) -> HleResult<u64> {
        let h = HleHandle::from_raw(handle);
        let res = self.handles.get_file(h).and_then(|state| {
            state.with_cursor_mut(|cur| {
                let anchor = match move_method {
                    FILE_BEGIN => 0i128,
                    FILE_CURRENT => i128::from(*cur),
                    FILE_END => i128::from(state.size),
                    _ => {
                        return Err(HleError::InvalidArgument(format!(
                            "unsupported move_method {move_method}"
                        )));
                    }
                };
                let target = anchor + i128::from(distance);
                if target < 0 {
                    return Err(HleError::InvalidArgument("negative file seek".into()));
                }
                let next = u64::try_from(target)
                    .map_err(|_| HleError::InvalidArgument("file seek offset overflow".into()))?;
                *cur = next;
                Ok(next)
            })
        });
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(HleError::InvalidArgument(msg)) if msg.contains("negative") => {
                set_last_error(ERROR_NEGATIVE_SEEK);
            }
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        res
    }

    /// Query the byte length of opened file `handle`.
    pub fn get_file_size_ex(&self, handle: u64) -> HleResult<u64> {
        let h = HleHandle::from_raw(handle);
        let res = self.handles.get_file(h).map(|state| state.size);
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        res
    }

    /// Close an open file or event handle.
    pub fn close_handle(&self, handle: u64) -> HleResult<()> {
        let res = self.handles.close(HleHandle::from_raw(handle));
        match &res {
            Ok(()) => set_last_error(ERROR_SUCCESS),
            Err(_) => set_last_error(ERROR_INVALID_HANDLE),
        }
        res
    }

    /// Guest `VirtualAlloc` implementation backed by [`HostMemory`].
    ///
    /// Returns the base virtual address on success, or `0` on failure.
    pub fn virtual_alloc(
        &self,
        addr: usize,
        size: usize,
        alloc_type: u32,
        win32_protect: u32,
    ) -> usize {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(prot) = win32_to_memory_protection(win32_protect) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let wants_reserve = (alloc_type & MEM_RESERVE) != 0;
        let wants_commit = (alloc_type & MEM_COMMIT) != 0;
        if !wants_reserve && !wants_commit {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let page_size = self.memory.page_size();

        if wants_reserve || addr == 0 {
            let reserve_size = match align_up_usize(size, ALLOCATION_GRANULARITY) {
                Some(s) => s,
                None => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
            let hint = if addr != 0 { Some(addr) } else { None };
            let region = match self
                .memory
                .reserve_at(hint, reserve_size, ALLOCATION_GRANULARITY)
            {
                Ok(r) => r,
                Err(_) => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
            let base = region.base();
            let host_size = region.size();
            let write_watch = region.is_write_watched();
            let page_count = host_size / page_size;
            let mut piece = GuestAllocation {
                region: VirtualRegion::from_raw(base, host_size, write_watch),
                reservation_base: base,
                is_placeholder: false,
                was_placeholder: false,
                xmem_flags: 0,
                page_count,
                runs: GuestAllocation::new_runs(page_count, PageState::UNCOMMITTED),
                page_size,
            };

            if wants_commit {
                let commit_size = match align_up_usize(size, page_size) {
                    Some(s) => s.min(host_size),
                    None => {
                        let _ = self.memory.free(region);
                        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                        return 0;
                    }
                };
                if self
                    .memory
                    .commit(&piece.region, 0, commit_size, prot)
                    .is_err()
                {
                    let _ = self.memory.free(region);
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
                let committed_pages = commit_size / page_size;
                piece.set_range_state(
                    0..committed_pages,
                    PageState {
                        committed: true,
                        protection: win32_protect,
                    },
                );
            }

            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard.insert_reservation_and_piece(region, piece);
            set_last_error(ERROR_SUCCESS);
            return base;
        }

        // Commit inside an existing guest reservation piece.
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let (target_base, page_start, page_end, is_placeholder) = {
            let Some(alloc) = guard.find_containing(addr, size) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return 0;
            };
            let base = alloc.region.base();
            let page_start = align_down_usize(addr - base, alloc.page_size);
            let page_end = match align_up_usize((addr - base) + size, alloc.page_size) {
                Some(e) if e <= alloc.region.size() => e,
                _ => {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return 0;
                }
            };
            (base, page_start, page_end, alloc.is_placeholder)
        };
        if is_placeholder {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        if (!is_readable_win32_protection(win32_protect)
            && guard.has_overlapping_pin(target_base + page_start, target_base + page_end))
            || (!is_writable_win32_protection(win32_protect)
                && guard
                    .has_overlapping_writable_pin(target_base + page_start, target_base + page_end))
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        let Some(alloc) = guard.allocations.get_mut(&target_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        };
        let commit_len = page_end - page_start;
        if self
            .memory
            .commit(&alloc.region, page_start, commit_len, prot)
            .is_err()
        {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        let first_idx = page_start / alloc.page_size;
        let last_idx = page_end / alloc.page_size;
        alloc.set_range_state(
            first_idx..last_idx,
            PageState {
                committed: true,
                protection: win32_protect,
            },
        );
        set_last_error(ERROR_SUCCESS);
        target_base + page_start
    }

    /// Reserve a placeholder address range for `XMemVirtualAlloc` with
    /// `MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`.
    ///
    /// Placeholder pages are reserved and uncommitted (`PAGE_NOACCESS`) until replaced.
    pub fn virtual_alloc_placeholder(&self, addr: usize, size: usize, xmem_flags: u64) -> usize {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if addr != 0 && !addr.is_multiple_of(ALLOCATION_GRANULARITY) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(reserve_size) = align_up_usize(size, ALLOCATION_GRANULARITY) else {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        };
        let hint = if addr != 0 { Some(addr) } else { None };
        let region = match self
            .memory
            .reserve_at(hint, reserve_size, ALLOCATION_GRANULARITY)
        {
            Ok(region) => region,
            Err(_) => {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return 0;
            }
        };
        let base = region.base();
        let host_size = region.size();
        let write_watch = region.is_write_watched();
        let page_size = self.memory.page_size();
        let piece = GuestAllocation::placeholder(
            VirtualRegion::from_raw(base, host_size, write_watch),
            base,
            page_size,
            xmem_flags,
        );
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert_reservation_and_piece(region, piece);
        set_last_error(ERROR_SUCCESS);
        base
    }

    /// Replace an exact placeholder piece for `XMemVirtualAlloc` with
    /// `MEM_REPLACE_PLACEHOLDER`. Returns the base address on success, or `0` on failure.
    pub fn virtual_replace_placeholder(
        &self,
        addr: usize,
        size: usize,
        alloc_type: u32,
        win32_protect: u32,
        xmem_flags: u64,
    ) -> usize {
        if addr == 0 || size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let wants_commit = (alloc_type & MEM_COMMIT) != 0;
        let prot = if wants_commit {
            match win32_to_memory_protection(win32_protect) {
                Some(prot) => prot,
                None => {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
            }
        } else {
            MemoryProtection::NoAccess
        };
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let Some(alloc) = guard.allocations.get_mut(&addr) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        };
        if !alloc.is_placeholder || alloc.region.base() != addr || alloc.region.size() != size {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        if wants_commit {
            if self.memory.commit(&alloc.region, 0, size, prot).is_err() {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return 0;
            }
            let pages = size / alloc.page_size;
            alloc.set_range_state(
                0..pages,
                PageState {
                    committed: true,
                    protection: win32_protect,
                },
            );
        }
        alloc.is_placeholder = false;
        alloc.was_placeholder = true;
        alloc.xmem_flags = xmem_flags;
        set_last_error(ERROR_SUCCESS);
        addr
    }

    /// Query the tracked virtual memory region containing `addr`.
    ///
    /// Returns `(region_base, allocation_base, region_size, is_committed, win32_protect)`
    /// for the contiguous sub-range of pages sharing the same commit state and protection.
    #[must_use]
    pub fn query_virtual_region(&self, addr: usize) -> Option<(usize, usize, usize, bool, u32)> {
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let alloc = guard.find_containing(addr, 1)?;
        let base = alloc.region.base();
        let page_idx = (addr - base) / alloc.page_size;
        let (start_idx, end_idx, state) = alloc.run_at(page_idx);
        let region_base = base + start_idx * alloc.page_size;
        let region_size = (end_idx - start_idx) * alloc.page_size;
        Some((
            region_base,
            base,
            region_size,
            state.committed,
            state.protection,
        ))
    }

    /// Query the full tracked `VirtualAlloc` allocation containing `addr`.
    ///
    /// Returns `None` when `addr` is outside every live guest allocation.
    #[must_use]
    pub fn query_virtual_allocation(&self, addr: usize) -> Option<VirtualAllocationInfo> {
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let alloc = guard.find_containing(addr, 1)?;
        let base = alloc.region.base();
        let page_idx = (addr - base) / alloc.page_size;
        let (start_idx, end_idx, state) = alloc.run_at(page_idx);
        let region_base = base + start_idx * alloc.page_size;
        let region_size = (end_idx - start_idx) * alloc.page_size;
        Some(VirtualAllocationInfo {
            allocation_base: base,
            allocation_size: alloc.region.size(),
            region_base,
            region_size,
            committed: state.committed,
            protection: state.protection,
        })
    }

    /// Pin `[addr .. addr + size)` if it is completely covered by non-placeholder committed,
    /// CPU-readable guest virtual pages.
    ///
    /// While the returned [`VirtualRangePin`] is alive, `virtual_free` (`MEM_DECOMMIT` /
    /// `MEM_RELEASE` / `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`) and `virtual_protect` calls that
    /// revoke CPU readability fail closed with `ERROR_INVALID_ADDRESS` for any overlapping range.
    #[must_use]
    pub fn pin_virtual_range(&self, addr: usize, size: usize) -> Option<VirtualRangePin> {
        self.pin_virtual_range_inner(addr, size, false)
    }

    /// Pin `[addr .. addr + size)` if it is completely covered by committed, CPU-writable guest
    /// virtual pages.
    ///
    /// While the returned [`VirtualRangePin`] is alive, `virtual_free`, `virtual_protect`, and
    /// `virtual_alloc` recommit calls that decommit, release, or revoke writability fail closed
    /// with `ERROR_INVALID_ADDRESS` for any overlapping range.
    #[must_use]
    pub fn pin_virtual_range_writable(&self, addr: usize, size: usize) -> Option<VirtualRangePin> {
        self.pin_virtual_range_inner(addr, size, true)
    }

    fn pin_virtual_range_inner(
        &self,
        addr: usize,
        size: usize,
        writable: bool,
    ) -> Option<VirtualRangePin> {
        if addr == 0 || size == 0 {
            return None;
        }
        let end = addr.checked_add(size)?;
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let mut cursor = addr;
        while cursor < end {
            let alloc = guard.find_containing(cursor, 1)?;
            if alloc.is_placeholder {
                return None;
            }
            let base = alloc.region.base();
            let alloc_end = base.checked_add(alloc.region.size())?;
            let chunk_end = end.min(alloc_end);
            let first_page = (cursor - base) / alloc.page_size;
            let last_page = (chunk_end - base).div_ceil(alloc.page_size);
            let valid = if writable {
                alloc.is_range_committed_and_writable(first_page..last_page)
            } else {
                alloc.is_range_committed_and_readable(first_page..last_page)
            };
            if !valid {
                return None;
            }
            if chunk_end <= cursor {
                return None;
            }
            cursor = chunk_end;
        }
        guard.next_pin_id = guard.next_pin_id.wrapping_add(1);
        if guard.next_pin_id == 0 {
            guard.next_pin_id = 1;
        }
        let pin_id = guard.next_pin_id;
        guard.pinned_ranges.push(PinnedRange {
            id: pin_id,
            start: addr,
            end,
            writable,
        });
        Some(VirtualRangePin {
            state: Arc::clone(&self.virtual_memory),
            pin_id,
        })
    }

    /// Guest `VirtualProtect` implementation returning the previous Win32 protection bits.
    pub fn virtual_protect(&self, addr: usize, size: usize, new_protect: u32) -> HleResult<u32> {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(
                "VirtualProtect size must be non-zero".into(),
            ));
        }
        let Some(prot) = win32_to_memory_protection(new_protect) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(format!(
                "unsupported Win32 protection {new_protect:#x}"
            )));
        };

        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let (target_base, page_start, page_end, is_placeholder) = {
            let Some(alloc) = guard.find_containing(addr, size) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return Err(HleError::InvalidArgument(
                    "address range does not belong to any guest allocation".into(),
                ));
            };
            let base = alloc.region.base();
            let page_start = align_down_usize(addr - base, alloc.page_size);
            let page_end = align_up_usize((addr - base) + size, alloc.page_size)
                .filter(|&e| e <= alloc.region.size())
                .ok_or_else(|| {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    HleError::InvalidArgument("VirtualProtect range overflow".into())
                })?;
            (base, page_start, page_end, alloc.is_placeholder)
        };
        if is_placeholder {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "cannot protect placeholder pages before replacement".into(),
            ));
        }
        if !is_readable_win32_protection(new_protect)
            && guard.has_overlapping_pin(target_base + page_start, target_base + page_end)
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "cannot revoke readability on a pinned guest allocation".into(),
            ));
        }
        if !is_writable_win32_protection(new_protect)
            && guard.has_overlapping_writable_pin(target_base + page_start, target_base + page_end)
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "cannot revoke writability on a writable-pinned guest allocation".into(),
            ));
        }
        let Some(alloc) = guard.allocations.get_mut(&target_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "address range does not belong to any guest allocation".into(),
            ));
        };

        self.memory
            .protect(&alloc.region, page_start, page_end - page_start, prot)?;
        let first_idx = page_start / alloc.page_size;
        let last_idx = page_end / alloc.page_size;
        let old = alloc.set_range_protection(first_idx..last_idx, new_protect);
        set_last_error(ERROR_SUCCESS);
        Ok(old)
    }

    /// Guest `VirtualFree` implementation (`MEM_RELEASE`, `MEM_DECOMMIT`, and placeholder
    /// split/coalesce/free-back modifiers).
    pub fn virtual_free(&self, addr: usize, size: usize, free_type: u32) -> bool {
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());

        if free_type == MEM_RELEASE {
            if size != 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some((alloc_base, alloc_end)) = guard
                .allocations
                .get(&addr)
                .map(|a| (a.region.base(), a.region.base() + a.region.size()))
            else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if guard.has_overlapping_pin(alloc_base, alloc_end) {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let Some((_alloc, host_region_to_free)) = guard.remove_piece_and_release_if_last(addr)
            else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            drop(guard);
            if let Some(region) = host_region_to_free
                && self.memory.free(region).is_err()
            {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        if free_type == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) {
            let Some(alloc) = guard.allocations.get(&addr) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if alloc.region.base() != addr {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            if alloc.is_placeholder {
                if size == 0
                    || !size.is_multiple_of(ALLOCATION_GRANULARITY)
                    || size >= alloc.region.size()
                {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return false;
                }
                let total_size = alloc.region.size();
                let reservation_base = alloc.reservation_base;
                let page_size = alloc.page_size;
                let xmem_flags = alloc.xmem_flags;
                let write_watch = alloc.region.is_write_watched();
                let upper_base = addr + size;

                guard.allocations.remove(&addr);
                guard.allocations.insert(
                    addr,
                    GuestAllocation::placeholder(
                        VirtualRegion::from_raw(addr, size, write_watch),
                        reservation_base,
                        page_size,
                        xmem_flags,
                    ),
                );
                guard.allocations.insert(
                    upper_base,
                    GuestAllocation::placeholder(
                        VirtualRegion::from_raw(upper_base, total_size - size, write_watch),
                        reservation_base,
                        page_size,
                        xmem_flags,
                    ),
                );
                if let Some(reservation) = guard.reservations.get_mut(&reservation_base) {
                    reservation.piece_count = reservation.piece_count.saturating_add(1);
                }
                set_last_error(ERROR_SUCCESS);
                return true;
            }
            if size == 0 && alloc.was_placeholder {
                let total_size = alloc.region.size();
                let write_watch = alloc.region.is_write_watched();
                let needs_decommit = alloc.has_committed_pages();
                if guard.has_overlapping_pin(addr, addr + total_size) {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                }
                let region = VirtualRegion::from_raw(addr, total_size, write_watch);
                if needs_decommit && self.memory.decommit(&region, 0, total_size).is_err() {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                }
                if let Some(alloc_mut) = guard.allocations.get_mut(&addr) {
                    alloc_mut.reset_uncommitted();
                    alloc_mut.is_placeholder = true;
                    alloc_mut.was_placeholder = false;
                }
                set_last_error(ERROR_SUCCESS);
                return true;
            }
            set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }

        if free_type == (MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) {
            if size == 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some(first) = guard.allocations.get(&addr) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if !first.is_placeholder || first.region.base() != addr {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let reservation_base = first.reservation_base;
            let page_size = first.page_size;
            let xmem_flags = first.xmem_flags;
            let write_watch = first.region.is_write_watched();

            let mut pieces: Vec<(usize, usize)> = Vec::new();
            let mut cursor = addr;
            let mut remaining = size;
            loop {
                let Some(piece) = guard.allocations.get(&cursor) else {
                    break;
                };
                if !piece.is_placeholder || piece.reservation_base != reservation_base {
                    break;
                }
                let piece_size = piece.region.size();
                if piece_size > remaining {
                    break;
                }
                pieces.push((cursor, piece_size));
                if piece_size == remaining {
                    remaining = 0;
                    break;
                }
                remaining -= piece_size;
                let Some(next) = cursor.checked_add(piece_size) else {
                    remaining = usize::MAX;
                    break;
                };
                cursor = next;
            }
            if remaining != 0 || pieces.len() < 2 {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            for &(piece_base, _) in &pieces {
                guard.allocations.remove(&piece_base);
            }
            let combined = GuestAllocation::placeholder(
                VirtualRegion::from_raw(addr, size, write_watch),
                reservation_base,
                page_size,
                xmem_flags,
            );
            guard.allocations.insert(addr, combined);
            if let Some(reservation) = guard.reservations.get_mut(&reservation_base) {
                reservation.piece_count = reservation
                    .piece_count
                    .saturating_sub(pieces.len().saturating_sub(1));
            }
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        if free_type == MEM_DECOMMIT {
            if size == 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some((base, page_start, page_end, is_placeholder)) =
                guard.find_containing(addr, size).and_then(|alloc| {
                    let base = alloc.region.base();
                    let page_start = align_down_usize(addr - base, alloc.page_size);
                    let page_end = align_up_usize((addr - base) + size, alloc.page_size)
                        .filter(|&e| e <= alloc.region.size())?;
                    Some((base, page_start, page_end, alloc.is_placeholder))
                })
            else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if is_placeholder {
                set_last_error(ERROR_SUCCESS);
                return true;
            }
            if guard.has_overlapping_pin(base + page_start, base + page_end) {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let Some(alloc) = guard.allocations.get_mut(&base) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            let first_idx = page_start / alloc.page_size;
            let last_idx = page_end / alloc.page_size;
            if !alloc.has_committed_in_range(first_idx..last_idx) {
                set_last_error(ERROR_SUCCESS);
                return true;
            }
            if self
                .memory
                .decommit(&alloc.region, page_start, page_end - page_start)
                .is_err()
            {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            alloc.set_range_state(first_idx..last_idx, PageState::UNCOMMITTED);
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        set_last_error(ERROR_INVALID_PARAMETER);
        false
    }

    /// Guest `QueryPerformanceCounter`.
    #[must_use]
    pub fn query_performance_counter(&self) -> u64 {
        self.clock.now_ticks()
    }

    /// Guest `QueryPerformanceFrequency`.
    #[must_use]
    pub fn query_performance_frequency(&self) -> u64 {
        self.clock.frequency_hz()
    }

    /// Guest `Sleep`.
    pub fn sleep_ms(&self, millis: u32) {
        self.clock.sleep(Duration::from_millis(u64::from(millis)));
    }

    /// Guest `CreateEventA` (unnamed synchronization event).
    pub fn create_event(&self, manual_reset: bool, initial_state: bool) -> u64 {
        let mode = if manual_reset {
            EventResetMode::Manual
        } else {
            EventResetMode::Auto
        };
        let event = Arc::new(HostEvent::new(mode, initial_state));
        let h = self.handles.insert_event(event);
        set_last_error(ERROR_SUCCESS);
        h.raw()
    }

    /// Guest `SetEvent`.
    pub fn set_event(&self, handle: u64) -> HleResult<()> {
        let ev = self.handles.get_event(HleHandle::from_raw(handle))?;
        ev.set();
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    /// Guest `ResetEvent`.
    pub fn reset_event(&self, handle: u64) -> HleResult<()> {
        let ev = self.handles.get_event(HleHandle::from_raw(handle))?;
        ev.reset();
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    /// Guest `WaitForSingleObject` returning `WAIT_OBJECT_0`, `WAIT_TIMEOUT`, or `WAIT_FAILED`.
    ///
    /// Supports Event, Thread, Semaphore, and Mutex handles.
    pub fn wait_for_single_object(&self, handle: u64, timeout_ms: u32) -> u32 {
        let probe = WaitTraceProbe::start();
        let Ok(waitable) = self.handles.get_waitable(HleHandle::from_raw(handle)) else {
            set_last_error(ERROR_INVALID_HANDLE);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "WaitForSingleObject(h={handle:#x}, timeout_ms={timeout_ms}) -> result={WAIT_FAILED:#x} (waited_us=0)"
                    )
                });
            }
            return WAIT_FAILED;
        };
        let timeout = if timeout_ms == INFINITE {
            None
        } else {
            Some(Duration::from_millis(u64::from(timeout_ms)))
        };
        let w = as_os_waitable(&waitable);
        let result = match wait_multiple(&[w], false, timeout) {
            Ok(MultiWaitResult::Signaled(_)) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_OBJECT_0
            }
            Ok(MultiWaitResult::TimedOut) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_TIMEOUT
            }
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                WAIT_FAILED
            }
        };
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(
                waited_us,
                result == WAIT_TIMEOUT,
                result == WAIT_FAILED,
                timeout_ms,
                || {
                    format!(
                        "WaitForSingleObject(h={handle:#x}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited_us})"
                    )
                },
            );
        }
        result
    }

    /// Guest `WaitForMultipleObjects` across Event, Thread, Semaphore, and Mutex handles.
    pub fn wait_for_multiple_objects(
        &self,
        handles: &[u64],
        wait_all: bool,
        timeout_ms: u32,
    ) -> u32 {
        let probe = WaitTraceProbe::start();
        let count = handles.len();
        let h0 = handles.first().copied();
        let render = |result: u32, waited_us: u128| -> String {
            match h0 {
                Some(h0) => format!(
                    "WaitForMultipleObjects(count={count}, wait_all={wait_all}, h0={h0:#x}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited_us})"
                ),
                None => format!(
                    "WaitForMultipleObjects(count={count}, wait_all={wait_all}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited_us})"
                ),
            }
        };
        if handles.is_empty() || handles.len() > MAXIMUM_WAIT_OBJECTS {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || render(WAIT_FAILED, 0));
            }
            return WAIT_FAILED;
        }
        let mut owned = Vec::with_capacity(handles.len());
        for &raw in handles {
            let Ok(w) = self.handles.get_waitable(HleHandle::from_raw(raw)) else {
                set_last_error(ERROR_INVALID_HANDLE);
                if probe.finish().is_some() {
                    log_slow_wait_trace(0, false, true, timeout_ms, || render(WAIT_FAILED, 0));
                }
                return WAIT_FAILED;
            };
            owned.push(w);
        }
        let waitables: Vec<Waitable<'_>> = owned.iter().map(as_os_waitable).collect();
        let timeout = if timeout_ms == INFINITE {
            None
        } else {
            Some(Duration::from_millis(u64::from(timeout_ms)))
        };
        let result = match wait_multiple(&waitables, wait_all, timeout) {
            Ok(MultiWaitResult::Signaled(idx)) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_OBJECT_0.saturating_add(idx as u32)
            }
            Ok(MultiWaitResult::TimedOut) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_TIMEOUT
            }
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                WAIT_FAILED
            }
        };
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(
                waited_us,
                result == WAIT_TIMEOUT,
                result == WAIT_FAILED,
                timeout_ms,
                || render(result, waited_us),
            );
        }
        result
    }

    /// Guest `CreateThread` over [`HostThread`], propagating this [`KernelContext`]
    /// into the spawned guest thread automatically.
    ///
    /// Returns `(handle, thread_id)` on success.
    ///
    /// # Safety
    ///
    /// `start_address` must point to valid AMD64 machine code implementing
    /// `extern "win64" fn(usize) -> u32`.
    pub unsafe fn create_thread(
        self: &Arc<Self>,
        stack_size: usize,
        start_address: usize,
        parameter: usize,
        creation_flags: u32,
    ) -> HleResult<(u64, u32)> {
        if start_address == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(
                "CreateThread start_address cannot be null".into(),
            ));
        }
        if let Err(err) = crate::error::require_x86_64_guest_execution() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(err);
        }

        let suspended = (creation_flags & CREATE_SUSPENDED) != 0;
        let done_event = Arc::new(HostEvent::new(EventResetMode::Manual, false));
        let start_gate = suspended.then(|| Arc::new(HostEvent::new(EventResetMode::Manual, false)));

        let state = Arc::new(ThreadHandleState {
            thread_id: AtomicU64::new(0),
            exit_code: AtomicU32::new(STILL_ACTIVE),
            finished: AtomicBool::new(false),
            done_event,
            start_gate: start_gate.clone(),
            suspend_count: Mutex::new(u32::from(suspended)),
            join_handle: Mutex::new(None),
        });

        let catch_faults = self.should_catch_worker_faults();

        let ctx_child = Arc::clone(self);
        let state_child = Arc::clone(&state);

        struct ThreadCleanup {
            ctx: Arc<KernelContext>,
            state: Arc<ThreadHandleState>,
            skip_tls_detach: bool,
        }
        impl Drop for ThreadCleanup {
            fn drop(&mut self) {
                if !self.skip_tls_detach {
                    self.ctx.modules.sync_active_guest_static_tls();
                    // SAFETY: `notify_thread_tls` runs on thread exit with active KernelContext.
                    unsafe { self.ctx.modules.notify_thread_tls(false) };
                }
                self.state.finished.store(true, Ordering::Release);
                self.state.done_event.set();
            }
        }

        let cfg = ThreadConfig {
            stack_size: Some(effective_guest_thread_stack_size(stack_size)),
            ..Default::default()
        };

        let host_handle = self
            .threads
            .spawn(
                cfg,
                Box::new(move || {
                    let _kernel_guard = KernelContext::enter(&ctx_child);
                    // Snapshots static-TLS modules loaded at thread start; modules loaded later
                    // require a nested `enter_guest_static_tls` guard on the accessing thread.
                    let _tls_guard = ctx_child.modules.enter_guest_static_tls().ok();
                    let mut cleanup = ThreadCleanup {
                        ctx: Arc::clone(&ctx_child),
                        state: Arc::clone(&state_child),
                        skip_tls_detach: false,
                    };
                    if let Some(gate) = &start_gate {
                        let _ = gate.wait();
                    }
                    if catch_faults {
                        crate::exception_dispatch::ensure_thread_stack_guarantee();
                    }
                    ctx_child.modules.sync_active_guest_static_tls();
                    // SAFETY: caller guarantees `start_address` is valid `extern "win64" fn(usize) -> u32`.
                    let entry: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> u32)=
                        unsafe { std::mem::transmute(start_address) };
                    if catch_faults {
                        match run_guest_entry_catching_faults(|| {
                            // SAFETY: caller guarantees mapped TLS callbacks are valid Win64 code.
                            unsafe { ctx_child.modules.notify_thread_tls(true) };
                            u64::from(unsafe { entry(parameter) })
                        }) {
                            GuestEntryOutcome::Exited(code) => {
                                state_child.exit_code.store(code as u32, Ordering::Release);
                            }
                            GuestEntryOutcome::Faulted {
                                exception_code,
                                rip,
                            } => {
                                // Skip DLL_THREAD_DETACH callbacks after an unhandled fault so
                                // potentially corrupted guest TLS/lock state is never executed.
                                cleanup.skip_tls_detach = true;
                                let tid = current_thread_id() as u32;
                                ctx_child.record_worker_fault(tid, exception_code, rip);
                                state_child
                                    .exit_code
                                    .store(exception_code, Ordering::Release);
                                if crate::trace::should_trace_capped(
                                    crate::trace::HleTraceCategory::Exception,
                                ) {
                                    crate::trace::record_hle_call(format!(
                                        "CreateThread worker fault recovered (tid={tid}, code={exception_code:#x}, rip={rip:#x})"
                                    ));
                                }
                            }
                        }
                    } else {
                        // SAFETY: caller guarantees mapped TLS callbacks are valid Win64 code.
                        unsafe { ctx_child.modules.notify_thread_tls(true) };
                        let code = run_guest_entry(|| u64::from(unsafe { entry(parameter) })) as u32;
                        state_child.exit_code.store(code, Ordering::Release);
                    }
                }),
            )
            .inspect_err(|_| set_last_error(ERROR_NOT_ENOUGH_MEMORY))?;

        let tid = host_handle.id();
        state.thread_id.store(tid, Ordering::Release);
        *state.join_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(host_handle);

        let h = self.handles.insert_thread(state);
        set_last_error(ERROR_SUCCESS);
        Ok((h.raw(), tid as u32))
    }

    /// Guest `ResumeThread`, returning previous suspend count or `u32::MAX` on invalid handle.
    pub fn resume_thread(&self, handle: u64) -> u32 {
        let Ok(th) = self.handles.get_thread(HleHandle::from_raw(handle)) else {
            set_last_error(ERROR_INVALID_HANDLE);
            if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::ThreadResume) {
                crate::trace::record_hle_call(format!(
                    "ResumeThread(h={handle:#x}) -> FAILED (prev_suspend=0xffffffff)"
                ));
            }
            return u32::MAX;
        };
        let prev = {
            let mut count = th.suspend_count.lock().unwrap_or_else(|e| e.into_inner());
            let prev = *count;
            if *count > 0 {
                *count -= 1;
                if *count == 0
                    && let Some(gate) = &th.start_gate
                {
                    gate.set();
                }
            }
            prev
        };
        set_last_error(ERROR_SUCCESS);
        if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::ThreadResume) {
            crate::trace::record_hle_call(format!(
                "ResumeThread(h={handle:#x}) -> prev_suspend={prev}"
            ));
        }
        prev
    }

    /// Guest `GetExitCodeThread`, returning `STILL_ACTIVE` while running.
    pub fn get_exit_code_thread(&self, handle: u64) -> HleResult<u32> {
        let th = self
            .handles
            .get_thread(HleHandle::from_raw(handle))
            .inspect_err(|_| {
                set_last_error(ERROR_INVALID_HANDLE);
            })?;
        let code = th.exit_code().unwrap_or(STILL_ACTIVE);
        set_last_error(ERROR_SUCCESS);
        Ok(code)
    }

    /// Guest `CreateSemaphoreA` / `CreateSemaphoreW`.
    pub fn create_semaphore(&self, initial_count: i32, max_count: i32) -> u64 {
        if initial_count < 0 || max_count <= 0 || initial_count > max_count {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Ok(sem) = HostSemaphore::new(initial_count as u32, max_count as u32) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let h = self.handles.insert_semaphore(Arc::new(sem));
        set_last_error(ERROR_SUCCESS);
        h.raw()
    }

    /// Guest `ReleaseSemaphore`.
    pub fn release_semaphore(&self, handle: u64, release_count: i32) -> HleResult<u32> {
        if release_count <= 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(
                "ReleaseSemaphore count must be positive".into(),
            ));
        }
        let sem = self
            .handles
            .get_semaphore(HleHandle::from_raw(handle))
            .inspect_err(|_| set_last_error(ERROR_INVALID_HANDLE))?;
        let prev = sem
            .release(release_count as u32)
            .inspect_err(|_| set_last_error(ERROR_INVALID_PARAMETER))?;
        set_last_error(ERROR_SUCCESS);
        Ok(prev)
    }

    /// Guest `CreateMutexA` / `CreateMutexW`.
    pub fn create_mutex(&self, initial_owner: bool) -> u64 {
        let mtx = Arc::new(HostMutex::new(initial_owner));
        let h = self.handles.insert_mutex(mtx);
        set_last_error(ERROR_SUCCESS);
        h.raw()
    }

    /// Guest `ReleaseMutex`.
    pub fn release_mutex(&self, handle: u64) -> HleResult<()> {
        let mtx = self
            .handles
            .get_mutex(HleHandle::from_raw(handle))
            .inspect_err(|_| set_last_error(ERROR_INVALID_HANDLE))?;
        mtx.release()
            .inspect_err(|_| set_last_error(ERROR_ACCESS_DENIED))?;
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    fn get_or_insert_cs(&self, addr: usize) -> Arc<HostMutex> {
        let mut guard = self
            .critical_sections
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(addr)
                .or_insert_with(|| Arc::new(HostMutex::new(false))),
        )
    }

    /// Guest `InitializeCriticalSection` / `InitializeCriticalSectionAndSpinCount`.
    pub fn initialize_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self
                .critical_sections
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.insert(addr, Arc::new(HostMutex::new(false)));
        }
    }

    /// Guest `EnterCriticalSection`.
    pub fn enter_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mtx = self.get_or_insert_cs(addr);
            let _ = mtx.wait();
        }
    }

    /// Guest `TryEnterCriticalSection`.
    #[must_use]
    pub fn try_enter_critical_section(&self, addr: usize) -> bool {
        addr != 0 && self.get_or_insert_cs(addr).try_acquire()
    }

    /// Guest `LeaveCriticalSection`.
    pub fn leave_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mtx = self.get_or_insert_cs(addr);
            let _ = mtx.release();
        }
    }

    /// Guest `DeleteCriticalSection`.
    pub fn delete_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self
                .critical_sections
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.remove(&addr);
        }
    }

    fn get_or_insert_srw(&self, addr: usize) -> Arc<SrwLockState> {
        let mut guard = self.srw_locks.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(addr)
                .or_insert_with(|| Arc::new(SrwLockState::default())),
        )
    }

    /// Guest `InitializeSRWLock`.
    pub fn initialize_srw_lock(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self.srw_locks.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(addr, Arc::new(SrwLockState::default()));
        }
    }

    /// Guest `AcquireSRWLockExclusive`.
    pub fn acquire_srw_exclusive(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).acquire_exclusive();
        }
    }

    /// Guest `TryAcquireSRWLockExclusive`.
    #[must_use]
    pub fn try_acquire_srw_exclusive(&self, addr: usize) -> bool {
        addr != 0 && self.get_or_insert_srw(addr).try_acquire_exclusive()
    }

    /// Guest `ReleaseSRWLockExclusive`.
    pub fn release_srw_exclusive(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).release_exclusive();
        }
    }

    /// Guest `AcquireSRWLockShared`.
    pub fn acquire_srw_shared(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).acquire_shared();
        }
    }

    /// Guest `TryAcquireSRWLockShared`.
    #[must_use]
    pub fn try_acquire_srw_shared(&self, addr: usize) -> bool {
        addr != 0 && self.get_or_insert_srw(addr).try_acquire_shared()
    }

    /// Guest `ReleaseSRWLockShared`.
    pub fn release_srw_shared(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).release_shared();
        }
    }

    fn get_or_insert_cv(&self, addr: usize) -> Arc<CondVarState> {
        let mut guard = self.cond_vars.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(addr)
                .or_insert_with(|| Arc::new(CondVarState::default())),
        )
    }

    /// Guest `InitializeConditionVariable`.
    pub fn initialize_condition_variable(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self.cond_vars.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(addr, Arc::new(CondVarState::default()));
        }
    }

    /// Guest `WakeConditionVariable`.
    pub fn wake_condition_variable(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_cv(addr).wake_one();
        }
    }

    /// Guest `WakeAllConditionVariable`.
    pub fn wake_all_condition_variable(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_cv(addr).wake_all();
        }
    }

    /// Guest `SleepConditionVariableCS`.
    pub fn sleep_condition_variable_cs(
        &self,
        cv_addr: usize,
        cs_addr: usize,
        timeout_ms: u32,
    ) -> bool {
        let probe = WaitTraceProbe::start();
        if cv_addr == 0 || cs_addr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "SleepConditionVariableCS(cv={cv_addr:#x}, cs={cs_addr:#x}, timeout_ms={timeout_ms}) -> result=0 (waited_us=0)"
                    )
                });
            }
            return false;
        }
        let cv = self.get_or_insert_cv(cv_addr);
        let cs = self.get_or_insert_cs(cs_addr);
        let waiter = cv.register_waiter();
        let _ = cs.release();
        let timeout =
            (timeout_ms != INFINITE).then(|| Duration::from_millis(u64::from(timeout_ms)));
        let woken = waiter.wait_timeout(timeout);
        if !woken {
            cv.remove_waiter(&waiter);
        }
        let _ = cs.wait();
        if woken {
            set_last_error(ERROR_SUCCESS);
        } else {
            set_last_error(ERROR_TIMEOUT);
        }
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(waited_us, !woken, false, timeout_ms, || {
                format!(
                    "SleepConditionVariableCS(cv={cv_addr:#x}, cs={cs_addr:#x}, timeout_ms={timeout_ms}) -> result={} (waited_us={waited_us})",
                    i32::from(woken)
                )
            });
        }
        woken
    }

    /// Guest `SleepConditionVariableSRW`.
    pub fn sleep_condition_variable_srw(
        &self,
        cv_addr: usize,
        srw_addr: usize,
        timeout_ms: u32,
        flags: u32,
    ) -> bool {
        let probe = WaitTraceProbe::start();
        if cv_addr == 0 || srw_addr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "SleepConditionVariableSRW(cv={cv_addr:#x}, srw={srw_addr:#x}, timeout_ms={timeout_ms}, flags={flags:#x}) -> result=0 (waited_us=0)"
                    )
                });
            }
            return false;
        }
        let cv = self.get_or_insert_cv(cv_addr);
        let srw = self.get_or_insert_srw(srw_addr);
        let shared = (flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
        let waiter = cv.register_waiter();
        if shared {
            srw.release_shared();
        } else {
            srw.release_exclusive();
        }
        let timeout =
            (timeout_ms != INFINITE).then(|| Duration::from_millis(u64::from(timeout_ms)));
        let woken = waiter.wait_timeout(timeout);
        if !woken {
            cv.remove_waiter(&waiter);
        }
        if shared {
            srw.acquire_shared();
        } else {
            srw.acquire_exclusive();
        }
        if woken {
            set_last_error(ERROR_SUCCESS);
        } else {
            set_last_error(ERROR_TIMEOUT);
        }
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(waited_us, !woken, false, timeout_ms, || {
                format!(
                    "SleepConditionVariableSRW(cv={cv_addr:#x}, srw={srw_addr:#x}, timeout_ms={timeout_ms}, flags={flags:#x}) -> result={} (waited_us={waited_us})",
                    i32::from(woken)
                )
            });
        }
        woken
    }

    /// Guest `WaitOnAddress`.
    ///
    /// # Safety
    /// `address` and `compare_address` must be readable for `address_size` bytes.
    pub unsafe fn wait_on_address(
        &self,
        address: *const u8,
        compare_address: *const u8,
        address_size: usize,
        timeout_ms: u32,
    ) -> bool {
        let probe = WaitTraceProbe::start();
        if address.is_null() || compare_address.is_null() || !matches!(address_size, 1 | 2 | 4 | 8)
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "WaitOnAddress(addr={:#x}, size={address_size}, timeout_ms={timeout_ms}) -> result=0 (waited_us=0)",
                        address as usize
                    )
                });
            }
            return false;
        }
        // SAFETY: caller guarantees `compare_address` is readable for `address_size` bytes.
        let cmp = unsafe { std::slice::from_raw_parts(compare_address, address_size) };
        let timeout =
            (timeout_ms != INFINITE).then(|| Duration::from_millis(u64::from(timeout_ms)));
        // SAFETY: caller guarantees `address` is readable for `address_size` bytes.
        let (ok, timed_out, failed) = match unsafe {
            self.address_wait_table
                .wait_on_address(address, cmp, timeout)
        } {
            Ok(WaitResult::Signaled) => {
                set_last_error(ERROR_SUCCESS);
                (true, false, false)
            }
            Ok(WaitResult::TimedOut) => {
                set_last_error(ERROR_TIMEOUT);
                (false, true, false)
            }
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                (false, false, true)
            }
        };
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(waited_us, timed_out, failed, timeout_ms, || {
                format!(
                    "WaitOnAddress(addr={:#x}, size={address_size}, timeout_ms={timeout_ms}) -> result={} (waited_us={waited_us})",
                    address as usize,
                    i32::from(ok)
                )
            });
        }
        ok
    }

    /// Guest `WakeByAddressSingle`.
    pub fn wake_by_address_single(&self, address: usize) {
        self.address_wait_table.wake_single(address);
    }

    /// Guest `WakeByAddressAll`.
    pub fn wake_by_address_all(&self, address: usize) {
        self.address_wait_table.wake_all(address);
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

fn as_os_waitable(handle: &WaitableHandle) -> Waitable<'_> {
    match handle {
        WaitableHandle::Event(ev) => Waitable::Event(ev),
        WaitableHandle::Semaphore(sem) => Waitable::Semaphore(sem),
        WaitableHandle::Mutex(mtx) => Waitable::Mutex(mtx),
        WaitableHandle::Thread(th) => Waitable::Event(&th.done_event),
    }
}

impl Drop for KernelContext {
    fn drop(&mut self) {
        self.notify_shutdown_listeners();
        // SAFETY: `KernelContext` owns all loaded module images; detach remaining DLLs on teardown.
        unsafe { self.modules.detach_all() };
        let reservations = {
            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard.allocations.clear();
            std::mem::take(&mut guard.reservations)
        };
        for (_, reservation) in reservations {
            let _ = self.memory.free(reservation.region);
        }
    }
}

fn win32_to_memory_protection(prot: u32) -> Option<MemoryProtection> {
    let base = prot & !(PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE);
    match base {
        PAGE_NOACCESS => Some(MemoryProtection::NoAccess),
        PAGE_READONLY => Some(MemoryProtection::ReadOnly),
        PAGE_READWRITE | PAGE_WRITECOPY => Some(MemoryProtection::ReadWrite),
        PAGE_EXECUTE => Some(MemoryProtection::Execute),
        PAGE_EXECUTE_READ => Some(MemoryProtection::ExecuteRead),
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => Some(MemoryProtection::ExecuteReadWrite),
        _ => None,
    }
}

fn align_down_usize(val: usize, align: usize) -> usize {
    val & !(align - 1)
}

fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

/// Register all built-in clean-room Win64 kernel HLE thunks under `"kernelbase"`.
pub fn register_kernel_exports(registry: &mut ExportRegistry) {
    let m = "kernelbase";
    registry.register_fn(
        m,
        "CreateFileA",
        abi::win64_create_file_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateFileW",
        abi::win64_create_file_w as *const () as usize,
    );
    registry.register_fn(m, "ReadFile", abi::win64_read_file as *const () as usize);
    registry.register_fn(
        m,
        "SetFilePointerEx",
        abi::win64_set_file_pointer_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetFileSizeEx",
        abi::win64_get_file_size_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetOverlappedResult",
        abi::win64_get_overlapped_result as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetOverlappedResultEx",
        abi::win64_get_overlapped_result_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "CloseHandle",
        abi::win64_close_handle as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualAlloc",
        abi::win64_virtual_alloc as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualProtect",
        abi::win64_virtual_protect as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualFree",
        abi::win64_virtual_free as *const () as usize,
    );
    registry.register_fn(
        m,
        "QueryPerformanceCounter",
        abi::win64_query_performance_counter as *const () as usize,
    );
    registry.register_fn(
        m,
        "QueryPerformanceFrequency",
        abi::win64_query_performance_frequency as *const () as usize,
    );
    registry.register_fn(m, "Sleep", abi::win64_sleep as *const () as usize);
    registry.register_fn(
        m,
        "CreateEventA",
        abi::win64_create_event_a as *const () as usize,
    );
    registry.register_fn(m, "SetEvent", abi::win64_set_event as *const () as usize);
    registry.register_fn(
        m,
        "ResetEvent",
        abi::win64_reset_event as *const () as usize,
    );
    registry.register_fn(
        m,
        "WaitForSingleObject",
        abi::win64_wait_for_single_object as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetLastError",
        abi::win64_get_last_error as *const () as usize,
    );
    registry.register_fn(
        m,
        "SetLastError",
        abi::win64_set_last_error as *const () as usize,
    );

    // Dynamic loader & TLS
    registry.register_fn(
        m,
        "LoadLibraryA",
        abi::win64_load_library_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "LoadLibraryW",
        abi::win64_load_library_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetModuleHandleA",
        abi::win64_get_module_handle_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetModuleHandleW",
        abi::win64_get_module_handle_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetProcAddress",
        abi::win64_get_proc_address as *const () as usize,
    );
    registry.register_fn(
        m,
        "FreeLibrary",
        abi::win64_free_library as *const () as usize,
    );
    registry.register_fn(m, "TlsAlloc", abi::win64_tls_alloc as *const () as usize);
    registry.register_fn(m, "TlsFree", abi::win64_tls_free as *const () as usize);
    registry.register_fn(
        m,
        "TlsGetValue",
        abi::win64_tls_get_value as *const () as usize,
    );
    registry.register_fn(
        m,
        "TlsSetValue",
        abi::win64_tls_set_value as *const () as usize,
    );

    // Threading & multi-wait
    registry.register_fn(
        m,
        "CreateThread",
        abi::win64_create_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "ResumeThread",
        abi::win64_resume_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetCurrentThreadId",
        abi::win64_get_current_thread_id as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetCurrentProcessId",
        abi::win64_get_current_process_id as *const () as usize,
    );
    registry.register_fn(
        m,
        "SwitchToThread",
        abi::win64_switch_to_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetExitCodeThread",
        abi::win64_get_exit_code_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "WaitForMultipleObjects",
        abi::win64_wait_for_multiple_objects as *const () as usize,
    );

    // Synchronization
    registry.register_fn(
        m,
        "InitializeCriticalSection",
        abi::win64_initialize_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "InitializeCriticalSectionAndSpinCount",
        abi::win64_initialize_critical_section_and_spin_count as *const () as usize,
    );
    registry.register_fn(
        m,
        "EnterCriticalSection",
        abi::win64_enter_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "TryEnterCriticalSection",
        abi::win64_try_enter_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "LeaveCriticalSection",
        abi::win64_leave_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "DeleteCriticalSection",
        abi::win64_delete_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "InitializeSRWLock",
        abi::win64_initialize_srw_lock as *const () as usize,
    );
    registry.register_fn(
        m,
        "AcquireSRWLockExclusive",
        abi::win64_acquire_srw_lock_exclusive as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseSRWLockExclusive",
        abi::win64_release_srw_lock_exclusive as *const () as usize,
    );
    registry.register_fn(
        m,
        "AcquireSRWLockShared",
        abi::win64_acquire_srw_lock_shared as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseSRWLockShared",
        abi::win64_release_srw_lock_shared as *const () as usize,
    );
    registry.register_fn(
        m,
        "TryAcquireSRWLockExclusive",
        abi::win64_try_acquire_srw_lock_exclusive as *const () as usize,
    );
    registry.register_fn(
        m,
        "TryAcquireSRWLockShared",
        abi::win64_try_acquire_srw_lock_shared as *const () as usize,
    );
    registry.register_fn(
        m,
        "InitializeConditionVariable",
        abi::win64_initialize_condition_variable as *const () as usize,
    );
    registry.register_fn(
        m,
        "SleepConditionVariableCS",
        abi::win64_sleep_condition_variable_cs as *const () as usize,
    );
    registry.register_fn(
        m,
        "SleepConditionVariableSRW",
        abi::win64_sleep_condition_variable_srw as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeConditionVariable",
        abi::win64_wake_condition_variable as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeAllConditionVariable",
        abi::win64_wake_all_condition_variable as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateSemaphoreA",
        abi::win64_create_semaphore_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateSemaphoreW",
        abi::win64_create_semaphore_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseSemaphore",
        abi::win64_release_semaphore as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateMutexA",
        abi::win64_create_mutex_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateMutexW",
        abi::win64_create_mutex_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseMutex",
        abi::win64_release_mutex as *const () as usize,
    );
    registry.register_fn(
        m,
        "WaitOnAddress",
        abi::win64_wait_on_address as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeByAddressSingle",
        abi::win64_wake_by_address_single as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeByAddressAll",
        abi::win64_wake_by_address_all as *const () as usize,
    );

    // Heap
    registry.register_fn(
        m,
        "GetProcessHeap",
        abi::win64_get_process_heap as *const () as usize,
    );
    registry.register_fn(
        m,
        "HeapCreate",
        abi::win64_heap_create as *const () as usize,
    );
    registry.register_fn(
        m,
        "HeapDestroy",
        abi::win64_heap_destroy as *const () as usize,
    );
    registry.register_fn(m, "HeapAlloc", abi::win64_heap_alloc as *const () as usize);
    registry.register_fn(
        m,
        "HeapReAlloc",
        abi::win64_heap_realloc as *const () as usize,
    );
    registry.register_fn(m, "HeapFree", abi::win64_heap_free as *const () as usize);
    registry.register_fn(m, "HeapSize", abi::win64_heap_size as *const () as usize);

    // Input (XInput)
    let xi = "xinput1_4";
    registry.register_alias("xinput1_3", xi);
    registry.register_alias("xinput9_1_0", xi);
    registry.register_fn(
        xi,
        "XInputGetState",
        abi::win64_xinput_get_state as *const () as usize,
    );
    registry.register_fn(
        xi,
        "XInputGetCapabilities",
        abi::win64_xinput_get_capabilities as *const () as usize,
    );

    // CRT / Process / Console / String / Exception HLE
    let crt_fns: [(&str, usize); 33] = [
        (
            "GetCommandLineA",
            abi::win64_get_command_line_a as *const () as usize,
        ),
        (
            "GetCommandLineW",
            abi::win64_get_command_line_w as *const () as usize,
        ),
        (
            "GetEnvironmentStringsW",
            abi::win64_get_environment_strings_w as *const () as usize,
        ),
        (
            "FreeEnvironmentStringsW",
            abi::win64_free_environment_strings_w as *const () as usize,
        ),
        (
            "GetStdHandle",
            abi::win64_get_std_handle as *const () as usize,
        ),
        (
            "GetFileType",
            abi::win64_get_file_type as *const () as usize,
        ),
        ("WriteFile", abi::win64_write_file as *const () as usize),
        (
            "WriteConsoleA",
            abi::win64_write_console_a as *const () as usize,
        ),
        (
            "WriteConsoleW",
            abi::win64_write_console_w as *const () as usize,
        ),
        ("ExitProcess", abi::win64_exit_process as *const () as usize),
        (
            "GetModuleFileNameA",
            abi::win64_get_module_file_name_a as *const () as usize,
        ),
        (
            "GetModuleFileNameW",
            abi::win64_get_module_file_name_w as *const () as usize,
        ),
        (
            "GetStartupInfoW",
            abi::win64_get_startup_info_w as *const () as usize,
        ),
        (
            "GetSystemTimeAsFileTime",
            abi::win64_get_system_time_as_file_time as *const () as usize,
        ),
        (
            "IsProcessorFeaturePresent",
            abi::win64_is_processor_feature_present as *const () as usize,
        ),
        (
            "IsDebuggerPresent",
            abi::win64_is_debugger_present as *const () as usize,
        ),
        (
            "SetUnhandledExceptionFilter",
            abi::win64_set_unhandled_exception_filter as *const () as usize,
        ),
        (
            "UnhandledExceptionFilter",
            abi::win64_unhandled_exception_filter as *const () as usize,
        ),
        (
            "EncodePointer",
            abi::win64_encode_pointer as *const () as usize,
        ),
        (
            "DecodePointer",
            abi::win64_decode_pointer as *const () as usize,
        ),
        ("FlsAlloc", abi::win64_fls_alloc as *const () as usize),
        ("FlsFree", abi::win64_fls_free as *const () as usize),
        (
            "FlsGetValue",
            abi::win64_fls_get_value as *const () as usize,
        ),
        (
            "FlsSetValue",
            abi::win64_fls_set_value as *const () as usize,
        ),
        (
            "InitializeSListHead",
            abi::win64_initialize_slist_head as *const () as usize,
        ),
        ("GetACP", abi::win64_get_acp as *const () as usize),
        ("GetCPInfo", abi::win64_get_cp_info as *const () as usize),
        (
            "MultiByteToWideChar",
            abi::win64_multi_byte_to_wide_char as *const () as usize,
        ),
        (
            "WideCharToMultiByte",
            abi::win64_wide_char_to_multi_byte as *const () as usize,
        ),
        (
            "OutputDebugStringA",
            abi::win64_output_debug_string_a as *const () as usize,
        ),
        (
            "OutputDebugStringW",
            abi::win64_output_debug_string_w as *const () as usize,
        ),
        (
            "GetTickCount64",
            abi::win64_get_tick_count64 as *const () as usize,
        ),
        ("LocalFree", abi::win64_local_free as *const () as usize),
    ];
    for (name, addr) in crt_fns {
        registry.register_fn(m, name, addr);
    }

    // Additional Win64 kernel / exception-unwinding / CRT-startup exports
    let extra_kernel_fns: [(&str, usize); 10] = [
        (
            "GetCurrentProcess",
            abi::win64_get_current_process as *const () as usize,
        ),
        (
            "GetModuleHandleExA",
            abi::win64_get_module_handle_ex_a as *const () as usize,
        ),
        (
            "GetModuleHandleExW",
            abi::win64_get_module_handle_ex_w as *const () as usize,
        ),
        (
            "InitializeCriticalSectionEx",
            abi::win64_initialize_critical_section_ex as *const () as usize,
        ),
        (
            "TerminateProcess",
            abi::win64_terminate_process as *const () as usize,
        ),
        (
            "RtlCaptureContext",
            abi::win64_rtl_capture_context as *const () as usize,
        ),
        (
            "RtlLookupFunctionEntry",
            abi::win64_rtl_lookup_function_entry as *const () as usize,
        ),
        (
            "RtlVirtualUnwind",
            abi::win64_rtl_virtual_unwind as *const () as usize,
        ),
        (
            "RtlAddFunctionTable",
            abi::win64_rtl_add_function_table as *const () as usize,
        ),
        (
            "RtlDeleteFunctionTable",
            abi::win64_rtl_delete_function_table as *const () as usize,
        ),
    ];
    for (name, addr) in extra_kernel_fns {
        registry.register_fn(m, name, addr);
        if name.starts_with("Rtl") {
            registry.register_fn("ntdll", name, addr);
        }
    }

    // Clean-room UCRT / VCRuntime exports (`ucrtbase`, `vcruntime140`, `vcruntime140_1`, `msvcp140`)
    let ucrt_fns: [(&str, usize); 33] = [
        ("_initterm", abi::win64_crt_initterm as *const () as usize),
        (
            "_initterm_e",
            abi::win64_crt_initterm_e as *const () as usize,
        ),
        ("_crt_atexit", abi::win64_crt_atexit as *const () as usize),
        (
            "_configure_narrow_argv",
            abi::win64_crt_configure_narrow_argv as *const () as usize,
        ),
        (
            "_configure_wide_argv",
            abi::win64_crt_configure_wide_argv as *const () as usize,
        ),
        (
            "_initialize_narrow_environment",
            abi::win64_crt_initialize_narrow_environment as *const () as usize,
        ),
        (
            "_initialize_wide_environment",
            abi::win64_crt_initialize_wide_environment as *const () as usize,
        ),
        ("__p___argc", abi::win64_crt_p_argc as *const () as usize),
        ("__p___argv", abi::win64_crt_p_argv as *const () as usize),
        ("__p___wargv", abi::win64_crt_p_wargv as *const () as usize),
        (
            "_set_app_type",
            abi::win64_crt_set_app_type as *const () as usize,
        ),
        ("_set_fmode", abi::win64_crt_set_fmode as *const () as usize),
        ("memcpy", abi::win64_crt_memcpy as *const () as usize),
        ("memmove", abi::win64_crt_memmove as *const () as usize),
        ("memset", abi::win64_crt_memset as *const () as usize),
        ("memcmp", abi::win64_crt_memcmp as *const () as usize),
        ("strlen", abi::win64_crt_strlen as *const () as usize),
        ("malloc", abi::win64_crt_malloc as *const () as usize),
        ("calloc", abi::win64_crt_calloc as *const () as usize),
        ("realloc", abi::win64_crt_realloc as *const () as usize),
        ("free", abi::win64_crt_free as *const () as usize),
        (
            "__C_specific_handler",
            abi::win64_crt_c_specific_handler as *const () as usize,
        ),
        ("_cexit", abi::win64_crt_cexit as *const () as usize),
        ("_exit", abi::win64_exit_process as *const () as usize),
        ("exit", abi::win64_exit_process as *const () as usize),
        (
            "_register_onexit_function",
            abi::win64_crt_register_onexit_function as *const () as usize,
        ),
        (
            "_initialize_onexit_table",
            abi::win64_crt_initialize_onexit_table as *const () as usize,
        ),
        (
            "_seh_filter_exe",
            abi::win64_crt_seh_filter as *const () as usize,
        ),
        (
            "_seh_filter_dll",
            abi::win64_crt_seh_filter as *const () as usize,
        ),
        (
            "_get_initial_narrow_environment",
            abi::win64_crt_get_initial_narrow_environment as *const () as usize,
        ),
        (
            "_get_initial_wide_environment",
            abi::win64_crt_get_initial_wide_environment as *const () as usize,
        ),
        ("abort", abi::win64_crt_abort as *const () as usize),
        ("terminate", abi::win64_crt_abort as *const () as usize),
    ];
    for (name, addr) in ucrt_fns {
        registry.register_fn("ucrtbase", name, addr);
        registry.register_fn("vcruntime140", name, addr);
    }

    // Virtual shell32.dll
    registry.register_fn(
        "shell32",
        "CommandLineToArgvW",
        abi::win64_command_line_to_argv_w as *const () as usize,
    );

    // Virtual headless user32.dll
    crate::user32::register_user32_exports(registry);

    // Expanded Win32 kernelbase, advapi32, bcrypt, and ole32 exports
    crate::win32_extra::register_win32_extra_exports(registry);
    crate::threadpool::register_threadpool_exports(registry);
    crate::winrt::register_winrt_exports(registry);
    crate::etw_crypt::register_etw_crypt_exports(registry);

    // Expanded UCRT / ISO C exports
    crate::ucrt::register_ucrt_exports(registry);

    // Xbox GDK / XAudio2 / DirectStorage / GameCore
    crate::gdk::register_gdk_exports(registry);
    crate::gamecore::register_gamecore_exports(registry);

    // Offline-safe Winsock2, WinHTTP, Media Foundation, and Xbox Audio/DSP
    crate::winsock::register_winsock_exports(registry);
    crate::winhttp::register_winhttp_exports(registry);
    crate::media::register_media_exports(registry);
    crate::audio_dsp::register_audio_dsp_exports(registry);
}

/// Guest-callable `extern "win64"` HLE ABI thunks dispatching to the active [`KernelContext`].
pub mod abi {
    use std::ffi::c_void;

    use super::*;

    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    fn active_ctx() -> Option<Arc<KernelContext>> {
        let ctx = KernelContext::current();
        if let Some(ref c) = ctx {
            c.modules.sync_active_guest_static_tls();
        } else {
            set_last_error(ERROR_INVALID_HANDLE);
        }
        ctx
    }

    unsafe fn read_utf16_z(ptr: *const u16) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let mut units = Vec::new();
        for idx in 0..4096usize {
            // SAFETY: caller passes a NUL-terminated UTF-16 string pointer.
            let ch = unsafe { *ptr.add(idx) };
            if ch == 0 {
                return String::from_utf16(&units).ok();
            }
            units.push(ch);
        }
        None
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateFileA`.
    ///
    /// # Safety
    /// `lp_file_name` must be null or point to a valid NUL-terminated C string.
    pub unsafe extern "win64" fn win64_create_file_a(
            lp_file_name: *const u8,
            dw_desired_access: u32,
            _dw_share_mode: u32,
            _lp_security_attributes: usize,
            dw_creation_disposition: u32,
            _dw_flags_and_attributes: u32,
            _h_template_file: u64,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return INVALID_HANDLE_VALUE;
            };
            if lp_file_name.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            }
            // SAFETY: `lp_file_name` is non-null and NUL-terminated per Win64 contract.
            let cstr = unsafe { CStr::from_ptr(lp_file_name.cast()) };
            let Ok(path) = cstr.to_str() else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            };
            let handle = ctx.create_file(path, dw_desired_access, dw_creation_disposition);
            crate::trace::record_hle_call(format!(
                "CreateFileA(\"{path}\", access={dw_desired_access:#x}, disp={dw_creation_disposition}) -> {handle:#x}"
            ));
            handle
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateFileW`.
    ///
    /// # Safety
    /// `lp_file_name` must be null or point to a valid NUL-terminated UTF-16 string.
    pub unsafe extern "win64" fn win64_create_file_w(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            _dw_share_mode: u32,
            _lp_security_attributes: usize,
            dw_creation_disposition: u32,
            _dw_flags_and_attributes: u32,
            _h_template_file: u64,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return INVALID_HANDLE_VALUE;
            };
            // SAFETY: `lp_file_name` is null-checked inside `read_utf16_z`.
            let Some(path) = (unsafe { read_utf16_z(lp_file_name) }) else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            };
            let handle = ctx.create_file(&path, dw_desired_access, dw_creation_disposition);
            crate::trace::record_hle_call(format!(
                "CreateFileW(\"{path}\", access={dw_desired_access:#x}, disp={dw_creation_disposition}) -> {handle:#x}"
            ));
            handle
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ReadFile`.
    ///
    /// # Safety
    /// `lp_buffer` (when `n_number_of_bytes_to_read > 0`), `lp_number_of_bytes_read`
    /// (when non-null), and `lp_overlapped` (when non-zero) must point to valid
    /// writable guest memory.
    pub unsafe extern "win64" fn win64_read_file(
            h_file: u64,
            lp_buffer: *mut u8,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: usize,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let len = n_number_of_bytes_to_read as usize;
            if len > 0 && lp_buffer.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: caller provides writable buffer of `len` bytes.
            let slice = if len == 0 {
                &mut [][..]
            } else {
                unsafe { std::slice::from_raw_parts_mut(lp_buffer, len) }
            };
            if lp_overlapped == 0 {
                return match ctx.read_file(h_file, slice) {
                    Ok(bytes_read) => {
                        if !lp_number_of_bytes_read.is_null() {
                            // SAFETY: `lp_number_of_bytes_read` is non-null and writable per Win64 contract.
                            unsafe { *lp_number_of_bytes_read = bytes_read };
                        }
                        if crate::trace::hle_trace_stderr_enabled() {
                            crate::trace::record_hle_call(format!(
                                "ReadFile(h={h_file:#x}, len={len}) -> 1 (read={bytes_read})"
                            ));
                        }
                        1
                    }
                    Err(_) => {
                        if crate::trace::hle_trace_stderr_enabled() {
                            crate::trace::record_hle_call(format!(
                                "ReadFile(h={h_file:#x}, len={len}) -> 0"
                            ));
                        }
                        0
                    }
                };
            }

            // SAFETY: `lp_overlapped` is non-zero and points to writable `Overlapped` storage.
            let ov = unsafe { &mut *(lp_overlapped as *mut Overlapped) };
            let event_handle = ov.h_event & !1;
            let offset = (u64::from(ov.offset_high) << 32) | u64::from(ov.offset);
            match ctx.read_file_at(h_file, offset, slice) {
                Ok((_bytes_read, true)) => {
                    ov.internal = STATUS_END_OF_FILE;
                    ov.internal_high = 0;
                    if !lp_number_of_bytes_read.is_null() {
                        // SAFETY: `lp_number_of_bytes_read` is non-null and writable per Win64 contract.
                        unsafe { *lp_number_of_bytes_read = 0 };
                    }
                    if event_handle != 0 {
                        let _ = ctx.set_event(event_handle);
                    }
                    set_last_error(ERROR_HANDLE_EOF);
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "ReadFile(h={h_file:#x}, len={len}, ov_off={offset:#x}) -> 0 (EOF)"
                        ));
                    }
                    0
                }
                Ok((bytes_read, false)) => {
                    ov.internal = 0;
                    ov.internal_high = bytes_read as usize;
                    if !lp_number_of_bytes_read.is_null() {
                        // SAFETY: `lp_number_of_bytes_read` is non-null and writable per Win64 contract.
                        unsafe { *lp_number_of_bytes_read = bytes_read };
                    }
                    if event_handle != 0 {
                        let _ = ctx.set_event(event_handle);
                    }
                    set_last_error(ERROR_SUCCESS);
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "ReadFile(h={h_file:#x}, len={len}, ov_off={offset:#x}) -> 1 (read={bytes_read})"
                        ));
                    }
                    1
                }
                Err(_) => {
                    ov.internal = STATUS_INVALID_HANDLE;
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "ReadFile(h={h_file:#x}, len={len}, ov_off={offset:#x}) -> 0 (err)"
                        ));
                    }
                    0
                }
            }
        }
    }

    unsafe fn get_overlapped_result_impl(
        h_file: u64,
        lp_overlapped: *const Overlapped,
        lp_number_of_bytes_transferred: *mut u32,
        wait_timeout_ms: Option<u32>,
        fn_name: &str,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_overlapped.is_null() || lp_number_of_bytes_transferred.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if ctx.handles().get_file(HleHandle::from_raw(h_file)).is_err() {
            set_last_error(ERROR_INVALID_HANDLE);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "{fn_name}(h={h_file:#x}) -> 0 (invalid handle)"
                ));
            }
            return 0;
        }
        // SAFETY: `lp_overlapped` is validated non-null above.
        let ov = unsafe { &*lp_overlapped };
        if let Some(timeout_ms) = wait_timeout_ms {
            let event_handle = ov.h_event & !1;
            if event_handle != 0 {
                let _ = ctx.wait_for_single_object(event_handle, timeout_ms);
            }
        }
        let transferred = ov.internal_high.min(u32::MAX as usize) as u32;
        // SAFETY: `lp_number_of_bytes_transferred` is validated non-null above.
        unsafe { *lp_number_of_bytes_transferred = transferred };
        if ov.internal == STATUS_END_OF_FILE {
            set_last_error(ERROR_HANDLE_EOF);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "{fn_name}(h={h_file:#x}) -> 0 (EOF, bytes={transferred})"
                ));
            }
            return 0;
        }
        if ov.internal != 0 {
            set_last_error(ERROR_INVALID_HANDLE);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "{fn_name}(h={h_file:#x}) -> 0 (status={:#x})",
                    ov.internal
                ));
            }
            return 0;
        }
        set_last_error(ERROR_SUCCESS);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "{fn_name}(h={h_file:#x}) -> 1 (bytes={transferred})"
            ));
        }
        1
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetOverlappedResult`.
    ///
    /// # Safety
    /// `lp_overlapped` and `lp_number_of_bytes_transferred` must point to valid guest memory.
    pub unsafe extern "win64" fn win64_get_overlapped_result(
            h_file: u64,
            lp_overlapped: *const Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            b_wait: i32,
        ) -> i32 {
            let wait_timeout = if b_wait != 0 { Some(INFINITE) } else { None };
            // SAFETY: Caller guarantees pointer validity.
            unsafe {
                get_overlapped_result_impl(
                    h_file,
                    lp_overlapped,
                    lp_number_of_bytes_transferred,
                    wait_timeout,
                    "GetOverlappedResult",
                )
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetOverlappedResultEx`.
    ///
    /// # Safety
    /// `lp_overlapped` and `lp_number_of_bytes_transferred` must point to valid guest memory.
    pub unsafe extern "win64" fn win64_get_overlapped_result_ex(
            h_file: u64,
            lp_overlapped: *const Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            dw_milliseconds: u32,
            _b_alertable: i32,
        ) -> i32 {
            let wait_timeout = if dw_milliseconds != 0 {
                Some(dw_milliseconds)
            } else {
                None
            };
            // SAFETY: Caller guarantees pointer validity.
            unsafe {
                get_overlapped_result_impl(
                    h_file,
                    lp_overlapped,
                    lp_number_of_bytes_transferred,
                    wait_timeout,
                    "GetOverlappedResultEx",
                )
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `SetFilePointerEx`.
    ///
    /// # Safety
    /// `lp_new_file_pointer` must be null or point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_set_file_pointer_ex(
            h_file: u64,
            li_distance_to_move: i64,
            lp_new_file_pointer: *mut i64,
            dw_move_method: u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            match ctx.set_file_pointer_ex(h_file, li_distance_to_move, dw_move_method) {
                Ok(pos) => {
                    if !lp_new_file_pointer.is_null() {
                        // SAFETY: `lp_new_file_pointer` is non-null and writable per caller contract.
                        unsafe { *lp_new_file_pointer = pos as i64 };
                    }
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "SetFilePointerEx(h={h_file:#x}, dist={li_distance_to_move}, method={dw_move_method}) -> 1 (pos={pos})"
                        ));
                    }
                    1
                }
                Err(_) => {
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "SetFilePointerEx(h={h_file:#x}, dist={li_distance_to_move}, method={dw_move_method}) -> 0"
                        ));
                    }
                    0
                }
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetFileSizeEx`.
    ///
    /// # Safety
    /// `lp_file_size` must point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_get_file_size_ex(
            h_file: u64,
            lp_file_size: *mut i64,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lp_file_size.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            match ctx.get_file_size_ex(h_file) {
                Ok(sz) => {
                    // SAFETY: `lp_file_size` is non-null and writable per caller contract.
                    unsafe { *lp_file_size = sz as i64 };
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "GetFileSizeEx(h={h_file:#x}) -> 1 (size={sz})"
                        ));
                    }
                    1
                }
                Err(_) => {
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!("GetFileSizeEx(h={h_file:#x}) -> 0"));
                    }
                    0
                }
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CloseHandle`.
    pub extern "win64" fn win64_close_handle(h_object: u64) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            i32::from(ctx.close_handle(h_object).is_ok())
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `VirtualAlloc`.
    pub extern "win64" fn win64_virtual_alloc(
            lp_address: usize,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let addr = ctx.virtual_alloc(lp_address, dw_size, fl_allocation_type, fl_protect);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "VirtualAlloc(addr={lp_address:#x}, size={dw_size:#x}, type={fl_allocation_type:#x}, prot={fl_protect:#x}) -> {addr:#x}"
                ));
            }
            addr
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `VirtualProtect`.
    ///
    /// # Safety
    /// `lpfl_old_protect` must be non-null and point to writable `u32` storage.
    pub unsafe extern "win64" fn win64_virtual_protect(
            lp_address: usize,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lpfl_old_protect.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            match ctx.virtual_protect(lp_address, dw_size, fl_new_protect) {
                Ok(old) => {
                    // SAFETY: `lpfl_old_protect` is non-null and writable per Win64 contract.
                    unsafe { *lpfl_old_protect = old };
                    1
                }
                Err(_) => 0,
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `VirtualFree`.
    pub extern "win64" fn win64_virtual_free(
            lp_address: usize,
            dw_size: usize,
            dw_free_type: u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let result = i32::from(ctx.virtual_free(lp_address, dw_size, dw_free_type));
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "VirtualFree(addr={lp_address:#x}, size={dw_size:#x}, type={dw_free_type:#x}) -> {result}"
                ));
            }
            result
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `QueryPerformanceCounter`.
    ///
    /// # Safety
    /// `lp_performance_count` must point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_query_performance_counter(
            lp_performance_count: *mut i64,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lp_performance_count.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: `lp_performance_count` is non-null and writable per Win64 contract.
            unsafe { *lp_performance_count = ctx.query_performance_counter() as i64 };
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `QueryPerformanceFrequency`.
    ///
    /// # Safety
    /// `lp_frequency` must point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_query_performance_frequency(lp_frequency: *mut i64) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lp_frequency.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: `lp_frequency` is non-null and writable per Win64 contract.
            unsafe { *lp_frequency = ctx.query_performance_frequency() as i64 };
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `Sleep`.
    pub extern "win64" fn win64_sleep(dw_milliseconds: u32) {
            if let Some(ctx) = active_ctx() {
                ctx.sleep_ms(dw_milliseconds);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateEventA`.
    pub extern "win64" fn win64_create_event_a(
            _lp_event_attributes: usize,
            b_manual_reset: i32,
            b_initial_state: i32,
            _lp_name: *const u8,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let handle = ctx.create_event(b_manual_reset != 0, b_initial_state != 0);
            if handle == INVALID_HANDLE_VALUE {
                0
            } else {
                handle
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `SetEvent`.
    pub extern "win64" fn win64_set_event(h_event: u64) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            i32::from(ctx.set_event(h_event).is_ok())
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ResetEvent`.
    pub extern "win64" fn win64_reset_event(h_event: u64) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            i32::from(ctx.reset_event(h_event).is_ok())
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `WaitForSingleObject`.
    pub extern "win64" fn win64_wait_for_single_object(h_handle: u64, dw_milliseconds: u32) -> u32 {
            let Some(ctx) = active_ctx() else {
                return WAIT_FAILED;
            };
            ctx.wait_for_single_object(h_handle, dw_milliseconds)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetLastError`.
    pub extern "win64" fn win64_get_last_error() -> u32 {
            get_last_error()
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `SetLastError`.
    pub extern "win64" fn win64_set_last_error(dw_err_code: u32) {
            set_last_error(dw_err_code);
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `LoadLibraryA`.
    ///
    /// # Safety
    /// `lp_lib_file_name` must be null or a valid NUL-terminated ASCII C string.
    pub unsafe extern "win64" fn win64_load_library_a(lp_lib_file_name: *const u8) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lp_lib_file_name.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: `lp_lib_file_name` is non-null and NUL-terminated per Win64 contract.
            let Ok(name) = (unsafe { CStr::from_ptr(lp_lib_file_name.cast()) }).to_str() else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            // SAFETY: caller guarantees loaded guest DLL callbacks/DllMain are valid Win64 code.
            let res = match unsafe {
                ctx.modules
                    .load_library_handle(&*ctx.vfs, &ctx.memory, name, None)
            } {
                Ok(base) => {
                    set_last_error(ERROR_SUCCESS);
                    base
                }
                Err(_) => {
                    set_last_error(ERROR_MOD_NOT_FOUND);
                    0
                }
            };
            crate::trace::record_hle_call(format!("LoadLibraryA(\"{name}\") -> {res:#x}"));
            res
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `LoadLibraryW`.
    ///
    /// # Safety
    /// `lp_lib_file_name` must be null or a valid NUL-terminated UTF-16 string.
    pub unsafe extern "win64" fn win64_load_library_w(lp_lib_file_name: *const u16) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            // SAFETY: `lp_lib_file_name` is null-checked inside `read_utf16_z`.
            let Some(name) = (unsafe { read_utf16_z(lp_lib_file_name) }) else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            // SAFETY: caller guarantees loaded guest DLL callbacks/DllMain are valid Win64 code.
            let res = match unsafe {
                ctx.modules
                    .load_library_handle(&*ctx.vfs, &ctx.memory, &name, None)
            } {
                Ok(base) => {
                    set_last_error(ERROR_SUCCESS);
                    base
                }
                Err(_) => {
                    set_last_error(ERROR_MOD_NOT_FOUND);
                    0
                }
            };
            crate::trace::record_hle_call(format!("LoadLibraryW(\"{name}\") -> {res:#x}"));
            res
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetModuleHandleA`.
    ///
    /// # Safety
    /// `lp_module_name` must be null or a valid NUL-terminated ASCII C string.
    pub unsafe extern "win64" fn win64_get_module_handle_a(lp_module_name: *const u8) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let name = if lp_module_name.is_null() {
                None
            } else {
                // SAFETY: `lp_module_name` is non-null and NUL-terminated per Win64 contract.
                let Ok(s) = (unsafe { CStr::from_ptr(lp_module_name.cast()) }).to_str() else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                };
                Some(s)
            };
            let res = match ctx.modules.get_module_handle(name) {
                Some(base) => {
                    set_last_error(ERROR_SUCCESS);
                    base
                }
                None => {
                    set_last_error(ERROR_MOD_NOT_FOUND);
                    0
                }
            };
            crate::trace::record_hle_call(format!(
                "GetModuleHandleA({}) -> {res:#x}",
                name.unwrap_or("<null>")
            ));
            res
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetModuleHandleW`.
    ///
    /// # Safety
    /// `lp_module_name` must be null or a valid NUL-terminated UTF-16 string.
    pub unsafe extern "win64" fn win64_get_module_handle_w(lp_module_name: *const u16) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let owned = if lp_module_name.is_null() {
                None
            } else {
                // SAFETY: `lp_module_name` is null-checked inside `read_utf16_z`.
                let Some(s) = (unsafe { read_utf16_z(lp_module_name) }) else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                };
                Some(s)
            };
            let res = match ctx.modules.get_module_handle(owned.as_deref()) {
                Some(base) => {
                    set_last_error(ERROR_SUCCESS);
                    base
                }
                None => {
                    set_last_error(ERROR_MOD_NOT_FOUND);
                    0
                }
            };
            crate::trace::record_hle_call(format!(
                "GetModuleHandleW({}) -> {res:#x}",
                owned.as_deref().unwrap_or("<null>")
            ));
            res
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetProcAddress`.
    ///
    /// # Safety
    /// If `(lp_proc_name as usize) > 0xFFFF`, it must point to a valid NUL-terminated ASCII C string.
    pub unsafe extern "win64" fn win64_get_proc_address(
            h_module: usize,
            lp_proc_name: *const u8,
        ) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let raw = lp_proc_name as usize;
            if raw == 0 || h_module == 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let symbol = if raw <= 0xFFFF {
                ImportSymbol::Ordinal(raw as u16)
            } else {
                // SAFETY: `raw > 0xFFFF` indicates a C string pointer per Win64 `GetProcAddress` contract.
                let Ok(name) = (unsafe { CStr::from_ptr(lp_proc_name.cast()) }).to_str() else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                };
                ImportSymbol::Name {
                    hint: 0,
                    name: name.to_string(),
                }
            };
            let res = match ctx.modules.get_proc_address(h_module, &symbol) {
                Some(addr) => {
                    set_last_error(ERROR_SUCCESS);
                    addr
                }
                None => {
                    set_last_error(ERROR_PROC_NOT_FOUND);
                    0
                }
            };
            let mod_name = ctx
                .modules
                .module_name_for_handle(h_module)
                .unwrap_or_else(|| "<unknown>".to_string());
            let sym_display = match &symbol {
                ImportSymbol::Name { name, .. } => format!("\"{name}\""),
                ImportSymbol::Ordinal(ord) => format!("#{ord}"),
            };
            crate::trace::record_hle_call(format!(
                "GetProcAddress({mod_name} [{h_module:#x}], {sym_display}) -> {res:#x}"
            ));
            res
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `FreeLibrary`.
    ///
    /// # Safety
    /// If the library is unloaded, its `DllMain`/`TLS` detach callbacks must be valid Win64 code.
    pub unsafe extern "win64" fn win64_free_library(h_lib_module: usize) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            // SAFETY: caller guarantees mapped teardown callbacks are valid Win64 code.
            match unsafe { ctx.modules.free_library(h_lib_module) } {
                Ok(true) => {
                    set_last_error(ERROR_SUCCESS);
                    1
                }
                _ => {
                    set_last_error(ERROR_MOD_NOT_FOUND);
                    0
                }
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `TlsAlloc`.
    pub extern "win64" fn win64_tls_alloc() -> u32 {
            let Some(ctx) = active_ctx() else {
                return TLS_OUT_OF_INDEXES;
            };
            let idx = ctx.tls.alloc();
            if idx == TLS_OUT_OF_INDEXES {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            } else {
                set_last_error(ERROR_SUCCESS);
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!("TlsAlloc() -> {idx:#x}"));
            }
            idx
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `TlsFree`.
    pub extern "win64" fn win64_tls_free(dw_tls_index: u32) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if ctx.tls.free(dw_tls_index) {
                set_last_error(ERROR_SUCCESS);
                1
            } else {
                set_last_error(ERROR_INVALID_PARAMETER);
                0
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `TlsGetValue`.
    pub extern "win64" fn win64_tls_get_value(dw_tls_index: u32) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            match ctx.tls.get_value(dw_tls_index) {
                Ok(v) => {
                    set_last_error(ERROR_SUCCESS);
                    v
                }
                Err(()) => {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    0
                }
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `TlsSetValue`.
    pub extern "win64" fn win64_tls_set_value(dw_tls_index: u32, lp_tls_value: usize) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if ctx.tls.set_value(dw_tls_index, lp_tls_value) {
                set_last_error(ERROR_SUCCESS);
                if crate::trace::should_trace_capped_hle_call() {
                    crate::trace::record_hle_call(format!(
                        "TlsSetValue(idx={dw_tls_index:#x}, val={lp_tls_value:#x}) -> 1"
                    ));
                }
                1
            } else {
                set_last_error(ERROR_INVALID_PARAMETER);
                0
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateThread`.
    ///
    /// # Safety
    /// `lp_start_address` must point to valid `extern "win64" fn(usize) -> u32` code,
    /// and `lp_thread_id` (when non-null) must point to writable `u32` storage.
    pub unsafe extern "win64" fn win64_create_thread(
            _lp_thread_attributes: usize,
            dw_stack_size: usize,
            lp_start_address: usize,
            lp_parameter: usize,
            dw_creation_flags: u32,
            lp_thread_id: *mut u32,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            // SAFETY: caller guarantees `lp_start_address` is valid Win64 thread entry code.
            let (handle, tid_out) = match unsafe {
                ctx.create_thread(
                    dw_stack_size,
                    lp_start_address,
                    lp_parameter,
                    dw_creation_flags,
                )
            } {
                Ok((handle, tid)) => {
                    if !lp_thread_id.is_null() {
                        // SAFETY: `lp_thread_id` is non-null and writable per Win64 contract.
                        unsafe { *lp_thread_id = tid };
                    }
                    (handle, tid)
                }
                Err(_) => (0, 0),
            };
            crate::trace::record_hle_call(format!(
                "CreateThread(start={lp_start_address:#x}, param={lp_parameter:#x}, flags={dw_creation_flags:#x}) -> handle={handle:#x}, tid={tid_out}"
            ));
            handle
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ResumeThread`.
    pub extern "win64" fn win64_resume_thread(h_thread: u64) -> u32 {
            let Some(ctx) = active_ctx() else {
                return u32::MAX;
            };
            ctx.resume_thread(h_thread)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetCurrentThreadId`.
    pub extern "win64" fn win64_get_current_thread_id() -> u32 {
            current_thread_id() as u32
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetCurrentProcessId`.
    pub extern "win64" fn win64_get_current_process_id() -> u32 {
            std::process::id()
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `SwitchToThread`.
    pub extern "win64" fn win64_switch_to_thread() -> i32 {
            std::thread::yield_now();
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetExitCodeThread`.
    ///
    /// # Safety
    /// `lp_exit_code` must point to writable `u32` storage.
    pub unsafe extern "win64" fn win64_get_exit_code_thread(
            h_thread: u64,
            lp_exit_code: *mut u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lp_exit_code.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            match ctx.get_exit_code_thread(h_thread) {
                Ok(code) => {
                    // SAFETY: `lp_exit_code` is non-null and writable per Win64 contract.
                    unsafe { *lp_exit_code = code };
                    1
                }
                Err(_) => 0,
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `WaitForMultipleObjects`.
    ///
    /// # Safety
    /// `lp_handles` must be readable for `n_count` `u64` handle elements.
    pub unsafe extern "win64" fn win64_wait_for_multiple_objects(
            n_count: u32,
            lp_handles: *const u64,
            b_wait_all: i32,
            dw_milliseconds: u32,
        ) -> u32 {
            let Some(ctx) = active_ctx() else {
                return WAIT_FAILED;
            };
            let count = n_count as usize;
            if count == 0 || count > MAXIMUM_WAIT_OBJECTS || lp_handles.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return WAIT_FAILED;
            }
            // SAFETY: caller guarantees `lp_handles` points to `count` valid `u64` handles.
            let handles = unsafe { std::slice::from_raw_parts(lp_handles, count) };
            ctx.wait_for_multiple_objects(handles, b_wait_all != 0, dw_milliseconds)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `InitializeCriticalSection`.
    pub extern "win64" fn win64_initialize_critical_section(lp_critical_section: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.initialize_critical_section(lp_critical_section);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `InitializeCriticalSectionAndSpinCount`.
    pub extern "win64" fn win64_initialize_critical_section_and_spin_count(
            lp_critical_section: usize,
            _dw_spin_count: u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            ctx.initialize_critical_section(lp_critical_section);
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `EnterCriticalSection`.
    pub extern "win64" fn win64_enter_critical_section(lp_critical_section: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.enter_critical_section(lp_critical_section);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `TryEnterCriticalSection`.
    pub extern "win64" fn win64_try_enter_critical_section(lp_critical_section: usize) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            i32::from(ctx.try_enter_critical_section(lp_critical_section))
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `LeaveCriticalSection`.
    pub extern "win64" fn win64_leave_critical_section(lp_critical_section: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.leave_critical_section(lp_critical_section);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `DeleteCriticalSection`.
    pub extern "win64" fn win64_delete_critical_section(lp_critical_section: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.delete_critical_section(lp_critical_section);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `InitializeSRWLock`.
    pub extern "win64" fn win64_initialize_srw_lock(srw_lock: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.initialize_srw_lock(srw_lock);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `AcquireSRWLockExclusive`.
    pub extern "win64" fn win64_acquire_srw_lock_exclusive(srw_lock: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.acquire_srw_exclusive(srw_lock);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ReleaseSRWLockExclusive`.
    pub extern "win64" fn win64_release_srw_lock_exclusive(srw_lock: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.release_srw_exclusive(srw_lock);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `AcquireSRWLockShared`.
    pub extern "win64" fn win64_acquire_srw_lock_shared(srw_lock: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.acquire_srw_shared(srw_lock);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ReleaseSRWLockShared`.
    pub extern "win64" fn win64_release_srw_lock_shared(srw_lock: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.release_srw_shared(srw_lock);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `TryAcquireSRWLockExclusive`.
    pub extern "win64" fn win64_try_acquire_srw_lock_exclusive(srw_lock: usize) -> u8 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            u8::from(ctx.try_acquire_srw_exclusive(srw_lock))
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `TryAcquireSRWLockShared`.
    pub extern "win64" fn win64_try_acquire_srw_lock_shared(srw_lock: usize) -> u8 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            u8::from(ctx.try_acquire_srw_shared(srw_lock))
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `InitializeConditionVariable`.
    pub extern "win64" fn win64_initialize_condition_variable(cv: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.initialize_condition_variable(cv);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `SleepConditionVariableCS`.
    pub extern "win64" fn win64_sleep_condition_variable_cs(
            cv: usize,
            cs: usize,
            dw_milliseconds: u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            i32::from(ctx.sleep_condition_variable_cs(cv, cs, dw_milliseconds))
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `SleepConditionVariableSRW`.
    pub extern "win64" fn win64_sleep_condition_variable_srw(
            cv: usize,
            srw: usize,
            dw_milliseconds: u32,
            flags: u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            i32::from(ctx.sleep_condition_variable_srw(cv, srw, dw_milliseconds, flags))
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `WakeConditionVariable`.
    pub extern "win64" fn win64_wake_condition_variable(cv: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.wake_condition_variable(cv);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `WakeAllConditionVariable`.
    pub extern "win64" fn win64_wake_all_condition_variable(cv: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.wake_all_condition_variable(cv);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateSemaphoreA`.
    pub extern "win64" fn win64_create_semaphore_a(
            _lp_semaphore_attributes: usize,
            l_initial_count: i32,
            l_maximum_count: i32,
            _lp_name: *const u8,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            ctx.create_semaphore(l_initial_count, l_maximum_count)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateSemaphoreW`.
    pub extern "win64" fn win64_create_semaphore_w(
            _lp_semaphore_attributes: usize,
            l_initial_count: i32,
            l_maximum_count: i32,
            _lp_name: *const u16,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            ctx.create_semaphore(l_initial_count, l_maximum_count)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ReleaseSemaphore`.
    ///
    /// # Safety
    /// `lp_previous_count` must be null or point to writable `i32` storage.
    pub unsafe extern "win64" fn win64_release_semaphore(
            h_semaphore: u64,
            l_release_count: i32,
            lp_previous_count: *mut i32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            match ctx.release_semaphore(h_semaphore, l_release_count) {
                Ok(prev) => {
                    if !lp_previous_count.is_null() {
                        // SAFETY: `lp_previous_count` is non-null and writable per Win64 contract.
                        unsafe { *lp_previous_count = prev as i32 };
                    }
                    1
                }
                Err(_) => 0,
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateMutexA`.
    pub extern "win64" fn win64_create_mutex_a(
            _lp_mutex_attributes: usize,
            b_initial_owner: i32,
            _lp_name: *const u8,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            ctx.create_mutex(b_initial_owner != 0)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `CreateMutexW`.
    pub extern "win64" fn win64_create_mutex_w(
            _lp_mutex_attributes: usize,
            b_initial_owner: i32,
            _lp_name: *const u16,
        ) -> u64 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            ctx.create_mutex(b_initial_owner != 0)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ReleaseMutex`.
    pub extern "win64" fn win64_release_mutex(h_mutex: u64) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            i32::from(ctx.release_mutex(h_mutex).is_ok())
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `WaitOnAddress`.
    ///
    /// # Safety
    /// `address` and `compare_address` must be readable for `address_size` bytes.
    pub unsafe extern "win64" fn win64_wait_on_address(
            address: *const u8,
            compare_address: *const u8,
            address_size: usize,
            dw_milliseconds: u32,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            // SAFETY: caller guarantees `address` and `compare_address` are readable.
            i32::from(unsafe {
                ctx.wait_on_address(address, compare_address, address_size, dw_milliseconds)
            })
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `WakeByAddressSingle`.
    pub extern "win64" fn win64_wake_by_address_single(address: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.wake_by_address_single(address);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `WakeByAddressAll`.
    pub extern "win64" fn win64_wake_by_address_all(address: usize) {
            if let Some(ctx) = active_ctx() {
                ctx.wake_by_address_all(address);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `GetProcessHeap`.
    pub extern "win64" fn win64_get_process_heap() -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            set_last_error(ERROR_SUCCESS);
            ctx.heap.process_heap()
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `HeapCreate`.
    pub extern "win64" fn win64_heap_create(
            fl_options: u32,
            dw_initial_size: usize,
            dw_maximum_size: usize,
        ) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            set_last_error(ERROR_SUCCESS);
            let heap = ctx.heap.create_heap();
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "HeapCreate(flags={fl_options:#x}, init={dw_initial_size}, max={dw_maximum_size}) -> {heap:#x}"
                ));
            }
            heap
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `HeapDestroy`.
    pub extern "win64" fn win64_heap_destroy(h_heap: usize) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if ctx.heap.destroy_heap(h_heap) {
                set_last_error(ERROR_SUCCESS);
                1
            } else {
                set_last_error(ERROR_INVALID_HANDLE);
                0
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `HeapAlloc`.
    pub extern "win64" fn win64_heap_alloc(h_heap: usize, dw_flags: u32, dw_bytes: usize) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let ptr = ctx.heap.alloc(h_heap, dw_flags, dw_bytes);
            if ptr == 0 {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            } else {
                set_last_error(ERROR_SUCCESS);
            }
            if crate::trace::should_trace_capped_hle_call() {
                crate::trace::record_hle_call(format!(
                    "HeapAlloc(heap={h_heap:#x}, flags={dw_flags:#x}, bytes={dw_bytes}) -> {ptr:#x}"
                ));
            }
            ptr
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `HeapReAlloc`.
    pub extern "win64" fn win64_heap_realloc(
            h_heap: usize,
            dw_flags: u32,
            lp_mem: usize,
            dw_bytes: usize,
        ) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let ptr = ctx.heap.realloc(h_heap, dw_flags, lp_mem, dw_bytes);
            if ptr == 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
            } else {
                set_last_error(ERROR_SUCCESS);
            }
            ptr
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `HeapFree`.
    pub extern "win64" fn win64_heap_free(h_heap: usize, _dw_flags: u32, lp_mem: usize) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if ctx.heap.free(h_heap, lp_mem) {
                set_last_error(ERROR_SUCCESS);
                1
            } else {
                set_last_error(ERROR_INVALID_PARAMETER);
                0
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `HeapSize`.
    pub extern "win64" fn win64_heap_size(h_heap: usize, _dw_flags: u32, lp_mem: usize) -> usize {
            let Some(ctx) = active_ctx() else {
                return usize::MAX;
            };
            match ctx.heap.size(h_heap, lp_mem) {
                Some(sz) => {
                    set_last_error(ERROR_SUCCESS);
                    sz
                }
                None => {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    usize::MAX
                }
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `XInputGetState`.
    ///
    /// # Safety
    /// `p_state` must point to writable [`XInputState`] storage.
    pub unsafe extern "win64" fn win64_xinput_get_state(
            dw_user_index: u32,
            p_state: *mut XInputState,
        ) -> u32 {
            let Some(ctx) = active_ctx() else {
                return ERROR_DEVICE_NOT_CONNECTED;
            };
            if p_state.is_null() {
                return ERROR_INVALID_PARAMETER;
            }
            match ctx.xinput_get_state(dw_user_index) {
                Ok(state) => {
                    // SAFETY: `p_state` is non-null and writable per Win64 XInput contract.
                    unsafe { *p_state = state };
                    ERROR_SUCCESS
                }
                Err(code) => code,
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `XInputGetCapabilities`.
    ///
    /// # Safety
    /// `p_capabilities` must point to writable [`XInputCapabilities`] storage.
    pub unsafe extern "win64" fn win64_xinput_get_capabilities(
            dw_user_index: u32,
            _dw_flags: u32,
            p_capabilities: *mut XInputCapabilities,
        ) -> u32 {
            let Some(ctx) = active_ctx() else {
                return ERROR_DEVICE_NOT_CONNECTED;
            };
            if p_capabilities.is_null() {
                return ERROR_INVALID_PARAMETER;
            }
            match ctx.xinput_get_capabilities(dw_user_index) {
                Ok(caps) => {
                    // SAFETY: `p_capabilities` is non-null and writable per Win64 XInput contract.
                    unsafe { *p_capabilities = caps };
                    ERROR_SUCCESS
                }
                Err(code) => code,
            }
        }
    }

    const STD_INPUT_VAL: isize = 0x1_0000_0001;
    const STD_OUTPUT_VAL: isize = 0x1_0000_0002;
    const STD_ERROR_VAL: isize = 0x1_0000_0003;
    const POINTER_COOKIE: usize = 0x5A5A_5A5A_A5A5_A5A5;

    /// Win32 `FILETIME` (`#[repr(C)]`, 8 bytes).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct FILETIME {
        /// Low 32 bits.
        pub dw_low_date_time: u32,
        /// High 32 bits.
        pub dw_high_date_time: u32,
    }

    /// Win32 `CPINFO` (`#[repr(C)]`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct CPINFO {
        /// Max bytes per character.
        pub max_char_size: u32,
        /// Default character.
        pub default_char: [u8; 2],
        /// Lead byte ranges.
        pub lead_byte: [u8; 12],
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetCommandLineA`.
    pub extern "win64" fn win64_get_command_line_a() -> *const u8 {
            let Some(ctx) = active_ctx() else {
                return b"\0".as_ptr();
            };
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call("GetCommandLineA()".to_string());
            }
            ctx.command_line_a.as_ptr()
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetCommandLineW`.
    pub extern "win64" fn win64_get_command_line_w() -> *const u16 {
            static EMPTY: [u16; 1] = [0];
            let Some(ctx) = active_ctx() else {
                return EMPTY.as_ptr();
            };
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call("GetCommandLineW()".to_string());
            }
            ctx.command_line_w.as_ptr()
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetEnvironmentStringsW`.
    pub extern "win64" fn win64_get_environment_strings_w() -> *mut u16 {
            static EMPTY: [u16; 2] = [0, 0];
            let Some(ctx) = active_ctx() else {
                return EMPTY.as_ptr() as *mut u16;
            };
            ctx.env_strings_w.as_ptr() as *mut u16
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!FreeEnvironmentStringsW`.
    pub extern "win64" fn win64_free_environment_strings_w(_penv: *mut u16) -> i32 {
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetStdHandle`.
    pub extern "win64" fn win64_get_std_handle(n_std_handle: u32) -> isize {
            match n_std_handle as i32 {
                -10 => STD_INPUT_VAL,
                -11 => STD_OUTPUT_VAL,
                -12 => STD_ERROR_VAL,
                _ => {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    INVALID_HANDLE_VALUE as isize
                }
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetFileType`.
    pub extern "win64" fn win64_get_file_type(h_file: isize) -> u32 {
            if matches!(h_file, STD_INPUT_VAL | STD_OUTPUT_VAL | STD_ERROR_VAL) {
                return 2; // FILE_TYPE_CHAR
            }
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if ctx
                .handles
                .get_file(HleHandle::from_raw(h_file as u64))
                .is_ok()
            {
                return 1; // FILE_TYPE_DISK
            }
            set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!WriteFile`.
    ///
    /// # Safety
    /// `lp_buffer` must be readable for `n_number_of_bytes_to_write` bytes, and
    /// `lp_number_of_bytes_written` (if non-null) must be writable.
    pub unsafe extern "win64" fn win64_write_file(
            h_file: isize,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            _lp_overlapped: *mut c_void,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lp_buffer.is_null() && n_number_of_bytes_to_write > 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: Caller guarantees `n_number_of_bytes_to_write` readable bytes.
            let bytes = if n_number_of_bytes_to_write == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(lp_buffer, n_number_of_bytes_to_write as usize) }
            };
            if h_file == STD_OUTPUT_VAL {
                ctx.stdout_log
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend_from_slice(bytes);
            } else if h_file == STD_ERROR_VAL {
                ctx.stderr_log
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend_from_slice(bytes);
            } else {
                set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            }
            if !lp_number_of_bytes_written.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *lp_number_of_bytes_written = n_number_of_bytes_to_write };
            }
            set_last_error(ERROR_SUCCESS);
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!WriteConsoleA`.
    ///
    /// # Safety
    /// `lp_buffer` must be readable for `n_number_of_chars_to_write` bytes.
    pub unsafe extern "win64" fn win64_write_console_a(
            h_console_output: isize,
            lp_buffer: *const u8,
            n_number_of_chars_to_write: u32,
            lp_number_of_chars_written: *mut u32,
            _lp_reserved: *mut c_void,
        ) -> i32 {
            unsafe {
                win64_write_file(
                    h_console_output,
                    lp_buffer,
                    n_number_of_chars_to_write,
                    lp_number_of_chars_written,
                    std::ptr::null_mut(),
                )
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!WriteConsoleW`.
    ///
    /// # Safety
    /// `lp_buffer` must be readable for `n_number_of_chars_to_write` `u16` units.
    pub unsafe extern "win64" fn win64_write_console_w(
            h_console_output: isize,
            lp_buffer: *const u16,
            n_number_of_chars_to_write: u32,
            lp_number_of_chars_written: *mut u32,
            _lp_reserved: *mut c_void,
        ) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if lp_buffer.is_null() && n_number_of_chars_to_write > 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: Caller guarantees `n_number_of_chars_to_write` valid `u16` units.
            let units = if n_number_of_chars_to_write == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(lp_buffer, n_number_of_chars_to_write as usize) }
            };
            let text = String::from_utf16_lossy(units);
            if h_console_output == STD_OUTPUT_VAL {
                ctx.stdout_log
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend_from_slice(text.as_bytes());
            } else if h_console_output == STD_ERROR_VAL {
                ctx.stderr_log
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend_from_slice(text.as_bytes());
            } else {
                set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            }
            if !lp_number_of_chars_written.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *lp_number_of_chars_written = n_number_of_chars_to_write };
            }
            set_last_error(ERROR_SUCCESS);
            1
        }
    }

    fn exit_process_impl(u_exit_code: u32, trace_label: &str) {
        if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::ProcessExit) {
            crate::trace::record_hle_call(format!("{trace_label}(code={u_exit_code})"));
        }
        if let Some(ctx) = KernelContext::current() {
            *ctx.exit_code.lock().unwrap_or_else(|e| e.into_inner()) = Some(u_exit_code);
        }
        #[cfg(target_arch = "x86_64")]
        {
            let env = GUEST_EXIT_ENV.with(|c| c.get());
            if !env.is_null() {
                GUEST_EXIT_CODE.with(|c| c.set(u_exit_code));
                // SAFETY: `env` points to a live stack-pinned `GuestJumpBuf` in `run_guest_entry`.
                unsafe { nyxia_hle_longjmp(env) };
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!ExitProcess` (records exit code in [`KernelContext`] and
    /// transfers control back to the active [`run_guest_entry`] landing pad).
    pub extern "win64" fn win64_exit_process(u_exit_code: u32) {
            exit_process_impl(u_exit_code, "ExitProcess");
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetModuleFileNameA`.
    ///
    /// # Safety
    /// `lp_filename` must be writable for `n_size` bytes.
    pub unsafe extern "win64" fn win64_get_module_file_name_a(
            _h_module: isize,
            lp_filename: *mut u8,
            n_size: u32,
        ) -> u32 {
            if lp_filename.is_null() || n_size == 0 {
                return 0;
            }
            let path = b"C:\\nyxia-guest.exe";
            let max_copy = (n_size as usize).saturating_sub(1);
            let copy_len = path.len().min(max_copy);
            // SAFETY: `lp_filename` is writable for `n_size` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(path.as_ptr(), lp_filename, copy_len);
                *lp_filename.add(copy_len) = 0;
            }
            copy_len as u32
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetModuleFileNameW`.
    ///
    /// # Safety
    /// `lp_filename` must be writable for `n_size` `u16` units.
    pub unsafe extern "win64" fn win64_get_module_file_name_w(
            _h_module: isize,
            lp_filename: *mut u16,
            n_size: u32,
        ) -> u32 {
            if lp_filename.is_null() || n_size == 0 {
                return 0;
            }
            let units: Vec<u16> = "C:\\nyxia-guest.exe".encode_utf16().collect();
            let max_copy = (n_size as usize).saturating_sub(1);
            let copy_len = units.len().min(max_copy);
            // SAFETY: `lp_filename` is writable for `n_size` `u16` units.
            unsafe {
                std::ptr::copy_nonoverlapping(units.as_ptr(), lp_filename, copy_len);
                *lp_filename.add(copy_len) = 0;
            }
            copy_len as u32
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetStartupInfoW`.
    ///
    /// # Safety
    /// `lp_startup_info` must point to at least 104 bytes of writable `STARTUPINFOW` storage.
    pub unsafe extern "win64" fn win64_get_startup_info_w(lp_startup_info: *mut u8) {
            if lp_startup_info.is_null() {
                return;
            }
            // Win64 `STARTUPINFOW` is 104 bytes; `cb` is the first `u32`.
            // SAFETY: Caller guarantees valid `STARTUPINFOW` buffer.
            unsafe {
                std::ptr::write_bytes(lp_startup_info, 0, 104);
                *(lp_startup_info as *mut u32) = 104;
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetStartupInfoW(lp={:#x})",
                    lp_startup_info as usize
                ));
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetSystemTimeAsFileTime`.
    ///
    /// # Safety
    /// `lp_system_time_as_file_time` must point to writable [`FILETIME`] storage.
    pub unsafe extern "win64" fn win64_get_system_time_as_file_time(
            lp_system_time_as_file_time: *mut FILETIME,
        ) {
            if lp_system_time_as_file_time.is_null() {
                return;
            }
            // 100ns intervals between 1601-01-01 and 1970-01-01.
            const EPOCH_DIFF_100NS: u64 = 116_444_736_000_000_000;
            let unix_100ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| (d.as_nanos() / 100) as u64)
                .unwrap_or(0);
            let ft = EPOCH_DIFF_100NS.saturating_add(unix_100ns);
            // SAFETY: Checked non-null.
            unsafe {
                *lp_system_time_as_file_time = FILETIME {
                    dw_low_date_time: ft as u32,
                    dw_high_date_time: (ft >> 32) as u32,
                };
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!IsProcessorFeaturePresent`.
    pub extern "win64" fn win64_is_processor_feature_present(processor_feature: u32) -> i32 {
            // Report standard x86-64 baseline features (FP, MMX, SSE, SSE2, SSE3, CMPXCHG16B, RDTSC, NX).
            match processor_feature {
                0 | 3 | 6 | 10 | 12 | 13 | 14 | 17 | 20 => 1,
                _ => 0,
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!IsDebuggerPresent`.
    pub extern "win64" fn win64_is_debugger_present() -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!SetUnhandledExceptionFilter`.
    pub extern "win64" fn win64_set_unhandled_exception_filter(
            lp_top_level_exception_filter: usize,
        ) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let prev = ctx
                .unhandled_exception_filter
                .swap(lp_top_level_exception_filter, Ordering::AcqRel);
            ctx.unhandled_exception_filter_configured
                .store(true, Ordering::Release);
            if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
                crate::trace::record_hle_call(format!(
                    "SetUnhandledExceptionFilter(filter={lp_top_level_exception_filter:#x}) -> {prev:#x}"
                ));
            }
            prev
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!UnhandledExceptionFilter`.
    pub extern "win64" fn win64_unhandled_exception_filter(_exception_info: *const c_void) -> i32 {
            1 // EXCEPTION_EXECUTE_HANDLER
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!EncodePointer`.
    pub extern "win64" fn win64_encode_pointer(ptr: usize) -> usize {
            ptr ^ POINTER_COOKIE
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!DecodePointer`.
    pub extern "win64" fn win64_decode_pointer(ptr: usize) -> usize {
            ptr ^ POINTER_COOKIE
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!FlsAlloc`.
    pub extern "win64" fn win64_fls_alloc(lp_callback: usize) -> u32 {
            let Some(ctx) = active_ctx() else {
                return u32::MAX;
            };
            let mut slots = ctx.fls_callbacks.lock().unwrap_or_else(|e| e.into_inner());
            let idx = if let Some((idx, slot)) = slots.iter_mut().enumerate().find(|(_, s)| s.is_none())
            {
                *slot = Some(lp_callback);
                idx as u32
            } else {
                let idx = slots.len();
                slots.push(Some(lp_callback));
                idx as u32
            };
            drop(slots);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!("FlsAlloc(cb={lp_callback:#x}) -> {idx:#x}"));
            }
            idx
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!FlsFree`.
    pub extern "win64" fn win64_fls_free(dw_fls_index: u32) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let cb = {
                let mut slots = ctx.fls_callbacks.lock().unwrap_or_else(|e| e.into_inner());
                let Some(slot) = slots.get_mut(dw_fls_index as usize) else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                };
                let Some(cb) = slot.take() else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                };
                cb
            };
            let mut vals_to_free = Vec::new();
            {
                let mut vals = ctx.fls_values.lock().unwrap_or_else(|e| e.into_inner());
                let keys: Vec<_> = vals
                    .keys()
                    .filter(|&&(_, idx)| idx == dw_fls_index)
                    .copied()
                    .collect();
                for k in keys {
                    if let Some(v) = vals.remove(&k)
                        && v != 0
                    {
                        vals_to_free.push(v);
                    }
                }
            }
            if cb != 0 && crate::error::may_invoke_guest_callback(cb) {
                type FlsCallbackFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
                // SAFETY: `cb` was registered via `FlsAlloc`.
                let func: FlsCallbackFn = unsafe { std::mem::transmute(cb) };
                let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
                for v in vals_to_free {
                    unsafe { func(v as *mut c_void) };
                }
            }
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!FlsGetValue`.
    pub extern "win64" fn win64_fls_get_value(dw_fls_index: u32) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let valid = ctx
                .fls_callbacks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(dw_fls_index as usize)
                .copied()
                .flatten()
                .is_some();
            if !valid {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let tid = std::thread::current().id();
            let val = ctx
                .fls_values
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&(tid, dw_fls_index))
                .copied()
                .unwrap_or(0);
            set_last_error(ERROR_SUCCESS);
            val
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!FlsSetValue`.
    pub extern "win64" fn win64_fls_set_value(dw_fls_index: u32, lp_fls_data: usize) -> i32 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let valid = ctx
                .fls_callbacks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(dw_fls_index as usize)
                .copied()
                .flatten()
                .is_some();
            if !valid {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let tid = std::thread::current().id();
            ctx.fls_values
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((tid, dw_fls_index), lp_fls_data);
            set_last_error(ERROR_SUCCESS);
            if crate::trace::should_trace_capped_hle_call() {
                crate::trace::record_hle_call(format!(
                    "FlsSetValue(idx={dw_fls_index:#x}, val={lp_fls_data:#x}) -> 1"
                ));
            }
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!InitializeSListHead`.
    ///
    /// # Safety
    /// `list_head` must point to 16 bytes of writable `SLIST_HEADER` storage.
    pub unsafe extern "win64" fn win64_initialize_slist_head(list_head: *mut [u64; 2]) {
            if !list_head.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *list_head = [0, 0] };
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetACP`.
    pub extern "win64" fn win64_get_acp() -> u32 {
            65001 // CP_UTF8
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetCPInfo`.
    ///
    /// # Safety
    /// `lp_cp_info` must point to writable [`CPINFO`] storage.
    pub unsafe extern "win64" fn win64_get_cp_info(code_page: u32, lp_cp_info: *mut CPINFO) -> i32 {
            if lp_cp_info.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let max_char = if code_page == 65001 { 4 } else { 1 };
            // SAFETY: Checked non-null.
            unsafe {
                *lp_cp_info = CPINFO {
                    max_char_size: max_char,
                    default_char: [b'?', 0],
                    lead_byte: [0; 12],
                };
            }
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!MultiByteToWideChar`.
    ///
    /// # Safety
    /// `src` and `dst` must be valid for their respective lengths.
    pub unsafe extern "win64" fn win64_multi_byte_to_wide_char(
            _code_page: u32,
            _dw_flags: u32,
            lp_multi_byte_str: *const u8,
            cb_multi_byte: i32,
            lp_wide_char_str: *mut u16,
            cch_wide_char: i32,
        ) -> i32 {
            if lp_multi_byte_str.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let src_bytes: &[u8] = if cb_multi_byte < 0 {
                let mut len = 0usize;
                while len < 65536 {
                    // SAFETY: Caller guarantees NUL-terminated string when `cb_multi_byte == -1`.
                    if unsafe { *lp_multi_byte_str.add(len) } == 0 {
                        len += 1;
                        break;
                    }
                    len += 1;
                }
                // SAFETY: `len` bytes are valid.
                unsafe { std::slice::from_raw_parts(lp_multi_byte_str, len) }
            } else {
                // SAFETY: `cb_multi_byte` bytes are valid.
                unsafe { std::slice::from_raw_parts(lp_multi_byte_str, cb_multi_byte as usize) }
            };
            let utf16: Vec<u16> = String::from_utf8_lossy(src_bytes).encode_utf16().collect();
            if cch_wide_char == 0 {
                return utf16.len() as i32;
            }
            if lp_wide_char_str.is_null() || (cch_wide_char as usize) < utf16.len() {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: `lp_wide_char_str` has capacity >= `utf16.len()`.
            unsafe {
                std::ptr::copy_nonoverlapping(utf16.as_ptr(), lp_wide_char_str, utf16.len());
            }
            utf16.len() as i32
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!WideCharToMultiByte`.
    ///
    /// # Safety
    /// `src` and `dst` must be valid for their respective lengths.
    pub unsafe extern "win64" fn win64_wide_char_to_multi_byte(
            _code_page: u32,
            _dw_flags: u32,
            lp_wide_char_str: *const u16,
            cch_wide_char: i32,
            lp_multi_byte_str: *mut u8,
            cb_multi_byte: i32,
            _lp_default_char: *const u8,
            _lp_used_default_char: *mut i32,
        ) -> i32 {
            if lp_wide_char_str.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let src_units: &[u16] = if cch_wide_char < 0 {
                let mut len = 0usize;
                while len < 65536 {
                    // SAFETY: Caller guarantees NUL-terminated UTF-16 string.
                    if unsafe { *lp_wide_char_str.add(len) } == 0 {
                        len += 1;
                        break;
                    }
                    len += 1;
                }
                // SAFETY: `len` units are valid.
                unsafe { std::slice::from_raw_parts(lp_wide_char_str, len) }
            } else {
                // SAFETY: `cch_wide_char` units are valid.
                unsafe { std::slice::from_raw_parts(lp_wide_char_str, cch_wide_char as usize) }
            };
            let utf8 = String::from_utf16_lossy(src_units);
            let bytes = utf8.as_bytes();
            if cb_multi_byte == 0 {
                return bytes.len() as i32;
            }
            if lp_multi_byte_str.is_null() || (cb_multi_byte as usize) < bytes.len() {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: `lp_multi_byte_str` has capacity >= `bytes.len()`.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), lp_multi_byte_str, bytes.len());
            }
            bytes.len() as i32
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!OutputDebugStringA`.
    ///
    /// # Safety
    /// `lp_output_string` (if non-null) must be a NUL-terminated ASCII/UTF-8 string.
    pub unsafe extern "win64" fn win64_output_debug_string_a(lp_output_string: *const u8) {
            let Some(ctx) = KernelContext::current() else {
                return;
            };
            if lp_output_string.is_null() {
                return;
            }
            let mut len = 0usize;
            while len < 4096 {
                // SAFETY: Caller guarantees NUL-terminated string.
                if unsafe { *lp_output_string.add(len) } == 0 {
                    break;
                }
                len += 1;
            }
            // SAFETY: `len` bytes are valid.
            let slice = unsafe { std::slice::from_raw_parts(lp_output_string, len) };
            let msg = String::from_utf8_lossy(slice).into_owned();
            crate::trace::record_hle_call(format!("OutputDebugStringA(\"{msg}\")"));
            ctx.debug_strings
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(msg);
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!OutputDebugStringW`.
    ///
    /// # Safety
    /// `lp_output_string` (if non-null) must be a NUL-terminated UTF-16 string.
    pub unsafe extern "win64" fn win64_output_debug_string_w(lp_output_string: *const u16) {
            let Some(ctx) = KernelContext::current() else {
                return;
            };
            if let Some(s) = unsafe { read_utf16_z(lp_output_string) } {
                crate::trace::record_hle_call(format!("OutputDebugStringW(\"{s}\")"));
                ctx.debug_strings
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(s);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetTickCount64`.
    pub extern "win64" fn win64_get_tick_count64() -> u64 {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let freq = u128::from(ctx.query_performance_frequency().max(1));
            let count = u128::from(ctx.query_performance_counter());
            ((count * 1000) / freq) as u64
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!LocalFree`.
    pub extern "win64" fn win64_local_free(h_mem: usize) -> usize {
            if h_mem == 0 {
                set_last_error(ERROR_SUCCESS);
                return 0;
            }
            let Some(ctx) = active_ctx() else {
                return h_mem;
            };
            if ctx.heap.free(ctx.heap.process_heap(), h_mem) {
                set_last_error(ERROR_SUCCESS);
                0
            } else {
                set_last_error(ERROR_INVALID_PARAMETER);
                h_mem
            }
        }
    }

    fn split_command_line_args(cmd: &str) -> Vec<String> {
        let mut args = Vec::new();
        let mut cur = String::new();
        let mut in_quotes = false;
        let mut has_token = false;
        for ch in cmd.chars() {
            match ch {
                '"' => {
                    in_quotes = !in_quotes;
                    has_token = true;
                }
                c if c.is_whitespace() && !in_quotes => {
                    if has_token {
                        args.push(std::mem::take(&mut cur));
                        has_token = false;
                    }
                }
                c => {
                    cur.push(c);
                    has_token = true;
                }
            }
        }
        if has_token {
            args.push(cur);
        }
        if args.is_empty() {
            args.push("nyxia.exe".to_string());
        }
        args
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `shell32!CommandLineToArgvW`.
    ///
    /// # Safety
    /// `lp_cmd_line` (if non-null) must be a NUL-terminated UTF-16 string and
    /// `p_num_args` must point to writable `i32` storage.
    pub unsafe extern "win64" fn win64_command_line_to_argv_w(
            lp_cmd_line: *const u16,
            p_num_args: *mut i32,
        ) -> *mut *mut u16 {
            let Some(ctx) = active_ctx() else {
                return std::ptr::null_mut();
            };
            if p_num_args.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return std::ptr::null_mut();
            }
            let cmd = unsafe { read_utf16_z(lp_cmd_line) }
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    let slice = &ctx.command_line_w;
                    let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
                    String::from_utf16_lossy(&slice[..end])
                });
            let args = split_command_line_args(&cmd);
            let utf16_args: Vec<Vec<u16>> = args
                .iter()
                .map(|a| a.encode_utf16().chain(std::iter::once(0)).collect())
                .collect();
            let table_bytes = (utf16_args.len() + 1) * std::mem::size_of::<usize>();
            let str_bytes: usize = utf16_args.iter().map(|v| v.len() * 2).sum();
            let total_bytes = table_bytes + str_bytes;
            let base = ctx.heap.alloc(ctx.heap.process_heap(), 0, total_bytes);
            if base == 0 {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return std::ptr::null_mut();
            }
            let table_ptr = base as *mut usize;
            let mut str_cursor = base + table_bytes;
            for (i, units) in utf16_args.iter().enumerate() {
                // SAFETY: `base` was allocated with `total_bytes` capacity.
                unsafe {
                    *table_ptr.add(i) = str_cursor;
                    std::ptr::copy_nonoverlapping(units.as_ptr(), str_cursor as *mut u16, units.len());
                }
                str_cursor += units.len() * 2;
            }
            // SAFETY: Trailing NULL pointer in argv table + valid `p_num_args`.
            unsafe {
                *table_ptr.add(utf16_args.len()) = 0;
                *p_num_args = utf16_args.len() as i32;
            }
            set_last_error(ERROR_SUCCESS);
            base as *mut *mut u16
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetCurrentProcess`.
    pub extern "win64" fn win64_get_current_process() -> isize {
            -1
        }
    }

    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;

    unsafe fn get_module_handle_from_address(addr: usize, ph_module: *mut usize) -> (i32, usize) {
        let base = crate::seh::lookup_module_base_for_pc(addr).unwrap_or(0);
        // SAFETY: caller guarantees `ph_module` is non-null and writable.
        unsafe { *ph_module = base };
        let ok = i32::from(base != 0);
        if base != 0 {
            set_last_error(ERROR_SUCCESS);
        } else {
            set_last_error(ERROR_MOD_NOT_FOUND);
        }
        (ok, base)
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetModuleHandleExA`.
    ///
    /// # Safety
    /// `ph_module` must be writable if non-null; `lp_module_name` must be null,
    /// a valid NUL-terminated ASCII string, or an image address when `dw_flags & 4 != 0`.
    pub unsafe extern "win64" fn win64_get_module_handle_ex_a(
            dw_flags: u32,
            lp_module_name: *const u8,
            ph_module: *mut usize,
        ) -> i32 {
            if ph_module.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
                let addr = lp_module_name as usize;
                // SAFETY: `ph_module` is non-null and writable.
                let (ok, base) = unsafe { get_module_handle_from_address(addr, ph_module) };
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "GetModuleHandleExA(flags={dw_flags:#x}, addr={addr:#x}) -> {ok} (base={base:#x})"
                    ));
                }
                return ok;
            }
            // SAFETY: caller guarantees `lp_module_name` is null or valid ASCII C string.
            let h = unsafe { win64_get_module_handle_a(lp_module_name) };
            // SAFETY: `ph_module` is non-null and writable.
            unsafe { *ph_module = h };
            let ok = i32::from(h != 0);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetModuleHandleExA(flags={dw_flags:#x}) -> {ok} (base={h:#x})"
                ));
            }
            ok
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!GetModuleHandleExW`.
    ///
    /// # Safety
    /// `ph_module` must be writable if non-null; `lp_module_name` must be null,
    /// a valid UTF-16 string, or an image address when `dw_flags & 4 != 0`.
    pub unsafe extern "win64" fn win64_get_module_handle_ex_w(
            dw_flags: u32,
            lp_module_name: *const u16,
            ph_module: *mut usize,
        ) -> i32 {
            if ph_module.is_null() {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
                let addr = lp_module_name as usize;
                // SAFETY: `ph_module` is non-null and writable.
                let (ok, base) = unsafe { get_module_handle_from_address(addr, ph_module) };
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "GetModuleHandleExW(flags={dw_flags:#x}, addr={addr:#x}) -> {ok} (base={base:#x})"
                    ));
                }
                return ok;
            }
            // SAFETY: caller guarantees `lp_module_name` is null or valid UTF-16 string.
            let h = unsafe { win64_get_module_handle_w(lp_module_name) };
            // SAFETY: `ph_module` is non-null and writable.
            unsafe { *ph_module = h };
            let ok = i32::from(h != 0);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetModuleHandleExW(flags={dw_flags:#x}) -> {ok} (base={h:#x})"
                ));
            }
            ok
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!InitializeCriticalSectionEx`.
    pub extern "win64" fn win64_initialize_critical_section_ex(
            cs: usize,
            _dw_spin_count: u32,
            _flags: u32,
        ) -> i32 {
            if let Some(ctx) = active_ctx() {
                ctx.initialize_critical_section(cs);
                1
            } else {
                0
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `kernel32!TerminateProcess`.
    pub extern "win64" fn win64_terminate_process(_h_process: isize, u_exit_code: u32) -> i32 {
            exit_process_impl(u_exit_code, "TerminateProcess");
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `RtlCaptureContext` (happy-path CRT/SEH stub: zeroes `CONTEXT`
    /// and sets `CONTEXT_AMD64 | CONTEXT_CONTROL` without capturing live host registers).
    ///
    /// # Safety
    /// `context_record` (if non-null) must point to 1232 bytes of writable `CONTEXT` storage.
    pub unsafe extern "win64" fn win64_rtl_capture_context(context_record: *mut u8) {
            if !context_record.is_null() {
                // SAFETY: Win64 `CONTEXT` is 1232 bytes.
                unsafe {
                    std::ptr::write_bytes(context_record, 0, 1232);
                    // ContextFlags at offset 0x30 = CONTEXT_AMD64 (0x0010_0000) | CONTEXT_CONTROL (0x1)
                    *(context_record.add(0x30) as *mut u32) = 0x0010_0001;
                }
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `RtlLookupFunctionEntry`.
    ///
    /// # Safety
    /// `image_base` (if non-null) must be writable.
    pub unsafe extern "win64" fn win64_rtl_lookup_function_entry(
            _control_pc: u64,
            image_base: *mut u64,
            _history_table: *mut u8,
        ) -> usize {
            if !image_base.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *image_base = 0 };
            }
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `RtlVirtualUnwind`.
    ///
    /// # Safety
    /// `handler_data` and `establisher_frame` (if non-null) must be writable.
    pub unsafe extern "win64" fn win64_rtl_virtual_unwind(
            _handler_type: u32,
            _image_base: u64,
            _control_pc: u64,
            _function_entry: usize,
            _context_record: *mut u8,
            handler_data: *mut usize,
            establisher_frame: *mut u64,
            _context_pointers: *mut u8,
        ) -> usize {
            if !handler_data.is_null() {
                unsafe { *handler_data = 0 };
            }
            if !establisher_frame.is_null() {
                unsafe { *establisher_frame = 0 };
            }
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `RtlAddFunctionTable` (happy-path CRT/SEH stub: returns `TRUE`
    /// without registering dynamic unwind tables).
    pub extern "win64" fn win64_rtl_add_function_table(
            _function_table: usize,
            _entry_count: u32,
            _base_address: u64,
        ) -> u8 {
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `RtlDeleteFunctionTable`.
    pub extern "win64" fn win64_rtl_delete_function_table(_function_table: usize) -> u8 {
            1
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_initterm`.
    ///
    /// # Safety
    /// `pfbegin..pfend` must be a valid range of `usize` function pointers (`extern "win64" fn()`).
    pub unsafe extern "win64" fn win64_crt_initterm(pfbegin: *const usize, pfend: *const usize) {
            if pfbegin.is_null() || pfend.is_null() || pfbegin >= pfend {
                return;
            }
            let mut cur = pfbegin;
            while cur < pfend {
                // SAFETY: Caller guarantees valid function pointer table range.
                let addr = unsafe { *cur };
                if addr != 0 && crate::error::may_invoke_guest_callback(addr) {
                    // SAFETY: Non-null `_initterm` entry is `extern "win64" fn()`.
                    let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn()) = unsafe { std::mem::transmute(addr) };
                    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
                    unsafe { f() };
                }
                cur = unsafe { cur.add(1) };
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_initterm_e`.
    ///
    /// # Safety
    /// `pfbegin..pfend` must be a valid range of `usize` function pointers (`extern "win64" fn() -> i32`).
    pub unsafe extern "win64" fn win64_crt_initterm_e(
            pfbegin: *const usize,
            pfend: *const usize,
        ) -> i32 {
            if pfbegin.is_null() || pfend.is_null() || pfbegin >= pfend {
                return 0;
            }
            let mut cur = pfbegin;
            while cur < pfend {
                // SAFETY: Caller guarantees valid function pointer table range.
                let addr = unsafe { *cur };
                if addr != 0 && crate::error::may_invoke_guest_callback(addr) {
                    // SAFETY: Non-null `_initterm_e` entry is `extern "win64" fn() -> i32`.
                    let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> i32)= unsafe { std::mem::transmute(addr) };
                    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
                    let rc = unsafe { f() };
                    if rc != 0 {
                        return rc;
                    }
                } else if addr != 0 {
                    return -1;
                }
                cur = unsafe { cur.add(1) };
            }
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_crt_atexit`.
    pub extern "win64" fn win64_crt_atexit(_func: usize) -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_configure_narrow_argv`.
    pub extern "win64" fn win64_crt_configure_narrow_argv(_mode: i32) -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_configure_wide_argv`.
    pub extern "win64" fn win64_crt_configure_wide_argv(_mode: i32) -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_initialize_narrow_environment`.
    pub extern "win64" fn win64_crt_initialize_narrow_environment() -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_initialize_wide_environment`.
    pub extern "win64" fn win64_crt_initialize_wide_environment() -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!__p___argc`.
    pub extern "win64" fn win64_crt_p_argc() -> *mut i32 {
            static mut GUEST_ARGC: i32 = 1;
            std::ptr::addr_of_mut!(GUEST_ARGC)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!__p___argv`.
    pub extern "win64" fn win64_crt_p_argv() -> *mut *mut *mut u8 {
            static mut ARG0: [u8; 16] = *b"nyxia-guest.exe\0";
            static mut ARGV_LIST: [*mut u8; 2] = [
                std::ptr::addr_of_mut!(ARG0) as *mut u8,
                std::ptr::null_mut(),
            ];
            static mut ARGV_PTR: *mut *mut u8 = std::ptr::addr_of_mut!(ARGV_LIST) as *mut *mut u8;
            std::ptr::addr_of_mut!(ARGV_PTR)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!__p___wargv`.
    pub extern "win64" fn win64_crt_p_wargv() -> *mut *mut *mut u16 {
            static mut WARG0: [u16; 16] = [
                b'n' as u16,
                b'y' as u16,
                b'x' as u16,
                b'i' as u16,
                b'a' as u16,
                b'-' as u16,
                b'g' as u16,
                b'u' as u16,
                b'e' as u16,
                b's' as u16,
                b't' as u16,
                b'.' as u16,
                b'e' as u16,
                b'x' as u16,
                b'e' as u16,
                0,
            ];
            static mut WARGV_LIST: [*mut u16; 2] = [
                std::ptr::addr_of_mut!(WARG0) as *mut u16,
                std::ptr::null_mut(),
            ];
            static mut WARGV_PTR: *mut *mut u16 = std::ptr::addr_of_mut!(WARGV_LIST) as *mut *mut u16;
            std::ptr::addr_of_mut!(WARGV_PTR)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_set_app_type`.
    pub extern "win64" fn win64_crt_set_app_type(_app_type: i32) {}
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `ucrtbase!_set_fmode`.
    pub extern "win64" fn win64_crt_set_fmode(_mode: i32) -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `memcpy`.
    ///
    /// # Safety
    /// `dst` and `src` must be valid for `count` bytes.
    pub unsafe extern "win64" fn win64_crt_memcpy(
            dst: *mut u8,
            src: *const u8,
            count: usize,
        ) -> *mut u8 {
            if count > 0 && !dst.is_null() && !src.is_null() {
                unsafe { std::ptr::copy(src, dst, count) };
            }
            dst
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `memmove`.
    ///
    /// # Safety
    /// `dst` and `src` must be valid for `count` bytes.
    pub unsafe extern "win64" fn win64_crt_memmove(
            dst: *mut u8,
            src: *const u8,
            count: usize,
        ) -> *mut u8 {
            if count > 0 && !dst.is_null() && !src.is_null() {
                unsafe { std::ptr::copy(src, dst, count) };
            }
            dst
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `memset`.
    ///
    /// # Safety
    /// `dst` must be writable for `count` bytes.
    pub unsafe extern "win64" fn win64_crt_memset(dst: *mut u8, val: i32, count: usize) -> *mut u8 {
            if count > 0 && !dst.is_null() {
                unsafe { std::ptr::write_bytes(dst, val as u8, count) };
            }
            dst
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `memcmp`.
    ///
    /// # Safety
    /// `a` and `b` must be readable for `count` bytes.
    pub unsafe extern "win64" fn win64_crt_memcmp(a: *const u8, b: *const u8, count: usize) -> i32 {
            if count == 0 || a.is_null() || b.is_null() {
                return 0;
            }
            let sa = unsafe { std::slice::from_raw_parts(a, count) };
            let sb = unsafe { std::slice::from_raw_parts(b, count) };
            match sa.cmp(sb) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `strlen`.
    ///
    /// # Safety
    /// `s` (if non-null) must be a NUL-terminated C string.
    pub unsafe extern "win64" fn win64_crt_strlen(s: *const u8) -> usize {
            if s.is_null() {
                return 0;
            }
            unsafe { CStr::from_ptr(s.cast()).to_bytes().len() }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `malloc`.
    pub extern "win64" fn win64_crt_malloc(size: usize) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            ctx.heap.alloc(ctx.heap.process_heap(), 0, size)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `calloc`.
    pub extern "win64" fn win64_crt_calloc(num: usize, size: usize) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            let Some(total) = num.checked_mul(size) else {
                return 0;
            };
            ctx.heap
                .alloc(ctx.heap.process_heap(), crate::HEAP_ZERO_MEMORY, total)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `realloc`.
    pub extern "win64" fn win64_crt_realloc(ptr: usize, new_size: usize) -> usize {
            let Some(ctx) = active_ctx() else {
                return 0;
            };
            if ptr == 0 {
                return ctx.heap.alloc(ctx.heap.process_heap(), 0, new_size);
            }
            ctx.heap.realloc(ctx.heap.process_heap(), 0, ptr, new_size)
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `free`.
    pub extern "win64" fn win64_crt_free(ptr: usize) {
            if ptr == 0 {
                return;
            }
            if let Some(ctx) = active_ctx() {
                ctx.heap.free(ctx.heap.process_heap(), ptr);
            }
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `__C_specific_handler`.
    pub extern "win64" fn win64_crt_c_specific_handler(
            _exception_record: usize,
            _establisher_frame: usize,
            _context_record: usize,
            _dispatcher_context: usize,
        ) -> i32 {
            1 // ExceptionContinueSearch
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `_cexit`.
    pub extern "win64" fn win64_crt_cexit() {}
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `_register_onexit_function`.
    pub extern "win64" fn win64_crt_register_onexit_function(_table: usize, _func: usize) -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `_initialize_onexit_table`.
    pub extern "win64" fn win64_crt_initialize_onexit_table(_table: usize) -> i32 {
            0
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `_seh_filter_exe` / `_seh_filter_dll`.
    pub extern "win64" fn win64_crt_seh_filter(_xcpt_num: u32, _pxcpt_info: usize) -> i32 {
            1 // EXCEPTION_EXECUTE_HANDLER
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `_get_initial_narrow_environment`.
    pub extern "win64" fn win64_crt_get_initial_narrow_environment() -> *mut *mut u8 {
            static mut EMPTY_ENV: [*mut u8; 1] = [std::ptr::null_mut()];
            std::ptr::addr_of_mut!(EMPTY_ENV) as *mut *mut u8
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `_get_initial_wide_environment`.
    pub extern "win64" fn win64_crt_get_initial_wide_environment() -> *mut *mut u16 {
            static mut EMPTY_WENV: [*mut u16; 1] = [std::ptr::null_mut()];
            std::ptr::addr_of_mut!(EMPTY_WENV) as *mut *mut u16
        }
    }

    nyxia_guest_fn! {
    /// Win64 ABI thunk for `abort` / `terminate`.
    pub extern "win64" fn win64_crt_abort() {
            win64_exit_process(3);
        }
    }
}

#[cfg(test)]
mod pin_tests {
    use super::*;
    use nyxia_os::{default_clock, default_memory};
    use nyxia_vfs::LooseDirVfs;

    #[test]
    fn pin_virtual_range_blocks_decommit_release_and_unreadable_protect_until_drop() {
        let dir = std::env::temp_dir().join(format!("nyxia-pin-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
        let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

        let base = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(base, 0, "commit 8 KiB");
        let pin = kernel
            .pin_virtual_range(base, 4096)
            .expect("pin first committed page");

        assert!(!kernel.virtual_free(base, 4096, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(kernel.virtual_protect(base, 4096, PAGE_NOACCESS).is_err());
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(
            kernel
                .virtual_protect(base, 4096, PAGE_READWRITE | PAGE_GUARD)
                .is_err()
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

        // Non-overlapping page remains mutable; dropping the pin unblocks the first page.
        assert!(
            kernel
                .virtual_protect(base + 4096, 4096, PAGE_READONLY)
                .is_ok()
        );
        assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_ok());

        drop(pin);
        assert!(kernel.virtual_protect(base, 4096, PAGE_NOACCESS).is_ok());
        assert!(kernel.virtual_free(base, 4096, MEM_DECOMMIT));
        assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pin_virtual_range_blocks_recommit_unreadable_protect_until_drop() {
        let dir =
            std::env::temp_dir().join(format!("nyxia-pin-recommit-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
        let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

        let base = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(base, 0, "commit 8 KiB");
        let pin = kernel
            .pin_virtual_range(base, 4096)
            .expect("pin first committed page");

        // Recommit revoking readability on the pinned page must fail closed.
        assert_eq!(
            kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_NOACCESS),
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(
            kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD),
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

        // Non-overlapping page remains mutable; readable recommit on pinned page succeeds.
        assert_eq!(
            kernel.virtual_alloc(base + 4096, 4096, MEM_COMMIT, PAGE_NOACCESS),
            base + 4096
        );
        assert_eq!(
            kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READONLY),
            base
        );

        // Dropping the pin unblocks unreadable recommit.
        drop(pin);
        assert_eq!(
            kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_NOACCESS),
            base
        );
        assert_eq!(
            kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD),
            base
        );
        assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pin_virtual_range_writable_rejects_readonly_uncommitted_and_blocks_revoke_until_drop() {
        let dir =
            std::env::temp_dir().join(format!("nyxia-pin-writable-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
        let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

        let base = kernel.virtual_alloc(0, 12288, MEM_RESERVE, PAGE_NOACCESS);
        assert_ne!(base, 0);
        // Uncommitted pages cannot be writable-pinned.
        assert!(kernel.pin_virtual_range_writable(base, 4096).is_none());

        // Commit first page RW, second page RO, third page stays uncommitted.
        assert_eq!(
            kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE),
            base
        );
        assert_eq!(
            kernel.virtual_alloc(base + 4096, 4096, MEM_COMMIT, PAGE_READONLY),
            base + 4096
        );
        assert!(
            kernel
                .pin_virtual_range_writable(base + 4096, 4096)
                .is_none()
        );
        assert!(kernel.pin_virtual_range_writable(base, 8192).is_none());

        let pin = kernel
            .pin_virtual_range_writable(base, 4096)
            .expect("pin committed RW page");

        // While held, decommit, release, VirtualProtect(RO), and recommit(RO) all fail closed.
        assert!(!kernel.virtual_free(base, 4096, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_err());
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(
            kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READONLY),
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(
            kernel
                .virtual_protect(base, 4096, PAGE_READWRITE | PAGE_GUARD)
                .is_err()
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

        // Another writable protection (PAGE_EXECUTE_READWRITE) remains allowed.
        assert!(
            kernel
                .virtual_protect(base, 4096, PAGE_EXECUTE_READWRITE)
                .is_ok()
        );

        // After drop, VirtualProtect(RO) and VirtualFree succeed.
        drop(pin);
        assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_ok());
        assert!(kernel.virtual_free(base, 4096, MEM_DECOMMIT));
        assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod guest_allocation_runs_tests {
    use super::*;
    use nyxia_os::{default_clock, default_memory};
    use nyxia_vfs::LooseDirVfs;
    use std::path::PathBuf;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(1);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("nyxia-vm-runs-{label}-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_synthetic_alloc(base: usize, page_count: usize, page_size: usize) -> GuestAllocation {
        let size = page_count * page_size;
        GuestAllocation::placeholder(
            VirtualRegion::from_raw(base, size, false),
            base,
            page_size,
            0,
        )
    }

    fn assert_run_invariants(alloc: &GuestAllocation) {
        if alloc.page_count == 0 {
            assert!(
                alloc.runs.is_empty(),
                "zero-page allocation must have empty runs"
            );
            return;
        }
        assert!(
            alloc.runs.contains_key(&0),
            "non-empty allocation must have key 0"
        );
        let mut prev: Option<(usize, PageState)> = None;
        for (&start, &state) in &alloc.runs {
            assert!(
                start < alloc.page_count,
                "run start {start} must be < page_count {}",
                alloc.page_count
            );
            if let Some((prev_start, prev_state)) = prev {
                assert!(prev_start < start);
                assert_ne!(
                    prev_state, state,
                    "adjacent runs at {prev_start} and {start} must be coalesced"
                );
            }
            prev = Some((start, state));
        }
    }

    #[test]
    fn empty_allocation_invariants() {
        let mut alloc = make_synthetic_alloc(0x1000_0000, 0, 4096);
        assert_run_invariants(&alloc);
        assert!(!alloc.has_committed_pages());
        assert!(alloc.is_range_committed_and_readable(0..0));
        alloc.set_range_state(
            0..0,
            PageState {
                committed: true,
                protection: PAGE_READWRITE,
            },
        );
        assert_eq!(
            alloc.set_range_protection(0..0, PAGE_READONLY),
            PAGE_NOACCESS
        );
        alloc.reset_uncommitted();
        assert_run_invariants(&alloc);
    }

    #[test]
    fn split_merge_and_coalesce_state_and_protection() {
        let rw = PageState {
            committed: true,
            protection: PAGE_READWRITE,
        };
        let ro = PageState {
            committed: true,
            protection: PAGE_READONLY,
        };
        let mut alloc = make_synthetic_alloc(0x2000_0000, 16, 4096);
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 1);
        assert_eq!(alloc.run_at(0), (0, 16, PageState::UNCOMMITTED));
        assert_eq!(alloc.run_at(15), (0, 16, PageState::UNCOMMITTED));
        assert!(!alloc.has_committed_pages());

        // Partial commit in the middle splits into 3 runs.
        alloc.set_range_state(4..8, rw);
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 3);
        assert_eq!(alloc.run_at(3), (0, 4, PageState::UNCOMMITTED));
        assert_eq!(alloc.run_at(5), (4, 8, rw));
        assert_eq!(alloc.run_at(8), (8, 16, PageState::UNCOMMITTED));
        assert!(alloc.has_committed_pages());

        // No-op commit inside an identical run keeps run count unchanged.
        alloc.set_range_state(5..7, rw);
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 3);

        // Adjacent commit extends and coalesces on both sides.
        alloc.set_range_state(2..4, rw);
        alloc.set_range_state(8..10, rw);
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 3);
        assert_eq!(alloc.run_at(2), (2, 10, rw));

        // Partial protect splits inside the committed run.
        assert_eq!(
            alloc.set_range_protection(4..6, PAGE_READONLY),
            PAGE_READWRITE
        );
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 5);
        assert_eq!(alloc.run_at(3), (2, 4, rw));
        assert_eq!(alloc.run_at(4), (4, 6, ro));
        assert_eq!(alloc.run_at(6), (6, 10, rw));

        // Protect across mixed uncommitted + committed + uncommitted preserves committed flags
        // and coalesces the internal committed runs (2..4 RW, 4..6 RO, 6..10 RW -> 2..10 RO).
        assert_eq!(
            alloc.set_range_protection(1..12, PAGE_READONLY),
            PAGE_NOACCESS
        );
        assert_run_invariants(&alloc);
        let uncomm_ro = PageState {
            committed: false,
            protection: PAGE_READONLY,
        };
        assert_eq!(alloc.run_at(0), (0, 1, PageState::UNCOMMITTED));
        assert_eq!(alloc.run_at(1), (1, 2, uncomm_ro));
        assert_eq!(alloc.run_at(2), (2, 10, ro));
        assert_eq!(alloc.run_at(10), (10, 12, uncomm_ro));
        assert_eq!(alloc.run_at(12), (12, 16, PageState::UNCOMMITTED));

        // Protecting uncommitted sub-ranges back to NOACCESS coalesces with outer runs.
        assert_eq!(
            alloc.set_range_protection(0..2, PAGE_NOACCESS),
            PAGE_NOACCESS
        );
        assert_eq!(
            alloc.set_range_protection(10..16, PAGE_NOACCESS),
            PAGE_READONLY
        );
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 3);
        assert_eq!(alloc.run_at(0), (0, 2, PageState::UNCOMMITTED));
        assert_eq!(alloc.run_at(5), (2, 10, ro));
        assert_eq!(alloc.run_at(10), (10, 16, PageState::UNCOMMITTED));

        // Partial decommit splits committed run; full decommit coalesces back to 1 run.
        alloc.set_range_state(4..6, PageState::UNCOMMITTED);
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 5);
        alloc.set_range_state(2..10, PageState::UNCOMMITTED);
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 1);
        assert!(!alloc.has_committed_pages());
    }

    #[test]
    fn differential_model_matches_run_map() {
        let page_count = 64;
        let mut alloc = make_synthetic_alloc(0x3000_0000, page_count, 4096);
        let mut model = vec![PageState::UNCOMMITTED; page_count];
        let prots = [
            PAGE_NOACCESS,
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_EXECUTE,
            PAGE_EXECUTE_READ,
            PAGE_READWRITE | PAGE_GUARD,
        ];

        // Deterministic LCG for reproducible differential testing.
        let mut seed: u64 = 0x51A7_C0DE_1234_5678;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        for step in 0..500 {
            let a = (next_u64() as usize) % page_count;
            let b = (next_u64() as usize) % page_count;
            let (start, end) = if a <= b { (a, b + 1) } else { (b, a + 1) };
            let prot = prots[(next_u64() as usize) % prots.len()];

            if step % 3 == 0 {
                let committed = (next_u64() & 1) != 0;
                let state = PageState {
                    committed,
                    protection: prot,
                };
                alloc.set_range_state(start..end, state);
                model[start..end].fill(state);
            } else if step % 3 == 1 {
                let got_old = alloc.set_range_protection(start..end, prot);
                let expected_old = model[start].protection;
                assert_eq!(got_old, expected_old, "step {step} old protection mismatch");
                for slot in &mut model[start..end] {
                    slot.protection = prot;
                }
            } else {
                alloc.reset_uncommitted();
                model.fill(PageState::UNCOMMITTED);
            }

            assert_run_invariants(&alloc);
            assert_eq!(
                alloc.has_committed_pages(),
                model.iter().any(|s| s.committed),
                "step {step} has_committed_pages mismatch"
            );

            for idx in 0..page_count {
                let expected = model[idx];
                let mut exp_start = idx;
                while exp_start > 0 && model[exp_start - 1] == expected {
                    exp_start -= 1;
                }
                let mut exp_end = idx + 1;
                while exp_end < page_count && model[exp_end] == expected {
                    exp_end += 1;
                }
                assert_eq!(
                    alloc.run_at(idx),
                    (exp_start, exp_end, expected),
                    "step {step} run_at({idx}) mismatch"
                );
            }

            let qa = (next_u64() as usize) % page_count;
            let qb = (next_u64() as usize) % page_count;
            let (qs, qe) = if qa <= qb { (qa, qb + 1) } else { (qb, qa + 1) };
            let exp_readable = model[qs..qe]
                .iter()
                .all(|s| s.committed && is_readable_win32_protection(s.protection));
            assert_eq!(
                alloc.is_range_committed_and_readable(qs..qe),
                exp_readable,
                "step {step} is_range_committed_and_readable({qs}..{qe}) mismatch"
            );
        }
    }

    #[test]
    fn kernel_multi_run_query_protect_pin_and_placeholder_lifecycle() {
        let temp = TempDir::new("kernel-vm-lifecycle");
        let vfs = Arc::new(LooseDirVfs::open(&temp.0).unwrap());
        let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());
        let page = default_memory().page_size();
        let alloc_size = ALLOCATION_GRANULARITY * 2;
        let pages_total = alloc_size / page;

        // Reserve without commit -> single uncommitted run.
        let base = kernel.virtual_alloc(0, alloc_size, MEM_RESERVE, PAGE_NOACCESS);
        assert_ne!(base, 0);
        assert_eq!(
            kernel.query_virtual_region(base),
            Some((base, base, alloc_size, false, PAGE_NOACCESS))
        );
        assert_eq!(
            kernel.query_virtual_allocation(base + page),
            Some(VirtualAllocationInfo {
                allocation_base: base,
                allocation_size: alloc_size,
                region_base: base,
                region_size: alloc_size,
                committed: false,
                protection: PAGE_NOACCESS,
            })
        );
        assert!(kernel.query_virtual_allocation(base + alloc_size).is_none());

        // Commit pages [2..5) RW and [5..8) RO.
        assert_eq!(
            kernel.virtual_alloc(base + 2 * page, 3 * page, MEM_COMMIT, PAGE_READWRITE),
            base + 2 * page
        );
        assert_eq!(
            kernel.virtual_alloc(base + 5 * page, 3 * page, MEM_COMMIT, PAGE_READONLY),
            base + 5 * page
        );

        assert_eq!(
            kernel.query_virtual_region(base),
            Some((base, base, 2 * page, false, PAGE_NOACCESS))
        );
        assert_eq!(
            kernel.query_virtual_region(base + 4 * page),
            Some((base + 2 * page, base, 3 * page, true, PAGE_READWRITE))
        );
        assert_eq!(
            kernel.query_virtual_region(base + 5 * page),
            Some((base + 5 * page, base, 3 * page, true, PAGE_READONLY))
        );
        assert_eq!(
            kernel.query_virtual_region(base + 8 * page),
            Some((
                base + 8 * page,
                base,
                (pages_total - 8) * page,
                false,
                PAGE_NOACCESS
            ))
        );

        // Pin spanning two adjacent committed readable runs (RW + RO) succeeds.
        let pin = kernel
            .pin_virtual_range(base + 3 * page, 4 * page)
            .expect("pin across adjacent RW and RO committed runs");
        assert!(!kernel.virtual_free(base + 4 * page, 2 * page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(
            kernel
                .virtual_protect(base + 4 * page, 2 * page, PAGE_NOACCESS)
                .is_err()
        );
        drop(pin);

        // Pin overlapping uncommitted page fails.
        assert!(kernel.pin_virtual_range(base + page, 3 * page).is_none());

        // VirtualProtect splits inside a committed run [2..5) RW -> [2..3) RW, [3..4) RO, [4..5) RW.
        let old_mid = kernel
            .virtual_protect(base + 3 * page, page, PAGE_READONLY)
            .expect("split committed RW run with RO page");
        assert_eq!(old_mid, PAGE_READWRITE);
        assert_eq!(
            kernel.query_virtual_region(base + 2 * page),
            Some((base + 2 * page, base, page, true, PAGE_READWRITE))
        );
        assert_eq!(
            kernel.query_virtual_region(base + 3 * page),
            Some((base + 3 * page, base, page, true, PAGE_READONLY))
        );
        assert_eq!(
            kernel.query_virtual_region(base + 4 * page),
            Some((base + 4 * page, base, page, true, PAGE_READWRITE))
        );

        // VirtualProtect across committed [2..5) (RW, RO, RW) + [5..7) RO returns the old
        // protection at the start page and coalesces the committed runs into [2..8) RO.
        let old = kernel
            .virtual_protect(base + 2 * page, 5 * page, PAGE_READONLY)
            .expect("protect adjacent committed runs");
        assert_eq!(old, PAGE_READWRITE);
        assert_eq!(
            kernel.query_virtual_allocation(base + 2 * page),
            Some(VirtualAllocationInfo {
                allocation_base: base,
                allocation_size: alloc_size,
                region_base: base + 2 * page,
                region_size: 6 * page,
                committed: true,
                protection: PAGE_READONLY,
            })
        );

        // Execute-only and guard pages are not CPU-readable for pinning.
        assert!(
            kernel
                .virtual_protect(base + 2 * page, page, PAGE_EXECUTE)
                .is_ok()
        );
        assert!(kernel.pin_virtual_range(base + 2 * page, page).is_none());
        assert!(
            kernel
                .virtual_protect(base + 3 * page, page, PAGE_READONLY | PAGE_GUARD)
                .is_ok()
        );
        assert!(kernel.pin_virtual_range(base + 3 * page, page).is_none());

        // Decommit middle and verify full coalescing back into a single uncommitted run.
        assert!(kernel.virtual_free(base + 2 * page, 6 * page, MEM_DECOMMIT));
        assert_eq!(
            kernel.query_virtual_region(base + 4 * page),
            Some((base, base, alloc_size, false, PAGE_NOACCESS))
        );
        assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

        // Placeholder split -> replace -> pin denied on placeholder -> revert -> coalesce -> release.
        let ph = kernel.virtual_alloc_placeholder(0, alloc_size, 0);
        assert_ne!(ph, 0);
        assert!(kernel.virtual_free(
            ph,
            ALLOCATION_GRANULARITY,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER
        ));
        let ph_upper = ph + ALLOCATION_GRANULARITY;
        assert_eq!(
            kernel.virtual_replace_placeholder(
                ph,
                ALLOCATION_GRANULARITY,
                MEM_COMMIT,
                PAGE_READWRITE,
                0
            ),
            ph
        );
        assert_eq!(
            kernel.query_virtual_region(ph),
            Some((ph, ph, ALLOCATION_GRANULARITY, true, PAGE_READWRITE))
        );
        assert_eq!(
            kernel.query_virtual_region(ph_upper),
            Some((
                ph_upper,
                ph_upper,
                ALLOCATION_GRANULARITY,
                false,
                PAGE_NOACCESS
            ))
        );
        assert!(
            kernel
                .pin_virtual_range(ph, ALLOCATION_GRANULARITY)
                .is_some()
        );
        assert!(
            kernel
                .pin_virtual_range(ph_upper, ALLOCATION_GRANULARITY)
                .is_none()
        );

        // Replace upper placeholder as well and verify pinning across adjacent allocations.
        assert_eq!(
            kernel.virtual_replace_placeholder(
                ph_upper,
                ALLOCATION_GRANULARITY,
                MEM_COMMIT,
                PAGE_READONLY,
                0
            ),
            ph_upper
        );
        let cross_pin = kernel
            .pin_virtual_range(ph_upper - page, 2 * page)
            .expect("pin across adjacent committed allocations");
        assert!(!kernel.virtual_free(ph_upper, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        drop(cross_pin);

        // Revert both committed replacements back to placeholders.
        assert!(kernel.virtual_free(ph_upper, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert!(kernel.virtual_free(ph, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert_eq!(
            kernel.query_virtual_region(ph),
            Some((ph, ph, ALLOCATION_GRANULARITY, false, PAGE_NOACCESS))
        );
        assert!(
            kernel
                .pin_virtual_range(ph, ALLOCATION_GRANULARITY)
                .is_none()
        );

        // Coalesce split placeholders back into a single allocation.
        assert!(kernel.virtual_free(ph, alloc_size, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS));
        assert_eq!(
            kernel.query_virtual_allocation(ph + ALLOCATION_GRANULARITY),
            Some(VirtualAllocationInfo {
                allocation_base: ph,
                allocation_size: alloc_size,
                region_base: ph,
                region_size: alloc_size,
                committed: false,
                protection: PAGE_NOACCESS,
            })
        );
        assert!(kernel.virtual_free(ph, 0, MEM_RELEASE));
    }

    #[test]
    fn multi_million_page_reservation_queries_are_logarithmic() {
        // 4,194,304 x 4 KiB pages = 16 GiB virtual reservation.
        let page_count = 4 * 1024 * 1024;
        let page_size = 4096;
        let mut alloc = make_synthetic_alloc(0x1_0000_0000, page_count, page_size);
        let rw = PageState {
            committed: true,
            protection: PAGE_READWRITE,
        };
        let ro = PageState {
            committed: true,
            protection: PAGE_READONLY,
        };

        alloc.set_range_state(1_000_000..1_001_024, rw);
        alloc.set_range_state(2_500_000..2_504_096, ro);
        alloc.set_range_state(4_000_000..4_000_512, rw);
        assert_run_invariants(&alloc);
        assert_eq!(alloc.runs.len(), 7);

        let queries = 100_000usize;
        let start = Instant::now();
        for i in 0..queries {
            let page_idx = (i * 2654435761usize) % page_count;
            let (s, e, st) = alloc.run_at(page_idx);
            assert!(s <= page_idx && page_idx < e);
            if (1_000_000..1_001_024).contains(&page_idx) {
                assert_eq!((s, e, st), (1_000_000, 1_001_024, rw));
            } else if (2_500_000..2_504_096).contains(&page_idx) {
                assert_eq!((s, e, st), (2_500_000, 2_504_096, ro));
            } else if (4_000_000..4_000_512).contains(&page_idx) {
                assert_eq!((s, e, st), (4_000_000, 4_000_512, rw));
            } else {
                assert!(!st.committed);
            }
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "{queries} run_at queries over {page_count} pages took {elapsed:?}"
        );
    }
}

#[cfg(test)]
mod stack_floor_tests {
    use super::*;
    use std::ffi::c_void;
    use std::path::PathBuf;

    use crate::dstorage::{
        DStorageQueueDescXbox, DStorageRequestDestinationXbox, DStorageRequestOptionsXbox,
        DStorageRequestSourceXbox, DStorageRequestXbox, IDStorageFactoryX2Vtbl,
        IDStorageQueueX2Vtbl, IDStorageStatusArrayVtbl, win64_xcrdapi_dstorage_get_factory,
    };
    use crate::gdk::S_OK;
    use nyxia_os::{default_clock, default_memory};
    use nyxia_vfs::LooseDirVfs;

    #[repr(C)]
    struct ComObject<V> {
        lp_vtbl: *const V,
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(1);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "nyxia-stack-floor-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn effective_guest_thread_stack_size_enforces_minimum_floor() {
        assert_eq!(
            effective_guest_thread_stack_size(0),
            MIN_GUEST_THREAD_STACK_BYTES
        );
        assert_eq!(
            effective_guest_thread_stack_size(64 * 1024),
            MIN_GUEST_THREAD_STACK_BYTES
        );
        assert_eq!(
            effective_guest_thread_stack_size(2 * 1024 * 1024),
            2 * 1024 * 1024
        );
        assert_eq!(
            effective_guest_thread_stack_size(4 * 1024 * 1024),
            4 * 1024 * 1024
        );
    }

    #[test]
    fn small_requested_guest_stack_survives_dstorage_zlib_submit() {
        use std::io::Write;

        let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 37) ^ (i >> 2)) as u8).collect();
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&payload).unwrap();
        let compressed = enc.finish().unwrap();

        let temp = TempDir::new("dstorage-zlib");
        let vfs = Arc::new(LooseDirVfs::open(&temp.0).unwrap());
        let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());

        let cfg = ThreadConfig {
            stack_size: Some(effective_guest_thread_stack_size(64 * 1024)),
            ..Default::default()
        };

        let ctx_child = Arc::clone(&ctx);
        let handle = default_thread()
            .spawn(
                cfg,
                Box::new(move || {
                    let _guard = KernelContext::enter(&ctx_child);

                    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
                    // SAFETY: output pointer is valid and aligned.
                    unsafe {
                        assert_eq!(
                            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
                            S_OK
                        );
                    }
                    let factory =
                        // SAFETY: factory creation returned S_OK with a valid COM pointer.
                        unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
                    let f_vtbl = unsafe { &*factory.lp_vtbl };

                    let mut status_ptr: *mut c_void = std::ptr::null_mut();
                    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
                    let desc_x = DStorageQueueDescXbox::default();
                    unsafe {
                        assert_eq!(
                            (f_vtbl.create_status_array)(
                                factory_ptr,
                                4,
                                std::ptr::null(),
                                std::ptr::null(),
                                &mut status_ptr
                            ),
                            S_OK
                        );
                        assert_eq!(
                            (f_vtbl.create_queue)(
                                factory_ptr,
                                &desc_x,
                                std::ptr::null(),
                                &mut queue_ptr
                            ),
                            S_OK
                        );
                    }

                    let q = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
                    let q_vtbl = unsafe { &*q.lp_vtbl };
                    let st =
                        unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
                    let st_vtbl = unsafe { &*st.lp_vtbl };

                    let mut dst = vec![0u8; payload.len()];
                    let req = DStorageRequestXbox {
                        options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                        destination: DStorageRequestDestinationXbox {
                            destination: dst.as_mut_ptr() as *mut c_void,
                        },
                        destination_size: dst.len() as u32,
                        source: DStorageRequestSourceXbox {
                            source: compressed.as_ptr() as *const c_void,
                        },
                        source_size: compressed.len() as u32,
                        intermediate_size: 0,
                        cancellation_tag: 0x355,
                        name: std::ptr::null(),
                    };

                    unsafe {
                        (q_vtbl.enqueue_request)(queue_ptr, &req);
                        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                        (q_vtbl.submit)(queue_ptr);
                        assert!((st_vtbl.is_complete)(status_ptr, 0));
                        assert_eq!((st_vtbl.get_hresult)(status_ptr, 0), S_OK);
                        assert_eq!(dst, payload);

                        (st_vtbl.release)(status_ptr);
                        (q_vtbl.close)(queue_ptr);
                        (q_vtbl.release)(queue_ptr);
                        (f_vtbl.release)(factory_ptr);
                    }
                }),
            )
            .expect("spawn guest-floor worker thread");

        handle
            .join()
            .expect("worker thread completed without overflow");
    }

    struct CountingHostMemory {
        inner: Box<dyn HostMemory>,
        decommit_calls: std::sync::atomic::AtomicUsize,
    }

    impl CountingHostMemory {
        fn new(inner: Box<dyn HostMemory>) -> Self {
            Self {
                inner,
                decommit_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn decommit_calls(&self) -> usize {
            self.decommit_calls.load(Ordering::SeqCst)
        }
    }

    impl HostMemory for CountingHostMemory {
        fn page_size(&self) -> usize {
            self.inner.page_size()
        }

        fn allocation_granularity(&self) -> usize {
            self.inner.allocation_granularity()
        }

        fn reserve(&self, size: usize, alignment: usize) -> nyxia_os::OsResult<VirtualRegion> {
            self.inner.reserve(size, alignment)
        }

        fn reserve_at(
            &self,
            preferred_base: Option<usize>,
            size: usize,
            alignment: usize,
        ) -> nyxia_os::OsResult<VirtualRegion> {
            self.inner.reserve_at(preferred_base, size, alignment)
        }

        fn reserve_watched(
            &self,
            size: usize,
            alignment: usize,
        ) -> nyxia_os::OsResult<VirtualRegion> {
            self.inner.reserve_watched(size, alignment)
        }

        fn commit(
            &self,
            region: &VirtualRegion,
            offset: usize,
            size: usize,
            prot: MemoryProtection,
        ) -> nyxia_os::OsResult<()> {
            self.inner.commit(region, offset, size, prot)
        }

        fn decommit(
            &self,
            region: &VirtualRegion,
            offset: usize,
            size: usize,
        ) -> nyxia_os::OsResult<()> {
            self.decommit_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.decommit(region, offset, size)
        }

        fn protect(
            &self,
            region: &VirtualRegion,
            offset: usize,
            size: usize,
            prot: MemoryProtection,
        ) -> nyxia_os::OsResult<()> {
            self.inner.protect(region, offset, size, prot)
        }

        fn free(&self, region: VirtualRegion) -> nyxia_os::OsResult<()> {
            self.inner.free(region)
        }
    }

    #[test]
    fn guest_allocation_has_committed_in_range_tracks_runs() {
        let mut alloc = GuestAllocation::placeholder(
            VirtualRegion::from_raw(0x1000_0000, 16 * 4096, false),
            0x1000_0000,
            4096,
            0,
        );
        assert!(!alloc.has_committed_in_range(0..0));
        assert!(!alloc.has_committed_in_range(0..16));

        alloc.set_range_state(
            4..6,
            PageState {
                committed: true,
                protection: PAGE_READWRITE,
            },
        );
        assert!(!alloc.has_committed_in_range(0..4));
        assert!(alloc.has_committed_in_range(3..5));
        assert!(alloc.has_committed_in_range(4..5));
        assert!(alloc.has_committed_in_range(5..6));
        assert!(alloc.has_committed_in_range(5..10));
        assert!(!alloc.has_committed_in_range(6..16));

        alloc.set_range_state(4..6, PageState::UNCOMMITTED);
        assert!(!alloc.has_committed_in_range(0..16));
    }

    #[test]
    fn virtual_free_decommit_skips_uncommitted_and_preserves_guards() {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-decommit-fastpath-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
        let mem = Arc::new(CountingHostMemory::new(default_memory()));
        let page = mem.page_size();
        let kernel = KernelContext::new(
            vfs,
            Arc::clone(&mem) as Arc<dyn HostMemory>,
            default_clock().into(),
        );

        // Unreserved range fails without issuing host decommit.
        assert!(!kernel.virtual_free(0x1000_0000, page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(mem.decommit_calls(), 0);

        let base = kernel.virtual_alloc(0, 4 * page, MEM_RESERVE, PAGE_NOACCESS);
        assert_ne!(base, 0);

        // Reserved-but-uncommitted range succeeds without issuing host decommit.
        assert!(kernel.virtual_free(base, 4 * page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_SUCCESS);
        assert_eq!(mem.decommit_calls(), 0);
        assert!(kernel.virtual_free(base + page, page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_SUCCESS);
        assert_eq!(mem.decommit_calls(), 0);

        // Pinned-but-uncommitted range (injected pin entry) still fails before the fast path.
        {
            let mut guard = kernel
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard.pinned_ranges.push(PinnedRange {
                id: u64::MAX,
                start: base,
                end: base + page,
                writable: false,
            });
        }
        assert!(!kernel.virtual_free(base, page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(mem.decommit_calls(), 0);
        {
            let mut guard = kernel
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard.pinned_ranges.retain(|pin| pin.id != u64::MAX);
        }

        // Committed range still invokes host decommit and zeroes pages upon recommit.
        let p = base + page;
        assert_eq!(kernel.virtual_alloc(p, page, MEM_COMMIT, PAGE_READWRITE), p);
        unsafe {
            std::ptr::write_bytes(p as *mut u8, 0xAB, page);
        }
        assert!(kernel.virtual_free(p, page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_SUCCESS);
        assert_eq!(mem.decommit_calls(), 1);

        // Second decommit on the now-uncommitted page skips host decommit.
        assert!(kernel.virtual_free(p, page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_SUCCESS);
        assert_eq!(mem.decommit_calls(), 1);

        // Recommit returns zeroed memory.
        assert_eq!(kernel.virtual_alloc(p, page, MEM_COMMIT, PAGE_READWRITE), p);
        unsafe {
            let slice = std::slice::from_raw_parts(p as *const u8, page);
            assert!(
                slice.iter().all(|&b| b == 0),
                "recommitted page must be zeroed"
            );
        }

        // Range partially overlapping a committed page still issues host decommit.
        assert!(kernel.virtual_free(base, 4 * page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_SUCCESS);
        assert_eq!(mem.decommit_calls(), 2);

        assert!(kernel.virtual_free(base, 0, MEM_RELEASE));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn virtual_memory_rwlock_allows_concurrent_reads_and_safe_mutations() {
        let dir = std::env::temp_dir().join(format!("nyxia-hle-vm-rwlock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let vfs = Arc::new(LooseDirVfs::open(&dir).expect("open vfs"));
        let mem: Arc<dyn HostMemory> = default_memory().into();
        let page = mem.page_size();
        let kernel = KernelContext::new(vfs, mem, default_clock().into());

        let base = kernel.virtual_alloc(0, 4 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(base, 0);

        // Two threads must be able to hold `.read()` simultaneously (would deadlock under Mutex).
        let barrier = Arc::new(std::sync::Barrier::new(2));
        std::thread::scope(|s| {
            let k1 = Arc::clone(&kernel);
            let b1 = Arc::clone(&barrier);
            let h1 = s.spawn(move || {
                let g = k1.virtual_memory.read().unwrap_or_else(|e| e.into_inner());
                b1.wait();
                g.find_containing(base, 1).is_some()
            });
            let k2 = Arc::clone(&kernel);
            let b2 = Arc::clone(&barrier);
            let h2 = s.spawn(move || {
                let g = k2.virtual_memory.read().unwrap_or_else(|e| e.into_inner());
                b2.wait();
                g.allocations.len()
            });
            assert!(h1.join().unwrap());
            assert_eq!(h2.join().unwrap(), 1);
        });

        // Concurrent readers querying while a mutator pins/protects/allocates/frees.
        let done = Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            let mut readers = Vec::new();
            for _ in 0..4 {
                let k = Arc::clone(&kernel);
                let stop = Arc::clone(&done);
                readers.push(s.spawn(move || {
                    let mut seen = 0usize;
                    while !stop.load(Ordering::Acquire) {
                        let info = k
                            .query_virtual_allocation(base)
                            .expect("live allocation must stay mapped");
                        assert_eq!(info.allocation_base, base);
                        assert!(info.committed);
                        let (_, alloc_base, _, committed, _) = k
                            .query_virtual_region(base)
                            .expect("live region must stay mapped");
                        assert_eq!(alloc_base, base);
                        assert!(committed);
                        assert!(k.allocation_count() >= 1);
                        seen += 1;
                        std::thread::yield_now();
                    }
                    seen
                }));
            }

            for iter in 0..32usize {
                let extra = kernel.virtual_alloc(0, page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                assert_ne!(extra, 0);
                let pin = kernel
                    .pin_virtual_range(extra, page)
                    .expect("pin committed page");
                assert!(kernel.virtual_protect(extra, page, PAGE_NOACCESS).is_err());
                drop(pin);
                let target_prot = if iter % 2 == 0 {
                    PAGE_READONLY
                } else {
                    PAGE_READWRITE
                };
                assert!(kernel.virtual_protect(extra, page, target_prot).is_ok());
                assert!(kernel.virtual_free(extra, 0, MEM_RELEASE));
            }
            done.store(true, Ordering::Release);

            for r in readers {
                let _ = r.join().unwrap();
            }
        });

        assert!(kernel.virtual_free(base, 0, MEM_RELEASE));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
