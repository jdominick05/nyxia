//! Clean-room Xbox GDK / GameCore runtime HLE (`XGameRuntime`, `XTaskQueue`,
//! `XAsync`, `XUser`, `XSystem`, `XNetworking`).
//!
//! Implemented strictly from public Microsoft GDK documentation.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::dstorage::{E_NOTIMPL, IID_IUNKNOWN};
use crate::exports::ExportRegistry;
use crate::kernel::{KernelContext, WorkerContextGuard};

/// `S_OK` (`0`).
pub const S_OK: i32 = 0;
/// `E_PENDING` (`0x8000000A`).
pub const E_PENDING: i32 = 0x8000_000Au32 as i32;
/// `E_NOINTERFACE` (`0x80004002`).
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
/// `E_POINTER` (`0x80004003`).
pub const E_POINTER: i32 = 0x8000_4003u32 as i32;
/// `E_ABORT` (`0x80004004`).
pub const E_ABORT: i32 = 0x8000_4004u32 as i32;
/// `E_FAIL` (`0x80004005`).
pub const E_FAIL: i32 = 0x8000_4005u32 as i32;
/// `E_HANDLE` (`0x80070006`).
pub const E_HANDLE: i32 = 0x8007_0006u32 as i32;
/// `E_INVALIDARG` (`0x80070057`).
pub const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)` (`0x8007007A`).
pub const E_INSUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

/// `XSystemDeviceType::XboxScarlettLockhart` (Xbox Series S, `6`).
pub const XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S: u32 = 6;
/// `XSystemDeviceType::XboxScarlettAnaconda` (Xbox Series X, `7`).
pub const XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X: u32 = 7;
/// `XUserState::SignedIn` (`0`).
pub const XUSER_STATE_SIGNED_IN: u32 = 0;
/// Synthetic offline Xbox Title ID (`"NYX1"`).
pub const SYNTHETIC_XBOX_TITLE_ID: u32 = 0x4E59_5831;
/// Synthetic offline XUID.
pub const SYNTHETIC_XUID: u64 = 0x0009_0000_0000_0001;

const SYNTHETIC_GAMERTAG: &[u8] = b"NyxiaPlayer\0";
const SYNTHETIC_CONSOLE_ID: &[u8] = b"00000000.00000000.00000000.00000000.00\0";
const SYNTHETIC_SANDBOX_ID: &[u8] = b"RETAIL\0";
const SYNTHETIC_APP_DEVICE_ID: &[u8] = b"NYXIA-DEVICE-0001\0";
const ASYNC_MAGIC: u64 = 0x4E59_5841_5359_4E43; // "NYXASYNC"
const INFINITE_TIMEOUT: u32 = 0xFFFF_FFFF;

/// Clean-room `XGameRuntimeOptions` matching the public Win64 GDK ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XGameRuntimeOptions {
    /// Game config source (`XGameRuntimeGameConfigSource`).
    pub game_config_source: u32,
    /// Optional pointer to game config path or inline XML.
    pub game_config: *const c_void,
}

/// Clean-room `XVersion` matching the public Win64 GDK ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XVersion {
    /// Major version.
    pub major: u16,
    /// Minor version.
    pub minor: u16,
    /// Build number.
    pub build: u16,
    /// Revision number.
    pub revision: u16,
}

/// Clean-room `XSystemAnalyticsInfo` matching the public Win64 GDK ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XSystemAnalyticsInfo {
    /// Guest OS version.
    pub os_version: XVersion,
    /// Hosting OS version.
    pub hosting_os_version: XVersion,
    /// Device family (e.g., `"Xbox"`).
    pub family: [u8; 64],
    /// Device form (e.g., `"Xbox Series X"`).
    pub form: [u8; 64],
}

/// Clean-room 16-byte GUID matching Win32 `GUID` layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdkGuid {
    /// First 32-bit group.
    pub data1: u32,
    /// Second 16-bit group.
    pub data2: u16,
    /// Third 16-bit group.
    pub data3: u16,
    /// Remaining 8 bytes.
    pub data4: [u8; 8],
}

/// `XErrorCallback` signature (`extern "win64"`).
pub type XErrorCallback = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(hr: i32, msg: *const u8, context: *mut c_void) -> bool
);

/// Opaque handle to an `XTaskQueue`.
pub type XTaskQueueHandle = *mut c_void;
/// Opaque handle to an `XUser`.
pub type XUserHandle = *mut c_void;

/// `XTaskQueueCallback` signature (`extern "win64"`).
pub type XTaskQueueCallback =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(context: *mut c_void, canceled: bool));

/// `XAsyncCompletionRoutine` signature (`extern "win64"`).
pub type XAsyncCompletionRoutine =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(async_block: *mut XAsyncBlock));

/// `XTaskQueueDispatchMode` values from public GDK documentation.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XTaskQueueDispatchMode {
    /// Callbacks are queued and dispatched manually via `XTaskQueueDispatch`.
    Manual = 0,
    /// Callbacks are dispatched concurrently on a background thread pool.
    ThreadPool = 1,
    /// Callbacks are dispatched sequentially on a background thread pool.
    SerializedThreadPool = 2,
    /// Callbacks execute immediately on the submitting thread.
    Immediate = 3,
}

impl XTaskQueueDispatchMode {
    fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Manual),
            1 => Some(Self::ThreadPool),
            2 => Some(Self::SerializedThreadPool),
            3 => Some(Self::Immediate),
            _ => None,
        }
    }
}

/// `XTaskQueuePort` values from public GDK documentation.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XTaskQueuePort {
    /// Work port.
    Work = 0,
    /// Completion port.
    Completion = 1,
}

impl XTaskQueuePort {
    fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Work),
            1 => Some(Self::Completion),
            _ => None,
        }
    }
}

/// Clean-room `XAsyncBlock` matching the public Win64 GDK ABI layout (56 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XAsyncBlock {
    /// Task queue used to invoke `callback` (may be null).
    pub queue: XTaskQueueHandle,
    /// User-supplied context pointer passed to `callback`.
    pub context: *mut c_void,
    /// Optional completion callback invoked when the async operation finishes.
    pub callback: Option<XAsyncCompletionRoutine>,
    /// Internal runtime-reserved storage.
    pub internal: [u8; 32],
}

impl Default for XAsyncBlock {
    fn default() -> Self {
        Self {
            queue: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0u8; 32],
        }
    }
}

#[derive(Clone, Copy)]
struct QueuedCallback {
    callback: XTaskQueueCallback,
    context: usize,
    canceled: bool,
}

/// Invoke an `XTaskQueueCallback` when the address is a host routine or the host is x86_64.
///
/// Guest-span addresses are skipped on non-x86_64 hosts, matching `threadpool.rs`.
fn invoke_xtask_queue_callback(callback: XTaskQueueCallback, context: *mut c_void, canceled: bool) {
    if !crate::error::may_invoke_guest_callback(callback as usize) {
        return;
    }
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    // SAFETY: the caller registered `callback` for `context`; guest-span addresses
    // are refused on non-x86 hosts before this call.
    unsafe {
        callback(context, canceled);
    }
}

/// Invoke an `XAsyncCompletionRoutine` when the address is a host routine or the host is x86_64.
fn invoke_xasync_completion(callback: XAsyncCompletionRoutine, block: *mut XAsyncBlock) {
    if !crate::error::may_invoke_guest_callback(callback as usize) {
        return;
    }
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    // SAFETY: `callback` matches `XAsyncCompletionRoutine` for `block`; guest-span
    // addresses are refused on non-x86 hosts before this call.
    unsafe {
        callback(block);
    }
}

struct PortQueue {
    mode: XTaskQueueDispatchMode,
    items: Mutex<VecDeque<QueuedCallback>>,
    cv: Condvar,
    closed: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl PortQueue {
    fn new(mode: XTaskQueueDispatchMode, parent_ctx: Option<Arc<KernelContext>>) -> Arc<Self> {
        let port = Arc::new(Self {
            mode,
            items: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
            worker: Mutex::new(None),
        });
        if matches!(
            mode,
            XTaskQueueDispatchMode::ThreadPool | XTaskQueueDispatchMode::SerializedThreadPool
        ) {
            let weak = Arc::downgrade(&port);
            let handle = thread::spawn(move || {
                let _worker_ctx = parent_ctx.as_ref().map(WorkerContextGuard::enter);
                while let Some(p) = weak.upgrade() {
                    let task = {
                        let mut guard = p.items.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(item) = guard.pop_front() {
                                break Some(item);
                            }
                            if p.closed.load(Ordering::Acquire) {
                                break None;
                            }
                            guard = p.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    match task {
                        Some(item) => {
                            if let Some(ref ctx) = parent_ctx {
                                ctx.modules().sync_active_guest_static_tls();
                            }
                            // SAFETY: guest callback and context were registered via XTaskQueueSubmitCallback.
                            invoke_xtask_queue_callback(
                                item.callback,
                                item.context as *mut c_void,
                                item.canceled,
                            );
                        }
                        None => break,
                    }
                }
            });
            *port.worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        }
        port
    }

    fn push(&self, item: QueuedCallback) {
        let mut guard = self.items.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_back(item);
        self.cv.notify_one();
    }

    fn pop_wait(&self, timeout_ms: u32) -> Option<QueuedCallback> {
        let mut guard = self.items.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(item) = guard.pop_front() {
            return Some(item);
        }
        if timeout_ms == 0 {
            return None;
        }
        if timeout_ms == INFINITE_TIMEOUT {
            loop {
                if let Some(item) = guard.pop_front() {
                    return Some(item);
                }
                if self.closed.load(Ordering::Acquire) {
                    return None;
                }
                guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        } else {
            let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
            loop {
                if let Some(item) = guard.pop_front() {
                    return Some(item);
                }
                if self.closed.load(Ordering::Acquire) {
                    return None;
                }
                let now = Instant::now();
                if now >= deadline {
                    return None;
                }
                let (next_guard, wait_res) = self
                    .cv
                    .wait_timeout(guard, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
                if wait_res.timed_out() {
                    return guard.pop_front();
                }
            }
        }
    }

    fn shutdown(&self) {
        self.closed.store(true, Ordering::Release);
        self.cv.notify_all();
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

struct TaskQueueState {
    work: Arc<PortQueue>,
    completion: Arc<PortQueue>,
}

impl TaskQueueState {
    fn port(&self, port: XTaskQueuePort) -> &Arc<PortQueue> {
        match port {
            XTaskQueuePort::Work => &self.work,
            XTaskQueuePort::Completion => &self.completion,
        }
    }
}

struct TaskQueueEntry {
    refcount: usize,
    state: Arc<TaskQueueState>,
}

struct TaskQueueTable {
    next_id: usize,
    entries: HashMap<usize, TaskQueueEntry>,
}

impl TaskQueueTable {
    fn new() -> Self {
        Self {
            next_id: 0x4744_0001,
            entries: HashMap::new(),
        }
    }
}

static RUNTIME_INIT_REFS: AtomicUsize = AtomicUsize::new(0);
static TASK_QUEUES: LazyLock<Mutex<TaskQueueTable>> =
    LazyLock::new(|| Mutex::new(TaskQueueTable::new()));

#[derive(Debug, Clone, Copy)]
enum ProcessTaskQueueState {
    Uninitialized,
    Active(usize),
    Cleared,
}

static PROCESS_TASK_QUEUE: Mutex<ProcessTaskQueueState> =
    Mutex::new(ProcessTaskQueueState::Uninitialized);

#[derive(Default)]
struct ErrorReportingState {
    callback: Option<usize>,
    context: usize,
    options_debugger_present: u32,
    options_debugger_not_present: u32,
}

static ERROR_REPORTING: LazyLock<Mutex<ErrorReportingState>> =
    LazyLock::new(|| Mutex::new(ErrorReportingState::default()));

thread_local! {
    static THREAD_TIME_SENSITIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn lookup_queue(handle: XTaskQueueHandle) -> Option<Arc<TaskQueueState>> {
    if handle.is_null() {
        return None;
    }
    let key = handle as usize;
    let guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    guard.entries.get(&key).map(|e| Arc::clone(&e.state))
}

#[derive(Debug, Clone)]
enum AsyncStatus {
    Pending,
    Completed { result: i32, payload: Vec<u8> },
    Canceled,
}

struct AsyncOpState {
    status: Mutex<AsyncStatus>,
    cv: Condvar,
}

impl AsyncOpState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(AsyncStatus::Pending),
            cv: Condvar::new(),
        })
    }
}

static NEXT_ASYNC_ID: AtomicU64 = AtomicU64::new(1);
static ASYNC_OPS: LazyLock<Mutex<HashMap<u64, Arc<AsyncOpState>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

unsafe fn init_async_block(block: *mut XAsyncBlock) -> Option<Arc<AsyncOpState>> {
    if block.is_null() {
        return None;
    }
    let id = NEXT_ASYNC_ID.fetch_add(1, Ordering::Relaxed);
    let state = AsyncOpState::new();
    ASYNC_OPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, Arc::clone(&state));
    // SAFETY: caller verified `block` is non-null and writable.
    unsafe {
        let internal = &mut (*block).internal;
        internal[0..8].copy_from_slice(&id.to_le_bytes());
        internal[8..16].copy_from_slice(&ASYNC_MAGIC.to_le_bytes());
    }
    Some(state)
}

unsafe fn lookup_async_block(block: *const XAsyncBlock) -> Option<Arc<AsyncOpState>> {
    if block.is_null() {
        return None;
    }
    // SAFETY: caller verified `block` is non-null and readable.
    let internal = unsafe { &(*block).internal };
    let magic = u64::from_le_bytes(internal[8..16].try_into().ok()?);
    if magic != ASYNC_MAGIC {
        return None;
    }
    let id = u64::from_le_bytes(internal[0..8].try_into().ok()?);
    ASYNC_OPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .cloned()
}

nyxia_guest_fn! {
unsafe extern "win64" fn async_completion_trampoline(context: *mut c_void, _canceled: bool) {
    let block = context as *mut XAsyncBlock;
    if block.is_null() {
        return;
    }
    // SAFETY: `block` is the guest `XAsyncBlock` pointer passed to `complete_async_block`.
    if let Some(cb) = unsafe { (*block).callback } {
        invoke_xasync_completion(cb, block);
    }
}
}

/// Complete an `XAsyncBlock` operation with `result` and optional result `payload`,
/// waking any waiters and dispatching its completion callback on its `XTaskQueue`.
///
/// # Safety
///
/// `block` must point to a valid, writable [`XAsyncBlock`] initialized by an async HLE call.
pub unsafe fn complete_async_block(block: *mut XAsyncBlock, result: i32, payload: Vec<u8>) {
    // SAFETY: caller guarantees `block` is valid.
    let Some(state) = (unsafe { lookup_async_block(block) }) else {
        return;
    };
    {
        let mut guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, AsyncStatus::Canceled) {
            return;
        }
        *guard = AsyncStatus::Completed { result, payload };
        state.cv.notify_all();
    }

    // SAFETY: `block` is valid and readable.
    let (queue, callback) = unsafe { ((*block).queue, (*block).callback) };
    if let Some(cb) = callback {
        if !queue.is_null() {
            let hr = unsafe {
                win64_xtask_queue_submit_callback(
                    queue,
                    XTaskQueuePort::Completion as u32,
                    block as *mut c_void,
                    Some(async_completion_trampoline),
                )
            };
            if hr == S_OK {
                return;
            }
        }
        // No queue (or invalid queue) -> invoke directly per GDK contract.
        invoke_xasync_completion(cb, block);
    }
}

struct UserRecord {
    xuid: u64,
    refcount: usize,
}

struct UserTable {
    next_id: usize,
    entries: HashMap<usize, UserRecord>,
}

impl UserTable {
    fn new() -> Self {
        Self {
            next_id: 0x5553_0001,
            entries: HashMap::new(),
        }
    }
}

static USERS: LazyLock<Mutex<UserTable>> = LazyLock::new(|| Mutex::new(UserTable::new()));

fn alloc_user(xuid: u64) -> XUserHandle {
    let mut guard = USERS.lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.next_id;
    guard.next_id = guard.next_id.wrapping_add(1).max(0x5553_0001);
    guard.entries.insert(id, UserRecord { xuid, refcount: 1 });
    id as XUserHandle
}

fn lookup_user_xuid(handle: XUserHandle) -> Option<u64> {
    if handle.is_null() {
        return None;
    }
    let key = handle as usize;
    USERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entries
        .get(&key)
        .map(|u| u.xuid)
}

unsafe fn write_utf8_z_field(src: &[u8], dst_size: usize, dst: *mut u8, used: *mut usize) -> i32 {
    if !used.is_null() {
        // SAFETY: caller/guest provided writable `used` pointer.
        unsafe {
            *used = src.len();
        }
    }
    if dst.is_null() || dst_size < src.len() {
        return E_INSUFFICIENT_BUFFER;
    }
    // SAFETY: `dst` is non-null and has capacity for at least `src.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
    S_OK
}

// ============================================================================
// Guest-callable `extern "win64"` GDK thunks
// ============================================================================

nyxia_guest_fn! {
/// `XGameRuntimeInitialize() -> HRESULT`.
pub extern "win64" fn win64_xgame_runtime_initialize() -> i32 {
    let prev = RUNTIME_INIT_REFS.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_hle_call(format!(
        "XGameRuntimeInitialize() -> S_OK (refs={})",
        prev + 1
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameRuntimeInitializeWithOptions(options) -> HRESULT`.
///
/// # Safety
///
/// `options` may be null or point to a valid [`XGameRuntimeOptions`].
pub unsafe extern "win64" fn win64_xgame_runtime_initialize_with_options(
    options: *const XGameRuntimeOptions,
) -> i32 {
    let source = if options.is_null() {
        None
    } else {
        // SAFETY: caller guarantees `options` is readable when non-null.
        Some(unsafe { (*options).game_config_source })
    };
    let prev = RUNTIME_INIT_REFS.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_hle_call(format!(
        "XGameRuntimeInitializeWithOptions(source={source:?}) -> S_OK (refs={})",
        prev + 1
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameRuntimeInitializeInternal(version, options) -> HRESULT`.
///
/// # Safety
///
/// `options` may be null or point to a valid [`XGameRuntimeOptions`].
pub unsafe extern "win64" fn win64_xgame_runtime_initialize_internal(
    version: u32,
    options: *const XGameRuntimeOptions,
) -> i32 {
    let prev = RUNTIME_INIT_REFS.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_hle_call(format!(
        "XGameRuntimeInitializeInternal(version={version:#x}, has_options={}) -> S_OK (refs={})",
        !options.is_null(),
        prev + 1
    ));
    S_OK
}
}

fn decrement_runtime_init_refs() -> usize {
    let mut cur = RUNTIME_INIT_REFS.load(Ordering::Acquire);
    let mut next_val = cur;
    while cur > 0 {
        match RUNTIME_INIT_REFS.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                next_val = cur - 1;
                break;
            }
            Err(next) => {
                cur = next;
                next_val = cur;
            }
        }
    }
    next_val
}

fn format_mixed_endian_guid(bytes: &[u8; 16]) -> String {
    let d1 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let d2 = u16::from_le_bytes([bytes[4], bytes[5]]);
    let d3 = u16::from_le_bytes([bytes[6], bytes[7]]);
    format!(
        "{{{d1:08X}-{d2:04X}-{d3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]
    )
}

nyxia_guest_fn! {
/// `XGameRuntimeUninitialize()`.
pub extern "win64" fn win64_xgame_runtime_uninitialize() {
    let next_val = decrement_runtime_init_refs();
    crate::trace::record_hle_call(format!("XGameRuntimeUninitialize() (refs={next_val})"));
}
}

nyxia_guest_fn! {
/// `InitializeApiImpl(version, build) -> HRESULT`.
///
/// # Safety
///
/// Caller must invoke using the Win64 ABI.
pub unsafe extern "win64" fn win64_initialize_api_impl(version: u64, build: u64) -> i32 {
    RUNTIME_INIT_REFS.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_hle_call(format!(
        "InitializeApiImpl(version={version:#x}, build={build:#x}) -> S_OK"
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `InitializeApiImplEx(version, build, flags) -> HRESULT`.
///
/// # Safety
///
/// Caller must invoke using the Win64 ABI.
pub unsafe extern "win64" fn win64_initialize_api_impl_ex(
    version: u64,
    build: u64,
    flags: u32,
) -> i32 {
    RUNTIME_INIT_REFS.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_hle_call(format!(
        "InitializeApiImplEx(version={version:#x}, build={build:#x}, flags={flags:#x}) -> S_OK"
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `InitializeApiImplEx2(version, build, options) -> HRESULT`.
///
/// # Safety
///
/// `options` is logged as an opaque address and is never dereferenced.
pub unsafe extern "win64" fn win64_initialize_api_impl_ex2(
    version: u64,
    build: u64,
    options: *const c_void,
) -> i32 {
    RUNTIME_INIT_REFS.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_hle_call(format!(
        "InitializeApiImplEx2(version={version:#x}, build={build:#x}, options={:#x}) -> S_OK",
        options as usize
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `UninitializeApiImpl()`.
///
/// # Safety
///
/// Caller must invoke using the Win64 ABI.
pub unsafe extern "win64" fn win64_uninitialize_api_impl() {
    let next_val = decrement_runtime_init_refs();
    crate::trace::record_hle_call(format!("UninitializeApiImpl() (refs={next_val})"));
}
}

/// Mixed-endian Win32 GUID for the `XSystem` `QueryApiImpl` provider
/// (`{E349BD1A-FC20-4E40-B99C-4178CC6B409F}`).
pub const PROVIDER_XSYSTEM: [u8; 16] = [
    0x1A, 0xBD, 0x49, 0xE3, 0x20, 0xFC, 0x40, 0x4E, 0xB9, 0x9C, 0x41, 0x78, 0xCC, 0x6B, 0x40, 0x9F,
];
/// Mixed-endian Win32 GUID for the `XSystem` `QueryApiImpl` interface
/// (`{1861CF2E-E18B-4834-A9F5-B4A4E6EFB4CF}`).
pub const IID_XSYSTEM_PROVIDER: [u8; 16] = [
    0x2E, 0xCF, 0x61, 0x18, 0x8B, 0xE1, 0x34, 0x48, 0xA9, 0xF5, 0xB4, 0xA4, 0xE6, 0xEF, 0xB4, 0xCF,
];
/// Mixed-endian Win32 GUID for the `XGame` `QueryApiImpl` provider
/// (`{973A344E-24BF-4D0F-8457-56C534892B29}`).
pub const PROVIDER_XGAME: [u8; 16] = [
    0x4E, 0x34, 0x3A, 0x97, 0xBF, 0x24, 0x0F, 0x4D, 0x84, 0x57, 0x56, 0xC5, 0x34, 0x89, 0x2B, 0x29,
];
/// Mixed-endian Win32 GUID for the `XGame` `QueryApiImpl` interface
/// (`{2549F142-6419-4A06-97B5-931AAB7C2F34}`).
pub const IID_XGAME_PROVIDER: [u8; 16] = [
    0x42, 0xF1, 0x49, 0x25, 0x19, 0x64, 0x06, 0x4A, 0x97, 0xB5, 0x93, 0x1A, 0xAB, 0x7C, 0x2F, 0x34,
];
/// Mixed-endian Win32 GUID for the `XNetworking` `QueryApiImpl` provider
/// (`{37E56907-2F10-41E8-B72F-36EDB185331A}`).
pub const PROVIDER_XNETWORKING: [u8; 16] = [
    0x07, 0x69, 0xE5, 0x37, 0x10, 0x2F, 0xE8, 0x41, 0xB7, 0x2F, 0x36, 0xED, 0xB1, 0x85, 0x33, 0x1A,
];
/// Mixed-endian Win32 GUID for the `XNetworking` `QueryApiImpl` interface
/// (`{BF2346B2-39AF-4658-B5EA-44713C7E83B3}`).
pub const IID_XNETWORKING_PROVIDER: [u8; 16] = [
    0xB2, 0x46, 0x23, 0xBF, 0xAF, 0x39, 0x58, 0x46, 0xB5, 0xEA, 0x44, 0x71, 0x3C, 0x7E, 0x83, 0xB3,
];

/// Default Xbox Live preferred local UDP multiplayer port (`3074`).
pub const XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT: u16 = 3074;
/// `XNetworkingConnectivityLevelHint::None` (`1`).
pub const XNETWORKING_CONNECTIVITY_LEVEL_NONE: u32 = 1;
/// `XNetworkingConnectivityCostHint::Unknown` (`0`).
pub const XNETWORKING_CONNECTIVITY_COST_UNKNOWN: u32 = 0;

/// Clean-room `XNetworkingConnectivityHint` matching the public Win64 GDK ABI layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XNetworkingConnectivityHint {
    /// Connectivity level (`XNetworkingConnectivityLevelHint`: `0 = Unknown`, `1 = None`,
    /// `2 = LocalAccess`, `3 = InternetAccess`, `4 = ConstrainedInternetAccess`).
    pub connectivity_level: u32,
    /// Connectivity cost (`XNetworkingConnectivityCostHint`: `0 = Unknown`, `1 = Unrestricted`,
    /// `2 = Fixed`, `3 = Variable`).
    pub connectivity_cost: u32,
    /// IANA interface type identifier (`0` when offline/unknown).
    pub iana_interface_type: u32,
    /// Non-zero once the networking stack has initialized (`bool`).
    pub network_initialized: u8,
    /// Non-zero when approaching a metered data limit (`bool`).
    pub approaching_data_limit: u8,
    /// Non-zero when over a metered data limit (`bool`).
    pub over_data_limit: u8,
    /// Non-zero when roaming (`bool`).
    pub roaming: u8,
}

/// COM vtable for the `XSystem` `QueryApiImpl` provider (6 slots).
#[repr(C)]
pub struct IXSystemProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetConsoleId` (slot 3, `+0x18`).
    pub get_console_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            console_id_size: usize,
            console_id: *mut u8,
            console_id_used: *mut usize,
        ) -> i32
    ),
    /// `GetXboxLiveSandboxId` (slot 4, `+0x20`).
    pub get_xbox_live_sandbox_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            sandbox_id_size: usize,
            sandbox_id: *mut u8,
            sandbox_id_used: *mut usize,
        ) -> i32
    ),
    /// `GetAppSpecificDeviceId` (slot 5, `+0x28`).
    pub get_app_specific_device_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            app_specific_device_id_size: usize,
            app_specific_device_id: *mut u8,
            app_specific_device_id_used: *mut usize,
        ) -> i32
    ),
}

/// COM vtable for the `XGame` `QueryApiImpl` provider (5 slots).
#[repr(C)]
pub struct IXGameProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetXboxTitleId` (slot 3, `+0x18`).
    pub get_xbox_title_id:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, title_id: *mut u32) -> i32),
    /// `LaunchTitle` (slot 4, `+0x20`).
    pub launch_title: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, a1: usize, a2: usize, a3: usize) -> i32
    ),
}

/// COM vtable for the `XNetworking` `QueryApiImpl` provider (18 slots).
#[repr(C)]
pub struct IXNetworkingProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetPreferredLocalUdpMultiplayerPort` (slot 3, `+0x18`).
    pub get_preferred_local_udp_multiplayer_port:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, port: *mut u16) -> i32),
    /// `QueryPreferredLocalUdpMultiplayerPortAsync` (slot 4, `+0x20`).
    pub query_preferred_local_udp_multiplayer_port_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut c_void) -> i32
    ),
    /// `QueryPreferredLocalUdpMultiplayerPortAsyncResult` (slot 5, `+0x28`).
    pub query_preferred_local_udp_multiplayer_port_async_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            port: *mut u16,
        ) -> i32
    ),
    /// `RegisterPreferredLocalUdpMultiplayerPortChanged` (slot 6, `+0x30`).
    pub register_preferred_local_udp_multiplayer_port_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: *mut c_void,
            context: *mut c_void,
            callback: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterPreferredLocalUdpMultiplayerPortChanged` (slot 7, `+0x38`).
    pub unregister_preferred_local_udp_multiplayer_port_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: u8) -> u8
    ),
    /// `QuerySecurityInformationForUrlAsync` (slot 8, `+0x40`).
    pub query_security_information_for_url_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            url: *const u8,
            async_block: *mut c_void,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlAsyncResultSize` (slot 9, `+0x48`).
    pub query_security_information_for_url_async_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: *mut usize,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlAsyncResult` (slot 10, `+0x50`).
    pub query_security_information_for_url_async_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: usize,
            result_used: *mut usize,
            result: *mut u8,
            info: *mut *mut c_void,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlUtf16Async` (slot 11, `+0x58`).
    pub query_security_information_for_url_utf16_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            url: *const u16,
            async_block: *mut c_void,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlUtf16AsyncResultSize` (slot 12, `+0x60`).
    pub query_security_information_for_url_utf16_async_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: *mut usize,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlUtf16AsyncResult` (slot 13, `+0x68`).
    pub query_security_information_for_url_utf16_async_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: usize,
            result_used: *mut usize,
            result: *mut u8,
            info: *mut *mut c_void,
        ) -> i32
    ),
    /// `QueryStatistics` (slot 14, `+0x70`).
    pub query_statistics: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, stat_type: u32, result: *mut c_void) -> i32
    ),
    /// `GetConnectivityHint` (slot 15, `+0x78`).
    pub get_connectivity_hint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, hint: *mut XNetworkingConnectivityHint) -> i32
    ),
    /// `RegisterConnectivityHintChanged` (slot 16, `+0x80`).
    pub register_connectivity_hint_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: *mut c_void,
            context: *mut c_void,
            callback: *const c_void,
            token_out: *mut u64,
        ) -> i32
    ),
    /// `UnregisterConnectivityHintChanged` (slot 17, `+0x88`).
    pub unregister_connectivity_hint_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: u8) -> u8
    ),
}

#[repr(C)]
struct XSystemProviderObject {
    lp_vtbl: *const IXSystemProviderVtbl,
    refcount: AtomicU32,
}

#[repr(C)]
struct XGameProviderObject {
    lp_vtbl: *const IXGameProviderVtbl,
    refcount: AtomicU32,
}

#[repr(C)]
struct XNetworkingProviderObject {
    lp_vtbl: *const IXNetworkingProviderVtbl,
    refcount: AtomicU32,
}

static NEXT_XNET_CONNECTIVITY_TOKEN: AtomicU64 = AtomicU64::new(1);
static XNET_CONNECTIVITY_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn com_add_ref_count(refcount: &AtomicU32) -> u32 {
    let mut current = refcount.load(Ordering::Acquire);
    loop {
        if current == 0 {
            return 0;
        }
        let next = current.saturating_add(1);
        match refcount.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(actual) => current = actual,
        }
    }
}

unsafe fn com_release_obj<T>(this: *mut T, refcount_ptr: *const AtomicU32) -> u32 {
    // SAFETY: caller guarantees `this` is a live `Box<T>` and `refcount_ptr` points to its refcount field.
    let mut current = unsafe { (*refcount_ptr).load(Ordering::Acquire) };
    loop {
        if current == 0 {
            return 0;
        }
        // SAFETY: object remains live until this CAS transitions `1 -> 0`.
        match unsafe {
            (*refcount_ptr).compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
        } {
            Ok(_) => {
                if current == 1 {
                    // SAFETY: `this` was allocated via `Box::into_raw(Box::new(T))`
                    // and this thread transitioned the refcount from 1 to 0.
                    unsafe {
                        drop(Box::from_raw(this));
                    }
                }
                return current - 1;
            }
            Err(actual) => current = actual,
        }
    }
}

unsafe fn com_query_interface_single(
    this: *mut c_void,
    refcount: &AtomicU32,
    supported_iid: [u8; 16],
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
    let iid = unsafe { *(riid as *const [u8; 16]) };
    if iid == IID_IUNKNOWN || iid == supported_iid {
        if com_add_ref_count(refcount) == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: `ppv` is non-null and writable.
        unsafe {
            *ppv = this;
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` points to a live `XSystemProviderObject`.
    let obj = unsafe { &*(this as *const XSystemProviderObject) };
    // SAFETY: `ppv` is validated and `riid` is checked inside `com_query_interface_single`.
    unsafe { com_query_interface_single(this, &obj.refcount, IID_XSYSTEM_PROVIDER, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XSystemProviderObject`.
    let obj = unsafe { &*(this as *const XSystemProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XSystemProviderObject;
    // SAFETY: `obj` points to a live `XSystemProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XSystemProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_get_console_id(
    this: *mut c_void,
    console_id_size: usize,
    console_id: *mut u8,
    console_id_used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xsystem_get_console_id` with caller-validated buffers.
    unsafe { win64_xsystem_get_console_id(console_id_size, console_id, console_id_used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_get_xbox_live_sandbox_id(
    this: *mut c_void,
    sandbox_id_size: usize,
    sandbox_id: *mut u8,
    sandbox_id_used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xsystem_get_xbox_live_sandbox_id` with caller-validated buffers.
    unsafe { win64_xsystem_get_xbox_live_sandbox_id(sandbox_id_size, sandbox_id, sandbox_id_used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_get_app_specific_device_id(
    this: *mut c_void,
    app_specific_device_id_size: usize,
    app_specific_device_id: *mut u8,
    app_specific_device_id_used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xsystem_get_app_specific_device_id` with caller-validated buffers.
    unsafe {
        win64_xsystem_get_app_specific_device_id(
            app_specific_device_id_size,
            app_specific_device_id,
            app_specific_device_id_used,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` points to a live `XGameProviderObject`.
    let obj = unsafe { &*(this as *const XGameProviderObject) };
    // SAFETY: `ppv` is validated and `riid` is checked inside `com_query_interface_single`.
    unsafe { com_query_interface_single(this, &obj.refcount, IID_XGAME_PROVIDER, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XGameProviderObject`.
    let obj = unsafe { &*(this as *const XGameProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XGameProviderObject;
    // SAFETY: `obj` points to a live `XGameProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XGameProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_get_xbox_title_id(
    this: *mut c_void,
    title_id: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xgame_get_xbox_title_id` with caller-validated pointer.
    unsafe { win64_xgame_get_xbox_title_id(title_id) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_launch_title(
    _this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
) -> i32 {
    crate::trace::record_hle_call(format!(
        "IXGameProvider::LaunchTitle(a1={a1:#x}, a2={a2:#x}, a3={a3:#x}) -> E_NOTIMPL"
    ));
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` points to a live `XNetworkingProviderObject`.
    let obj = unsafe { &*(this as *const XNetworkingProviderObject) };
    // SAFETY: `ppv` is validated and `riid` is checked inside `com_query_interface_single`.
    unsafe { com_query_interface_single(this, &obj.refcount, IID_XNETWORKING_PROVIDER, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XNetworkingProviderObject`.
    let obj = unsafe { &*(this as *const XNetworkingProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XNetworkingProviderObject;
    // SAFETY: `obj` points to a live `XNetworkingProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XNetworkingProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_get_preferred_local_udp_multiplayer_port(
    this: *mut c_void,
    port: *mut u16,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if port.is_null() {
        return E_POINTER;
    }
    // SAFETY: `port` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(port, XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT);
    }
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(format!(
            "IXNetworkingProvider::GetPreferredLocalUdpMultiplayerPort() -> {XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT} (S_OK)"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_preferred_local_udp_multiplayer_port_async(
    _this: *mut c_void,
    _async_block: *mut c_void,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QueryPreferredLocalUdpMultiplayerPortAsync() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_preferred_local_udp_multiplayer_port_async_result(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _port: *mut u16,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QueryPreferredLocalUdpMultiplayerPortAsyncResult() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_register_preferred_local_udp_multiplayer_port_changed(
    _this: *mut c_void,
    _queue: *mut c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    _token: *mut u64,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::RegisterPreferredLocalUdpMultiplayerPortChanged() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_unregister_preferred_local_udp_multiplayer_port_changed(
    _this: *mut c_void,
    token: u64,
    _wait: u8,
) -> u8 {
    crate::trace::record_hle_call(format!(
        "IXNetworkingProvider::UnregisterPreferredLocalUdpMultiplayerPortChanged(token={token:#x}) -> 0"
    ));
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_async(
    _this: *mut c_void,
    _url: *const u8,
    _async_block: *mut c_void,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QuerySecurityInformationForUrlAsync() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_async_result_size(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: *mut usize,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QuerySecurityInformationForUrlAsyncResultSize() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_async_result(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: usize,
    _result_used: *mut usize,
    _result: *mut u8,
    _info: *mut *mut c_void,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QuerySecurityInformationForUrlAsyncResult() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_utf16_async(
    _this: *mut c_void,
    _url: *const u16,
    _async_block: *mut c_void,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QuerySecurityInformationForUrlUtf16Async() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_utf16_async_result_size(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: *mut usize,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QuerySecurityInformationForUrlUtf16AsyncResultSize() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_utf16_async_result(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: usize,
    _result_used: *mut usize,
    _result: *mut u8,
    _info: *mut *mut c_void,
) -> i32 {
    crate::trace::record_hle_call(
        "IXNetworkingProvider::QuerySecurityInformationForUrlUtf16AsyncResult() -> E_NOTIMPL",
    );
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_statistics(
    _this: *mut c_void,
    stat_type: u32,
    _result: *mut c_void,
) -> i32 {
    crate::trace::record_hle_call(format!(
        "IXNetworkingProvider::QueryStatistics(stat_type={stat_type:#x}) -> E_NOTIMPL"
    ));
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_get_connectivity_hint(
    this: *mut c_void,
    hint: *mut XNetworkingConnectivityHint,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if hint.is_null() {
        return E_POINTER;
    }
    // SAFETY: `hint` is non-null and writable; unaligned write guards against
    // callers passing a packed buffer.
    unsafe {
        std::ptr::write_unaligned(
            hint,
            XNetworkingConnectivityHint {
                connectivity_level: XNETWORKING_CONNECTIVITY_LEVEL_NONE,
                connectivity_cost: XNETWORKING_CONNECTIVITY_COST_UNKNOWN,
                iana_interface_type: 0,
                network_initialized: 1,
                approaching_data_limit: 0,
                over_data_limit: 0,
                roaming: 0,
            },
        );
    }
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::GetConnectivityHint() -> None, initialized=true (S_OK)",
        );
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_register_connectivity_hint_changed(
    this: *mut c_void,
    _queue: *mut c_void,
    _context: *mut c_void,
    callback: *const c_void,
    token_out: *mut u64,
) -> i32 {
    if token_out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `token_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token_out, 0);
    }
    if this.is_null() || callback.is_null() {
        return E_INVALIDARG;
    }
    let token = {
        let mut guard = XNET_CONNECTIVITY_TOKENS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            let candidate = NEXT_XNET_CONNECTIVITY_TOKEN.fetch_add(1, Ordering::Relaxed);
            if candidate != 0 && guard.insert(candidate) {
                break candidate;
            }
        }
    };
    // SAFETY: `token_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token_out, token);
    }
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(format!(
            "IXNetworkingProvider::RegisterConnectivityHintChanged() -> token={token:#x} (S_OK)"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_unregister_connectivity_hint_changed(
    this: *mut c_void,
    token: u64,
    _wait: u8,
) -> u8 {
    if this.is_null() || token == 0 {
        return 0;
    }
    let removed = XNET_CONNECTIVITY_TOKENS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&token);
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(format!(
            "IXNetworkingProvider::UnregisterConnectivityHintChanged(token={token:#x}) -> {}",
            u8::from(removed)
        ));
    }
    u8::from(removed)
}
}

fn xsystem_provider_vtbl() -> &'static IXSystemProviderVtbl {
    static VTBL: OnceLock<IXSystemProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXSystemProviderVtbl {
            query_interface: xsystem_provider_query_interface,
            add_ref: xsystem_provider_add_ref,
            release: xsystem_provider_release,
            get_console_id: xsystem_provider_get_console_id,
            get_xbox_live_sandbox_id: xsystem_provider_get_xbox_live_sandbox_id,
            get_app_specific_device_id: xsystem_provider_get_app_specific_device_id,
        };
        // SAFETY: `IXSystemProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

fn xgame_provider_vtbl() -> &'static IXGameProviderVtbl {
    static VTBL: OnceLock<IXGameProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXGameProviderVtbl {
            query_interface: xgame_provider_query_interface,
            add_ref: xgame_provider_add_ref,
            release: xgame_provider_release,
            get_xbox_title_id: xgame_provider_get_xbox_title_id,
            launch_title: xgame_provider_launch_title,
        };
        // SAFETY: `IXGameProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

fn xnetworking_provider_vtbl() -> &'static IXNetworkingProviderVtbl {
    static VTBL: LazyLock<IXNetworkingProviderVtbl> = LazyLock::new(|| {
        let mut v = IXNetworkingProviderVtbl {
            query_interface: xnetworking_provider_query_interface,
            add_ref: xnetworking_provider_add_ref,
            release: xnetworking_provider_release,
            get_preferred_local_udp_multiplayer_port:
                xnetworking_provider_get_preferred_local_udp_multiplayer_port,
            query_preferred_local_udp_multiplayer_port_async:
                xnetworking_provider_query_preferred_local_udp_multiplayer_port_async,
            query_preferred_local_udp_multiplayer_port_async_result:
                xnetworking_provider_query_preferred_local_udp_multiplayer_port_async_result,
            register_preferred_local_udp_multiplayer_port_changed:
                xnetworking_provider_register_preferred_local_udp_multiplayer_port_changed,
            unregister_preferred_local_udp_multiplayer_port_changed:
                xnetworking_provider_unregister_preferred_local_udp_multiplayer_port_changed,
            query_security_information_for_url_async:
                xnetworking_provider_query_security_information_for_url_async,
            query_security_information_for_url_async_result_size:
                xnetworking_provider_query_security_information_for_url_async_result_size,
            query_security_information_for_url_async_result:
                xnetworking_provider_query_security_information_for_url_async_result,
            query_security_information_for_url_utf16_async:
                xnetworking_provider_query_security_information_for_url_utf16_async,
            query_security_information_for_url_utf16_async_result_size:
                xnetworking_provider_query_security_information_for_url_utf16_async_result_size,
            query_security_information_for_url_utf16_async_result:
                xnetworking_provider_query_security_information_for_url_utf16_async_result,
            query_statistics: xnetworking_provider_query_statistics,
            get_connectivity_hint: xnetworking_provider_get_connectivity_hint,
            register_connectivity_hint_changed:
                xnetworking_provider_register_connectivity_hint_changed,
            unregister_connectivity_hint_changed:
                xnetworking_provider_unregister_connectivity_hint_changed,
        };
        // SAFETY: `IXNetworkingProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });
    &VTBL
}

nyxia_guest_fn! {
/// `QueryApiImpl(provider_id, interface_id, ppv_object) -> HRESULT`.
///
/// # Safety
///
/// Non-null `provider_id` and `interface_id` must point to 16-byte GUIDs, and
/// non-null `ppv_object` must be writable.
pub unsafe extern "win64" fn win64_query_api_impl(
    provider_id: *const [u8; 16],
    interface_id: *const [u8; 16],
    ppv_object: *mut *mut c_void,
) -> i32 {
    if !ppv_object.is_null() {
        // SAFETY: caller guarantees `ppv_object` is writable when non-null.
        unsafe {
            *ppv_object = std::ptr::null_mut();
        }
    } else {
        return E_POINTER;
    }
    if provider_id.is_null() || interface_id.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller guarantees non-null `provider_id` and `interface_id` point to 16-byte GUIDs.
    let provider_bytes = unsafe { *provider_id };
    // SAFETY: caller guarantees non-null `interface_id` points to a 16-byte GUID.
    let iid_bytes = unsafe { *interface_id };
    let provider_guid = format_mixed_endian_guid(&provider_bytes);
    let iid_guid = format_mixed_endian_guid(&iid_bytes);

    let obj_ptr = match (provider_bytes, iid_bytes) {
        (PROVIDER_XSYSTEM, IID_XSYSTEM_PROVIDER) => {
            let obj = Box::new(XSystemProviderObject {
                lp_vtbl: xsystem_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XGAME, IID_XGAME_PROVIDER) => {
            let obj = Box::new(XGameProviderObject {
                lp_vtbl: xgame_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XNETWORKING, iid) if iid == IID_XNETWORKING_PROVIDER || iid == IID_IUNKNOWN => {
            let obj = Box::new(XNetworkingProviderObject {
                lp_vtbl: xnetworking_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        _ => {
            crate::trace::record_hle_call(format!(
                "QueryApiImpl(provider={provider_guid}, iid={iid_guid}) -> E_NOINTERFACE"
            ));
            return E_NOINTERFACE;
        }
    };

    // SAFETY: `ppv_object` is non-null and writable.
    unsafe {
        *ppv_object = obj_ptr;
    }
    crate::trace::record_hle_call(format!(
        "QueryApiImpl(provider={provider_guid}, iid={iid_guid}) -> S_OK"
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `XTaskQueueCreate(work_mode, completion_mode, queue) -> HRESULT`.
///
/// # Safety
///
/// `queue` must be a valid writable pointer to [`XTaskQueueHandle`].
pub unsafe extern "win64" fn win64_xtask_queue_create(
    work_mode: u32,
    completion_mode: u32,
    queue: *mut XTaskQueueHandle,
) -> i32 {
    if queue.is_null() {
        return E_POINTER;
    }
    let Some(work) = XTaskQueueDispatchMode::from_u32(work_mode) else {
        return E_INVALIDARG;
    };
    let Some(completion) = XTaskQueueDispatchMode::from_u32(completion_mode) else {
        return E_INVALIDARG;
    };

    let parent_ctx = KernelContext::current();
    let state = Arc::new(TaskQueueState {
        work: PortQueue::new(work, parent_ctx.clone()),
        completion: PortQueue::new(completion, parent_ctx),
    });

    let mut guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.next_id;
    guard.next_id = guard.next_id.wrapping_add(1).max(0x4744_0001);
    guard
        .entries
        .insert(id, TaskQueueEntry { refcount: 1, state });
    // SAFETY: `queue` is non-null and writable.
    unsafe {
        *queue = id as XTaskQueueHandle;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XTaskQueueCloseHandle(queue)`.
pub extern "win64" fn win64_xtask_queue_close_handle(queue: XTaskQueueHandle) {
    if queue.is_null() {
        return;
    }
    let key = queue as usize;
    let removed = {
        let mut guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.entries.get_mut(&key) {
            entry.refcount = entry.refcount.saturating_sub(1);
            if entry.refcount == 0 {
                guard.entries.remove(&key).map(|e| e.state)
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some(state) = removed {
        state.work.shutdown();
        state.completion.shutdown();
    }
}
}

nyxia_guest_fn! {
/// `XTaskQueueDuplicateHandle(queue, duplicated_queue) -> HRESULT`.
///
/// # Safety
///
/// `duplicated_queue` must be a valid writable pointer to [`XTaskQueueHandle`].
pub unsafe extern "win64" fn win64_xtask_queue_duplicate_handle(
    queue: XTaskQueueHandle,
    duplicated_queue: *mut XTaskQueueHandle,
) -> i32 {
    if duplicated_queue.is_null() {
        return E_POINTER;
    }
    if queue.is_null() {
        return E_HANDLE;
    }
    let key = queue as usize;
    let mut guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = guard.entries.get_mut(&key) else {
        return E_HANDLE;
    };
    entry.refcount = entry.refcount.saturating_add(1);
    // SAFETY: `duplicated_queue` is non-null and writable.
    unsafe {
        *duplicated_queue = queue;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XTaskQueueGetCurrentProcessTaskQueue(queue) -> bool`.
///
/// # Safety
///
/// `queue` must be a valid writable pointer to [`XTaskQueueHandle`].
pub unsafe extern "win64" fn win64_xtask_queue_get_current_process_task_queue(
    queue: *mut XTaskQueueHandle,
) -> bool {
    if queue.is_null() {
        return false;
    }
    let mut ptq = PROCESS_TASK_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let handle = match *ptq {
        ProcessTaskQueueState::Uninitialized => {
            let mut created: XTaskQueueHandle = std::ptr::null_mut();
            // SAFETY: `created` is a valid stack pointer.
            let hr = unsafe {
                win64_xtask_queue_create(
                    XTaskQueueDispatchMode::ThreadPool as u32,
                    XTaskQueueDispatchMode::ThreadPool as u32,
                    &mut created,
                )
            };
            if hr != S_OK || created.is_null() {
                // SAFETY: `queue` is non-null and writable.
                unsafe { *queue = std::ptr::null_mut() };
                return false;
            }
            *ptq = ProcessTaskQueueState::Active(created as usize);
            created
        }
        ProcessTaskQueueState::Active(raw) => raw as XTaskQueueHandle,
        ProcessTaskQueueState::Cleared => {
            // SAFETY: `queue` is non-null and writable.
            unsafe { *queue = std::ptr::null_mut() };
            return false;
        }
    };
    // SAFETY: `queue` is non-null and writable.
    let hr = unsafe { win64_xtask_queue_duplicate_handle(handle, queue) };
    hr == S_OK
}
}

nyxia_guest_fn! {
/// `XTaskQueueSetCurrentProcessTaskQueue(queue)`.
pub extern "win64" fn win64_xtask_queue_set_current_process_task_queue(queue: XTaskQueueHandle) {
    let old_handle = {
        let mut ptq = PROCESS_TASK_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let next_state = if queue.is_null() {
            ProcessTaskQueueState::Cleared
        } else {
            let mut dup: XTaskQueueHandle = std::ptr::null_mut();
            // SAFETY: `dup` is a valid stack pointer.
            if unsafe { win64_xtask_queue_duplicate_handle(queue, &mut dup) } != S_OK {
                return;
            }
            ProcessTaskQueueState::Active(dup as usize)
        };
        let prev = *ptq;
        *ptq = next_state;
        match prev {
            ProcessTaskQueueState::Active(raw) => Some(raw as XTaskQueueHandle),
            ProcessTaskQueueState::Uninitialized | ProcessTaskQueueState::Cleared => None,
        }
    };
    if let Some(old) = old_handle {
        win64_xtask_queue_close_handle(old);
    }
}
}

nyxia_guest_fn! {
/// `XTaskQueueSubmitCallback(queue, port, context, callback) -> HRESULT`.
///
/// # Safety
///
/// `callback` must be a valid `extern "win64"` function pointer for `context`.
pub unsafe extern "win64" fn win64_xtask_queue_submit_callback(
    queue: XTaskQueueHandle,
    port: u32,
    context: *mut c_void,
    callback: Option<XTaskQueueCallback>,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XTaskQueueSubmitCallback(queue={:#x}, port={port}, cb={:#x}, ctx={:#x})",
            queue as usize,
            callback.map_or(0, |f| f as usize),
            context as usize
        ));
    }
    // SAFETY: delegates to delayed submission with `delay_ms = 0`.
    unsafe { win64_xtask_queue_submit_delayed_callback(queue, port, 0, context, callback) }
}
}

nyxia_guest_fn! {
/// `XTaskQueueSubmitDelayedCallback(queue, port, delay_ms, context, callback) -> HRESULT`.
///
/// # Safety
///
/// `callback` must be a valid `extern "win64"` function pointer for `context`.
pub unsafe extern "win64" fn win64_xtask_queue_submit_delayed_callback(
    queue: XTaskQueueHandle,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<XTaskQueueCallback>,
) -> i32 {
    let Some(state) = lookup_queue(queue) else {
        return E_HANDLE;
    };
    let Some(port_kind) = XTaskQueuePort::from_u32(port) else {
        return E_INVALIDARG;
    };
    let Some(cb) = callback else {
        return E_POINTER;
    };

    let item = QueuedCallback {
        callback: cb,
        context: context as usize,
        canceled: false,
    };
    let target_port = Arc::clone(state.port(port_kind));

    if delay_ms > 0 {
        let parent_ctx = KernelContext::current();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(u64::from(delay_ms)));
            if target_port.mode == XTaskQueueDispatchMode::Immediate {
                let _worker_ctx = parent_ctx.as_ref().map(WorkerContextGuard::enter);
                invoke_xtask_queue_callback(
                    item.callback,
                    item.context as *mut c_void,
                    item.canceled,
                );
            } else {
                target_port.push(item);
            }
        });
        return S_OK;
    }

    if target_port.mode == XTaskQueueDispatchMode::Immediate {
        invoke_xtask_queue_callback(
            item.callback,
            item.context as *mut c_void,
            item.canceled,
        );
    } else {
        target_port.push(item);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XTaskQueueDispatch(queue, port, timeout_ms) -> bool`.
pub extern "win64" fn win64_xtask_queue_dispatch(
    queue: XTaskQueueHandle,
    port: u32,
    timeout_ms: u32,
) -> bool {
    let Some(state) = lookup_queue(queue) else {
        return false;
    };
    let Some(port_kind) = XTaskQueuePort::from_u32(port) else {
        return false;
    };
    let target_port = state.port(port_kind);
    if let Some(item) = target_port.pop_wait(timeout_ms) {
        invoke_xtask_queue_callback(
            item.callback,
            item.context as *mut c_void,
            item.canceled,
        );
        true
    } else {
        false
    }
}
}

nyxia_guest_fn! {
/// `XAsyncGetStatus(async_block, wait) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xasync_get_status(
    async_block: *mut XAsyncBlock,
    wait: bool,
) -> i32 {
    // SAFETY: caller guarantees `async_block` is valid if non-null.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let mut guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match &*guard {
            AsyncStatus::Pending => {
                if !wait {
                    return E_PENDING;
                }
                guard = state.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            AsyncStatus::Completed { result, .. } => return *result,
            AsyncStatus::Canceled => return E_ABORT,
        }
    }
}
}

nyxia_guest_fn! {
/// `XAsyncWait(async_block, timeout_ms) -> HRESULT`.
///
/// Waits up to `timeout_ms` milliseconds (`0xFFFF_FFFF` for infinite) for the
/// async operation to complete. Returns `E_PENDING` if the timeout expires
/// before completion, `E_ABORT` if canceled, or the completion `HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xasync_wait(
    async_block: *mut XAsyncBlock,
    timeout_ms: u32,
) -> i32 {
    // SAFETY: caller guarantees `async_block` is valid if non-null.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let mut guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    let deadline = if timeout_ms == INFINITE_TIMEOUT {
        None
    } else {
        Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
    };
    loop {
        match &*guard {
            AsyncStatus::Pending => {
                let Some(dl) = deadline else {
                    guard = state.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    continue;
                };
                let now = Instant::now();
                if now >= dl {
                    return E_PENDING;
                }
                let (next_guard, wait_res) = state
                    .cv
                    .wait_timeout(guard, dl - now)
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
                if wait_res.timed_out() && matches!(*guard, AsyncStatus::Pending) {
                    return E_PENDING;
                }
            }
            AsyncStatus::Completed { result, .. } => return *result,
            AsyncStatus::Canceled => return E_ABORT,
        }
    }
}
}

nyxia_guest_fn! {
/// `XAsyncGetResultSize(async_block, buffer_size) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `buffer_size` must be valid pointers.
pub unsafe extern "win64" fn win64_xasync_get_result_size(
    async_block: *mut XAsyncBlock,
    buffer_size: *mut usize,
) -> i32 {
    if async_block.is_null() || buffer_size.is_null() {
        return E_POINTER;
    }
    // SAFETY: caller guarantees `async_block` is valid.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed { payload, .. } => {
            // SAFETY: `buffer_size` is non-null and writable.
            unsafe {
                *buffer_size = payload.len();
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
/// `XAsyncCancel(async_block)`.
///
/// # Safety
///
/// `async_block` must point to a valid [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xasync_cancel(async_block: *mut XAsyncBlock) {
    // SAFETY: caller guarantees `async_block` is valid if non-null.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return;
    };
    let transitioned = {
        let mut guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, AsyncStatus::Pending) {
            *guard = AsyncStatus::Canceled;
            state.cv.notify_all();
            true
        } else {
            false
        }
    };
    if transitioned {
        // SAFETY: `async_block` is valid and readable.
        let (queue, callback) = unsafe { ((*async_block).queue, (*async_block).callback) };
        if let Some(cb) = callback {
            if !queue.is_null() {
                let hr = unsafe {
                    win64_xtask_queue_submit_callback(
                        queue,
                        XTaskQueuePort::Completion as u32,
                        async_block as *mut c_void,
                        Some(async_completion_trampoline),
                    )
                };
                if hr == S_OK {
                    return;
                }
            }
            // Invoke directly when no queue is attached.
            invoke_xasync_completion(cb, async_block);
        }
    }
}
}

nyxia_guest_fn! {
/// `XUserAddAsync(options, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid, writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xuser_add_async(
    _options: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    let handle = alloc_user(SYNTHETIC_XUID) as usize as u64;
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, handle.to_le_bytes().to_vec());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("XUserAddAsync() -> S_OK (user={handle:#x})"));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XUserAddResult(async_block, new_user) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `new_user` must be valid pointers.
pub unsafe extern "win64" fn win64_xuser_add_result(
    async_block: *mut XAsyncBlock,
    new_user: *mut XUserHandle,
) -> i32 {
    if async_block.is_null() || new_user.is_null() {
        return E_POINTER;
    }
    // SAFETY: caller guarantees `async_block` is valid.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed { result, payload } => {
            if *result != S_OK {
                return *result;
            }
            if payload.len() < 8 {
                return E_FAIL;
            }
            let raw = u64::from_le_bytes(payload[0..8].try_into().unwrap_or([0; 8]));
            // SAFETY: `new_user` is non-null and writable.
            unsafe {
                *new_user = raw as usize as XUserHandle;
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
/// `XUserCloseHandle(user)`.
pub extern "win64" fn win64_xuser_close_handle(user: XUserHandle) {
    if user.is_null() {
        return;
    }
    let key = user as usize;
    let mut guard = USERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = guard.entries.get_mut(&key) {
        entry.refcount = entry.refcount.saturating_sub(1);
        if entry.refcount == 0 {
            guard.entries.remove(&key);
        }
    }
}
}

nyxia_guest_fn! {
/// `XUserDuplicateHandle(user, duplicated_user) -> HRESULT`.
///
/// # Safety
///
/// `duplicated_user` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xuser_duplicate_handle(
    user: XUserHandle,
    duplicated_user: *mut XUserHandle,
) -> i32 {
    if duplicated_user.is_null() {
        return E_POINTER;
    }
    if user.is_null() {
        return E_HANDLE;
    }
    let key = user as usize;
    let mut guard = USERS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = guard.entries.get_mut(&key) else {
        return E_HANDLE;
    };
    entry.refcount = entry.refcount.saturating_add(1);
    // SAFETY: `duplicated_user` is non-null and writable.
    unsafe {
        *duplicated_user = user;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XUserGetId(user, user_id) -> HRESULT`.
///
/// # Safety
///
/// `user_id` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xuser_get_id(user: XUserHandle, user_id: *mut u64) -> i32 {
    if user_id.is_null() {
        return E_POINTER;
    }
    let Some(xuid) = lookup_user_xuid(user) else {
        return E_HANDLE;
    };
    // SAFETY: `user_id` is non-null and writable.
    unsafe {
        *user_id = xuid;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XUserGetGamertag(user, component, gamertag_size, gamertag, gamertag_used) -> HRESULT`.
///
/// # Safety
///
/// `gamertag` (if non-null) must be writable for `gamertag_size` bytes, and
/// `gamertag_used` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xuser_get_gamertag(
    user: XUserHandle,
    _component: u32,
    gamertag_size: usize,
    gamertag: *mut u8,
    gamertag_used: *mut usize,
) -> i32 {
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: caller guarantees `gamertag` and `gamertag_used` validity per contract.
    unsafe { write_utf8_z_field(SYNTHETIC_GAMERTAG, gamertag_size, gamertag, gamertag_used) }
}
}

nyxia_guest_fn! {
/// `XUserGetState(user, state) -> HRESULT`.
///
/// # Safety
///
/// `state` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xuser_get_state(user: XUserHandle, state: *mut u32) -> i32 {
    if state.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `state` is non-null and writable.
    unsafe {
        *state = XUSER_STATE_SIGNED_IN;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XSystemGetDeviceType() -> u32`.
pub extern "win64" fn win64_xsystem_get_device_type() -> u32 {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XSystemGetDeviceType() -> {XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X}"
        ));
    }
    XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X
}
}

nyxia_guest_fn! {
/// `XSystemGetConsoleId(console_id_size, console_id, console_id_used) -> HRESULT`.
///
/// # Safety
///
/// `console_id` (if non-null) must be writable for `console_id_size` bytes, and
/// `console_id_used` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xsystem_get_console_id(
    console_id_size: usize,
    console_id: *mut u8,
    console_id_used: *mut usize,
) -> i32 {
    // SAFETY: caller guarantees `console_id` and `console_id_used` validity per contract.
    unsafe {
        write_utf8_z_field(
            SYNTHETIC_CONSOLE_ID,
            console_id_size,
            console_id,
            console_id_used,
        )
    }
}
}

nyxia_guest_fn! {
/// `XSystemGetAppSpecificDeviceId(size, id, used) -> HRESULT`.
///
/// # Safety
///
/// `id` (if non-null) must be writable for `size` bytes, and `used` (if non-null)
/// must be writable.
pub unsafe extern "win64" fn win64_xsystem_get_app_specific_device_id(
    app_specific_device_id_size: usize,
    app_specific_device_id: *mut u8,
    app_specific_device_id_used: *mut usize,
) -> i32 {
    // SAFETY: caller guarantees `app_specific_device_id` and `used` validity per contract.
    unsafe {
        write_utf8_z_field(
            SYNTHETIC_APP_DEVICE_ID,
            app_specific_device_id_size,
            app_specific_device_id,
            app_specific_device_id_used,
        )
    }
}
}

nyxia_guest_fn! {
/// `XGameGetXboxTitleId(title_id) -> HRESULT`.
///
/// # Safety
///
/// `title_id` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xgame_get_xbox_title_id(title_id: *mut u32) -> i32 {
    if title_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: `title_id` is non-null and writable.
    unsafe {
        *title_id = SYNTHETIC_XBOX_TITLE_ID;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XSystemGetXboxLiveSandboxId(sandbox_id_size, sandbox_id, sandbox_id_used) -> HRESULT`.
///
/// # Safety
///
/// `sandbox_id` (if non-null) must be writable for `sandbox_id_size` bytes, and
/// `sandbox_id_used` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xsystem_get_xbox_live_sandbox_id(
    sandbox_id_size: usize,
    sandbox_id: *mut u8,
    sandbox_id_used: *mut usize,
) -> i32 {
    // SAFETY: caller guarantees `sandbox_id` and `sandbox_id_used` validity per contract.
    let hr = unsafe {
        write_utf8_z_field(
            SYNTHETIC_SANDBOX_ID,
            sandbox_id_size,
            sandbox_id,
            sandbox_id_used,
        )
    };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("XSystemGetXboxLiveSandboxId() -> {hr:#x}"));
    }
    hr
}
}

fn copy_fixed_cstr<const N: usize>(src: &[u8]) -> [u8; N] {
    let mut buf = [0u8; N];
    let n = src.len().min(N.saturating_sub(1));
    buf[..n].copy_from_slice(&src[..n]);
    buf
}

nyxia_guest_fn! {
/// `XSystemGetAnalyticsInfo() -> XSystemAnalyticsInfo`.
pub extern "win64" fn win64_xsystem_get_analytics_info() -> XSystemAnalyticsInfo {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("XSystemGetAnalyticsInfo()".to_string());
    }
    let ver = XVersion {
        major: 10,
        minor: 0,
        build: 22621,
        revision: 0,
    };
    XSystemAnalyticsInfo {
        os_version: ver,
        hosting_os_version: ver,
        family: copy_fixed_cstr(b"Xbox"),
        form: copy_fixed_cstr(b"Xbox Series X"),
    }
}
}

nyxia_guest_fn! {
/// `XSystemGetInstallationId(installation_id) -> HRESULT`.
///
/// # Safety
///
/// `installation_id` must be a valid writable pointer to [`GdkGuid`].
pub unsafe extern "win64" fn win64_xsystem_get_installation_id(
    installation_id: *mut GdkGuid,
) -> i32 {
    if installation_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: `installation_id` is non-null and writable.
    unsafe {
        *installation_id = GdkGuid {
            data1: 0x4E59_5849,
            data2: 0x4130,
            data3: 0x4744,
            data4: [0x4B, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07],
        };
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XErrorSetCallback(callback, context)`.
pub extern "win64" fn win64_xerror_set_callback(
    callback: Option<XErrorCallback>,
    context: *mut c_void,
) {
    let mut guard = ERROR_REPORTING.lock().unwrap_or_else(|e| e.into_inner());
    guard.callback = callback.map(|cb| cb as usize);
    guard.context = context as usize;
}
}

nyxia_guest_fn! {
/// `XErrorSetOptions(options_debugger_present, options_debugger_not_present)`.
pub extern "win64" fn win64_xerror_set_options(
    options_debugger_present: u32,
    options_debugger_not_present: u32,
) {
    let mut guard = ERROR_REPORTING.lock().unwrap_or_else(|e| e.into_inner());
    guard.options_debugger_present = options_debugger_present;
    guard.options_debugger_not_present = options_debugger_not_present;
}
}

nyxia_guest_fn! {
/// `XErrorReport(hr, msg) -> bool`.
///
/// # Safety
///
/// `msg` may be null or point to a NUL-terminated string (at most 512 bytes are scanned).
pub unsafe extern "win64" fn win64_xerror_report(hr: i32, msg: *const u8) -> u8 {
    let msg_str = if msg.is_null() {
        String::new()
    } else {
        let mut len = 0usize;
        while len < 512 {
            // SAFETY: caller guarantees `msg` is readable up to the NUL terminator (bounded at 512 bytes).
            if unsafe { *msg.add(len) } == 0 {
                break;
            }
            len += 1;
        }
        // SAFETY: `msg` is non-null and `len <= 512` bytes were verified readable.
        let bytes = unsafe { std::slice::from_raw_parts(msg, len) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    crate::trace::record_hle_call(format!(
        "XErrorReport(hr={hr:#010x}, msg=\"{msg_str}\") -> false"
    ));
    0
}
}

nyxia_guest_fn! {
/// `XThreadIsTimeSensitive() -> bool`.
pub extern "win64" fn win64_xthread_is_time_sensitive() -> bool {
    THREAD_TIME_SENSITIVE.with(std::cell::Cell::get)
}
}

nyxia_guest_fn! {
/// `XThreadSetTimeSensitive(is_time_sensitive) -> HRESULT`.
pub extern "win64" fn win64_xthread_set_time_sensitive(is_time_sensitive: bool) -> i32 {
    THREAD_TIME_SENSITIVE.with(|flag| flag.set(is_time_sensitive));
    S_OK
}
}

nyxia_guest_fn! {
/// `XThreadAssertNotTimeSensitive()`.
pub extern "win64" fn win64_xthread_assert_not_time_sensitive() {
    if THREAD_TIME_SENSITIVE.with(std::cell::Cell::get) {
        crate::trace::record_hle_call(
            "XThreadAssertNotTimeSensitive() called on time-sensitive thread".to_string(),
        );
    }
}
}

/// Register all Xbox GDK, XAudio2, and DirectStorage HLE exports in `registry`.
pub fn register_gdk_exports(registry: &mut ExportRegistry) {
    let gdk = "xgameruntime";
    registry.register_alias("xgameplatform", gdk);

    registry.register_fn(
        gdk,
        "XGameRuntimeInitialize",
        win64_xgame_runtime_initialize as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameRuntimeInitializeWithOptions",
        win64_xgame_runtime_initialize_with_options as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameRuntimeInitializeInternal",
        win64_xgame_runtime_initialize_internal as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameRuntimeUninitialize",
        win64_xgame_runtime_uninitialize as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "InitializeApiImpl",
        win64_initialize_api_impl as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "InitializeApiImplEx",
        win64_initialize_api_impl_ex as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "InitializeApiImplEx2",
        win64_initialize_api_impl_ex2 as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "UninitializeApiImpl",
        win64_uninitialize_api_impl as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "QueryApiImpl",
        win64_query_api_impl as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueCreate",
        win64_xtask_queue_create as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueCloseHandle",
        win64_xtask_queue_close_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueDuplicateHandle",
        win64_xtask_queue_duplicate_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueGetCurrentProcessTaskQueue",
        win64_xtask_queue_get_current_process_task_queue as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueSetCurrentProcessTaskQueue",
        win64_xtask_queue_set_current_process_task_queue as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueSubmitCallback",
        win64_xtask_queue_submit_callback as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueSubmitDelayedCallback",
        win64_xtask_queue_submit_delayed_callback as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueDispatch",
        win64_xtask_queue_dispatch as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XAsyncGetStatus",
        win64_xasync_get_status as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XAsyncGetResultSize",
        win64_xasync_get_result_size as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XAsyncCancel",
        win64_xasync_cancel as *const () as usize,
    );
    registry.register_fn(gdk, "XAsyncWait", win64_xasync_wait as *const () as usize);
    registry.register_fn(
        gdk,
        "XUserAddAsync",
        win64_xuser_add_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserAddResult",
        win64_xuser_add_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserCloseHandle",
        win64_xuser_close_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserDuplicateHandle",
        win64_xuser_duplicate_handle as *const () as usize,
    );
    registry.register_fn(gdk, "XUserGetId", win64_xuser_get_id as *const () as usize);
    registry.register_fn(
        gdk,
        "XUserGetGamertag",
        win64_xuser_get_gamertag as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserGetState",
        win64_xuser_get_state as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetDeviceType",
        win64_xsystem_get_device_type as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetConsoleId",
        win64_xsystem_get_console_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetAppSpecificDeviceId",
        win64_xsystem_get_app_specific_device_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameGetXboxTitleId",
        win64_xgame_get_xbox_title_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetXboxLiveSandboxId",
        win64_xsystem_get_xbox_live_sandbox_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetAnalyticsInfo",
        win64_xsystem_get_analytics_info as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetInstallationId",
        win64_xsystem_get_installation_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XErrorSetCallback",
        win64_xerror_set_callback as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XErrorSetOptions",
        win64_xerror_set_options as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XErrorReport",
        win64_xerror_report as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XThreadIsTimeSensitive",
        win64_xthread_is_time_sensitive as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XThreadSetTimeSensitive",
        win64_xthread_set_time_sensitive as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XThreadAssertNotTimeSensitive",
        win64_xthread_assert_not_time_sensitive as *const () as usize,
    );

    crate::xaudio2::register_xaudio2_exports(registry);
    crate::dstorage::register_dstorage_exports(registry);
}
