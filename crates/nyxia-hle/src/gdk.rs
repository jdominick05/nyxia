//! Clean-room Xbox GDK / GameCore runtime HLE (`XGameRuntime`, `XTaskQueue`,
//! `XAsync`, `XUser`, `XSystem`, `XNetworking`).
//!
//! Implemented strictly from public Microsoft GDK documentation.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, RwLock};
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

/// Default offline Xbox/GDK local user gamertag (`"Nyxia User"`).
pub const DEFAULT_USER_GAMERTAG: &str = "Nyxia User";
/// Default offline Xbox/GDK local user XUID (`0x0009_0000_0000_0001`).
pub const DEFAULT_USER_XUID: u64 = SYNTHETIC_XUID;
/// Default offline Xbox/GDK local user ID (`1`).
pub const DEFAULT_USER_LOCAL_ID: u64 = 1;
/// Maximum UTF-8 byte length permitted for a sanitized local user gamertag (excluding NUL).
pub const MAX_USER_GAMERTAG_BYTES: usize = 32;

/// `XUserAgeGroup::Adult` (`3`).
pub const XUSER_AGE_GROUP_ADULT: u32 = 3;
/// `XUserGamertagComponent::Classic` (`0`).
pub const XUSER_GAMERTAG_COMPONENT_CLASSIC: u32 = 0;
/// `XUserGamertagComponent::Modern` (`1`).
pub const XUSER_GAMERTAG_COMPONENT_MODERN: u32 = 1;
/// `XUserGamertagComponent::ModernSuffix` (`2`).
pub const XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX: u32 = 2;
/// `XUserGamertagComponent::UniqueModern` (`3`).
pub const XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN: u32 = 3;
/// `E_GAMEUSER_USER_NOT_FOUND` (`0x89245104`).
pub const E_GAMEUSER_USER_NOT_FOUND: i32 = 0x8924_5104u32 as i32;
/// `E_GAMEUSER_FAILED_TO_GET_TOKEN` (`0x89245111`).
pub const E_GAMEUSER_FAILED_TO_GET_TOKEN: i32 = 0x8924_5111u32 as i32;

/// Configurable local offline Xbox/GDK user profile served by `XUser` APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalUserProfile {
    /// Display gamertag returned for Classic/Modern/UniqueModern components.
    pub gamertag: String,
    /// Synthetic offline XUID (`0` normalizes to [`DEFAULT_USER_XUID`]).
    pub xuid: u64,
    /// Synthetic local user identifier (`0` normalizes to [`DEFAULT_USER_LOCAL_ID`]).
    pub local_id: u64,
}

impl Default for LocalUserProfile {
    fn default() -> Self {
        Self {
            gamertag: DEFAULT_USER_GAMERTAG.to_string(),
            xuid: DEFAULT_USER_XUID,
            local_id: DEFAULT_USER_LOCAL_ID,
        }
    }
}

/// Sanitize a user-configured gamertag: trim surrounding whitespace, fall back to
/// [`DEFAULT_USER_GAMERTAG`] if blank, and clamp to [`MAX_USER_GAMERTAG_BYTES`]
/// UTF-8 bytes without splitting a code point.
#[must_use]
pub fn sanitize_user_gamertag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_USER_GAMERTAG.to_string();
    }
    if trimmed.len() <= MAX_USER_GAMERTAG_BYTES {
        return trimmed.to_string();
    }
    let mut end = MAX_USER_GAMERTAG_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let clamped = trimmed[..end].trim_end();
    if clamped.is_empty() {
        DEFAULT_USER_GAMERTAG.to_string()
    } else {
        clamped.to_string()
    }
}

impl LocalUserProfile {
    /// Return a sanitized copy of this profile.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        Self {
            gamertag: sanitize_user_gamertag(&self.gamertag),
            xuid: if self.xuid == 0 {
                DEFAULT_USER_XUID
            } else {
                self.xuid
            },
            local_id: if self.local_id == 0 {
                DEFAULT_USER_LOCAL_ID
            } else {
                self.local_id
            },
        }
    }
}

static LOCAL_USER_PROFILE: LazyLock<RwLock<LocalUserProfile>> =
    LazyLock::new(|| RwLock::new(LocalUserProfile::default()));

/// Return a snapshot of the active offline [`LocalUserProfile`].
#[must_use]
pub fn local_user_profile() -> LocalUserProfile {
    LOCAL_USER_PROFILE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Replace the active offline [`LocalUserProfile`] after sanitizing `gamertag`
/// and replacing zero `xuid`/`local_id` values with defaults.
///
/// Returns the sanitized profile that was installed.
pub fn set_local_user_profile(profile: LocalUserProfile) -> LocalUserProfile {
    let sanitized = profile.sanitized();
    let mut guard = LOCAL_USER_PROFILE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    *guard = sanitized.clone();
    sanitized
}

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

    fn terminate(&self, wait: bool) {
        self.closed.store(true, Ordering::Release);
        {
            let mut guard = self.items.lock().unwrap_or_else(|e| e.into_inner());
            guard.clear();
        }
        self.cv.notify_all();
        if wait {
            let mut w = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(handle) = w.take() {
                if handle.thread().id() != thread::current().id() {
                    let _ = handle.join();
                } else {
                    *w = Some(handle);
                }
            }
        }
    }

    fn shutdown(&self) {
        self.terminate(true);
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
    Completed {
        result: i32,
        payload: Vec<u8>,
        required_size: usize,
    },
    Canceled,
}

struct AsyncOpState {
    status: Mutex<AsyncStatus>,
    cv: Condvar,
    provider_fn: Mutex<Option<usize>>,
    provider_ctx: AtomicUsize,
    identity: AtomicUsize,
    work_fn: Mutex<Option<usize>>,
}

impl AsyncOpState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(AsyncStatus::Pending),
            cv: Condvar::new(),
            provider_fn: Mutex::new(None),
            provider_ctx: AtomicUsize::new(0),
            identity: AtomicUsize::new(0),
            work_fn: Mutex::new(None),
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
    let required_size = payload.len();
    // SAFETY: caller guarantees `block` is valid.
    unsafe { complete_async_block_with_size(block, result, payload, required_size) };
}

unsafe fn complete_async_block_with_size(
    block: *mut XAsyncBlock,
    result: i32,
    payload: Vec<u8>,
    required_size: usize,
) {
    // SAFETY: caller guarantees `block` is valid.
    let Some(state) = (unsafe { lookup_async_block(block) }) else {
        return;
    };
    {
        let mut guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(*guard, AsyncStatus::Pending) {
            return;
        }
        *guard = AsyncStatus::Completed {
            result,
            payload,
            required_size,
        };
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

#[derive(Clone, Copy)]
struct UserRecord {
    xuid: u64,
    local_id: u64,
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

fn alloc_user(xuid: u64, local_id: u64) -> XUserHandle {
    let mut guard = USERS.lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.next_id;
    guard.next_id = guard.next_id.wrapping_add(1).max(0x5553_0001);
    guard.entries.insert(
        id,
        UserRecord {
            xuid,
            local_id,
            refcount: 1,
        },
    );
    id as XUserHandle
}

fn lookup_user_record(handle: XUserHandle) -> Option<UserRecord> {
    if handle.is_null() {
        return None;
    }
    let key = handle as usize;
    USERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entries
        .get(&key)
        .copied()
}

fn lookup_user_xuid(handle: XUserHandle) -> Option<u64> {
    lookup_user_record(handle).map(|u| u.xuid)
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
/// Mixed-endian Win32 GUID for the `XUser` `QueryApiImpl` provider
/// (`{01ACD177-91F9-4763-A38E-CCBB55CE32E0}`).
pub const PROVIDER_XUSER: [u8; 16] = [
    0x77, 0xD1, 0xAC, 0x01, 0xF9, 0x91, 0x63, 0x47, 0xA3, 0x8E, 0xCC, 0xBB, 0x55, 0xCE, 0x32, 0xE0,
];
/// Mixed-endian Win32 GUID for the `XUser` `QueryApiImpl` interface
/// (`{EB9BF948-18DC-4D82-BBCC-40E0A809C4C0}`).
pub const IID_XUSER_PROVIDER: [u8; 16] = [
    0x48, 0xF9, 0x9B, 0xEB, 0xDC, 0x18, 0x82, 0x4D, 0xBB, 0xCC, 0x40, 0xE0, 0xA8, 0x09, 0xC4, 0xC0,
];
/// Mixed-endian Win32 GUID for the `XUser` gamertag COM interface
/// (`{CEF4FAC0-7676-4A94-A119-4C43F9EB5B74}`).
pub const IID_XUSER_GAMERTAG: [u8; 16] = [
    0xC0, 0xFA, 0xF4, 0xCE, 0x76, 0x76, 0x94, 0x4A, 0xA1, 0x19, 0x4C, 0x43, 0xF9, 0xEB, 0x5B, 0x74,
];
/// Mixed-endian Win32 GUID for the `XUser` device association `QueryApiImpl` provider
/// (`{7D824997-10DC-45AB-86B7-2737767C0BF1}`).
pub const PROVIDER_XUSER_DEVICE: [u8; 16] = [
    0x97, 0x49, 0x82, 0x7D, 0xDC, 0x10, 0xAB, 0x45, 0x86, 0xB7, 0x27, 0x37, 0x76, 0x7C, 0x0B, 0xF1,
];
/// Mixed-endian Win32 GUID for the `XUser` device association COM interface
/// (`{0CC6A956-E7E1-4FDF-9341-9D5DA649EBC8}`).
pub const IID_XUSER_DEVICE: [u8; 16] = [
    0x56, 0xA9, 0xC6, 0x0C, 0xE1, 0xE7, 0xDF, 0x4F, 0x93, 0x41, 0x9D, 0x5D, 0xA6, 0x49, 0xEB, 0xC8,
];
/// Mixed-endian Win32 GUID for the `XAsync` / `XTaskQueue` `QueryApiImpl` provider
/// (`{073B7DCB-1FCF-4030-94BE-E3C9EB623428}`).
pub const PROVIDER_XASYNC: [u8; 16] = [
    0xCB, 0x7D, 0x3B, 0x07, 0xCF, 0x1F, 0x30, 0x40, 0x94, 0xBE, 0xE3, 0xC9, 0xEB, 0x62, 0x34, 0x28,
];

/// Clean-room `XAsyncProviderData` matching the public Win64 GDK ABI layout (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XAsyncProviderData {
    /// Owning async block.
    pub async_block: *mut XAsyncBlock,
    /// Size of `buffer` in bytes.
    pub buffer_size: usize,
    /// Optional result buffer pointer.
    pub buffer: *mut c_void,
    /// Provider-supplied context pointer.
    pub context: *mut c_void,
}

/// `XAsyncProvider` callback signature (`extern "win64"`).
pub type XAsyncProviderCallback =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(op: u32, data: *const XAsyncProviderData) -> i32);

/// `XAsyncWork` callback signature (`extern "win64"`).
pub type XAsyncWorkCallback =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(async_block: *mut XAsyncBlock) -> i32);

const XASYNC_OP_BEGIN: u32 = 0;
const XASYNC_OP_DO_WORK: u32 = 1;
const XASYNC_OP_GET_RESULT: u32 = 2;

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

/// COM vtable for the `XUser` `QueryApiImpl` provider (35 slots).
#[repr(C)]
pub struct IXUserProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `DuplicateHandle` (slot 3, `+0x18`).
    pub duplicate_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            out: *mut XUserHandle,
        ) -> i32
    ),
    /// `CloseHandle` (slot 4, `+0x20`).
    pub close_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle)),
    /// `Compare` (slot 5, `+0x28`).
    pub compare: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, a: XUserHandle, b: XUserHandle) -> i32
    ),
    /// `GetMaxUsers` (slot 6, `+0x30`).
    pub get_max_users: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, max_users: *mut u32) -> i32
    ),
    /// `AddAsync` (slot 7, `+0x38`).
    pub add_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            options: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `AddResult` (slot 8, `+0x40`).
    pub add_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            out: *mut XUserHandle,
        ) -> i32
    ),
    /// `GetLocalId` (slot 9, `+0x48`).
    pub get_local_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u64) -> i32
    ),
    /// `FindUserByLocalId` (slot 10, `+0x50`).
    pub find_user_by_local_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, local_id: u64, out: *mut XUserHandle) -> i32
    ),
    /// `GetId` (slot 11, `+0x58`).
    pub get_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u64) -> i32
    ),
    /// `FindUserById` (slot 12, `+0x60`).
    pub find_user_by_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, xuid: u64, out: *mut XUserHandle) -> i32
    ),
    /// `GetIsGuest` (slot 13, `+0x68`).
    pub get_is_guest: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut bool) -> i32
    ),
    /// `GetState` (slot 14, `+0x70`).
    pub get_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u32) -> i32
    ),
    /// `GetGamertag` (slot 15, `+0x78`).
    pub get_gamertag: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            component: u32,
            size: usize,
            buf: *mut u8,
            used: *mut usize,
        ) -> i32
    ),
    /// `GetGamerPictureAsync` (slot 16, `+0x80`).
    pub get_gamer_picture_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            size: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetGamerPictureResultSize` (slot 17, `+0x88`).
    pub get_gamer_picture_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buffer_size: *mut usize,
        ) -> i32
    ),
    /// `GetGamerPictureResult` (slot 18, `+0x90`).
    pub get_gamer_picture_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buffer_size: usize,
            buffer: *mut u8,
            buffer_used: *mut usize,
        ) -> i32
    ),
    /// `GetAgeGroup` (slot 19, `+0x98`).
    pub get_age_group: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u32) -> i32
    ),
    /// `CheckPrivilege` (slot 20, `+0xA0`).
    pub check_privilege: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            privilege: u32,
            has_privilege: *mut bool,
            reason: *mut u32,
        ) -> i32
    ),
    /// `ResolvePrivilegeWithUiAsync` (slot 21, `+0xA8`).
    pub resolve_privilege_with_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            privilege: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ResolvePrivilegeWithUiResult` (slot 22, `+0xB0`).
    pub resolve_privilege_with_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `GetTokenAndSignatureUtf16OrUtf8Async` (slot 23, `+0xB8`).
    #[allow(clippy::too_many_arguments)]
    pub get_token_and_signature_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            method: *const u8,
            url: *const u8,
            header_count: usize,
            headers: *const c_void,
            body_size: usize,
            body: *const c_void,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetTokenAndSignatureResultSize` (slot 24, `+0xC0`).
    pub get_token_and_signature_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            out_size: *mut usize,
        ) -> i32
    ),
    /// `GetTokenAndSignatureResult` (slot 25, `+0xC8`).
    pub get_token_and_signature_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buf_size: usize,
            buf: *mut c_void,
            ptr_out: *mut *mut c_void,
            used: *mut usize,
        ) -> i32
    ),
    /// `GetTokenAndSignatureUtf16Async` (slot 26, `+0xD0`).
    pub get_token_and_signature_utf16_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            method: *const u16,
            url: *const u16,
            header_count: usize,
            headers: *const c_void,
            body_size: usize,
            body: *const c_void,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetTokenAndSignatureUtf16ResultSize` (slot 27, `+0xD8`).
    pub get_token_and_signature_utf16_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            out_size: *mut usize,
        ) -> i32
    ),
    /// `GetTokenAndSignatureUtf16Result` (slot 28, `+0xE0`).
    pub get_token_and_signature_utf16_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buf_size: usize,
            buf: *mut c_void,
            ptr_out: *mut *mut c_void,
            used: *mut usize,
        ) -> i32
    ),
    /// `ResolveIssueWithUiAsync` (slot 29, `+0xE8`).
    pub resolve_issue_with_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            url: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ResolveIssueWithUiResult` (slot 30, `+0xF0`).
    pub resolve_issue_with_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `ResolveIssueWithUiUtf16Async` (slot 31, `+0xF8`).
    pub resolve_issue_with_ui_utf16_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            url: *const u16,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ResolveIssueWithUiUtf16Result` (slot 32, `+0x100`).
    pub resolve_issue_with_ui_utf16_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `RegisterForChangeEvent` (slot 33, `+0x108`).
    pub register_for_change_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            ctx: *mut c_void,
            cb: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterForChangeEvent` (slot 34, `+0x110`).
    pub unregister_for_change_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: bool) -> bool
    ),
}

/// COM vtable for the `XUser` gamertag interface (4 slots).
#[repr(C)]
pub struct IXUserGamertagProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetGamertag` (slot 3, `+0x18`).
    pub get_gamertag: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            component: u32,
            size: usize,
            buf: *mut u8,
            used: *mut usize,
        ) -> i32
    ),
}

/// COM vtable for the `XUser` device association provider (6 slots).
#[repr(C)]
pub struct IXUserDeviceProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `FindUserByDevice` (slot 3, `+0x18`).
    pub find_user_by_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            device_id: *const c_void,
            out: *mut XUserHandle,
        ) -> i32
    ),
    /// `RegisterForDeviceAssociationChanged` (slot 4, `+0x20`).
    pub register_for_device_association_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            ctx: *mut c_void,
            cb: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterForDeviceAssociationChanged` (slot 5, `+0x28`).
    pub unregister_for_device_association_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: bool) -> bool
    ),
}

/// COM vtable for the `XAsync` / `XTaskQueue` `QueryApiImpl` provider (31 slots).
#[repr(C)]
pub struct IXAsyncProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `XAsyncGetStatus` (slot 3, `+0x18`).
    pub xasync_get_status: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, block: *mut XAsyncBlock, wait: bool) -> i32
    ),
    /// `XAsyncGetResultSize` (slot 4, `+0x20`).
    pub xasync_get_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            block: *mut XAsyncBlock,
            out: *mut usize,
        ) -> i32
    ),
    /// `XAsyncCancel` (slot 5, `+0x28`).
    pub xasync_cancel:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, block: *mut XAsyncBlock)),
    /// `XAsyncRun` (slot 6, `+0x30`).
    pub xasync_run: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            block: *mut XAsyncBlock,
            work: *const c_void,
        ) -> i32
    ),
    /// `XAsyncBegin` (slot 7, `+0x38`).
    pub xasync_begin: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            block: *mut XAsyncBlock,
            ctx: *mut c_void,
            identity: *const c_void,
            name: *const u8,
            provider: *const c_void,
        ) -> i32
    ),
    /// `XAsyncBeginAlloc` (slot 8, `+0x40`).
    pub xasync_begin_alloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            block: *mut XAsyncBlock,
            ctx: *mut c_void,
            identity: *const c_void,
            name: *const u8,
            provider: *const c_void,
            context_size: usize,
        ) -> i32
    ),
    /// `XAsyncSchedule` (slot 9, `+0x48`).
    pub xasync_schedule: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, block: *mut XAsyncBlock, delay_ms: u32) -> i32
    ),
    /// `XAsyncComplete` (slot 10, `+0x50`).
    pub xasync_complete: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, block: *mut XAsyncBlock, hr: i32, size: usize)
    ),
    /// `XAsyncGetResult` (slot 11, `+0x58`).
    pub xasync_get_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            block: *mut XAsyncBlock,
            identity: *const c_void,
            buf_size: usize,
            buf: *mut c_void,
            used: *mut usize,
        ) -> i32
    ),
    /// `XTaskQueueCreate` (slot 12, `+0x60`).
    pub xtask_queue_create: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            work: u32,
            completion: u32,
            out: *mut XTaskQueueHandle,
        ) -> i32
    ),
    /// `XTaskQueueCreateComposite` (slot 13, `+0x68`).
    pub xtask_queue_create_composite: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            work_port: *mut c_void,
            comp_port: *mut c_void,
            out: *mut XTaskQueueHandle,
        ) -> i32
    ),
    /// `XTaskQueueGetPort` (slot 14, `+0x70`).
    pub xtask_queue_get_port: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            port: u32,
            out: *mut *mut c_void,
        ) -> i32
    ),
    /// `XTaskQueueDuplicateHandle` (slot 15, `+0x78`).
    pub xtask_queue_duplicate_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            out: *mut XTaskQueueHandle,
        ) -> i32
    ),
    /// `XTaskQueueDispatch` (slot 16, `+0x80`).
    pub xtask_queue_dispatch: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            port: u32,
            timeout_ms: u32,
        ) -> bool
    ),
    /// `XTaskQueueCloseHandle` (slot 17, `+0x88`).
    pub xtask_queue_close_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, queue: XTaskQueueHandle)),
    /// `XTaskQueueSubmitCallback` (slot 18, `+0x90`).
    pub xtask_queue_submit_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            port: u32,
            ctx: *mut c_void,
            cb: *const c_void,
        ) -> i32
    ),
    /// `XTaskQueueSubmitDelayedCallback` (slot 19, `+0x98`).
    pub xtask_queue_submit_delayed_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            port: u32,
            delay_ms: u32,
            ctx: *mut c_void,
            cb: *const c_void,
        ) -> i32
    ),
    /// `XTaskQueueRegisterWaitHandle` (slot 20, `+0xA0`).
    pub xtask_queue_register_wait_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            port: u32,
            wait_handle: *mut c_void,
            ctx: *mut c_void,
            cb: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `XTaskQueueUnregisterWaitHandle` (slot 21, `+0xA8`).
    pub xtask_queue_unregister_wait_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, queue: XTaskQueueHandle, token: u64) -> i32
    ),
    /// `XTaskQueueTerminate` (slot 22, `+0xB0`).
    pub xtask_queue_terminate: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            wait: bool,
            ctx: *mut c_void,
            cb: *const c_void,
        ) -> i32
    ),
    /// `XTaskQueueRegisterMonitor` (slot 23, `+0xB8`).
    pub xtask_queue_register_monitor: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            ctx: *mut c_void,
            cb: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `XTaskQueueUnregisterMonitor` (slot 24, `+0xC0`).
    pub xtask_queue_unregister_monitor: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, queue: XTaskQueueHandle, token: u64)
    ),
    /// `XTaskQueueGetCurrentProcessTaskQueue` (slot 25, `+0xC8`).
    pub xtask_queue_get_current_process_task_queue: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, out: *mut XTaskQueueHandle) -> bool
    ),
    /// `XTaskQueueSetCurrentProcessTaskQueue` (slot 26, `+0xD0`).
    pub xtask_queue_set_current_process_task_queue:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, queue: XTaskQueueHandle)),
    /// `XThreadIsTimeSensitive` (slot 27, `+0xD8`).
    pub xthread_is_time_sensitive:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> bool),
    /// `XThreadSetTimeSensitive` (slot 28, `+0xE0`).
    pub xthread_set_time_sensitive:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, flag: bool) -> i32),
    /// `XThreadAssertNotTimeSensitive` (slot 29, `+0xE8`).
    pub xthread_assert_not_time_sensitive:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// Reserved trailing slot (slot 30, `+0xF0`).
    pub reserved: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
}

#[repr(C)]
struct XUserGamertagSubObject {
    lp_vtbl: *const IXUserGamertagProviderVtbl,
}

#[repr(C)]
struct XUserProviderObject {
    lp_vtbl: *const IXUserProviderVtbl,
    gamertag_sub: XUserGamertagSubObject,
    refcount: AtomicU32,
}

#[repr(C)]
struct XUserDeviceProviderObject {
    lp_vtbl: *const IXUserDeviceProviderVtbl,
    refcount: AtomicU32,
}

#[repr(C)]
struct XAsyncProviderObject {
    lp_vtbl: *const IXAsyncProviderVtbl,
    refcount: AtomicU32,
}

static NEXT_XUSER_CHANGE_TOKEN: AtomicU64 = AtomicU64::new(1);
static XUSER_CHANGE_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));
static NEXT_XUSER_DEVICE_TOKEN: AtomicU64 = AtomicU64::new(1);
static XUSER_DEVICE_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));
static NEXT_XTASK_MONITOR_TOKEN: AtomicU64 = AtomicU64::new(1);
static XTASK_MONITOR_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn alloc_provider_token(next: &AtomicU64, set: &LazyLock<Mutex<HashSet<u64>>>) -> u64 {
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let candidate = next.fetch_add(1, Ordering::Relaxed);
        if candidate != 0 && guard.insert(candidate) {
            break candidate;
        }
    }
}

fn remove_provider_token(set: &LazyLock<Mutex<HashSet<u64>>>, token: u64) -> bool {
    if token == 0 {
        return false;
    }
    set.lock().unwrap_or_else(|e| e.into_inner()).remove(&token)
}

unsafe fn com_query_interface_multi(
    this: *mut c_void,
    refcount: &AtomicU32,
    supported_iids: &[[u8; 16]],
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
    if iid == IID_IUNKNOWN || supported_iids.contains(&iid) {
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

unsafe fn xuser_gamertag_sub_owner(this: *mut c_void) -> *mut XUserProviderObject {
    // SAFETY: `this` points to the `gamertag_sub` field inside a live `Box<XUserProviderObject>`.
    unsafe {
        (this as *mut u8).sub(std::mem::offset_of!(XUserProviderObject, gamertag_sub))
            as *mut XUserProviderObject
    }
}

unsafe fn xuser_qi_dispatch(
    owner: *mut XUserProviderObject,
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
    if owner.is_null() {
        return E_INVALIDARG;
    }
    if riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
    let iid = unsafe { *(riid as *const [u8; 16]) };
    // SAFETY: `owner` points to a live `XUserProviderObject`.
    let obj = unsafe { &*owner };
    let target = if iid == IID_IUNKNOWN || iid == IID_XUSER_PROVIDER || iid == PROVIDER_XUSER {
        owner as *mut c_void
    } else if iid == IID_XUSER_GAMERTAG {
        // SAFETY: `owner` points to a live `XUserProviderObject`.
        unsafe { std::ptr::addr_of_mut!((*owner).gamertag_sub) as *mut c_void }
    } else {
        return E_NOINTERFACE;
    };
    if com_add_ref_count(&obj.refcount) == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = target;
    }
    S_OK
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `xuser_qi_dispatch` validates `this`, `riid`, and `ppv`.
    unsafe { xuser_qi_dispatch(this as *mut XUserProviderObject, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XUserProviderObject`.
    let obj = unsafe { &*(this as *const XUserProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XUserProviderObject;
    // SAFETY: `obj` points to a live `XUserProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XUserProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_duplicate_handle(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut XUserHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_duplicate_handle`.
    unsafe { win64_xuser_duplicate_handle(user, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_close_handle(this: *mut c_void, user: XUserHandle) {
    if this.is_null() {
        return;
    }
    win64_xuser_close_handle(user);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_compare(
    this: *mut c_void,
    a: XUserHandle,
    b: XUserHandle,
) -> i32 {
    if this.is_null() {
        return -1;
    }
    if a == b {
        return 0;
    }
    match (lookup_user_xuid(a), lookup_user_xuid(b)) {
        (Some(xa), Some(xb)) => xa.cmp(&xb) as i32,
        _ => (a as usize).cmp(&(b as usize)) as i32,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_max_users(
    this: *mut c_void,
    max_users: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if max_users.is_null() {
        return E_POINTER;
    }
    // SAFETY: `max_users` is non-null and writable.
    unsafe {
        *max_users = 1;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_add_async(
    this: *mut c_void,
    options: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_add_async`.
    unsafe { win64_xuser_add_async(options, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_add_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    out: *mut XUserHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_add_result`.
    unsafe { win64_xuser_add_result(async_block, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_local_id(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    let Some(record) = lookup_user_record(user) else {
        return E_HANDLE;
    };
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = record.local_id;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_find_user_by_local_id(
    this: *mut c_void,
    local_id: u64,
    out: *mut XUserHandle,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    let profile = local_user_profile();
    if local_id != profile.local_id {
        return E_GAMEUSER_USER_NOT_FOUND;
    }
    let handle = alloc_user(profile.xuid, profile.local_id);
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = handle;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_id(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_id`.
    unsafe { win64_xuser_get_id(user, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_find_user_by_id(
    this: *mut c_void,
    xuid: u64,
    out: *mut XUserHandle,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    let profile = local_user_profile();
    if xuid != profile.xuid {
        return E_GAMEUSER_USER_NOT_FOUND;
    }
    let handle = alloc_user(profile.xuid, profile.local_id);
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = handle;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_is_guest(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut bool,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = false;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_state(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_state`.
    unsafe { win64_xuser_get_state(user, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamertag(
    this: *mut c_void,
    user: XUserHandle,
    component: u32,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_gamertag`.
    unsafe { win64_xuser_get_gamertag(user, component, size, buf, used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamer_picture_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _size: u32,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamer_picture_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _buffer_size: *mut usize,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamer_picture_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _buffer_size: usize,
    _buffer: *mut u8,
    _buffer_used: *mut usize,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_age_group(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = XUSER_AGE_GROUP_ADULT;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_check_privilege(
    this: *mut c_void,
    user: XUserHandle,
    _options: u32,
    _privilege: u32,
    has_privilege: *mut bool,
    reason: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if has_privilege.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `has_privilege` is non-null and writable; `reason` is optional.
    unsafe {
        *has_privilege = true;
        if !reason.is_null() {
            *reason = 0;
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_privilege_with_ui_async(
    this: *mut c_void,
    user: XUserHandle,
    _options: u32,
    _privilege: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    // SAFETY: `async_block` was initialized above.
    unsafe { complete_async_block(async_block, S_OK, Vec::new()) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_privilege_with_ui_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: delegates to `win64_xasync_get_status`.
    unsafe { win64_xasync_get_status(async_block, false) }
}
}

nyxia_guest_fn! {
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn xuser_provider_get_token_and_signature_async(
    this: *mut c_void,
    user: XUserHandle,
    _options: u32,
    _method: *const u8,
    _url: *const u8,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, E_GAMEUSER_FAILED_TO_GET_TOKEN, Vec::new());
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_result_size(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    out_size: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() || out_size.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed { result, .. } if *result != S_OK => *result,
        AsyncStatus::Completed {
            payload,
            required_size,
            ..
        } => {
            // SAFETY: `out_size` is non-null and writable.
            unsafe {
                *out_size = payload.len().max(*required_size);
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    _buf_size: usize,
    _buf: *mut c_void,
    _ptr_out: *mut *mut c_void,
    _used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed { result, .. } if *result != S_OK => *result,
        AsyncStatus::Completed { .. } => E_GAMEUSER_FAILED_TO_GET_TOKEN,
    }
}
}

nyxia_guest_fn! {
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn xuser_provider_get_token_and_signature_utf16_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _options: u32,
    _method: *const u16,
    _url: *const u16,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_utf16_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _out_size: *mut usize,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_utf16_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _buf_size: usize,
    _buf: *mut c_void,
    _ptr_out: *mut *mut c_void,
    _used: *mut usize,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _url: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_utf16_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _url: *const u16,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_utf16_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_register_for_change_event(
    this: *mut c_void,
    _queue: XTaskQueueHandle,
    _ctx: *mut c_void,
    cb: *const c_void,
    token: *mut u64,
) -> i32 {
    if token.is_null() {
        return E_POINTER;
    }
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, 0);
    }
    if this.is_null() || cb.is_null() {
        return E_INVALIDARG;
    }
    let tok = alloc_provider_token(&NEXT_XUSER_CHANGE_TOKEN, &XUSER_CHANGE_TOKENS);
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, tok);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_unregister_for_change_event(
    this: *mut c_void,
    token: u64,
    _wait: bool,
) -> bool {
    if this.is_null() {
        return false;
    }
    remove_provider_token(&XUSER_CHANGE_TOKENS, token)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() {
        if !ppv.is_null() {
            // SAFETY: `ppv` is non-null and writable.
            unsafe {
                *ppv = std::ptr::null_mut();
            }
            return E_INVALIDARG;
        }
        return E_POINTER;
    }
    // SAFETY: `this` is a non-null `gamertag_sub` inside a live `XUserProviderObject`.
    let owner = unsafe { xuser_gamertag_sub_owner(this) };
    // SAFETY: `xuser_qi_dispatch` validates `riid` and `ppv`.
    unsafe { xuser_qi_dispatch(owner, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a non-null `gamertag_sub` inside a live `XUserProviderObject`.
    let owner = unsafe { xuser_gamertag_sub_owner(this) };
    // SAFETY: `owner` points to a live `XUserProviderObject`.
    com_add_ref_count(&unsafe { &*owner }.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a non-null `gamertag_sub` inside a live `XUserProviderObject`.
    let owner = unsafe { xuser_gamertag_sub_owner(this) };
    // SAFETY: `owner` points to a live `XUserProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*owner).refcount) };
    // SAFETY: `owner` was allocated as `Box<XUserProviderObject>`.
    unsafe { com_release_obj(owner, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_get_gamertag(
    this: *mut c_void,
    user: XUserHandle,
    component: u32,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_gamertag`.
    unsafe { win64_xuser_get_gamertag(user, component, size, buf, used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_query_interface(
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
    // SAFETY: `this` points to a live `XUserDeviceProviderObject`.
    let obj = unsafe { &*(this as *const XUserDeviceProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XUSER_DEVICE, PROVIDER_XUSER_DEVICE],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XUserDeviceProviderObject`.
    let obj = unsafe { &*(this as *const XUserDeviceProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XUserDeviceProviderObject;
    // SAFETY: `obj` points to a live `XUserDeviceProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XUserDeviceProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_find_user_by_device(
    this: *mut c_void,
    _device_id: *const c_void,
    out: *mut XUserHandle,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    E_GAMEUSER_USER_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_register_for_device_association_changed(
    this: *mut c_void,
    _queue: XTaskQueueHandle,
    _ctx: *mut c_void,
    cb: *const c_void,
    token: *mut u64,
) -> i32 {
    if token.is_null() {
        return E_POINTER;
    }
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, 0);
    }
    if this.is_null() || cb.is_null() {
        return E_INVALIDARG;
    }
    let tok = alloc_provider_token(&NEXT_XUSER_DEVICE_TOKEN, &XUSER_DEVICE_TOKENS);
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, tok);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_unregister_for_device_association_changed(
    this: *mut c_void,
    token: u64,
    _wait: bool,
) -> bool {
    if this.is_null() {
        return false;
    }
    remove_provider_token(&XUSER_DEVICE_TOKENS, token)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_run_work_trampoline(context: *mut c_void, _canceled: bool) {
    let block = context as *mut XAsyncBlock;
    if block.is_null() {
        return;
    }
    // SAFETY: `block` is the async block passed to `xasync_provider_run`.
    let Some(state) = (unsafe { lookup_async_block(block) }) else {
        return;
    };
    let work_addr = *state.work_fn.lock().unwrap_or_else(|e| e.into_inner());
    let hr = if let Some(addr) = work_addr {
        if crate::error::may_invoke_guest_callback(addr) {
            let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
            // SAFETY: caller supplied a valid `XAsyncWorkCallback` pointer.
            let cb: XAsyncWorkCallback = unsafe { std::mem::transmute(addr) };
            unsafe { cb(block) }
        } else {
            E_NOTIMPL
        }
    } else {
        S_OK
    };
    if hr != E_PENDING {
        // SAFETY: `block` is valid and initialized; first-terminal-wins prevents overwrite.
        unsafe { complete_async_block_with_size(block, hr, Vec::new(), 0) };
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_schedule_work_trampoline(context: *mut c_void, _canceled: bool) {
    let block = context as *mut XAsyncBlock;
    if block.is_null() {
        return;
    }
    // SAFETY: `block` is the async block passed to `xasync_provider_schedule`.
    let Some(state) = (unsafe { lookup_async_block(block) }) else {
        return;
    };
    let provider_addr = *state.provider_fn.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = state.provider_ctx.load(Ordering::Acquire) as *mut c_void;
    if let Some(addr) = provider_addr
        && crate::error::may_invoke_guest_callback(addr)
    {
        let data = XAsyncProviderData {
            async_block: block,
            buffer_size: 0,
            buffer: std::ptr::null_mut(),
            context: ctx,
        };
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        // SAFETY: caller supplied a valid `XAsyncProviderCallback` pointer.
        let cb: XAsyncProviderCallback = unsafe { std::mem::transmute(addr) };
        let hr = unsafe { cb(XASYNC_OP_DO_WORK, &data) };
        if hr != E_PENDING {
            // SAFETY: `block` is valid and initialized.
            unsafe { complete_async_block_with_size(block, hr, Vec::new(), 0) };
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_query_interface(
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
    // SAFETY: `this` points to a live `XAsyncProviderObject`.
    let obj = unsafe { &*(this as *const XAsyncProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_single`.
    unsafe { com_query_interface_single(this, &obj.refcount, PROVIDER_XASYNC, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XAsyncProviderObject`.
    let obj = unsafe { &*(this as *const XAsyncProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XAsyncProviderObject;
    // SAFETY: `obj` points to a live `XAsyncProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XAsyncProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_get_status(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    wait: bool,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xasync_get_status`.
    unsafe { win64_xasync_get_status(block, wait) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_get_result_size(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xasync_get_result_size`.
    unsafe { win64_xasync_get_result_size(block, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_cancel(this: *mut c_void, block: *mut XAsyncBlock) {
    if this.is_null() {
        return;
    }
    // SAFETY: delegates to `win64_xasync_cancel`.
    unsafe { win64_xasync_cancel(block) };
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_run(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    work: *const c_void,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if block.is_null() || work.is_null() {
        return E_POINTER;
    }
    // SAFETY: `block` is non-null and writable.
    let Some(state) = (unsafe { init_async_block(block) }) else {
        return E_FAIL;
    };
    *state.work_fn.lock().unwrap_or_else(|e| e.into_inner()) = Some(work as usize);
    // SAFETY: `block` is non-null and readable.
    let queue = unsafe { (*block).queue };
    if !queue.is_null() {
        // SAFETY: delegates to `win64_xtask_queue_submit_callback`.
        return unsafe {
            win64_xtask_queue_submit_callback(
                queue,
                XTaskQueuePort::Work as u32,
                block as *mut c_void,
                Some(xasync_run_work_trampoline),
            )
        };
    }
    // SAFETY: no queue attached, execute synchronously.
    unsafe { xasync_run_work_trampoline(block as *mut c_void, false) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_begin(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    ctx: *mut c_void,
    identity: *const c_void,
    _name: *const u8,
    provider: *const c_void,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `block` is non-null and writable.
    let Some(state) = (unsafe { init_async_block(block) }) else {
        return E_FAIL;
    };
    state.provider_ctx.store(ctx as usize, Ordering::Release);
    state.identity.store(identity as usize, Ordering::Release);
    *state.provider_fn.lock().unwrap_or_else(|e| e.into_inner()) =
        (!provider.is_null()).then_some(provider as usize);
    if !provider.is_null() && crate::error::may_invoke_guest_callback(provider as usize) {
        let data = XAsyncProviderData {
            async_block: block,
            buffer_size: 0,
            buffer: std::ptr::null_mut(),
            context: ctx,
        };
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        // SAFETY: caller supplied a valid `XAsyncProviderCallback` pointer.
        let cb: XAsyncProviderCallback = unsafe { std::mem::transmute(provider) };
        let hr = unsafe { cb(XASYNC_OP_BEGIN, &data) };
        if hr < 0 {
            // SAFETY: match reference `XAsyncBegin`: complete block with failure and return `S_OK`.
            unsafe { complete_async_block_with_size(block, hr, Vec::new(), 0) };
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_begin_alloc(
    _this: *mut c_void,
    _block: *mut XAsyncBlock,
    _ctx: *mut c_void,
    _identity: *const c_void,
    _name: *const u8,
    _provider: *const c_void,
    _context_size: usize,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_schedule(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    delay_ms: u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `block` is non-null.
    if unsafe { lookup_async_block(block) }.is_none() {
        return E_INVALIDARG;
    }
    // SAFETY: `block` is non-null and readable.
    let queue = unsafe { (*block).queue };
    if !queue.is_null() {
        // SAFETY: delegates to `win64_xtask_queue_submit_delayed_callback`.
        return unsafe {
            win64_xtask_queue_submit_delayed_callback(
                queue,
                XTaskQueuePort::Work as u32,
                delay_ms,
                block as *mut c_void,
                Some(xasync_schedule_work_trampoline),
            )
        };
    }
    if delay_ms > 0 {
        thread::sleep(Duration::from_millis(u64::from(delay_ms)));
    }
    // SAFETY: no queue attached, invoke inline.
    unsafe { xasync_schedule_work_trampoline(block as *mut c_void, false) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_complete(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    hr: i32,
    size: usize,
) {
    if this.is_null() || block.is_null() || hr == E_PENDING {
        return;
    }
    let required_size = if hr < 0 { 0 } else { size };
    // SAFETY: `block` is non-null and initialized.
    unsafe { complete_async_block_with_size(block, hr, Vec::new(), required_size) };
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_get_result(
    this: *mut c_void,
    block: *mut XAsyncBlock,
    identity: *const c_void,
    buf_size: usize,
    buf: *mut c_void,
    used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `block` is non-null.
    let Some(state) = (unsafe { lookup_async_block(block) }) else {
        return E_INVALIDARG;
    };
    let expected_identity = state.identity.load(Ordering::Acquire);
    if expected_identity != 0 && expected_identity != identity as usize {
        return E_INVALIDARG;
    }
    let (result, payload, required_size) = {
        let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            AsyncStatus::Pending => return E_PENDING,
            AsyncStatus::Canceled => return E_ABORT,
            AsyncStatus::Completed {
                result,
                payload,
                required_size,
            } => (*result, payload.clone(), *required_size),
        }
    };
    if result != S_OK {
        return result;
    }
    if !payload.is_empty() {
        if !used.is_null() {
            // SAFETY: `used` is non-null and writable.
            unsafe {
                *used = payload.len();
            }
        }
        if buf.is_null() || buf_size < payload.len() {
            return E_INSUFFICIENT_BUFFER;
        }
        // SAFETY: `buf` is non-null with capacity >= `payload.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), buf.cast::<u8>(), payload.len());
        }
        return S_OK;
    }
    if required_size > 0 {
        if !used.is_null() {
            // SAFETY: `used` is non-null and writable.
            unsafe {
                *used = required_size;
            }
        }
        if buf.is_null() || buf_size < required_size {
            return E_INSUFFICIENT_BUFFER;
        }
        let provider_addr = *state.provider_fn.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = state.provider_ctx.load(Ordering::Acquire) as *mut c_void;
        if let Some(addr) = provider_addr
            && crate::error::may_invoke_guest_callback(addr)
        {
            let data = XAsyncProviderData {
                async_block: block,
                buffer_size: buf_size,
                buffer: buf,
                context: ctx,
            };
            let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
            // SAFETY: caller supplied a valid `XAsyncProviderCallback` pointer.
            let cb: XAsyncProviderCallback = unsafe { std::mem::transmute(addr) };
            return unsafe { cb(XASYNC_OP_GET_RESULT, &data) };
        }
        return S_OK;
    }
    if !used.is_null() {
        // SAFETY: `used` is non-null and writable.
        unsafe {
            *used = 0;
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_create(
    this: *mut c_void,
    work: u32,
    completion: u32,
    out: *mut XTaskQueueHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xtask_queue_create`.
    unsafe { win64_xtask_queue_create(work, completion, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_create_composite(
    _this: *mut c_void,
    _work_port: *mut c_void,
    _comp_port: *mut c_void,
    _out: *mut XTaskQueueHandle,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_get_port(
    _this: *mut c_void,
    _queue: XTaskQueueHandle,
    _port: u32,
    _out: *mut *mut c_void,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_duplicate_handle(
    this: *mut c_void,
    queue: XTaskQueueHandle,
    out: *mut XTaskQueueHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xtask_queue_duplicate_handle`.
    unsafe { win64_xtask_queue_duplicate_handle(queue, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_dispatch(
    this: *mut c_void,
    queue: XTaskQueueHandle,
    port: u32,
    timeout_ms: u32,
) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xtask_queue_dispatch(queue, port, timeout_ms)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_close_handle(
    this: *mut c_void,
    queue: XTaskQueueHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xtask_queue_close_handle(queue);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_submit_callback(
    this: *mut c_void,
    queue: XTaskQueueHandle,
    port: u32,
    ctx: *mut c_void,
    cb: *const c_void,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let callback = if cb.is_null() {
        None
    } else {
        // SAFETY: caller supplied a valid `XTaskQueueCallback` pointer.
        Some(unsafe { std::mem::transmute::<*const c_void, XTaskQueueCallback>(cb) })
    };
    // SAFETY: delegates to `win64_xtask_queue_submit_callback`.
    unsafe { win64_xtask_queue_submit_callback(queue, port, ctx, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_submit_delayed_callback(
    this: *mut c_void,
    queue: XTaskQueueHandle,
    port: u32,
    delay_ms: u32,
    ctx: *mut c_void,
    cb: *const c_void,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let callback = if cb.is_null() {
        None
    } else {
        // SAFETY: caller supplied a valid `XTaskQueueCallback` pointer.
        Some(unsafe { std::mem::transmute::<*const c_void, XTaskQueueCallback>(cb) })
    };
    // SAFETY: delegates to `win64_xtask_queue_submit_delayed_callback`.
    unsafe { win64_xtask_queue_submit_delayed_callback(queue, port, delay_ms, ctx, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_register_wait_handle(
    _this: *mut c_void,
    _queue: XTaskQueueHandle,
    _port: u32,
    _wait_handle: *mut c_void,
    _ctx: *mut c_void,
    _cb: *const c_void,
    _token: *mut u64,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_unregister_wait_handle(
    _this: *mut c_void,
    _queue: XTaskQueueHandle,
    _token: u64,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_terminate(
    this: *mut c_void,
    queue: XTaskQueueHandle,
    wait: bool,
    ctx: *mut c_void,
    cb: *const c_void,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let Some(state) = lookup_queue(queue) else {
        return E_HANDLE;
    };
    state.work.terminate(wait);
    state.completion.terminate(wait);
    if !cb.is_null() && crate::error::may_invoke_guest_callback(cb as usize) {
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        let term_cb: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)) =
            // SAFETY: caller supplied a valid termination callback pointer.
            unsafe { std::mem::transmute(cb) };
        unsafe { term_cb(ctx) };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_register_monitor(
    this: *mut c_void,
    queue: XTaskQueueHandle,
    _ctx: *mut c_void,
    cb: *const c_void,
    token: *mut u64,
) -> i32 {
    if token.is_null() {
        return E_POINTER;
    }
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, 0);
    }
    if this.is_null() || cb.is_null() {
        return E_INVALIDARG;
    }
    if lookup_queue(queue).is_none() {
        return E_HANDLE;
    }
    let tok = alloc_provider_token(&NEXT_XTASK_MONITOR_TOKEN, &XTASK_MONITOR_TOKENS);
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, tok);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_unregister_monitor(
    this: *mut c_void,
    _queue: XTaskQueueHandle,
    token: u64,
) {
    if this.is_null() {
        return;
    }
    let _ = remove_provider_token(&XTASK_MONITOR_TOKENS, token);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_get_current_process_task_queue(
    this: *mut c_void,
    out: *mut XTaskQueueHandle,
) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: delegates to `win64_xtask_queue_get_current_process_task_queue`.
    unsafe { win64_xtask_queue_get_current_process_task_queue(out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_set_current_process_task_queue(
    this: *mut c_void,
    queue: XTaskQueueHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xtask_queue_set_current_process_task_queue(queue);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_thread_is_time_sensitive(this: *mut c_void) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xthread_is_time_sensitive()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_thread_set_time_sensitive(
    this: *mut c_void,
    flag: bool,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xthread_set_time_sensitive(flag)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_thread_assert_not_time_sensitive(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    win64_xthread_assert_not_time_sensitive();
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_reserved(_this: *mut c_void) -> i32 {
    E_NOTIMPL
}
}

fn xuser_provider_vtbl() -> &'static IXUserProviderVtbl {
    static VTBL: LazyLock<IXUserProviderVtbl> = LazyLock::new(|| {
        let mut v = IXUserProviderVtbl {
            query_interface: xuser_provider_query_interface,
            add_ref: xuser_provider_add_ref,
            release: xuser_provider_release,
            duplicate_handle: xuser_provider_duplicate_handle,
            close_handle: xuser_provider_close_handle,
            compare: xuser_provider_compare,
            get_max_users: xuser_provider_get_max_users,
            add_async: xuser_provider_add_async,
            add_result: xuser_provider_add_result,
            get_local_id: xuser_provider_get_local_id,
            find_user_by_local_id: xuser_provider_find_user_by_local_id,
            get_id: xuser_provider_get_id,
            find_user_by_id: xuser_provider_find_user_by_id,
            get_is_guest: xuser_provider_get_is_guest,
            get_state: xuser_provider_get_state,
            get_gamertag: xuser_provider_get_gamertag,
            get_gamer_picture_async: xuser_provider_get_gamer_picture_async,
            get_gamer_picture_result_size: xuser_provider_get_gamer_picture_result_size,
            get_gamer_picture_result: xuser_provider_get_gamer_picture_result,
            get_age_group: xuser_provider_get_age_group,
            check_privilege: xuser_provider_check_privilege,
            resolve_privilege_with_ui_async: xuser_provider_resolve_privilege_with_ui_async,
            resolve_privilege_with_ui_result: xuser_provider_resolve_privilege_with_ui_result,
            get_token_and_signature_async: xuser_provider_get_token_and_signature_async,
            get_token_and_signature_result_size: xuser_provider_get_token_and_signature_result_size,
            get_token_and_signature_result: xuser_provider_get_token_and_signature_result,
            get_token_and_signature_utf16_async: xuser_provider_get_token_and_signature_utf16_async,
            get_token_and_signature_utf16_result_size:
                xuser_provider_get_token_and_signature_utf16_result_size,
            get_token_and_signature_utf16_result:
                xuser_provider_get_token_and_signature_utf16_result,
            resolve_issue_with_ui_async: xuser_provider_resolve_issue_with_ui_async,
            resolve_issue_with_ui_result: xuser_provider_resolve_issue_with_ui_result,
            resolve_issue_with_ui_utf16_async: xuser_provider_resolve_issue_with_ui_utf16_async,
            resolve_issue_with_ui_utf16_result: xuser_provider_resolve_issue_with_ui_utf16_result,
            register_for_change_event: xuser_provider_register_for_change_event,
            unregister_for_change_event: xuser_provider_unregister_for_change_event,
        };
        // SAFETY: `IXUserProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });
    &VTBL
}

fn xuser_gamertag_provider_vtbl() -> &'static IXUserGamertagProviderVtbl {
    static VTBL: OnceLock<IXUserGamertagProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXUserGamertagProviderVtbl {
            query_interface: xuser_gamertag_query_interface,
            add_ref: xuser_gamertag_add_ref,
            release: xuser_gamertag_release,
            get_gamertag: xuser_gamertag_get_gamertag,
        };
        // SAFETY: `IXUserGamertagProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

fn xuser_device_provider_vtbl() -> &'static IXUserDeviceProviderVtbl {
    static VTBL: OnceLock<IXUserDeviceProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXUserDeviceProviderVtbl {
            query_interface: xuser_device_query_interface,
            add_ref: xuser_device_add_ref,
            release: xuser_device_release,
            find_user_by_device: xuser_device_find_user_by_device,
            register_for_device_association_changed:
                xuser_device_register_for_device_association_changed,
            unregister_for_device_association_changed:
                xuser_device_unregister_for_device_association_changed,
        };
        // SAFETY: `IXUserDeviceProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

fn xasync_provider_vtbl() -> &'static IXAsyncProviderVtbl {
    static VTBL: LazyLock<IXAsyncProviderVtbl> = LazyLock::new(|| {
        let mut v = IXAsyncProviderVtbl {
            query_interface: xasync_provider_query_interface,
            add_ref: xasync_provider_add_ref,
            release: xasync_provider_release,
            xasync_get_status: xasync_provider_get_status,
            xasync_get_result_size: xasync_provider_get_result_size,
            xasync_cancel: xasync_provider_cancel,
            xasync_run: xasync_provider_run,
            xasync_begin: xasync_provider_begin,
            xasync_begin_alloc: xasync_provider_begin_alloc,
            xasync_schedule: xasync_provider_schedule,
            xasync_complete: xasync_provider_complete,
            xasync_get_result: xasync_provider_get_result,
            xtask_queue_create: xasync_provider_task_queue_create,
            xtask_queue_create_composite: xasync_provider_task_queue_create_composite,
            xtask_queue_get_port: xasync_provider_task_queue_get_port,
            xtask_queue_duplicate_handle: xasync_provider_task_queue_duplicate_handle,
            xtask_queue_dispatch: xasync_provider_task_queue_dispatch,
            xtask_queue_close_handle: xasync_provider_task_queue_close_handle,
            xtask_queue_submit_callback: xasync_provider_task_queue_submit_callback,
            xtask_queue_submit_delayed_callback: xasync_provider_task_queue_submit_delayed_callback,
            xtask_queue_register_wait_handle: xasync_provider_task_queue_register_wait_handle,
            xtask_queue_unregister_wait_handle: xasync_provider_task_queue_unregister_wait_handle,
            xtask_queue_terminate: xasync_provider_task_queue_terminate,
            xtask_queue_register_monitor: xasync_provider_task_queue_register_monitor,
            xtask_queue_unregister_monitor: xasync_provider_task_queue_unregister_monitor,
            xtask_queue_get_current_process_task_queue:
                xasync_provider_task_queue_get_current_process_task_queue,
            xtask_queue_set_current_process_task_queue:
                xasync_provider_task_queue_set_current_process_task_queue,
            xthread_is_time_sensitive: xasync_provider_thread_is_time_sensitive,
            xthread_set_time_sensitive: xasync_provider_thread_set_time_sensitive,
            xthread_assert_not_time_sensitive: xasync_provider_thread_assert_not_time_sensitive,
            reserved: xasync_provider_reserved,
        };
        // SAFETY: `IXAsyncProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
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
        (PROVIDER_XUSER, iid)
            if iid == IID_XUSER_PROVIDER || iid == PROVIDER_XUSER || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XUserProviderObject {
                lp_vtbl: xuser_provider_vtbl(),
                gamertag_sub: XUserGamertagSubObject {
                    lp_vtbl: xuser_gamertag_provider_vtbl(),
                },
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XUSER, IID_XUSER_GAMERTAG) => {
            let obj = Box::into_raw(Box::new(XUserProviderObject {
                lp_vtbl: xuser_provider_vtbl(),
                gamertag_sub: XUserGamertagSubObject {
                    lp_vtbl: xuser_gamertag_provider_vtbl(),
                },
                refcount: AtomicU32::new(1),
            }));
            // SAFETY: `obj` is a freshly allocated `Box<XUserProviderObject>`.
            unsafe { std::ptr::addr_of_mut!((*obj).gamertag_sub) as *mut c_void }
        }
        (PROVIDER_XUSER_DEVICE, iid)
            if iid == IID_XUSER_DEVICE || iid == PROVIDER_XUSER_DEVICE || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XUserDeviceProviderObject {
                lp_vtbl: xuser_device_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XASYNC, iid) if iid == PROVIDER_XASYNC || iid == IID_IUNKNOWN => {
            let obj = Box::new(XAsyncProviderObject {
                lp_vtbl: xasync_provider_vtbl(),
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
    if target_port.closed.load(Ordering::Acquire) {
        return E_ABORT;
    }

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
        AsyncStatus::Completed {
            payload,
            required_size,
            ..
        } => {
            // SAFETY: `buffer_size` is non-null and writable.
            unsafe {
                *buffer_size = payload.len().max(*required_size);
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
    let profile = local_user_profile();
    let handle = alloc_user(profile.xuid, profile.local_id) as usize as u64;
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
        AsyncStatus::Completed {
            result, payload, ..
        } => {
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
    component: u32,
    gamertag_size: usize,
    gamertag: *mut u8,
    gamertag_used: *mut usize,
) -> i32 {
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    if component == XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX {
        // SAFETY: caller guarantees `gamertag` and `gamertag_used` validity per contract.
        return unsafe { write_utf8_z_field(b"\0", gamertag_size, gamertag, gamertag_used) };
    }
    let profile = local_user_profile();
    let mut bytes = profile.gamertag.into_bytes();
    bytes.push(0);
    // SAFETY: caller guarantees `gamertag` and `gamertag_used` validity per contract.
    unsafe { write_utf8_z_field(&bytes, gamertag_size, gamertag, gamertag_used) }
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
