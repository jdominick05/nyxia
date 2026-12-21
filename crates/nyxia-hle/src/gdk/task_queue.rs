use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::common::{
    E_ABORT, E_HANDLE, E_INVALIDARG, E_POINTER, INFINITE_TIMEOUT, S_OK, XTaskQueueCallback,
    XTaskQueueHandle,
};
use crate::kernel::{KernelContext, WorkerContextGuard};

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
    pub(super) fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Work),
            1 => Some(Self::Completion),
            _ => None,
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

pub(super) struct PortQueue {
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

    pub(super) fn terminate(&self, wait: bool) {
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

pub(super) struct TaskQueueState {
    pub(super) work: Arc<PortQueue>,
    pub(super) completion: Arc<PortQueue>,
}

impl TaskQueueState {
    pub(super) fn port(&self, port: XTaskQueuePort) -> &Arc<PortQueue> {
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

pub(super) fn lookup_queue(handle: XTaskQueueHandle) -> Option<Arc<TaskQueueState>> {
    if handle.is_null() {
        return None;
    }
    let key = handle as usize;
    let guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    guard.entries.get(&key).map(|e| Arc::clone(&e.state))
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
