use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::common::{
    E_ABORT, E_HANDLE, E_INVALIDARG, E_POINTER, INFINITE_TIMEOUT, S_OK, XTaskQueueCallback,
    XTaskQueueHandle, XTaskQueuePortHandle,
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

    fn push(&self, item: QueuedCallback) -> bool {
        let mut guard = self.items.lock().unwrap_or_else(|e| e.into_inner());
        if self.closed.load(Ordering::Acquire) {
            return false;
        }
        guard.push_back(item);
        self.cv.notify_one();
        true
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
        {
            let mut guard = self.items.lock().unwrap_or_else(|e| e.into_inner());
            self.closed.store(true, Ordering::Release);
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

impl Drop for PortQueue {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

pub(super) struct TaskQueueState {
    pub(super) work: Arc<PortQueue>,
    pub(super) completion: Arc<PortQueue>,
    terminated: AtomicBool,
}

impl TaskQueueState {
    fn new(work: Arc<PortQueue>, completion: Arc<PortQueue>) -> Arc<Self> {
        Arc::new(Self {
            work,
            completion,
            terminated: AtomicBool::new(false),
        })
    }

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
    work_port_id: Option<usize>,
    completion_port_id: Option<usize>,
}

struct TaskQueueTable {
    next_id: usize,
    next_port_id: usize,
    entries: HashMap<usize, TaskQueueEntry>,
    /// Stable port handle IDs mapped to weak references so the table never keeps a port alive.
    ports: HashMap<usize, Weak<PortQueue>>,
    /// Exact count of live queue entries referencing each `PortQueue` pointer.
    port_owners: HashMap<usize, usize>,
}

impl TaskQueueTable {
    const MIN_QUEUE_ID: usize = 0x4744_0001;
    const MIN_PORT_ID: usize = 0x5050_0001;

    fn new() -> Self {
        Self {
            next_id: Self::MIN_QUEUE_ID,
            next_port_id: Self::MIN_PORT_ID,
            entries: HashMap::new(),
            ports: HashMap::new(),
            port_owners: HashMap::new(),
        }
    }

    fn alloc_queue_id(&mut self) -> usize {
        loop {
            let candidate = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(Self::MIN_QUEUE_ID);
            if candidate != 0 && !self.entries.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    fn alloc_port_id(&mut self) -> usize {
        loop {
            let candidate = self.next_port_id;
            self.next_port_id = self.next_port_id.wrapping_add(1).max(Self::MIN_PORT_ID);
            if candidate != 0 && !self.ports.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    fn inc_port_owners(&mut self, state: &TaskQueueState) {
        let work_ptr = Arc::as_ptr(&state.work) as usize;
        *self.port_owners.entry(work_ptr).or_insert(0) += 1;
        let comp_ptr = Arc::as_ptr(&state.completion) as usize;
        if comp_ptr != work_ptr {
            *self.port_owners.entry(comp_ptr).or_insert(0) += 1;
        }
    }

    fn dec_port_owners(&mut self, state: &TaskQueueState) -> Vec<Arc<PortQueue>> {
        let mut unowned = Vec::new();
        let work_ptr = Arc::as_ptr(&state.work) as usize;
        if decrement_port_owner(&mut self.port_owners, work_ptr) {
            unowned.push(Arc::clone(&state.work));
        }
        let comp_ptr = Arc::as_ptr(&state.completion) as usize;
        if comp_ptr != work_ptr && decrement_port_owner(&mut self.port_owners, comp_ptr) {
            unowned.push(Arc::clone(&state.completion));
        }
        unowned
    }
}

fn decrement_port_owner(owners: &mut HashMap<usize, usize>, port_ptr: usize) -> bool {
    let Some(count) = owners.get_mut(&port_ptr) else {
        return true;
    };
    *count = count.saturating_sub(1);
    if *count == 0 {
        owners.remove(&port_ptr);
        true
    } else {
        false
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
    let state = TaskQueueState::new(
        PortQueue::new(work, parent_ctx.clone()),
        PortQueue::new(completion, parent_ctx),
    );

    let mut guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.alloc_queue_id();
    guard.inc_port_owners(&state);
    guard.entries.insert(
        id,
        TaskQueueEntry {
            refcount: 1,
            state,
            work_port_id: None,
            completion_port_id: None,
        },
    );
    // SAFETY: `queue` is non-null and writable.
    unsafe {
        *queue = id as XTaskQueueHandle;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XTaskQueueGetPort(queue, port, port_handle) -> HRESULT`.
///
/// # Safety
///
/// `port_handle` must be a valid writable pointer to [`XTaskQueuePortHandle`].
pub unsafe extern "win64" fn win64_xtask_queue_get_port(
    queue: XTaskQueueHandle,
    port: u32,
    port_handle: *mut XTaskQueuePortHandle,
) -> i32 {
    if port_handle.is_null() {
        return E_POINTER;
    }
    // SAFETY: `port_handle` is non-null and writable.
    unsafe {
        *port_handle = std::ptr::null_mut();
    }
    if queue.is_null() {
        return E_HANDLE;
    }
    let key = queue as usize;
    let mut guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.entries.contains_key(&key) {
        return E_HANDLE;
    }
    let Some(port_kind) = XTaskQueuePort::from_u32(port) else {
        return E_INVALIDARG;
    };
    let existing = {
        let entry = guard.entries.get(&key).expect("entry checked above");
        match port_kind {
            XTaskQueuePort::Work => entry.work_port_id,
            XTaskQueuePort::Completion => entry.completion_port_id,
        }
    };
    let port_id = if let Some(id) = existing {
        id
    } else {
        let id = guard.alloc_port_id();
        let entry = guard.entries.get_mut(&key).expect("entry checked above");
        let weak = Arc::downgrade(entry.state.port(port_kind));
        match port_kind {
            XTaskQueuePort::Work => entry.work_port_id = Some(id),
            XTaskQueuePort::Completion => entry.completion_port_id = Some(id),
        }
        guard.ports.insert(id, weak);
        id
    };
    // SAFETY: `port_handle` is non-null and writable.
    unsafe {
        *port_handle = port_id as XTaskQueuePortHandle;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XTaskQueueCreateComposite(work_port, completion_port, queue) -> HRESULT`.
///
/// # Safety
///
/// `queue` must be a valid writable pointer to [`XTaskQueueHandle`].
pub unsafe extern "win64" fn win64_xtask_queue_create_composite(
    work_port: XTaskQueuePortHandle,
    completion_port: XTaskQueuePortHandle,
    queue: *mut XTaskQueueHandle,
) -> i32 {
    if queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: `queue` is non-null and writable.
    unsafe {
        *queue = std::ptr::null_mut();
    }
    if work_port.is_null() || completion_port.is_null() {
        return E_HANDLE;
    }
    let work_key = work_port as usize;
    let comp_key = completion_port as usize;

    // Lookup, upgrade, insert, and port-owner increment all occur under TASK_QUEUES
    // so composite creation is atomic with last-owner shutdown and termination.
    let mut guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = guard.ports.get(&work_key).and_then(Weak::upgrade) else {
        return E_HANDLE;
    };
    let Some(completion) = guard.ports.get(&comp_key).and_then(Weak::upgrade) else {
        return E_HANDLE;
    };
    let state = TaskQueueState::new(work, completion);
    let id = guard.alloc_queue_id();
    guard.inc_port_owners(&state);
    guard.entries.insert(
        id,
        TaskQueueEntry {
            refcount: 1,
            state,
            work_port_id: None,
            completion_port_id: None,
        },
    );
    // SAFETY: `queue` is non-null and writable.
    unsafe {
        *queue = id as XTaskQueueHandle;
    }
    S_OK
}
}

/// Terminate `queue` and shut down any underlying ports that have no other live,
/// non-terminated queue owner.
pub(super) fn terminate_queue(queue: XTaskQueueHandle, wait: bool) -> i32 {
    if queue.is_null() {
        return E_HANDLE;
    }
    let key = queue as usize;
    let ports_to_terminate = {
        let guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.entries.get(&key) else {
            return E_HANDLE;
        };
        let state = Arc::clone(&entry.state);
        state.terminated.store(true, Ordering::Release);

        let mut candidate_ports = Vec::with_capacity(2);
        candidate_ports.push(Arc::clone(&state.work));
        if !Arc::ptr_eq(&state.work, &state.completion) {
            candidate_ports.push(Arc::clone(&state.completion));
        }

        candidate_ports
            .into_iter()
            .filter(|port| {
                let port_ptr = Arc::as_ptr(port) as usize;
                let has_other_live_owner = guard.entries.iter().any(|(&other_key, other_entry)| {
                    if other_key == key {
                        return false;
                    }
                    if other_entry.state.terminated.load(Ordering::Acquire) {
                        return false;
                    }
                    Arc::as_ptr(&other_entry.state.work) as usize == port_ptr
                        || Arc::as_ptr(&other_entry.state.completion) as usize == port_ptr
                });
                !has_other_live_owner
            })
            .collect::<Vec<_>>()
    };

    for port in ports_to_terminate {
        port.terminate(wait);
    }
    S_OK
}

nyxia_guest_fn! {
/// `XTaskQueueCloseHandle(queue)`.
pub extern "win64" fn win64_xtask_queue_close_handle(queue: XTaskQueueHandle) {
    if queue.is_null() {
        return;
    }
    let key = queue as usize;
    let unowned_ports = {
        let mut guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let removed = if let Some(entry) = guard.entries.get_mut(&key) {
            entry.refcount = entry.refcount.saturating_sub(1);
            if entry.refcount == 0 {
                guard.entries.remove(&key)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(entry) = removed {
            if let Some(port_id) = entry.work_port_id {
                guard.ports.remove(&port_id);
            }
            if let Some(port_id) = entry.completion_port_id {
                guard.ports.remove(&port_id);
            }
            guard.dec_port_owners(&entry.state)
        } else {
            Vec::new()
        }
    };
    for port in unowned_ports {
        port.shutdown();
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
    if state.terminated.load(Ordering::Acquire) {
        return E_ABORT;
    }
    let target_port = Arc::clone(state.port(port_kind));
    if target_port.closed.load(Ordering::Acquire) {
        return E_ABORT;
    }

    if delay_ms > 0 {
        let parent_ctx = KernelContext::current();
        let state_ref = Arc::clone(&state);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(u64::from(delay_ms)));
            if state_ref.terminated.load(Ordering::Acquire)
                || target_port.closed.load(Ordering::Acquire)
            {
                return;
            }
            if target_port.mode == XTaskQueueDispatchMode::Immediate {
                let _worker_ctx = parent_ctx.as_ref().map(WorkerContextGuard::enter);
                invoke_xtask_queue_callback(
                    item.callback,
                    item.context as *mut c_void,
                    item.canceled,
                );
            } else {
                let _ = target_port.push(item);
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
    } else if !target_port.push(item) {
        return E_ABORT;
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
    if state.terminated.load(Ordering::Acquire) {
        return false;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_handles_are_cleaned_up_and_threadpool_worker_joins_only_on_last_owner() {
        let mut orig: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_xtask_queue_create(
                    XTaskQueueDispatchMode::ThreadPool as u32,
                    XTaskQueueDispatchMode::Manual as u32,
                    &mut orig,
                )
            },
            S_OK
        );

        let mut work_port: XTaskQueuePortHandle = std::ptr::null_mut();
        let mut comp_port: XTaskQueuePortHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_xtask_queue_get_port(orig, XTaskQueuePort::Work as u32, &mut work_port)
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                win64_xtask_queue_get_port(orig, XTaskQueuePort::Completion as u32, &mut comp_port)
            },
            S_OK
        );

        // Capture raw Arc pointers to inspect port_owners/ports/worker state for this test's ports only.
        let (work_ptr, comp_ptr, work_arc, comp_arc) = {
            let state = lookup_queue(orig).expect("orig live");
            (
                Arc::as_ptr(&state.work) as usize,
                Arc::as_ptr(&state.completion) as usize,
                Arc::clone(&state.work),
                Arc::clone(&state.completion),
            )
        };

        let mut composite: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_xtask_queue_create_composite(work_port, work_port, &mut composite) },
            S_OK
        );

        // Duplicate orig handle: closing one copy must not remove its port handles or decrement owners.
        let mut orig_dup: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_xtask_queue_duplicate_handle(orig, &mut orig_dup) },
            S_OK
        );
        win64_xtask_queue_close_handle(orig);
        {
            let guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
            assert!(guard.ports.contains_key(&(work_port as usize)));
            assert!(guard.ports.contains_key(&(comp_port as usize)));
            assert_eq!(guard.port_owners.get(&work_ptr).copied(), Some(2));
            assert_eq!(guard.port_owners.get(&comp_ptr).copied(), Some(1));
        }

        // Closing the final orig handle removes its port handles and shuts down unshared comp_port,
        // while keeping the shared ThreadPool work_port and its worker thread alive for composite.
        win64_xtask_queue_close_handle(orig_dup);
        {
            let guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!guard.ports.contains_key(&(work_port as usize)));
            assert!(!guard.ports.contains_key(&(comp_port as usize)));
            assert_eq!(guard.port_owners.get(&work_ptr).copied(), Some(1));
            assert!(!guard.port_owners.contains_key(&comp_ptr));
        }
        assert!(comp_arc.closed.load(Ordering::Acquire));
        assert!(!work_arc.closed.load(Ordering::Acquire));
        assert!(
            work_arc
                .worker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some(),
            "shared ThreadPool worker must stay alive while composite queue owns the port"
        );

        // Port handles from closed orig are no longer usable.
        let mut stale_out: XTaskQueueHandle = 0x1234usize as XTaskQueueHandle;
        assert_eq!(
            unsafe { win64_xtask_queue_create_composite(work_port, work_port, &mut stale_out) },
            E_HANDLE
        );
        assert!(stale_out.is_null());

        // Also verify composite can still hand out its own port handle, which is cleaned up on close.
        let mut comp_work_port: XTaskQueuePortHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_xtask_queue_get_port(
                    composite,
                    XTaskQueuePort::Work as u32,
                    &mut comp_work_port,
                )
            },
            S_OK
        );

        // Closing the composite (final owner) shuts down and joins the ThreadPool worker cleanly.
        win64_xtask_queue_close_handle(composite);
        {
            let guard = TASK_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!guard.ports.contains_key(&(comp_work_port as usize)));
            assert!(!guard.port_owners.contains_key(&work_ptr));
        }
        assert!(work_arc.closed.load(Ordering::Acquire));
        assert!(
            work_arc
                .worker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_none(),
            "ThreadPool worker JoinHandle must be taken and joined when last owner closes"
        );
    }

    #[test]
    fn terminate_sibling_when_other_is_already_terminated_stops_shared_port() {
        let mut q1: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_xtask_queue_create(
                    XTaskQueueDispatchMode::ThreadPool as u32,
                    XTaskQueueDispatchMode::ThreadPool as u32,
                    &mut q1,
                )
            },
            S_OK
        );
        let mut p1: XTaskQueuePortHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_xtask_queue_get_port(q1, XTaskQueuePort::Work as u32, &mut p1) },
            S_OK
        );
        let mut q2: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_xtask_queue_create_composite(p1, p1, &mut q2) },
            S_OK
        );
        let shared = Arc::clone(&lookup_queue(q1).expect("q1 live").work);

        // Terminating q2 leaves shared port alive for q1.
        assert_eq!(terminate_queue(q2, true), S_OK);
        assert!(!shared.closed.load(Ordering::Acquire));
        assert!(
            shared
                .worker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
        );

        // Terminating q1 now sees q2 is already terminated, so shared port terminates and joins.
        assert_eq!(terminate_queue(q1, true), S_OK);
        assert!(shared.closed.load(Ordering::Acquire));
        assert!(
            shared
                .worker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_none()
        );

        win64_xtask_queue_close_handle(q2);
        win64_xtask_queue_close_handle(q1);
    }
}
