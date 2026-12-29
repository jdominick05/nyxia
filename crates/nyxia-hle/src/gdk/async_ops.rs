use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant};

use super::common::{
    ASYNC_MAGIC, E_ABORT, E_INVALIDARG, E_PENDING, E_POINTER, INFINITE_TIMEOUT, S_OK,
    XAsyncCompletionRoutine, XTaskQueueHandle,
};
use super::task_queue::{XTaskQueuePort, host_queue_callback, win64_xtask_queue_submit_callback};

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

#[derive(Debug, Clone)]
pub(super) enum AsyncStatus {
    Pending,
    Completed {
        result: i32,
        payload: Vec<u8>,
        required_size: usize,
    },
    Canceled,
}

pub(super) struct AsyncOpState {
    pub(super) status: Mutex<AsyncStatus>,
    cv: Condvar,
    pub(super) provider_fn: Mutex<Option<usize>>,
    pub(super) provider_ctx: AtomicUsize,
    pub(super) identity: AtomicUsize,
    pub(super) work_fn: Mutex<Option<usize>>,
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

pub(super) unsafe fn init_async_block(block: *mut XAsyncBlock) -> Option<Arc<AsyncOpState>> {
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

pub(super) unsafe fn lookup_async_block(block: *const XAsyncBlock) -> Option<Arc<AsyncOpState>> {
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
pub(super) unsafe extern "win64" fn async_completion_trampoline(context: *mut c_void, _canceled: bool) {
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

pub(super) unsafe fn complete_async_block_with_size(
    block: *mut XAsyncBlock,
    result: i32,
    payload: Vec<u8>,
    required_size: usize,
) {
    crate::tls_bridge::debug_check_host_tls("complete_async_block");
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
                    Some(host_queue_callback(async_completion_trampoline)),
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
    let _observed = wait.then(|| crate::kernel::observe_guest_wait(&[0]));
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
    let _observed = crate::kernel::observe_guest_wait(&[0]);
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
                        Some(host_queue_callback(async_completion_trampoline)),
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
