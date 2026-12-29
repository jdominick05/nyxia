use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::thread;
use std::time::Duration;

use super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block_with_size, init_async_block, lookup_async_block,
    win64_xasync_cancel, win64_xasync_get_result_size, win64_xasync_get_status,
};
use super::common::{
    E_ABORT, E_FAIL, E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_PENDING, E_POINTER,
    PROVIDER_XASYNC, S_OK, XASYNC_OP_BEGIN, XASYNC_OP_DO_WORK, XASYNC_OP_GET_RESULT,
    XAsyncProviderCallback, XAsyncProviderData, XAsyncWorkCallback, XTaskQueueCallback,
    XTaskQueueHandle, alloc_provider_token, com_add_ref_count, com_query_interface_single,
    com_release_obj, remove_provider_token,
};
use super::runtime::{
    win64_xthread_assert_not_time_sensitive, win64_xthread_is_time_sensitive,
    win64_xthread_set_time_sensitive,
};
use super::task_queue::{
    XTaskQueuePort, host_queue_callback, lookup_queue, terminate_queue,
    win64_xtask_queue_close_handle, win64_xtask_queue_create, win64_xtask_queue_create_composite,
    win64_xtask_queue_dispatch, win64_xtask_queue_duplicate_handle,
    win64_xtask_queue_get_current_process_task_queue, win64_xtask_queue_get_port,
    win64_xtask_queue_set_current_process_task_queue, win64_xtask_queue_submit_callback,
    win64_xtask_queue_submit_delayed_callback,
};
use crate::dstorage::E_NOTIMPL;
use crate::tls_bridge::call_guest;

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
pub(super) struct XAsyncProviderObject {
    pub(super) lp_vtbl: *const IXAsyncProviderVtbl,
    pub(super) refcount: AtomicU32,
}

static NEXT_XTASK_MONITOR_TOKEN: AtomicU64 = AtomicU64::new(1);
static XTASK_MONITOR_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_run_work_trampoline(context: *mut c_void, canceled: bool) {
    let block = context as *mut XAsyncBlock;
    if block.is_null() {
        return;
    }
    if canceled {
        // SAFETY: `block` is valid and initialized; first-terminal-wins prevents overwrite.
        unsafe { complete_async_block_with_size(block, E_ABORT, Vec::new(), 0) };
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
unsafe extern "win64" fn xasync_schedule_work_trampoline(context: *mut c_void, canceled: bool) {
    let block = context as *mut XAsyncBlock;
    if block.is_null() {
        return;
    }
    if canceled {
        // SAFETY: `block` is valid and initialized; first-terminal-wins prevents overwrite.
        unsafe { complete_async_block_with_size(block, E_ABORT, Vec::new(), 0) };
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
        // SAFETY: caller supplied a valid `XAsyncProviderCallback` pointer.
        let cb: XAsyncProviderCallback = unsafe { std::mem::transmute(addr) };
        let hr = call_guest(|| unsafe { cb(XASYNC_OP_DO_WORK, &data) });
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
                Some(host_queue_callback(xasync_run_work_trampoline)),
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
        // SAFETY: caller supplied a valid `XAsyncProviderCallback` pointer.
        let cb: XAsyncProviderCallback = unsafe { std::mem::transmute(provider) };
        let hr = call_guest(|| unsafe { cb(XASYNC_OP_BEGIN, &data) });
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
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXAsyncProvider::XAsyncBeginAlloc() -> E_NOTIMPL");
    }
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
                Some(host_queue_callback(xasync_schedule_work_trampoline)),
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
    this: *mut c_void,
    work_port: *mut c_void,
    comp_port: *mut c_void,
    out: *mut XTaskQueueHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xtask_queue_create_composite`.
    unsafe { win64_xtask_queue_create_composite(work_port, comp_port, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_get_port(
    this: *mut c_void,
    queue: XTaskQueueHandle,
    port: u32,
    out: *mut *mut c_void,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xtask_queue_get_port`.
    unsafe { win64_xtask_queue_get_port(queue, port, out) }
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
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXAsyncProvider::XTaskQueueRegisterWaitHandle() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xasync_provider_task_queue_unregister_wait_handle(
    _this: *mut c_void,
    _queue: XTaskQueueHandle,
    _token: u64,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXAsyncProvider::XTaskQueueUnregisterWaitHandle() -> E_NOTIMPL",
        );
    }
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
    let hr = terminate_queue(queue, wait);
    if hr != S_OK {
        return hr;
    }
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
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXAsyncProvider::Reserved() -> E_NOTIMPL");
    }
    E_NOTIMPL
}
}

pub(super) fn xasync_provider_vtbl() -> &'static IXAsyncProviderVtbl {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{
        HLE_TRACE_CAPACITY, clear_hle_trace, hle_trace_stderr_enabled, lock_trace_for_test,
        recent_hle_calls, set_hle_trace_stderr,
    };

    struct TraceRestoreGuard {
        prev: bool,
    }

    impl Drop for TraceRestoreGuard {
        fn drop(&mut self) {
            clear_hle_trace();
            set_hle_trace_stderr(self.prev);
        }
    }

    fn recent_async_provider_unimpl_calls() -> Vec<String> {
        recent_hle_calls(HLE_TRACE_CAPACITY)
            .into_iter()
            .filter(|line| {
                line.contains("IXAsyncProvider::Reserved() -> E_NOTIMPL")
                    || line.contains("IXAsyncProvider::XTaskQueueRegisterWaitHandle() -> E_NOTIMPL")
            })
            .collect()
    }

    #[test]
    fn unimpl_stubs_trace_when_enabled() {
        let _lock = lock_trace_for_test();
        let _restore = TraceRestoreGuard {
            prev: hle_trace_stderr_enabled(),
        };
        clear_hle_trace();

        set_hle_trace_stderr(false);
        // SAFETY: stubs ignore all pointer arguments.
        assert_eq!(
            unsafe { xasync_provider_reserved(std::ptr::null_mut()) },
            E_NOTIMPL
        );
        assert!(recent_async_provider_unimpl_calls().is_empty());

        set_hle_trace_stderr(true);
        // SAFETY: stubs ignore all pointer arguments.
        assert_eq!(
            unsafe {
                xasync_provider_task_queue_register_wait_handle(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            E_NOTIMPL
        );
        let entries = recent_async_provider_unimpl_calls();
        assert_eq!(entries.len(), 1);
        assert!(
            entries[0].contains("IXAsyncProvider::XTaskQueueRegisterWaitHandle() -> E_NOTIMPL")
        );
    }

    #[cfg(all(windows, target_arch = "x86_64", debug_assertions))]
    mod host_tls {
        use super::*;
        use crate::gdk::task_queue::XTaskQueueDispatchMode;
        use crate::tls_bridge::GuestFrameForTest;

        nyxia_guest_fn! {
        /// Returns `S_OK` from `DoWork` instead of `E_PENDING`, which makes the framework
        /// complete the block, and fails `Begin` when it has a context. Uses no thread local.
        unsafe extern "win64" fn provider(op: u32, data: *const XAsyncProviderData) -> i32 {
            // SAFETY: the provider entry points pass a live `XAsyncProviderData`.
            let fail = !unsafe { (*data).context }.is_null();
            if op == XASYNC_OP_BEGIN && fail { E_FAIL } else { S_OK }
        }
        }

        nyxia_guest_fn! {
        unsafe extern "win64" fn ignore_completion(_block: *mut XAsyncBlock) {}
        }

        /// Begins an operation on a block with a manual queue, lets `run` finish it, and
        /// returns how many of our thread locals ran under the guest table meanwhile.
        fn misuses_of(ctx: *mut c_void, run: impl FnOnce(*mut XAsyncBlock)) -> usize {
            let mut queue: XTaskQueueHandle = std::ptr::null_mut();
            let manual = XTaskQueueDispatchMode::Manual as u32;
            // SAFETY: `queue` is writable.
            let hr = unsafe { win64_xtask_queue_create(manual, manual, &mut queue) };
            assert_eq!(hr, S_OK);
            let mut block = XAsyncBlock {
                queue,
                callback: Some(ignore_completion),
                ..XAsyncBlock::default()
            };
            let guest = GuestFrameForTest::install();
            let this = std::ptr::dangling_mut::<c_void>();
            // SAFETY: `block` lives until the queue is closed below, and `this` is only
            // checked for null.
            unsafe {
                let provider = provider as *const c_void;
                let null = std::ptr::null();
                let hr = xasync_provider_begin(this, &mut block, ctx, null, null.cast(), provider);
                assert_eq!(hr, S_OK);
            }
            run(&mut block);
            let misuses = guest.misuses();
            let completion = XTaskQueuePort::Completion as u32;
            assert!(
                win64_xtask_queue_dispatch(queue, completion, 0),
                "the operation finished and queued its completion"
            );
            win64_xtask_queue_close_handle(queue);
            misuses
        }

        #[test]
        fn a_provider_that_fails_to_begin_completes_with_the_host_tls() {
            let fail = std::ptr::dangling_mut::<c_void>();
            assert_eq!(misuses_of(fail, |_| {}), 0);
        }

        #[test]
        fn a_provider_that_finishes_in_do_work_completes_with_the_host_tls() {
            let misuses = misuses_of(std::ptr::null_mut(), |block| {
                // SAFETY: the context of this trampoline is the block that was begun.
                unsafe { xasync_schedule_work_trampoline(block.cast(), false) };
            });
            assert_eq!(misuses, 0);
        }
    }
}
