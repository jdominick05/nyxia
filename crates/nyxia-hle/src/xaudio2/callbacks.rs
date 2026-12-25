//! XAudio2 callback execution synchronization and Win64 guest vtable dispatch.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};

struct CallbackExecState {
    executing: bool,
    thread_id: Option<std::thread::ThreadId>,
}

pub(super) struct CallbackExecSync {
    stopped: AtomicBool,
    state: Mutex<CallbackExecState>,
    cv: Condvar,
}

impl CallbackExecSync {
    pub(super) fn new() -> Self {
        Self {
            stopped: AtomicBool::new(false),
            state: Mutex::new(CallbackExecState {
                executing: false,
                thread_id: None,
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn try_enter(&self) -> Option<CallbackExecGuard<'_>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.stopped.load(Ordering::Acquire) {
            return None;
        }
        guard.executing = true;
        guard.thread_id = Some(std::thread::current().id());
        Some(CallbackExecGuard { sync: self })
    }

    pub(super) fn stop_and_wait(&self) {
        let current = std::thread::current().id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.stopped.store(true, Ordering::Release);
        while guard.executing && guard.thread_id != Some(current) {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

pub(super) struct CallbackExecGuard<'a> {
    sync: &'a CallbackExecSync,
}

impl Drop for CallbackExecGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.executing = false;
        guard.thread_id = None;
        self.sync.cv.notify_all();
    }
}

pub(super) struct EngineCallbackEntry {
    pub(super) ptr: usize,
    pub(super) exec: CallbackExecSync,
}

/// Read a vtable slot address safely without forming a reference over potentially null slots.
unsafe fn read_vtbl_slot(obj_addr: usize, slot_index: usize) -> usize {
    if obj_addr == 0 {
        return 0;
    }
    // SAFETY: caller guarantees `obj_addr` points to a live C++ interface with a vtable pointer.
    let vtbl_addr = unsafe { std::ptr::read_unaligned(obj_addr as *const usize) };
    if vtbl_addr == 0 {
        return 0;
    }
    // SAFETY: `slot_index` is within the fixed public XAudio2 callback vtable layout.
    unsafe {
        std::ptr::read_unaligned(
            (vtbl_addr + slot_index * std::mem::size_of::<usize>()) as *const usize,
        )
    }
}

pub(super) fn invoke_voice_pass_start(cb_addr: usize, bytes_required: u32) {
    // SAFETY: `cb_addr` is guarded by `CallbackExecSync` while active.
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 0) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32));
    // SAFETY: slot 0 matches `IXAudio2VoiceCallback::OnVoiceProcessingPassStart`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void, bytes_required) };
}

pub(super) fn invoke_voice_pass_end(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 1) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 1 matches `IXAudio2VoiceCallback::OnVoiceProcessingPassEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}

pub(super) fn invoke_voice_stream_end(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 2) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 2 matches `IXAudio2VoiceCallback::OnStreamEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}

pub(super) fn invoke_voice_buffer_start(cb_addr: usize, context: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 3) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
    // SAFETY: slot 3 matches `IXAudio2VoiceCallback::OnBufferStart`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void, context as *mut c_void) };
}

pub(super) fn invoke_voice_buffer_end(cb_addr: usize, context: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 4) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
    // SAFETY: slot 4 matches `IXAudio2VoiceCallback::OnBufferEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void, context as *mut c_void) };
}

pub(super) fn invoke_engine_pass_start(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 0) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 0 matches `IXAudio2EngineCallback::OnProcessingPassStart`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}

pub(super) fn invoke_engine_pass_end(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 1) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 1 matches `IXAudio2EngineCallback::OnProcessingPassEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}
