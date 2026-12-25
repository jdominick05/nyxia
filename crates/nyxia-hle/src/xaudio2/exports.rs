//! Win64 DLL entry points and export registration for `xaudio2_9.dll` and `xaudio2_9redist.dll`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::{Arc, Condvar, Mutex};

use nyxia_os::RingBufferAudio;

use crate::exports::ExportRegistry;
use crate::gdk::{E_FAIL, E_POINTER, S_OK};
use crate::kernel::KernelContext;

use super::engine::{XAudio2EngineState, XAudio2Object, xaudio2_vtbl};

nyxia_guest_fn! {
/// `XAudio2Create(ppXAudio2, Flags, XAudio2Processor) -> HRESULT`.
///
/// # Safety
///
/// `pp_xaudio2` must be a valid writable pointer to receive the `IXAudio2*` COM interface.
pub unsafe extern "win64" fn win64_xaudio2_create(
    pp_xaudio2: *mut *mut c_void,
    flags: u32,
    xaudio2_processor: u32,
) -> i32 {
    if pp_xaudio2.is_null() {
        crate::trace::record_hle_call(format!(
            "XAudio2Create(ppXAudio2=0x0, flags={flags:#x}, proc={xaudio2_processor:#x}) -> {E_POINTER:#x}"
        ));
        return E_POINTER;
    }
    let current_ctx = KernelContext::current();
    let (ring, clock, parent_ctx) = match current_ctx {
        Some(ctx) => (
            Arc::clone(ctx.audio()),
            Arc::clone(ctx.clock()),
            Some(Arc::downgrade(&ctx)),
        ),
        None => match RingBufferAudio::new(48_000, 2, 32_768) {
            Ok(r) => (Arc::new(r), Arc::from(nyxia_os::default_clock()), None),
            Err(_) => {
                crate::trace::record_hle_call(format!(
                    "XAudio2Create(ppXAudio2={:#x}, flags={flags:#x}, proc={xaudio2_processor:#x}) -> {E_FAIL:#x}",
                    pp_xaudio2 as usize
                ));
                return E_FAIL;
            }
        },
    };
    let engine = Arc::new(XAudio2EngineState {
        ring,
        clock,
        running: AtomicBool::new(true),
        shutdown: AtomicBool::new(false),
        master_volume: Mutex::new(1.0),
        total_source_voices: AtomicU32::new(0),
        active_source_voices: AtomicU32::new(0),
        parent_ctx,
        voices: Mutex::new(Vec::new()),
        engine_callbacks: Mutex::new(Vec::new()),
        has_engine_callbacks: AtomicBool::new(false),
        wake_pending: Mutex::new(false),
        wake_cv: Condvar::new(),
        audio_thread: Mutex::new(None),
    });
    let obj = Box::new(XAudio2Object {
        lp_vtbl: xaudio2_vtbl(),
        refcount: AtomicU32::new(1),
        engine,
    });
    let ptr = Box::into_raw(obj) as *mut c_void;
    // SAFETY: `pp_xaudio2` is non-null and writable.
    unsafe {
        *pp_xaudio2 = ptr;
    }
    crate::trace::record_hle_call(format!(
        "XAudio2Create(ppXAudio2={:#x}, flags={flags:#x}, proc={xaudio2_processor:#x}) -> S_OK ({:#x})",
        pp_xaudio2 as usize, ptr as usize
    ));
    S_OK
}
}

/// Register `xaudio2_9.dll` and `xaudio2_9redist.dll` exports.
pub fn register_xaudio2_exports(registry: &mut ExportRegistry) {
    let create_addr = win64_xaudio2_create as *const () as usize;
    registry.register_fn("xaudio2_9", "XAudio2Create", create_addr);
    registry.register_ordinal("xaudio2_9", 1, create_addr);
    registry.register_alias("xaudio2_9redist", "xaudio2_9");
}
