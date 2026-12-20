//! Clean-room Windows Media Foundation (`mfplat.dll`, `mfreadwrite.dll`) HLE.
//!
//! Implemented strictly from public Media Foundation documentation.
//! `MFStartup`, `MFShutdown`, and `MFGetSystemTime` provide real refcounted
//! lifecycle and monotonic 100-ns timestamps; COM object factories return
//! honest `E_NOTIMPL` (`0x8000_4001`) while cleanly zeroing non-null out-ptrs.

use std::ffi::c_void;
use std::ptr;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use crate::dstorage::E_NOTIMPL;
use crate::exports::ExportRegistry;
use crate::gdk::S_OK;

static MF_START: LazyLock<Instant> = LazyLock::new(Instant::now);
static MF_REFCOUNT: AtomicU32 = AtomicU32::new(0);

nyxia_guest_fn! {
/// `MFStartup(Version, dwFlags)`.
pub unsafe extern "win64" fn win64_mf_startup(_version: u32, _dw_flags: u32) -> i32 {
    MF_REFCOUNT.fetch_add(1, Ordering::Relaxed);
    S_OK
}
}

nyxia_guest_fn! {
/// `MFShutdown()`.
pub unsafe extern "win64" fn win64_mf_shutdown() -> i32 {
    let mut cur = MF_REFCOUNT.load(Ordering::Relaxed);
    while cur > 0 {
        match MF_REFCOUNT.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `MFGetSystemTime()` — monotonic 100-nanosecond units since process start.
pub unsafe extern "win64" fn win64_mf_get_system_time() -> i64 {
    (MF_START.elapsed().as_nanos() / 100) as i64
}
}

nyxia_guest_fn! {
/// `MFCreateAttributes(ppMFAttributes, cInitialSize)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_mf_create_attributes(
    pp_mf_attributes: *mut *mut c_void,
    _c_initial_size: u32,
) -> i32 {
    if !pp_mf_attributes.is_null() {
        // SAFETY: Caller passed a valid output pointer.
        unsafe { *pp_mf_attributes = ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
/// `MFCreateMediaType(ppMFType)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_mf_create_media_type(pp_mf_type: *mut *mut c_void) -> i32 {
    if !pp_mf_type.is_null() {
        // SAFETY: Caller passed a valid output pointer.
        unsafe { *pp_mf_type = ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
/// `MFCreateSourceResolver(ppISourceResolver)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_mf_create_source_resolver(
    pp_source_resolver: *mut *mut c_void,
) -> i32 {
    if !pp_source_resolver.is_null() {
        // SAFETY: Caller passed a valid output pointer.
        unsafe { *pp_source_resolver = ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
/// `MFCreateSourceReaderFromMediaSource(pMediaSource, pAttributes, ppSourceReader)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_mf_create_source_reader_from_media_source(
    _p_media_source: *mut c_void,
    _p_attributes: *mut c_void,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    if !pp_source_reader.is_null() {
        // SAFETY: Caller passed a valid output pointer.
        unsafe { *pp_source_reader = ptr::null_mut() };
    }
    E_NOTIMPL
}
}

/// Register all `mfplat.dll` and `mfreadwrite.dll` exports.
pub fn register_media_exports(registry: &mut ExportRegistry) {
    let mfplat_fns: [(&str, usize); 6] = [
        ("MFStartup", win64_mf_startup as *const () as usize),
        ("MFShutdown", win64_mf_shutdown as *const () as usize),
        (
            "MFGetSystemTime",
            win64_mf_get_system_time as *const () as usize,
        ),
        (
            "MFCreateAttributes",
            win64_mf_create_attributes as *const () as usize,
        ),
        (
            "MFCreateMediaType",
            win64_mf_create_media_type as *const () as usize,
        ),
        (
            "MFCreateSourceResolver",
            win64_mf_create_source_resolver as *const () as usize,
        ),
    ];

    for (name, addr) in mfplat_fns {
        registry.register_fn("mfplat", name, addr);
    }

    registry.register_fn(
        "mfreadwrite",
        "MFCreateSourceReaderFromMediaSource",
        win64_mf_create_source_reader_from_media_source as *const () as usize,
    );
}
