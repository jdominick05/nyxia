use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use super::common::{S_OK, XErrorCallback, XGameRuntimeOptions};

static RUNTIME_INIT_REFS: AtomicUsize = AtomicUsize::new(0);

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
