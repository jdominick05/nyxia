//! Clean-room `XPackage` provider (`IXPackageProviderVtbl`) and flat
//! `xgameruntime` exports with offline package, chunk, installation monitor,
//! and mount-path semantics.
//!
//! Implemented strictly from public Microsoft GDK `XPackage.h` documentation.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, init_async_block, lookup_async_block,
};
use super::common::{
    E_ABORT, E_FAIL, E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_PENDING, E_POINTER,
    IID_XPACKAGE_PROVIDER, PROVIDER_XPACKAGE, S_OK, SYNTHETIC_PACKAGE_IDENTIFIER,
    XPACKAGE_MOUNT_PATH, XPackageChunkAvailability, XPackageChunkSelector, XPackageDetails,
    XPackageInstallationProgress, XPackageKind, XTaskQueueHandle, XVersion, com_add_ref_count,
    com_query_interface_multi, com_release_obj, remove_provider_token,
};
use crate::dstorage::E_NOTIMPL;

/// Opaque handle to an `XPackage` installation monitor.
pub type XPackageInstallationMonitorHandle = *mut c_void;
/// Opaque handle to a mounted `XPackage`.
pub type XPackageMountHandle = *mut c_void;

/// `XPackageInstallationProgressCallback` signature (`extern "win64"`).
pub type XPackageInstallationProgressCallback = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(context: *mut c_void, monitor: XPackageInstallationMonitorHandle)
);

/// `XPackageEnumerationCallback` signature (`extern "win64"`).
pub type XPackageEnumerationCallback = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(context: *mut c_void, details: *const XPackageDetails) -> bool
);

/// Extended `XPackageDetails` layout matching later GDK headers (80 bytes on x64).
///
/// Embedded around [`XPackageDetails`] (56 bytes at offset `0`) when invoking
/// `XPackageEnumerationCallback` so guests compiled against either the 56-byte
/// base struct or the 80-byte extended struct never read out of bounds.
#[repr(C)]
struct XPackageDetailsEx {
    base: XPackageDetails,
    installing: bool,
    index: u32,
    count: u32,
    age_restricted: bool,
    title_id: *const u8,
}

const OFFLINE_DISPLAY_NAME: &[u8] = b"Nyxia Package\0";
const OFFLINE_DESCRIPTION: &[u8] = b"\0";
const OFFLINE_PUBLISHER: &[u8] = b"Nyxia\0";
const OFFLINE_STORE_ID: &[u8] = b"000000000000\0";
// Matches `SYNTHETIC_XBOX_TITLE_ID` (`0x4E59_5831`, 8 uppercase hex digits, no `0x`).
const OFFLINE_TITLE_ID: &[u8] = b"4E595831\0";

static NEXT_MONITOR_HANDLE: AtomicUsize = AtomicUsize::new(0x5850_4D01);
static INSTALLATION_MONITORS: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

static NEXT_MOUNT_HANDLE: AtomicUsize = AtomicUsize::new(0x5850_4801);
static MOUNT_HANDLES: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

static NEXT_PROGRESS_TOKEN: AtomicU64 = AtomicU64::new(1);
static PROGRESS_TOKENS: LazyLock<Mutex<HashMap<u64, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(test)]
static NEXT_PACKAGE_INSTALLED_TOKEN: AtomicU64 = AtomicU64::new(1);
static PACKAGE_INSTALLED_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn alloc_handle(next: &AtomicUsize, set: &LazyLock<Mutex<HashSet<usize>>>, floor: usize) -> usize {
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let candidate = next.fetch_add(1, Ordering::Relaxed);
        if candidate >= floor && guard.insert(candidate) {
            return candidate;
        }
        if candidate < floor {
            next.store(floor, Ordering::Relaxed);
        }
    }
}

fn alloc_monitor_handle() -> XPackageInstallationMonitorHandle {
    alloc_handle(&NEXT_MONITOR_HANDLE, &INSTALLATION_MONITORS, 0x5850_4D01)
        as XPackageInstallationMonitorHandle
}

fn is_valid_monitor(monitor: XPackageInstallationMonitorHandle) -> bool {
    let id = monitor as usize;
    if id == 0 {
        return false;
    }
    INSTALLATION_MONITORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&id)
}

fn alloc_mount_handle() -> XPackageMountHandle {
    alloc_handle(&NEXT_MOUNT_HANDLE, &MOUNT_HANDLES, 0x5850_4801) as XPackageMountHandle
}

fn is_valid_mount(mount: XPackageMountHandle) -> bool {
    let id = mount as usize;
    if id == 0 {
        return false;
    }
    MOUNT_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&id)
}

fn validate_selectors(selector_count: u32, selectors: *const XPackageChunkSelector) -> i32 {
    if selector_count > 0 && selectors.is_null() {
        E_INVALIDARG
    } else {
        S_OK
    }
}

unsafe fn read_async_handle_result(
    async_block: *mut XAsyncBlock,
    handle_out: *mut *mut c_void,
) -> i32 {
    if async_block.is_null() || handle_out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `handle_out` is non-null and writable.
    unsafe {
        *handle_out = std::ptr::null_mut();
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
            // SAFETY: `handle_out` is non-null and writable.
            unsafe {
                *handle_out = raw as usize as *mut c_void;
            }
            S_OK
        }
    }
}

/// COM vtable for the `XPackage` `QueryApiImpl` provider (40 slots, `0..=39`).
#[repr(C)]
pub struct IXPackageProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetCurrentProcessPackageIdentifier` (slot 3, `+0x18`).
    pub get_current_process_package_identifier: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, buffer_size: usize, buffer: *mut u8) -> i32
    ),
    /// `IsPackagedProcess` (slot 4, `+0x20`).
    pub is_packaged_process:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> bool),
    /// `CreateInstallationMonitor` (slot 5, `+0x28`).
    pub create_installation_monitor: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            package_id: *const u8,
            selector_count: u32,
            selectors: *const XPackageChunkSelector,
            min_update_interval_ms: u32,
            queue: XTaskQueueHandle,
            installation_monitor_out: *mut XPackageInstallationMonitorHandle,
        ) -> i32
    ),
    /// `CloseInstallationMonitorHandle` (slot 6, `+0x30`).
    pub close_installation_monitor_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, monitor: XPackageInstallationMonitorHandle)
    ),
    /// `GetInstallationProgress` (slot 7, `+0x38`).
    pub get_installation_progress: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            monitor: XPackageInstallationMonitorHandle,
            progress: *mut XPackageInstallationProgress,
        )
    ),
    /// `UpdateInstallationMonitor` (slot 8, `+0x40`).
    pub update_installation_monitor: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            monitor: XPackageInstallationMonitorHandle,
        ) -> bool
    ),
    /// `RegisterInstallationProgressChanged` (slot 9, `+0x48`).
    pub register_installation_progress_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            monitor: XPackageInstallationMonitorHandle,
            context: *mut c_void,
            callback: *const c_void,
            token_out: *mut u64,
        ) -> i32
    ),
    /// `UnregisterInstallationProgressChanged` (slot 10, `+0x50`).
    pub unregister_installation_progress_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            monitor: XPackageInstallationMonitorHandle,
            token: u64,
            wait: bool,
        ) -> bool
    ),
    /// Reserved / unimplemented (slot 11, `+0x58`).
    pub reserved_11: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `FindChunkAvailability` (slot 12, `+0x60`).
    pub find_chunk_availability: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            package_id: *const u8,
            selector_count: u32,
            selectors: *const XPackageChunkSelector,
            availability_out: *mut u32,
        ) -> i32
    ),
    /// Reserved / unimplemented (slot 13, `+0x68`).
    pub reserved_13: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `ChangeChunkInstallOrder` (slot 14, `+0x70`).
    pub change_chunk_install_order: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            package_id: *const u8,
            selector_count: u32,
            selectors: *const XPackageChunkSelector,
        ) -> i32
    ),
    /// Reserved / unimplemented (slot 15, `+0x78`).
    pub reserved_15: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `InstallChunksAsync` (slot 16, `+0x80`).
    pub install_chunks_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            package_id: *const u8,
            selector_count: u32,
            selectors: *const XPackageChunkSelector,
            min_update_interval_ms: u32,
            suppress_user_confirmation: bool,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `InstallChunksResult` (slot 17, `+0x88`).
    pub install_chunks_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            monitor_out: *mut XPackageInstallationMonitorHandle,
        ) -> i32
    ),
    /// `EstimateDownloadSize` (slot 18, `+0x90`).
    pub estimate_download_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            package_id: *const u8,
            selector_count: u32,
            selectors: *const XPackageChunkSelector,
            download_size_out: *mut u64,
            should_present_user_confirmation_out: *mut bool,
        ) -> i32
    ),
    /// `UninstallChunks` (slot 19, `+0x98`).
    pub uninstall_chunks: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            package_id: *const u8,
            selector_count: u32,
            selectors: *const XPackageChunkSelector,
        ) -> i32
    ),
    /// Reserved / unimplemented (slot 20, `+0xA0`).
    pub reserved_20: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 21, `+0xA8`).
    pub reserved_21: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 22, `+0xB0`).
    pub reserved_22: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 23, `+0xB8`).
    pub reserved_23: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `GetMountPathSize` (slot 24, `+0xC0`).
    pub get_mount_path_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            mount: XPackageMountHandle,
            path_size_out: *mut usize,
        ) -> i32
    ),
    /// `GetMountPath` (slot 25, `+0xC8`).
    pub get_mount_path: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            mount: XPackageMountHandle,
            path_size: usize,
            path: *mut u8,
        ) -> i32
    ),
    /// `CloseMountHandle` (slot 26, `+0xD0`).
    pub close_mount_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, mount: XPackageMountHandle)
    ),
    /// Reserved / unimplemented (slot 27, `+0xD8`).
    pub reserved_27: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 28, `+0xE0`).
    pub reserved_28: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 29, `+0xE8`).
    pub reserved_29: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 30, `+0xF0`).
    pub reserved_30: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 31, `+0xF8`).
    pub reserved_31: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 32, `+0x100`).
    pub reserved_32: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 33, `+0x108`).
    pub reserved_33: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `UnregisterPackageInstalled` / single-handle bool check (slot 34, `+0x110`).
    ///
    /// Does not dereference any argument; `_wait` is a volatile register argument
    /// ignored if a caller invokes this slot with only a single token/handle.
    pub unregister_package_installed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token_or_handle: u64, wait: bool) -> bool
    ),
    /// Reserved / unimplemented (slot 35, `+0x118`).
    pub reserved_35: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved / unimplemented (slot 36, `+0x120`).
    pub reserved_36: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `MountWithUiAsync` (slot 37, `+0x128`).
    pub mount_with_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            package_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `MountWithUiResult` (slot 38, `+0x130`).
    pub mount_with_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            mount_out: *mut XPackageMountHandle,
        ) -> i32
    ),
    /// `EnumeratePackages` (slot 39, `+0x138`).
    pub enumerate_packages: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            kind: u32,
            scope: u32,
            context: *mut c_void,
            callback: Option<XPackageEnumerationCallback>,
        ) -> i32
    ),
}

#[repr(C)]
pub(super) struct XPackageProviderObject {
    pub(super) lp_vtbl: *const IXPackageProviderVtbl,
    pub(super) refcount: AtomicU32,
}

nyxia_guest_fn! {
/// `XPackageGetCurrentProcessPackageIdentifier(buffer_size, buffer) -> HRESULT`.
///
/// # Safety
///
/// `buffer` (if non-null) must be writable for `buffer_size` bytes.
pub unsafe extern "win64" fn win64_xpackage_get_current_process_package_identifier(
    buffer_size: usize,
    buffer: *mut u8,
) -> i32 {
    if buffer.is_null() {
        return E_INVALIDARG;
    }
    if buffer_size < SYNTHETIC_PACKAGE_IDENTIFIER.len() {
        return E_INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` is non-null and has space for `SYNTHETIC_PACKAGE_IDENTIFIER.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
            buffer,
            SYNTHETIC_PACKAGE_IDENTIFIER.len(),
        );
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageIsPackagedProcess() -> bool`.
pub extern "win64" fn win64_xpackage_is_packaged_process() -> bool {
    true
}
}

nyxia_guest_fn! {
/// `XPackageCreateInstallationMonitor(package_id, selector_count, selectors, min_update_interval_ms, queue, installation_monitor_out) -> HRESULT`.
///
/// # Safety
///
/// `installation_monitor_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xpackage_create_installation_monitor(
    _package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    _min_update_interval_ms: u32,
    _queue: XTaskQueueHandle,
    installation_monitor_out: *mut XPackageInstallationMonitorHandle,
) -> i32 {
    if installation_monitor_out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `installation_monitor_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(installation_monitor_out, std::ptr::null_mut());
    }
    let hr = validate_selectors(selector_count, selectors);
    if hr != S_OK {
        return hr;
    }
    let handle = alloc_monitor_handle();
    // SAFETY: `installation_monitor_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(installation_monitor_out, handle);
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XPackageCreateInstallationMonitor(selector_count={selector_count}) -> S_OK (handle={:#x})",
            handle as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageCloseInstallationMonitorHandle(monitor)`.
pub extern "win64" fn win64_xpackage_close_installation_monitor_handle(
    monitor: XPackageInstallationMonitorHandle,
) {
    let id = monitor as usize;
    if id == 0 {
        return;
    }
    INSTALLATION_MONITORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id);
    PROGRESS_TOKENS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|_, owner| *owner != id);
}
}

nyxia_guest_fn! {
/// `XPackageGetInstallationProgress(monitor, progress)`.
///
/// # Safety
///
/// `progress` (if non-null) must be a valid writable pointer to [`XPackageInstallationProgress`].
pub unsafe extern "win64" fn win64_xpackage_get_installation_progress(
    monitor: XPackageInstallationMonitorHandle,
    progress: *mut XPackageInstallationProgress,
) {
    if progress.is_null() {
        return;
    }
    let value = if is_valid_monitor(monitor) {
        XPackageInstallationProgress {
            total_bytes: 1,
            installed_bytes: 1,
            launch_bytes: 1,
            launchable: true,
            completed: true,
        }
    } else {
        XPackageInstallationProgress::default()
    };
    // SAFETY: `progress` is non-null and writable; unaligned write guards packed buffers.
    unsafe {
        std::ptr::write_unaligned(progress, value);
    }
}
}

nyxia_guest_fn! {
/// `XPackageUpdateInstallationMonitor(monitor) -> bool`.
pub extern "win64" fn win64_xpackage_update_installation_monitor(
    monitor: XPackageInstallationMonitorHandle,
) -> bool {
    is_valid_monitor(monitor)
}
}

nyxia_guest_fn! {
/// `XPackageRegisterInstallationProgressChanged(monitor, context, callback, token_out) -> HRESULT`.
///
/// # Safety
///
/// `token_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xpackage_register_installation_progress_changed(
    monitor: XPackageInstallationMonitorHandle,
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
    if !is_valid_monitor(monitor) {
        return E_HANDLE;
    }
    if callback.is_null() {
        return E_INVALIDARG;
    }
    let monitor_id = monitor as usize;
    let token = {
        let mut guard = PROGRESS_TOKENS.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let candidate = NEXT_PROGRESS_TOKEN.fetch_add(1, Ordering::Relaxed);
            if candidate != 0 && !guard.contains_key(&candidate) {
                guard.insert(candidate, monitor_id);
                break candidate;
            }
        }
    };
    // SAFETY: `token_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token_out, token);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageUnregisterInstallationProgressChanged(monitor, token, wait) -> bool`.
pub extern "win64" fn win64_xpackage_unregister_installation_progress_changed(
    monitor: XPackageInstallationMonitorHandle,
    token: u64,
    _wait: bool,
) -> bool {
    let monitor_id = monitor as usize;
    if monitor_id == 0 || token == 0 {
        return false;
    }
    let mut guard = PROGRESS_TOKENS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.get(&token).copied() == Some(monitor_id) {
        guard.remove(&token);
        true
    } else {
        false
    }
}
}

nyxia_guest_fn! {
/// `XPackageFindChunkAvailability(package_id, selector_count, selectors, availability_out) -> HRESULT`.
///
/// # Safety
///
/// `availability_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xpackage_find_chunk_availability(
    _package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    availability_out: *mut u32,
) -> i32 {
    if availability_out.is_null() {
        return E_POINTER;
    }
    let hr = validate_selectors(selector_count, selectors);
    if hr != S_OK {
        return hr;
    }
    // SAFETY: `availability_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(availability_out, XPackageChunkAvailability::Ready as u32);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageChangeChunkInstallOrder(package_id, selector_count, selectors) -> HRESULT`.
pub extern "win64" fn win64_xpackage_change_chunk_install_order(
    _package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
) -> i32 {
    validate_selectors(selector_count, selectors)
}
}

nyxia_guest_fn! {
/// `XPackageInstallChunksAsync(package_id, selector_count, selectors, min_update_interval_ms, suppress_user_confirmation, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid, writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xpackage_install_chunks_async(
    _package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    _min_update_interval_ms: u32,
    _suppress_user_confirmation: bool,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    let hr = validate_selectors(selector_count, selectors);
    if hr != S_OK {
        return hr;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    let monitor = alloc_monitor_handle();
    let raw = monitor as usize as u64;
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, raw.to_le_bytes().to_vec());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XPackageInstallChunksAsync(selector_count={selector_count}) -> S_OK (monitor={raw:#x})"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageInstallChunksResult(async_block, monitor_out) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `monitor_out` must be valid pointers.
pub unsafe extern "win64" fn win64_xpackage_install_chunks_result(
    async_block: *mut XAsyncBlock,
    monitor_out: *mut XPackageInstallationMonitorHandle,
) -> i32 {
    // SAFETY: `read_async_handle_result` validates both pointers.
    unsafe { read_async_handle_result(async_block, monitor_out) }
}
}

nyxia_guest_fn! {
/// `XPackageEstimateDownloadSize(package_id, selector_count, selectors, download_size_out, should_present_user_confirmation_out) -> HRESULT`.
///
/// # Safety
///
/// `download_size_out` must be a valid writable pointer;
/// `should_present_user_confirmation_out` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xpackage_estimate_download_size(
    _package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    download_size_out: *mut u64,
    should_present_user_confirmation_out: *mut bool,
) -> i32 {
    if download_size_out.is_null() {
        return E_POINTER;
    }
    let hr = validate_selectors(selector_count, selectors);
    if hr != S_OK {
        return hr;
    }
    // SAFETY: `download_size_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(download_size_out, 0u64);
        if !should_present_user_confirmation_out.is_null() {
            std::ptr::write_unaligned(should_present_user_confirmation_out, false);
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageUninstallChunks(package_id, selector_count, selectors) -> HRESULT`.
pub extern "win64" fn win64_xpackage_uninstall_chunks(
    _package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
) -> i32 {
    validate_selectors(selector_count, selectors)
}
}

nyxia_guest_fn! {
/// `XPackageGetMountPathSize(mount, path_size_out) -> HRESULT`.
///
/// # Safety
///
/// `path_size_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xpackage_get_mount_path_size(
    mount: XPackageMountHandle,
    path_size_out: *mut usize,
) -> i32 {
    if path_size_out.is_null() {
        return E_POINTER;
    }
    if !is_valid_mount(mount) {
        return E_HANDLE;
    }
    // SAFETY: `path_size_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(path_size_out, XPACKAGE_MOUNT_PATH.len());
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageGetMountPath(mount, path_size, path) -> HRESULT`.
///
/// # Safety
///
/// `path` (if non-null) must be writable for `path_size` bytes.
pub unsafe extern "win64" fn win64_xpackage_get_mount_path(
    mount: XPackageMountHandle,
    path_size: usize,
    path: *mut u8,
) -> i32 {
    if !is_valid_mount(mount) {
        return E_HANDLE;
    }
    if path.is_null() {
        return E_INVALIDARG;
    }
    if path_size < XPACKAGE_MOUNT_PATH.len() {
        return E_INSUFFICIENT_BUFFER;
    }
    // SAFETY: `path` is non-null and has space for `XPACKAGE_MOUNT_PATH.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(XPACKAGE_MOUNT_PATH.as_ptr(), path, XPACKAGE_MOUNT_PATH.len());
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageCloseMountHandle(mount)`.
pub extern "win64" fn win64_xpackage_close_mount_handle(mount: XPackageMountHandle) {
    let id = mount as usize;
    if id == 0 {
        return;
    }
    MOUNT_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id);
}
}

nyxia_guest_fn! {
/// `XPackageUnregisterPackageInstalled(token, wait) -> bool`.
pub extern "win64" fn win64_xpackage_unregister_package_installed(token: u64, _wait: bool) -> bool {
    remove_provider_token(&PACKAGE_INSTALLED_TOKENS, token)
}
}

nyxia_guest_fn! {
/// `XPackageMountWithUiAsync(package_id, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid, writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xpackage_mount_with_ui_async(
    _package_id: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    let mount = alloc_mount_handle();
    let raw = mount as usize as u64;
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, raw.to_le_bytes().to_vec());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XPackageMountWithUiAsync() -> S_OK (mount={raw:#x})"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPackageMountWithUiResult(async_block, mount_out) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `mount_out` must be valid pointers.
pub unsafe extern "win64" fn win64_xpackage_mount_with_ui_result(
    async_block: *mut XAsyncBlock,
    mount_out: *mut XPackageMountHandle,
) -> i32 {
    // SAFETY: `read_async_handle_result` validates both pointers.
    unsafe { read_async_handle_result(async_block, mount_out) }
}
}

nyxia_guest_fn! {
/// `XPackageEnumeratePackages(kind, scope, context, callback) -> HRESULT`.
///
/// # Safety
///
/// If `callback` is `Some`, it must be a valid callable `XPackageEnumerationCallback`.
pub unsafe extern "win64" fn win64_xpackage_enumerate_packages(
    kind: u32,
    _scope: u32,
    context: *mut c_void,
    callback: Option<XPackageEnumerationCallback>,
) -> i32 {
    let Some(cb) = callback else {
        return E_INVALIDARG;
    };
    if kind == XPackageKind::Game as u32 && crate::error::may_invoke_guest_callback(cb as usize) {
        let details = XPackageDetailsEx {
            base: XPackageDetails {
                package_identifier: SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                version: XVersion {
                    major: 1,
                    minor: 0,
                    build: 0,
                    revision: 0,
                },
                kind: XPackageKind::Game as u32,
                display_name: OFFLINE_DISPLAY_NAME.as_ptr(),
                description: OFFLINE_DESCRIPTION.as_ptr(),
                publisher: OFFLINE_PUBLISHER.as_ptr(),
                store_id: OFFLINE_STORE_ID.as_ptr(),
            },
            installing: false,
            index: 0,
            count: 1,
            age_restricted: false,
            title_id: OFFLINE_TITLE_ID.as_ptr(),
        };
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        // SAFETY: `cb` was verified invocable and `details` outlives the call.
        let _keep_going = unsafe { cb(context, &details.base) };
    }
    S_OK
}
}

/// Helper used by tests to allocate a synthetic package-installed registration token.
#[cfg(test)]
fn alloc_test_package_installed_token() -> u64 {
    super::common::alloc_provider_token(&NEXT_PACKAGE_INSTALLED_TOKEN, &PACKAGE_INSTALLED_TOKENS)
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_not_impl(_this: *mut c_void) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXPackageProvider::<unimpl>() -> E_NOTIMPL");
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_query_interface(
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
    // SAFETY: `this` points to a live `XPackageProviderObject`.
    let obj = unsafe { &*(this as *const XPackageProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XPACKAGE_PROVIDER, PROVIDER_XPACKAGE],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XPackageProviderObject`.
    let obj = unsafe { &*(this as *const XPackageProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XPackageProviderObject;
    // SAFETY: `obj` points to a live `XPackageProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XPackageProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_get_current_process_package_identifier(
    this: *mut c_void,
    buffer_size: usize,
    buffer: *mut u8,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_get_current_process_package_identifier(buffer_size, buffer) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_is_packaged_process(this: *mut c_void) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xpackage_is_packaged_process()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_create_installation_monitor(
    this: *mut c_void,
    package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    min_update_interval_ms: u32,
    queue: XTaskQueueHandle,
    installation_monitor_out: *mut XPackageInstallationMonitorHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe {
        win64_xpackage_create_installation_monitor(
            package_id,
            selector_count,
            selectors,
            min_update_interval_ms,
            queue,
            installation_monitor_out,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_close_installation_monitor_handle(
    this: *mut c_void,
    monitor: XPackageInstallationMonitorHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xpackage_close_installation_monitor_handle(monitor);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_get_installation_progress(
    this: *mut c_void,
    monitor: XPackageInstallationMonitorHandle,
    progress: *mut XPackageInstallationProgress,
) {
    if this.is_null() {
        return;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_get_installation_progress(monitor, progress) };
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_update_installation_monitor(
    this: *mut c_void,
    monitor: XPackageInstallationMonitorHandle,
) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xpackage_update_installation_monitor(monitor)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_register_installation_progress_changed(
    this: *mut c_void,
    monitor: XPackageInstallationMonitorHandle,
    context: *mut c_void,
    callback: *const c_void,
    token_out: *mut u64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe {
        win64_xpackage_register_installation_progress_changed(monitor, context, callback, token_out)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_unregister_installation_progress_changed(
    this: *mut c_void,
    monitor: XPackageInstallationMonitorHandle,
    token: u64,
    wait: bool,
) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xpackage_unregister_installation_progress_changed(monitor, token, wait)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_find_chunk_availability(
    this: *mut c_void,
    package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    availability_out: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe {
        win64_xpackage_find_chunk_availability(
            package_id,
            selector_count,
            selectors,
            availability_out,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_change_chunk_install_order(
    this: *mut c_void,
    package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xpackage_change_chunk_install_order(package_id, selector_count, selectors)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_install_chunks_async(
    this: *mut c_void,
    package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    min_update_interval_ms: u32,
    suppress_user_confirmation: bool,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe {
        win64_xpackage_install_chunks_async(
            package_id,
            selector_count,
            selectors,
            min_update_interval_ms,
            suppress_user_confirmation,
            async_block,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_install_chunks_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    monitor_out: *mut XPackageInstallationMonitorHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_install_chunks_result(async_block, monitor_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_estimate_download_size(
    this: *mut c_void,
    package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
    download_size_out: *mut u64,
    should_present_user_confirmation_out: *mut bool,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe {
        win64_xpackage_estimate_download_size(
            package_id,
            selector_count,
            selectors,
            download_size_out,
            should_present_user_confirmation_out,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_uninstall_chunks(
    this: *mut c_void,
    package_id: *const u8,
    selector_count: u32,
    selectors: *const XPackageChunkSelector,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xpackage_uninstall_chunks(package_id, selector_count, selectors)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_get_mount_path_size(
    this: *mut c_void,
    mount: XPackageMountHandle,
    path_size_out: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_get_mount_path_size(mount, path_size_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_get_mount_path(
    this: *mut c_void,
    mount: XPackageMountHandle,
    path_size: usize,
    path: *mut u8,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_get_mount_path(mount, path_size, path) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_close_mount_handle(
    this: *mut c_void,
    mount: XPackageMountHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xpackage_close_mount_handle(mount);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_unregister_package_installed(
    this: *mut c_void,
    token_or_handle: u64,
    wait: bool,
) -> bool {
    if this.is_null() || token_or_handle == 0 {
        return false;
    }
    if win64_xpackage_unregister_package_installed(token_or_handle, wait) {
        return true;
    }
    // Safely support single-handle `UpdateInstallationMonitor`-style calls on slot 34
    // without removing the handle or reading `wait`.
    is_valid_monitor(token_or_handle as usize as XPackageInstallationMonitorHandle)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_mount_with_ui_async(
    this: *mut c_void,
    package_id: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_mount_with_ui_async(package_id, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_mount_with_ui_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    mount_out: *mut XPackageMountHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_mount_with_ui_result(async_block, mount_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xpackage_provider_enumerate_packages(
    this: *mut c_void,
    kind: u32,
    scope: u32,
    context: *mut c_void,
    callback: Option<XPackageEnumerationCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to flat export.
    unsafe { win64_xpackage_enumerate_packages(kind, scope, context, callback) }
}
}

pub(super) fn xpackage_provider_vtbl() -> &'static IXPackageProviderVtbl {
    static VTBL: OnceLock<IXPackageProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXPackageProviderVtbl {
            query_interface: xpackage_provider_query_interface,
            add_ref: xpackage_provider_add_ref,
            release: xpackage_provider_release,
            get_current_process_package_identifier:
                xpackage_provider_get_current_process_package_identifier,
            is_packaged_process: xpackage_provider_is_packaged_process,
            create_installation_monitor: xpackage_provider_create_installation_monitor,
            close_installation_monitor_handle: xpackage_provider_close_installation_monitor_handle,
            get_installation_progress: xpackage_provider_get_installation_progress,
            update_installation_monitor: xpackage_provider_update_installation_monitor,
            register_installation_progress_changed:
                xpackage_provider_register_installation_progress_changed,
            unregister_installation_progress_changed:
                xpackage_provider_unregister_installation_progress_changed,
            reserved_11: xpackage_provider_not_impl,
            find_chunk_availability: xpackage_provider_find_chunk_availability,
            reserved_13: xpackage_provider_not_impl,
            change_chunk_install_order: xpackage_provider_change_chunk_install_order,
            reserved_15: xpackage_provider_not_impl,
            install_chunks_async: xpackage_provider_install_chunks_async,
            install_chunks_result: xpackage_provider_install_chunks_result,
            estimate_download_size: xpackage_provider_estimate_download_size,
            uninstall_chunks: xpackage_provider_uninstall_chunks,
            reserved_20: xpackage_provider_not_impl,
            reserved_21: xpackage_provider_not_impl,
            reserved_22: xpackage_provider_not_impl,
            reserved_23: xpackage_provider_not_impl,
            get_mount_path_size: xpackage_provider_get_mount_path_size,
            get_mount_path: xpackage_provider_get_mount_path,
            close_mount_handle: xpackage_provider_close_mount_handle,
            reserved_27: xpackage_provider_not_impl,
            reserved_28: xpackage_provider_not_impl,
            reserved_29: xpackage_provider_not_impl,
            reserved_30: xpackage_provider_not_impl,
            reserved_31: xpackage_provider_not_impl,
            reserved_32: xpackage_provider_not_impl,
            reserved_33: xpackage_provider_not_impl,
            unregister_package_installed: xpackage_provider_unregister_package_installed,
            reserved_35: xpackage_provider_not_impl,
            reserved_36: xpackage_provider_not_impl,
            mount_with_ui_async: xpackage_provider_mount_with_ui_async,
            mount_with_ui_result: xpackage_provider_mount_with_ui_result,
            enumerate_packages: xpackage_provider_enumerate_packages,
        };
        // SAFETY: `IXPackageProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;
    use std::mem::{offset_of, size_of};

    use super::*;
    use crate::dstorage::IID_IUNKNOWN;
    use crate::exports::ExportRegistry;
    use crate::gdk::{
        E_NOINTERFACE, XPACKAGE_IDENTIFIER_MAX_LENGTH, XPackageEnumerationScope,
        register_gdk_exports, win64_query_api_impl,
    };
    use crate::pe::ImportSymbol;

    #[repr(C)]
    struct ComObject<V> {
        lp_vtbl: *const V,
    }

    fn unknown_guid() -> [u8; 16] {
        [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
            0xFF, 0x00,
        ]
    }

    struct EnumCollect {
        entries: Vec<(
            String,
            XVersion,
            u32,
            String,
            String,
            String,
            bool,
            u32,
            u32,
        )>,
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn enum_collect_cb(
        context: *mut c_void,
        details: *const XPackageDetails,
    ) -> bool {
        let state = unsafe { &mut *(context as *mut EnumCollect) };
        let ex = unsafe { &*(details as *const XPackageDetailsEx) };
        let id = unsafe { CStr::from_ptr(ex.base.package_identifier as *const _) }
            .to_string_lossy()
            .into_owned();
        let display = unsafe { CStr::from_ptr(ex.base.display_name as *const _) }
            .to_string_lossy()
            .into_owned();
        let publisher = unsafe { CStr::from_ptr(ex.base.publisher as *const _) }
            .to_string_lossy()
            .into_owned();
        let title_id = unsafe { CStr::from_ptr(ex.title_id as *const _) }
            .to_string_lossy()
            .into_owned();
        state.entries.push((
            id,
            ex.base.version,
            ex.base.kind,
            display,
            publisher,
            title_id,
            ex.installing,
            ex.index,
            ex.count,
        ));
        true
    }
    }

    #[test]
    fn xpackage_struct_layouts_and_constants_match_gdk() {
        assert_eq!(
            crate::gdk::common::format_mixed_endian_guid(&PROVIDER_XPACKAGE),
            "{AF406016-E850-4AA8-A88D-2F3DCB9DAC7E}"
        );
        assert_eq!(
            crate::gdk::common::format_mixed_endian_guid(&IID_XPACKAGE_PROVIDER),
            "{0B9D556E-AB70-43F4-BAA0-9999AC4CB040}"
        );

        assert_eq!(XPACKAGE_IDENTIFIER_MAX_LENGTH, 33);
        assert_eq!(SYNTHETIC_PACKAGE_IDENTIFIER.len(), 33);
        assert_eq!(SYNTHETIC_PACKAGE_IDENTIFIER[32], 0);
        assert_eq!(XPACKAGE_MOUNT_PATH, b"G:\\\0");

        assert_eq!(XPackageChunkAvailability::Ready as u32, 0);
        assert_eq!(XPackageChunkAvailability::Pending as u32, 1);
        assert_eq!(XPackageChunkAvailability::Installable as u32, 2);
        assert_eq!(XPackageChunkAvailability::Unavailable as u32, 3);

        assert_eq!(size_of::<XPackageInstallationProgress>(), 32);
        assert_eq!(offset_of!(XPackageInstallationProgress, total_bytes), 0x00);
        assert_eq!(
            offset_of!(XPackageInstallationProgress, installed_bytes),
            0x08
        );
        assert_eq!(offset_of!(XPackageInstallationProgress, launch_bytes), 0x10);
        assert_eq!(offset_of!(XPackageInstallationProgress, launchable), 0x18);
        assert_eq!(offset_of!(XPackageInstallationProgress, completed), 0x19);

        assert_eq!(size_of::<XPackageChunkSelector>(), 16);
        assert_eq!(offset_of!(XPackageChunkSelector, ty), 0x00);
        assert_eq!(offset_of!(XPackageChunkSelector, value), 0x08);

        assert_eq!(size_of::<XPackageDetails>(), 56);
        assert_eq!(offset_of!(XPackageDetails, package_identifier), 0x00);
        assert_eq!(offset_of!(XPackageDetails, version), 0x08);
        assert_eq!(offset_of!(XPackageDetails, kind), 0x10);
        assert_eq!(offset_of!(XPackageDetails, display_name), 0x18);
        assert_eq!(offset_of!(XPackageDetails, description), 0x20);
        assert_eq!(offset_of!(XPackageDetails, publisher), 0x28);
        assert_eq!(offset_of!(XPackageDetails, store_id), 0x30);

        assert_eq!(size_of::<XPackageDetailsEx>(), 80);
        assert_eq!(offset_of!(XPackageDetailsEx, base), 0x00);
        assert_eq!(offset_of!(XPackageDetailsEx, installing), 0x38);
        assert_eq!(offset_of!(XPackageDetailsEx, index), 0x3C);
        assert_eq!(offset_of!(XPackageDetailsEx, count), 0x40);
        assert_eq!(offset_of!(XPackageDetailsEx, age_restricted), 0x44);
        assert_eq!(offset_of!(XPackageDetailsEx, title_id), 0x48);
    }

    #[test]
    fn xpackage_vtbl_has_40_slots_at_exact_offsets() {
        assert_eq!(size_of::<IXPackageProviderVtbl>(), 40 * size_of::<usize>());
        assert_eq!(offset_of!(IXPackageProviderVtbl, query_interface), 0x00);
        assert_eq!(offset_of!(IXPackageProviderVtbl, add_ref), 0x08);
        assert_eq!(offset_of!(IXPackageProviderVtbl, release), 0x10);
        assert_eq!(
            offset_of!(
                IXPackageProviderVtbl,
                get_current_process_package_identifier
            ),
            0x18
        );
        assert_eq!(offset_of!(IXPackageProviderVtbl, is_packaged_process), 0x20);
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, create_installation_monitor),
            0x28
        );
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, close_installation_monitor_handle),
            0x30
        );
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, get_installation_progress),
            0x38
        );
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, update_installation_monitor),
            0x40
        );
        assert_eq!(
            offset_of!(
                IXPackageProviderVtbl,
                register_installation_progress_changed
            ),
            0x48
        );
        assert_eq!(
            offset_of!(
                IXPackageProviderVtbl,
                unregister_installation_progress_changed
            ),
            0x50
        );
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_11), 0x58);
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, find_chunk_availability),
            0x60
        );
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_13), 0x68);
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, change_chunk_install_order),
            0x70
        );
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_15), 0x78);
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, install_chunks_async),
            0x80
        );
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, install_chunks_result),
            0x88
        );
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, estimate_download_size),
            0x90
        );
        assert_eq!(offset_of!(IXPackageProviderVtbl, uninstall_chunks), 0x98);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_20), 0xA0);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_21), 0xA8);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_22), 0xB0);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_23), 0xB8);
        assert_eq!(offset_of!(IXPackageProviderVtbl, get_mount_path_size), 0xC0);
        assert_eq!(offset_of!(IXPackageProviderVtbl, get_mount_path), 0xC8);
        assert_eq!(offset_of!(IXPackageProviderVtbl, close_mount_handle), 0xD0);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_27), 0xD8);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_28), 0xE0);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_29), 0xE8);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_30), 0xF0);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_31), 0xF8);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_32), 0x100);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_33), 0x108);
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, unregister_package_installed),
            0x110
        );
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_35), 0x118);
        assert_eq!(offset_of!(IXPackageProviderVtbl, reserved_36), 0x120);
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, mount_with_ui_async),
            0x128
        );
        assert_eq!(
            offset_of!(IXPackageProviderVtbl, mount_with_ui_result),
            0x130
        );
        assert_eq!(offset_of!(IXPackageProviderVtbl, enumerate_packages), 0x138);
    }

    #[test]
    fn xpackage_exports_are_registered() {
        let mut reg = ExportRegistry::new();
        register_gdk_exports(&mut reg);

        let names = [
            "XPackageGetCurrentProcessPackageIdentifier",
            "XPackageIsPackagedProcess",
            "XPackageCreateInstallationMonitor",
            "XPackageCloseInstallationMonitorHandle",
            "XPackageGetInstallationProgress",
            "XPackageUpdateInstallationMonitor",
            "XPackageRegisterInstallationProgressChanged",
            "XPackageUnregisterInstallationProgressChanged",
            "XPackageFindChunkAvailability",
            "XPackageChangeChunkInstallOrder",
            "XPackageInstallChunksAsync",
            "XPackageInstallChunksResult",
            "XPackageEstimateDownloadSize",
            "XPackageUninstallChunks",
            "XPackageGetMountPathSize",
            "XPackageGetMountPath",
            "XPackageCloseMountHandle",
            "XPackageUnregisterPackageInstalled",
            "XPackageMountWithUiAsync",
            "XPackageMountWithUiResult",
            "XPackageEnumeratePackages",
        ];
        for name in names {
            let sym = ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            };
            assert!(
                reg.resolve("xgameruntime", &sym).is_some(),
                "missing xgameruntime export {name}"
            );
            assert!(
                reg.resolve("xgameplatform", &sym).is_some(),
                "missing xgameplatform alias export {name}"
            );
        }
    }

    #[test]
    fn xpackage_com_provider_qi_refcount_and_reserved_slots() {
        for iid in [IID_XPACKAGE_PROVIDER, PROVIDER_XPACKAGE, IID_IUNKNOWN] {
            let mut obj: *mut c_void = std::ptr::null_mut();
            let hr = unsafe { win64_query_api_impl(&PROVIDER_XPACKAGE, &iid, &mut obj) };
            assert_eq!(hr, S_OK);
            assert!(!obj.is_null());

            let vtbl = unsafe { &*(*(obj as *const ComObject<IXPackageProviderVtbl>)).lp_vtbl };
            let qi = vtbl.query_interface;
            let add_ref = vtbl.add_ref;
            let release = vtbl.release;

            let bogus = unknown_guid();
            let mut out = 0xDEADusize as *mut c_void;
            assert_eq!(unsafe { qi(obj, bogus.as_ptr(), &mut out) }, E_NOINTERFACE);
            assert!(out.is_null());

            let mut self_out: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { qi(obj, IID_XPACKAGE_PROVIDER.as_ptr(), &mut self_out) },
                S_OK
            );
            assert_eq!(self_out, obj);
            assert_eq!(unsafe { add_ref(obj) }, 3);

            // Reserved slots return E_NOTIMPL cleanly.
            for slot in [
                vtbl.reserved_11,
                vtbl.reserved_13,
                vtbl.reserved_15,
                vtbl.reserved_20,
                vtbl.reserved_21,
                vtbl.reserved_22,
                vtbl.reserved_23,
                vtbl.reserved_27,
                vtbl.reserved_28,
                vtbl.reserved_29,
                vtbl.reserved_30,
                vtbl.reserved_31,
                vtbl.reserved_32,
                vtbl.reserved_33,
                vtbl.reserved_35,
                vtbl.reserved_36,
            ] {
                assert_eq!(unsafe { slot(obj) }, E_NOTIMPL);
            }

            assert_eq!(unsafe { release(self_out) }, 2);
            assert_eq!(unsafe { release(obj) }, 1);
            assert_eq!(unsafe { release(obj) }, 0);
        }
    }

    #[test]
    fn xpackage_identity_monitors_chunks_mounts_and_enumeration() {
        let mut obj: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_query_api_impl(&PROVIDER_XPACKAGE, &IID_XPACKAGE_PROVIDER, &mut obj) },
            S_OK
        );
        let vtbl = unsafe { &*(*(obj as *const ComObject<IXPackageProviderVtbl>)).lp_vtbl };

        // Slot 3 & 4: package ID & packaged flag.
        assert!(unsafe { (vtbl.is_packaged_process)(obj) });
        assert_eq!(
            unsafe {
                (vtbl.get_current_process_package_identifier)(
                    obj,
                    XPACKAGE_IDENTIFIER_MAX_LENGTH,
                    std::ptr::null_mut(),
                )
            },
            E_INVALIDARG
        );
        let mut short_id = [0xAAu8; 32];
        assert_eq!(
            unsafe {
                (vtbl.get_current_process_package_identifier)(
                    obj,
                    short_id.len(),
                    short_id.as_mut_ptr(),
                )
            },
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(short_id, [0xAA; 32]);
        let mut id_buf = [0u8; XPACKAGE_IDENTIFIER_MAX_LENGTH];
        assert_eq!(
            unsafe {
                (vtbl.get_current_process_package_identifier)(
                    obj,
                    id_buf.len(),
                    id_buf.as_mut_ptr(),
                )
            },
            S_OK
        );
        assert_eq!(&id_buf, SYNTHETIC_PACKAGE_IDENTIFIER);

        // Slots 5..=10: monitor lifecycle + progress + notifications.
        let mut monitor: XPackageInstallationMonitorHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_installation_monitor)(
                    obj,
                    std::ptr::null(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    &mut monitor,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                (vtbl.create_installation_monitor)(
                    obj,
                    SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                    0,
                    std::ptr::null(),
                    100,
                    std::ptr::null_mut(),
                    &mut monitor,
                )
            },
            S_OK
        );
        assert!(!monitor.is_null());
        assert!(unsafe { (vtbl.update_installation_monitor)(obj, monitor) });

        let mut progress = XPackageInstallationProgress::default();
        unsafe { (vtbl.get_installation_progress)(obj, monitor, &mut progress) };
        assert_eq!(
            progress,
            XPackageInstallationProgress {
                total_bytes: 1,
                installed_bytes: 1,
                launch_bytes: 1,
                launchable: true,
                completed: true,
            }
        );

        let dummy_cb = enum_collect_cb as *const () as *const c_void;
        let mut token = 0u64;
        assert_eq!(
            unsafe {
                (vtbl.register_installation_progress_changed)(
                    obj,
                    monitor,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut token,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                (vtbl.register_installation_progress_changed)(
                    obj,
                    monitor,
                    std::ptr::null_mut(),
                    dummy_cb,
                    &mut token,
                )
            },
            S_OK
        );
        assert_ne!(token, 0);

        // Slot 34 safely recognizes a live monitor handle without removing it.
        assert!(unsafe {
            (vtbl.unregister_package_installed)(obj, monitor as usize as u64, false)
        });
        assert!(unsafe { (vtbl.update_installation_monitor)(obj, monitor) });
        // Slot 34 removes a registered package-installed token.
        let pkg_token = alloc_test_package_installed_token();
        assert!(unsafe { (vtbl.unregister_package_installed)(obj, pkg_token, false) });
        assert!(!unsafe { (vtbl.unregister_package_installed)(obj, pkg_token, false) });
        assert!(!unsafe { (vtbl.unregister_package_installed)(obj, 0, false) });

        assert!(unsafe {
            (vtbl.unregister_installation_progress_changed)(obj, monitor, token, false)
        });
        assert!(!unsafe {
            (vtbl.unregister_installation_progress_changed)(obj, monitor, token, false)
        });
        unsafe { (vtbl.close_installation_monitor_handle)(obj, std::ptr::null_mut()) };
        unsafe { (vtbl.close_installation_monitor_handle)(obj, monitor) };
        assert!(!unsafe { (vtbl.update_installation_monitor)(obj, monitor) });

        // Slots 12, 14, 16..=19: chunks.
        let mut availability = 99u32;
        assert_eq!(
            unsafe {
                (vtbl.find_chunk_availability)(
                    obj,
                    SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                    0,
                    std::ptr::null(),
                    &mut availability,
                )
            },
            S_OK
        );
        assert_eq!(availability, XPackageChunkAvailability::Ready as u32);
        assert_eq!(
            unsafe {
                (vtbl.change_chunk_install_order)(
                    obj,
                    SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                    0,
                    std::ptr::null(),
                )
            },
            S_OK
        );

        let mut dl_size = 99u64;
        let mut confirm = true;
        assert_eq!(
            unsafe {
                (vtbl.estimate_download_size)(
                    obj,
                    SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                    0,
                    std::ptr::null(),
                    &mut dl_size,
                    &mut confirm,
                )
            },
            S_OK
        );
        assert_eq!(dl_size, 0);
        assert!(!confirm);
        assert_eq!(
            unsafe {
                (vtbl.uninstall_chunks)(
                    obj,
                    SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                    0,
                    std::ptr::null(),
                )
            },
            S_OK
        );

        let mut install_block = XAsyncBlock::default();
        let mut installed_monitor: XPackageInstallationMonitorHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.install_chunks_async)(
                    obj,
                    SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                    0,
                    std::ptr::null(),
                    50,
                    true,
                    &mut install_block,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                (vtbl.install_chunks_result)(obj, &mut install_block, &mut installed_monitor)
            },
            S_OK
        );
        assert!(!installed_monitor.is_null());
        assert!(unsafe { (vtbl.update_installation_monitor)(obj, installed_monitor) });
        unsafe { (vtbl.close_installation_monitor_handle)(obj, installed_monitor) };

        // Slots 37, 38, 24, 25, 26: mount lifecycle.
        let mut mount_block = XAsyncBlock::default();
        let mut mount: XPackageMountHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.mount_with_ui_async)(
                    obj,
                    SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                    &mut mount_block,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe { (vtbl.mount_with_ui_result)(obj, &mut mount_block, &mut mount) },
            S_OK
        );
        assert!(!mount.is_null());

        let mut path_size = 0usize;
        assert_eq!(
            unsafe { (vtbl.get_mount_path_size)(obj, mount, &mut path_size) },
            S_OK
        );
        assert_eq!(path_size, 4);

        let mut short_path = [0xBBu8; 3];
        assert_eq!(
            unsafe { (vtbl.get_mount_path)(obj, mount, short_path.len(), short_path.as_mut_ptr()) },
            E_INSUFFICIENT_BUFFER
        );
        let mut path_buf = [0u8; 8];
        assert_eq!(
            unsafe { (vtbl.get_mount_path)(obj, mount, path_buf.len(), path_buf.as_mut_ptr()) },
            S_OK
        );
        assert_eq!(&path_buf[..4], b"G:\\\0");

        unsafe { (vtbl.close_mount_handle)(obj, mount) };
        assert_eq!(
            unsafe { (vtbl.get_mount_path_size)(obj, mount, &mut path_size) },
            E_HANDLE
        );
        assert_eq!(
            unsafe { (vtbl.get_mount_path)(obj, mount, path_buf.len(), path_buf.as_mut_ptr()) },
            E_HANDLE
        );

        // Slot 39: enumerate packages.
        let mut collected = EnumCollect {
            entries: Vec::new(),
        };
        assert_eq!(
            unsafe {
                (vtbl.enumerate_packages)(
                    obj,
                    XPackageKind::Game as u32,
                    XPackageEnumerationScope::ThisAndRelated as u32,
                    (&mut collected as *mut EnumCollect).cast(),
                    Some(enum_collect_cb),
                )
            },
            S_OK
        );
        assert_eq!(collected.entries.len(), 1);
        assert_eq!(collected.entries[0].0, "NYXIA000-0000-0000-0000-00000001");
        assert_eq!(collected.entries[0].2, XPackageKind::Game as u32);
        assert_eq!(collected.entries[0].5, "4E595831");
        assert!(!collected.entries[0].6);
        assert_eq!(collected.entries[0].7, 0);
        assert_eq!(collected.entries[0].8, 1);

        // Content enumeration returns empty list with S_OK.
        collected.entries.clear();
        assert_eq!(
            unsafe {
                (vtbl.enumerate_packages)(
                    obj,
                    XPackageKind::Content as u32,
                    XPackageEnumerationScope::ThisAndRelated as u32,
                    (&mut collected as *mut EnumCollect).cast(),
                    Some(enum_collect_cb),
                )
            },
            S_OK
        );
        assert!(collected.entries.is_empty());

        // Null callback rejected.
        assert_eq!(
            unsafe {
                (vtbl.enumerate_packages)(
                    obj,
                    XPackageKind::Game as u32,
                    XPackageEnumerationScope::ThisOnly as u32,
                    std::ptr::null_mut(),
                    None,
                )
            },
            E_INVALIDARG
        );

        assert_eq!(unsafe { (vtbl.release)(obj) }, 0);
    }
}
