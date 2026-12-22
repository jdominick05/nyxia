use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;

use super::async_ops::{
    XAsyncBlock, complete_async_block, init_async_block, win64_xasync_get_status,
};
use super::common::{
    E_FAIL, E_INVALIDARG, E_POINTER, IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER,
    PROVIDER_XPERSISTENT_LOCAL_STORAGE, S_OK, com_add_ref_count, com_query_interface_multi,
    com_release_obj, write_utf8_z_field,
};

/// Virtual root path reported for persistent local storage (`"p:\\\0"`, 4 bytes).
pub const PERSISTENT_LOCAL_STORAGE_PATH: &[u8] = b"p:\\\0";

/// Deterministic capacity reported by `XPersistentLocalStorageGetSpaceInfo` (1 GiB).
pub const PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES: u64 = 1024 * 1024 * 1024;

/// Clean-room `XPersistentLocalStorageSpaceInfo` matching the public Win64 GDK ABI layout (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XPersistentLocalStorageSpaceInfo {
    /// Available free space currently usable by the title (bytes).
    pub available_free_bytes: u64,
    /// Total free space remaining on the underlying volume (bytes).
    pub total_free_bytes: u64,
    /// Storage currently used by the title's persistent local storage (bytes).
    pub used_bytes: u64,
    /// Total storage capacity provisioned for persistent local storage (bytes).
    pub total_bytes: u64,
}

/// COM vtable for the `XPersistentLocalStorage` `QueryApiImpl` provider (8 slots).
#[repr(C)]
pub struct IXPersistentLocalStorageProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetPathSize` (slot 3, `+0x18`).
    pub get_path_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, path_size: *mut usize) -> i32
    ),
    /// `GetPath` (slot 4, `+0x20`).
    pub get_path: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            path_size: usize,
            path: *mut u8,
            path_used: *mut usize,
        ) -> i32
    ),
    /// `GetSpaceInfo` (slot 5, `+0x28`).
    pub get_space_info: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            space_info: *mut XPersistentLocalStorageSpaceInfo,
        ) -> i32
    ),
    /// `PromptUserForSpaceAsync` (slot 6, `+0x30`).
    pub prompt_user_for_space_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            requested_bytes: u64,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `PromptUserForSpaceResult` (slot 7, `+0x38`).
    pub prompt_user_for_space_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
}

#[repr(C)]
pub(super) struct XPersistentLocalStorageProviderObject {
    pub(super) lp_vtbl: *const IXPersistentLocalStorageProviderVtbl,
    pub(super) refcount: AtomicU32,
}

nyxia_guest_fn! {
/// `XPersistentLocalStorageGetPathSize(path_size) -> HRESULT`.
///
/// # Safety
///
/// `path_size` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xpersistent_local_storage_get_path_size(
    path_size: *mut usize,
) -> i32 {
    if path_size.is_null() {
        return E_POINTER;
    }
    // SAFETY: `path_size` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(path_size, PERSISTENT_LOCAL_STORAGE_PATH.len());
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPersistentLocalStorageGetPath(path_size, path, path_used) -> HRESULT`.
///
/// # Safety
///
/// `path` (if non-null) must be writable for `path_size` bytes, and `path_used`
/// (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xpersistent_local_storage_get_path(
    path_size: usize,
    path: *mut u8,
    path_used: *mut usize,
) -> i32 {
    // SAFETY: caller guarantees `path` and `path_used` validity per contract.
    unsafe { write_utf8_z_field(PERSISTENT_LOCAL_STORAGE_PATH, path_size, path, path_used) }
}
}

nyxia_guest_fn! {
/// `XPersistentLocalStorageGetSpaceInfo(space_info) -> HRESULT`.
///
/// # Safety
///
/// `space_info` must be a valid writable pointer to [`XPersistentLocalStorageSpaceInfo`].
pub unsafe extern "win64" fn win64_xpersistent_local_storage_get_space_info(
    space_info: *mut XPersistentLocalStorageSpaceInfo,
) -> i32 {
    if space_info.is_null() {
        return E_POINTER;
    }
    // SAFETY: `space_info` is non-null and writable; unaligned write guards packed buffers.
    unsafe {
        std::ptr::write_unaligned(
            space_info,
            XPersistentLocalStorageSpaceInfo {
                available_free_bytes: PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES,
                total_free_bytes: PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES,
                used_bytes: 0,
                total_bytes: PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES,
            },
        );
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPersistentLocalStoragePromptUserForSpaceAsync(requested_bytes, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid, writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xpersistent_local_storage_prompt_user_for_space_async(
    requested_bytes: u64,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, Vec::new());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XPersistentLocalStoragePromptUserForSpaceAsync(requested_bytes={requested_bytes}) -> S_OK"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XPersistentLocalStoragePromptUserForSpaceResult(async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xpersistent_local_storage_prompt_user_for_space_result(
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: delegates to `win64_xasync_get_status`.
    unsafe { win64_xasync_get_status(async_block, false) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_query_interface(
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
    // SAFETY: `this` points to a live `XPersistentLocalStorageProviderObject`.
    let obj = unsafe { &*(this as *const XPersistentLocalStorageProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[
                IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER,
                PROVIDER_XPERSISTENT_LOCAL_STORAGE,
            ],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XPersistentLocalStorageProviderObject`.
    let obj = unsafe { &*(this as *const XPersistentLocalStorageProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XPersistentLocalStorageProviderObject;
    // SAFETY: `obj` points to a live `XPersistentLocalStorageProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XPersistentLocalStorageProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_get_path_size(
    this: *mut c_void,
    path_size: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xpersistent_local_storage_get_path_size`.
    unsafe { win64_xpersistent_local_storage_get_path_size(path_size) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_get_path(
    this: *mut c_void,
    path_size: usize,
    path: *mut u8,
    path_used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xpersistent_local_storage_get_path`.
    unsafe { win64_xpersistent_local_storage_get_path(path_size, path, path_used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_get_space_info(
    this: *mut c_void,
    space_info: *mut XPersistentLocalStorageSpaceInfo,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xpersistent_local_storage_get_space_info`.
    unsafe { win64_xpersistent_local_storage_get_space_info(space_info) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_prompt_user_for_space_async(
    this: *mut c_void,
    requested_bytes: u64,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xpersistent_local_storage_prompt_user_for_space_async`.
    unsafe { win64_xpersistent_local_storage_prompt_user_for_space_async(requested_bytes, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn pls_provider_prompt_user_for_space_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xpersistent_local_storage_prompt_user_for_space_result`.
    unsafe { win64_xpersistent_local_storage_prompt_user_for_space_result(async_block) }
}
}

pub(super) fn xpersistent_local_storage_provider_vtbl()
-> &'static IXPersistentLocalStorageProviderVtbl {
    static VTBL: OnceLock<IXPersistentLocalStorageProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXPersistentLocalStorageProviderVtbl {
            query_interface: pls_provider_query_interface,
            add_ref: pls_provider_add_ref,
            release: pls_provider_release,
            get_path_size: pls_provider_get_path_size,
            get_path: pls_provider_get_path,
            get_space_info: pls_provider_get_space_info,
            prompt_user_for_space_async: pls_provider_prompt_user_for_space_async,
            prompt_user_for_space_result: pls_provider_prompt_user_for_space_result,
        };
        // SAFETY: `IXPersistentLocalStorageProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}
