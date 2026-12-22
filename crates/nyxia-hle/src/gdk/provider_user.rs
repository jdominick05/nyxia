use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, init_async_block, lookup_async_block,
    win64_xasync_get_status,
};
use super::common::{
    E_ABORT, E_FAIL, E_GAMEUSER_FAILED_TO_GET_TOKEN, E_GAMEUSER_USER_NOT_FOUND, E_HANDLE,
    E_INVALIDARG, E_NOINTERFACE, E_PENDING, E_POINTER, IID_XUSER_GAMERTAG, IID_XUSER_PROVIDER,
    PROVIDER_XUSER, S_OK, XTaskQueueHandle, XUSER_AGE_GROUP_ADULT, XUserHandle,
    alloc_provider_token, com_add_ref_count, com_release_obj, local_user_profile,
    remove_provider_token,
};
use super::user::{
    alloc_user, lookup_user_record, lookup_user_xuid, win64_xuser_add_async,
    win64_xuser_add_result, win64_xuser_close_handle, win64_xuser_duplicate_handle,
    win64_xuser_get_gamertag, win64_xuser_get_id, win64_xuser_get_state,
};
use crate::dstorage::{E_NOTIMPL, IID_IUNKNOWN};

/// COM vtable for the `XUser` `QueryApiImpl` provider (35 slots).
#[repr(C)]
pub struct IXUserProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `DuplicateHandle` (slot 3, `+0x18`).
    pub duplicate_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            out: *mut XUserHandle,
        ) -> i32
    ),
    /// `CloseHandle` (slot 4, `+0x20`).
    pub close_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle)),
    /// `Compare` (slot 5, `+0x28`).
    pub compare: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, a: XUserHandle, b: XUserHandle) -> i32
    ),
    /// `GetMaxUsers` (slot 6, `+0x30`).
    pub get_max_users: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, max_users: *mut u32) -> i32
    ),
    /// `AddAsync` (slot 7, `+0x38`).
    pub add_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            options: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `AddResult` (slot 8, `+0x40`).
    pub add_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            out: *mut XUserHandle,
        ) -> i32
    ),
    /// `GetLocalId` (slot 9, `+0x48`).
    pub get_local_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u64) -> i32
    ),
    /// `FindUserByLocalId` (slot 10, `+0x50`).
    pub find_user_by_local_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, local_id: u64, out: *mut XUserHandle) -> i32
    ),
    /// `GetId` (slot 11, `+0x58`).
    pub get_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u64) -> i32
    ),
    /// `FindUserById` (slot 12, `+0x60`).
    pub find_user_by_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, xuid: u64, out: *mut XUserHandle) -> i32
    ),
    /// `GetIsGuest` (slot 13, `+0x68`).
    pub get_is_guest: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut bool) -> i32
    ),
    /// `GetState` (slot 14, `+0x70`).
    pub get_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u32) -> i32
    ),
    /// `GetGamertag` (slot 15, `+0x78`).
    pub get_gamertag: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            component: u32,
            size: usize,
            buf: *mut u8,
            used: *mut usize,
        ) -> i32
    ),
    /// `GetGamerPictureAsync` (slot 16, `+0x80`).
    pub get_gamer_picture_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            size: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetGamerPictureResultSize` (slot 17, `+0x88`).
    pub get_gamer_picture_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buffer_size: *mut usize,
        ) -> i32
    ),
    /// `GetGamerPictureResult` (slot 18, `+0x90`).
    pub get_gamer_picture_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buffer_size: usize,
            buffer: *mut u8,
            buffer_used: *mut usize,
        ) -> i32
    ),
    /// `GetAgeGroup` (slot 19, `+0x98`).
    pub get_age_group: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, user: XUserHandle, out: *mut u32) -> i32
    ),
    /// `CheckPrivilege` (slot 20, `+0xA0`).
    pub check_privilege: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            privilege: u32,
            has_privilege: *mut bool,
            reason: *mut u32,
        ) -> i32
    ),
    /// `ResolvePrivilegeWithUiAsync` (slot 21, `+0xA8`).
    pub resolve_privilege_with_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            privilege: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ResolvePrivilegeWithUiResult` (slot 22, `+0xB0`).
    pub resolve_privilege_with_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `GetTokenAndSignatureUtf16OrUtf8Async` (slot 23, `+0xB8`).
    #[allow(clippy::too_many_arguments)]
    pub get_token_and_signature_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            method: *const u8,
            url: *const u8,
            header_count: usize,
            headers: *const c_void,
            body_size: usize,
            body: *const c_void,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetTokenAndSignatureResultSize` (slot 24, `+0xC0`).
    pub get_token_and_signature_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            out_size: *mut usize,
        ) -> i32
    ),
    /// `GetTokenAndSignatureResult` (slot 25, `+0xC8`).
    pub get_token_and_signature_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buf_size: usize,
            buf: *mut c_void,
            ptr_out: *mut *mut c_void,
            used: *mut usize,
        ) -> i32
    ),
    /// `GetTokenAndSignatureUtf16Async` (slot 26, `+0xD0`).
    pub get_token_and_signature_utf16_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            options: u32,
            method: *const u16,
            url: *const u16,
            header_count: usize,
            headers: *const c_void,
            body_size: usize,
            body: *const c_void,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetTokenAndSignatureUtf16ResultSize` (slot 27, `+0xD8`).
    pub get_token_and_signature_utf16_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            out_size: *mut usize,
        ) -> i32
    ),
    /// `GetTokenAndSignatureUtf16Result` (slot 28, `+0xE0`).
    pub get_token_and_signature_utf16_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            buf_size: usize,
            buf: *mut c_void,
            ptr_out: *mut *mut c_void,
            used: *mut usize,
        ) -> i32
    ),
    /// `ResolveIssueWithUiAsync` (slot 29, `+0xE8`).
    pub resolve_issue_with_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            url: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ResolveIssueWithUiResult` (slot 30, `+0xF0`).
    pub resolve_issue_with_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `ResolveIssueWithUiUtf16Async` (slot 31, `+0xF8`).
    pub resolve_issue_with_ui_utf16_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            url: *const u16,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ResolveIssueWithUiUtf16Result` (slot 32, `+0x100`).
    pub resolve_issue_with_ui_utf16_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `RegisterForChangeEvent` (slot 33, `+0x108`).
    pub register_for_change_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            ctx: *mut c_void,
            cb: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterForChangeEvent` (slot 34, `+0x110`).
    pub unregister_for_change_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: bool) -> bool
    ),
}

/// COM vtable for the `XUser` gamertag interface (4 slots).
#[repr(C)]
pub struct IXUserGamertagProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetGamertag` (slot 3, `+0x18`).
    pub get_gamertag: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            component: u32,
            size: usize,
            buf: *mut u8,
            used: *mut usize,
        ) -> i32
    ),
}

#[repr(C)]
pub(super) struct XUserGamertagSubObject {
    pub(super) lp_vtbl: *const IXUserGamertagProviderVtbl,
}

#[repr(C)]
pub(super) struct XUserProviderObject {
    pub(super) lp_vtbl: *const IXUserProviderVtbl,
    pub(super) gamertag_sub: XUserGamertagSubObject,
    pub(super) refcount: AtomicU32,
}

static NEXT_XUSER_CHANGE_TOKEN: AtomicU64 = AtomicU64::new(1);
static XUSER_CHANGE_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

unsafe fn xuser_gamertag_sub_owner(this: *mut c_void) -> *mut XUserProviderObject {
    // SAFETY: `this` points to the `gamertag_sub` field inside a live `Box<XUserProviderObject>`.
    unsafe {
        (this as *mut u8).sub(std::mem::offset_of!(XUserProviderObject, gamertag_sub))
            as *mut XUserProviderObject
    }
}

unsafe fn xuser_qi_dispatch(
    owner: *mut XUserProviderObject,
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
    if owner.is_null() {
        return E_INVALIDARG;
    }
    if riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
    let iid = unsafe { *(riid as *const [u8; 16]) };
    // SAFETY: `owner` points to a live `XUserProviderObject`.
    let obj = unsafe { &*owner };
    let target = if iid == IID_IUNKNOWN || iid == IID_XUSER_PROVIDER || iid == PROVIDER_XUSER {
        owner as *mut c_void
    } else if iid == IID_XUSER_GAMERTAG {
        // SAFETY: `owner` points to a live `XUserProviderObject`.
        unsafe { std::ptr::addr_of_mut!((*owner).gamertag_sub) as *mut c_void }
    } else {
        return E_NOINTERFACE;
    };
    if com_add_ref_count(&obj.refcount) == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = target;
    }
    S_OK
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `xuser_qi_dispatch` validates `this`, `riid`, and `ppv`.
    unsafe { xuser_qi_dispatch(this as *mut XUserProviderObject, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XUserProviderObject`.
    let obj = unsafe { &*(this as *const XUserProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XUserProviderObject;
    // SAFETY: `obj` points to a live `XUserProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XUserProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_duplicate_handle(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut XUserHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_duplicate_handle`.
    unsafe { win64_xuser_duplicate_handle(user, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_close_handle(this: *mut c_void, user: XUserHandle) {
    if this.is_null() {
        return;
    }
    win64_xuser_close_handle(user);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_compare(
    this: *mut c_void,
    a: XUserHandle,
    b: XUserHandle,
) -> i32 {
    if this.is_null() {
        return -1;
    }
    if a == b {
        return 0;
    }
    match (lookup_user_xuid(a), lookup_user_xuid(b)) {
        (Some(xa), Some(xb)) => xa.cmp(&xb) as i32,
        _ => (a as usize).cmp(&(b as usize)) as i32,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_max_users(
    this: *mut c_void,
    max_users: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if max_users.is_null() {
        return E_POINTER;
    }
    // SAFETY: `max_users` is non-null and writable.
    unsafe {
        *max_users = 1;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_add_async(
    this: *mut c_void,
    options: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_add_async`.
    unsafe { win64_xuser_add_async(options, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_add_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    out: *mut XUserHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_add_result`.
    unsafe { win64_xuser_add_result(async_block, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_local_id(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    let Some(record) = lookup_user_record(user) else {
        return E_HANDLE;
    };
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = record.local_id;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_find_user_by_local_id(
    this: *mut c_void,
    local_id: u64,
    out: *mut XUserHandle,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    let profile = local_user_profile();
    if local_id != profile.local_id {
        return E_GAMEUSER_USER_NOT_FOUND;
    }
    let handle = alloc_user(profile.xuid, profile.local_id);
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = handle;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_id(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_id`.
    unsafe { win64_xuser_get_id(user, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_find_user_by_id(
    this: *mut c_void,
    xuid: u64,
    out: *mut XUserHandle,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    let profile = local_user_profile();
    if xuid != profile.xuid {
        return E_GAMEUSER_USER_NOT_FOUND;
    }
    let handle = alloc_user(profile.xuid, profile.local_id);
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = handle;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_is_guest(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut bool,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = false;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_state(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_state`.
    unsafe { win64_xuser_get_state(user, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamertag(
    this: *mut c_void,
    user: XUserHandle,
    component: u32,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_gamertag`.
    unsafe { win64_xuser_get_gamertag(user, component, size, buf, used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamer_picture_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _size: u32,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXUserProvider::GetGamerPictureAsync() -> E_NOTIMPL");
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamer_picture_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _buffer_size: *mut usize,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXUserProvider::GetGamerPictureResultSize() -> E_NOTIMPL");
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_gamer_picture_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _buffer_size: usize,
    _buffer: *mut u8,
    _buffer_used: *mut usize,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXUserProvider::GetGamerPictureResult() -> E_NOTIMPL");
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_age_group(
    this: *mut c_void,
    user: XUserHandle,
    out: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `out` is non-null and writable.
    unsafe {
        *out = XUSER_AGE_GROUP_ADULT;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_check_privilege(
    this: *mut c_void,
    user: XUserHandle,
    _options: u32,
    _privilege: u32,
    has_privilege: *mut bool,
    reason: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if has_privilege.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `has_privilege` is non-null and writable; `reason` is optional.
    unsafe {
        *has_privilege = true;
        if !reason.is_null() {
            *reason = 0;
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_privilege_with_ui_async(
    this: *mut c_void,
    user: XUserHandle,
    _options: u32,
    _privilege: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    // SAFETY: `async_block` was initialized above.
    unsafe { complete_async_block(async_block, S_OK, Vec::new()) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_privilege_with_ui_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: delegates to `win64_xasync_get_status`.
    unsafe { win64_xasync_get_status(async_block, false) }
}
}

nyxia_guest_fn! {
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn xuser_provider_get_token_and_signature_async(
    this: *mut c_void,
    user: XUserHandle,
    _options: u32,
    _method: *const u8,
    _url: *const u8,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, E_GAMEUSER_FAILED_TO_GET_TOKEN, Vec::new());
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_result_size(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    out_size: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() || out_size.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed { result, .. } if *result != S_OK => *result,
        AsyncStatus::Completed {
            payload,
            required_size,
            ..
        } => {
            // SAFETY: `out_size` is non-null and writable.
            unsafe {
                *out_size = payload.len().max(*required_size);
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    _buf_size: usize,
    _buf: *mut c_void,
    _ptr_out: *mut *mut c_void,
    _used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed { result, .. } if *result != S_OK => *result,
        AsyncStatus::Completed { .. } => E_GAMEUSER_FAILED_TO_GET_TOKEN,
    }
}
}

nyxia_guest_fn! {
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn xuser_provider_get_token_and_signature_utf16_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _options: u32,
    _method: *const u16,
    _url: *const u16,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXUserProvider::GetTokenAndSignatureUtf16Async() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_utf16_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _out_size: *mut usize,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXUserProvider::GetTokenAndSignatureUtf16ResultSize() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_get_token_and_signature_utf16_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _buf_size: usize,
    _buf: *mut c_void,
    _ptr_out: *mut *mut c_void,
    _used: *mut usize,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXUserProvider::GetTokenAndSignatureUtf16Result() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _url: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXUserProvider::ResolveIssueWithUiAsync() -> E_NOTIMPL");
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call("IXUserProvider::ResolveIssueWithUiResult() -> E_NOTIMPL");
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_utf16_async(
    _this: *mut c_void,
    _user: XUserHandle,
    _url: *const u16,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXUserProvider::ResolveIssueWithUiUtf16Async() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_resolve_issue_with_ui_utf16_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXUserProvider::ResolveIssueWithUiUtf16Result() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_register_for_change_event(
    this: *mut c_void,
    _queue: XTaskQueueHandle,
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
    let tok = alloc_provider_token(&NEXT_XUSER_CHANGE_TOKEN, &XUSER_CHANGE_TOKENS);
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, tok);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_provider_unregister_for_change_event(
    this: *mut c_void,
    token: u64,
    _wait: bool,
) -> bool {
    if this.is_null() {
        return false;
    }
    remove_provider_token(&XUSER_CHANGE_TOKENS, token)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() {
        if !ppv.is_null() {
            // SAFETY: `ppv` is non-null and writable.
            unsafe {
                *ppv = std::ptr::null_mut();
            }
            return E_INVALIDARG;
        }
        return E_POINTER;
    }
    // SAFETY: `this` is a non-null `gamertag_sub` inside a live `XUserProviderObject`.
    let owner = unsafe { xuser_gamertag_sub_owner(this) };
    // SAFETY: `xuser_qi_dispatch` validates `riid` and `ppv`.
    unsafe { xuser_qi_dispatch(owner, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a non-null `gamertag_sub` inside a live `XUserProviderObject`.
    let owner = unsafe { xuser_gamertag_sub_owner(this) };
    // SAFETY: `owner` points to a live `XUserProviderObject`.
    com_add_ref_count(&unsafe { &*owner }.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a non-null `gamertag_sub` inside a live `XUserProviderObject`.
    let owner = unsafe { xuser_gamertag_sub_owner(this) };
    // SAFETY: `owner` points to a live `XUserProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*owner).refcount) };
    // SAFETY: `owner` was allocated as `Box<XUserProviderObject>`.
    unsafe { com_release_obj(owner, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_gamertag_get_gamertag(
    this: *mut c_void,
    user: XUserHandle,
    component: u32,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xuser_get_gamertag`.
    unsafe { win64_xuser_get_gamertag(user, component, size, buf, used) }
}
}

pub(super) fn xuser_provider_vtbl() -> &'static IXUserProviderVtbl {
    static VTBL: LazyLock<IXUserProviderVtbl> = LazyLock::new(|| {
        let mut v = IXUserProviderVtbl {
            query_interface: xuser_provider_query_interface,
            add_ref: xuser_provider_add_ref,
            release: xuser_provider_release,
            duplicate_handle: xuser_provider_duplicate_handle,
            close_handle: xuser_provider_close_handle,
            compare: xuser_provider_compare,
            get_max_users: xuser_provider_get_max_users,
            add_async: xuser_provider_add_async,
            add_result: xuser_provider_add_result,
            get_local_id: xuser_provider_get_local_id,
            find_user_by_local_id: xuser_provider_find_user_by_local_id,
            get_id: xuser_provider_get_id,
            find_user_by_id: xuser_provider_find_user_by_id,
            get_is_guest: xuser_provider_get_is_guest,
            get_state: xuser_provider_get_state,
            get_gamertag: xuser_provider_get_gamertag,
            get_gamer_picture_async: xuser_provider_get_gamer_picture_async,
            get_gamer_picture_result_size: xuser_provider_get_gamer_picture_result_size,
            get_gamer_picture_result: xuser_provider_get_gamer_picture_result,
            get_age_group: xuser_provider_get_age_group,
            check_privilege: xuser_provider_check_privilege,
            resolve_privilege_with_ui_async: xuser_provider_resolve_privilege_with_ui_async,
            resolve_privilege_with_ui_result: xuser_provider_resolve_privilege_with_ui_result,
            get_token_and_signature_async: xuser_provider_get_token_and_signature_async,
            get_token_and_signature_result_size: xuser_provider_get_token_and_signature_result_size,
            get_token_and_signature_result: xuser_provider_get_token_and_signature_result,
            get_token_and_signature_utf16_async: xuser_provider_get_token_and_signature_utf16_async,
            get_token_and_signature_utf16_result_size:
                xuser_provider_get_token_and_signature_utf16_result_size,
            get_token_and_signature_utf16_result:
                xuser_provider_get_token_and_signature_utf16_result,
            resolve_issue_with_ui_async: xuser_provider_resolve_issue_with_ui_async,
            resolve_issue_with_ui_result: xuser_provider_resolve_issue_with_ui_result,
            resolve_issue_with_ui_utf16_async: xuser_provider_resolve_issue_with_ui_utf16_async,
            resolve_issue_with_ui_utf16_result: xuser_provider_resolve_issue_with_ui_utf16_result,
            register_for_change_event: xuser_provider_register_for_change_event,
            unregister_for_change_event: xuser_provider_unregister_for_change_event,
        };
        // SAFETY: `IXUserProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });
    &VTBL
}

pub(super) fn xuser_gamertag_provider_vtbl() -> &'static IXUserGamertagProviderVtbl {
    static VTBL: OnceLock<IXUserGamertagProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXUserGamertagProviderVtbl {
            query_interface: xuser_gamertag_query_interface,
            add_ref: xuser_gamertag_add_ref,
            release: xuser_gamertag_release,
            get_gamertag: xuser_gamertag_get_gamertag,
        };
        // SAFETY: `IXUserGamertagProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{
        HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT, HLE_TRACE_CAPACITY, clear_hle_trace,
        hle_trace_stderr_enabled, lock_trace_for_test, recent_hle_calls, set_hle_trace_stderr,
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

    fn recent_user_provider_unimpl_calls() -> Vec<String> {
        recent_hle_calls(HLE_TRACE_CAPACITY)
            .into_iter()
            .filter(|line| {
                line.contains("IXUserProvider::GetGamerPictureAsync")
                    || line.contains("IXUserProvider::ResolveIssueWithUiResult")
            })
            .collect()
    }

    #[test]
    fn unimpl_stubs_trace_gated_and_capped() {
        let _lock = lock_trace_for_test();
        let _restore = TraceRestoreGuard {
            prev: hle_trace_stderr_enabled(),
        };
        clear_hle_trace();

        set_hle_trace_stderr(false);
        // SAFETY: stubs ignore all pointer arguments.
        assert_eq!(
            unsafe {
                xuser_provider_get_gamer_picture_async(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                )
            },
            E_NOTIMPL
        );
        assert!(recent_user_provider_unimpl_calls().is_empty());

        set_hle_trace_stderr(true);
        // SAFETY: stubs ignore all pointer arguments.
        assert_eq!(
            unsafe {
                xuser_provider_get_gamer_picture_async(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                )
            },
            E_NOTIMPL
        );
        let entries = recent_user_provider_unimpl_calls();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains("IXUserProvider::GetGamerPictureAsync() -> E_NOTIMPL"));

        // Verify cap enforcement.
        clear_hle_trace();
        for _ in 0..(HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT + 4) {
            // SAFETY: stubs ignore all pointer arguments.
            assert_eq!(
                unsafe {
                    xuser_provider_resolve_issue_with_ui_result(
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                },
                E_NOTIMPL
            );
        }
        assert_eq!(
            recent_user_provider_unimpl_calls().len(),
            HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT
        );
    }
}
