use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::common::{
    E_INVALIDARG, E_POINTER, IID_XGAME_PROVIDER, IID_XNETWORKING_PROVIDER, IID_XSYSTEM_PROVIDER,
    S_OK, XNETWORKING_CONNECTIVITY_COST_UNKNOWN, XNETWORKING_CONNECTIVITY_LEVEL_NONE,
    XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT, XNetworkingConnectivityHint, com_add_ref_count,
    com_query_interface_single, com_release_obj,
};
use super::system::{
    win64_xgame_get_xbox_title_id, win64_xsystem_get_app_specific_device_id,
    win64_xsystem_get_console_id, win64_xsystem_get_xbox_live_sandbox_id,
};
use crate::dstorage::E_NOTIMPL;

/// COM vtable for the `XSystem` `QueryApiImpl` provider (6 slots).
#[repr(C)]
pub struct IXSystemProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetConsoleId` (slot 3, `+0x18`).
    pub get_console_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            console_id_size: usize,
            console_id: *mut u8,
            console_id_used: *mut usize,
        ) -> i32
    ),
    /// `GetXboxLiveSandboxId` (slot 4, `+0x20`).
    pub get_xbox_live_sandbox_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            sandbox_id_size: usize,
            sandbox_id: *mut u8,
            sandbox_id_used: *mut usize,
        ) -> i32
    ),
    /// `GetAppSpecificDeviceId` (slot 5, `+0x28`).
    pub get_app_specific_device_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            app_specific_device_id_size: usize,
            app_specific_device_id: *mut u8,
            app_specific_device_id_used: *mut usize,
        ) -> i32
    ),
}

/// COM vtable for the `XGame` `QueryApiImpl` provider (5 slots).
#[repr(C)]
pub struct IXGameProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetXboxTitleId` (slot 3, `+0x18`).
    pub get_xbox_title_id:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, title_id: *mut u32) -> i32),
    /// `LaunchTitle` (slot 4, `+0x20`).
    pub launch_title: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, a1: usize, a2: usize, a3: usize) -> i32
    ),
}

/// COM vtable for the `XNetworking` `QueryApiImpl` provider (18 slots).
#[repr(C)]
pub struct IXNetworkingProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `GetPreferredLocalUdpMultiplayerPort` (slot 3, `+0x18`).
    pub get_preferred_local_udp_multiplayer_port:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, port: *mut u16) -> i32),
    /// `QueryPreferredLocalUdpMultiplayerPortAsync` (slot 4, `+0x20`).
    pub query_preferred_local_udp_multiplayer_port_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut c_void) -> i32
    ),
    /// `QueryPreferredLocalUdpMultiplayerPortAsyncResult` (slot 5, `+0x28`).
    pub query_preferred_local_udp_multiplayer_port_async_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            port: *mut u16,
        ) -> i32
    ),
    /// `RegisterPreferredLocalUdpMultiplayerPortChanged` (slot 6, `+0x30`).
    pub register_preferred_local_udp_multiplayer_port_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: *mut c_void,
            context: *mut c_void,
            callback: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterPreferredLocalUdpMultiplayerPortChanged` (slot 7, `+0x38`).
    pub unregister_preferred_local_udp_multiplayer_port_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: u8) -> u8
    ),
    /// `QuerySecurityInformationForUrlAsync` (slot 8, `+0x40`).
    pub query_security_information_for_url_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            url: *const u8,
            async_block: *mut c_void,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlAsyncResultSize` (slot 9, `+0x48`).
    pub query_security_information_for_url_async_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: *mut usize,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlAsyncResult` (slot 10, `+0x50`).
    pub query_security_information_for_url_async_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: usize,
            result_used: *mut usize,
            result: *mut u8,
            info: *mut *mut c_void,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlUtf16Async` (slot 11, `+0x58`).
    pub query_security_information_for_url_utf16_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            url: *const u16,
            async_block: *mut c_void,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlUtf16AsyncResultSize` (slot 12, `+0x60`).
    pub query_security_information_for_url_utf16_async_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: *mut usize,
        ) -> i32
    ),
    /// `QuerySecurityInformationForUrlUtf16AsyncResult` (slot 13, `+0x68`).
    pub query_security_information_for_url_utf16_async_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut c_void,
            result_size: usize,
            result_used: *mut usize,
            result: *mut u8,
            info: *mut *mut c_void,
        ) -> i32
    ),
    /// `QueryStatistics` (slot 14, `+0x70`).
    pub query_statistics: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, stat_type: u32, result: *mut c_void) -> i32
    ),
    /// `GetConnectivityHint` (slot 15, `+0x78`).
    pub get_connectivity_hint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, hint: *mut XNetworkingConnectivityHint) -> i32
    ),
    /// `RegisterConnectivityHintChanged` (slot 16, `+0x80`).
    pub register_connectivity_hint_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: *mut c_void,
            context: *mut c_void,
            callback: *const c_void,
            token_out: *mut u64,
        ) -> i32
    ),
    /// `UnregisterConnectivityHintChanged` (slot 17, `+0x88`).
    pub unregister_connectivity_hint_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: u8) -> u8
    ),
}

#[repr(C)]
pub(super) struct XSystemProviderObject {
    pub(super) lp_vtbl: *const IXSystemProviderVtbl,
    pub(super) refcount: AtomicU32,
}

#[repr(C)]
pub(super) struct XGameProviderObject {
    pub(super) lp_vtbl: *const IXGameProviderVtbl,
    pub(super) refcount: AtomicU32,
}

#[repr(C)]
pub(super) struct XNetworkingProviderObject {
    pub(super) lp_vtbl: *const IXNetworkingProviderVtbl,
    pub(super) refcount: AtomicU32,
}

static NEXT_XNET_CONNECTIVITY_TOKEN: AtomicU64 = AtomicU64::new(1);
static XNET_CONNECTIVITY_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_query_interface(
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
    // SAFETY: `this` points to a live `XSystemProviderObject`.
    let obj = unsafe { &*(this as *const XSystemProviderObject) };
    // SAFETY: `ppv` is validated and `riid` is checked inside `com_query_interface_single`.
    unsafe { com_query_interface_single(this, &obj.refcount, IID_XSYSTEM_PROVIDER, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XSystemProviderObject`.
    let obj = unsafe { &*(this as *const XSystemProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XSystemProviderObject;
    // SAFETY: `obj` points to a live `XSystemProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XSystemProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_get_console_id(
    this: *mut c_void,
    console_id_size: usize,
    console_id: *mut u8,
    console_id_used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xsystem_get_console_id` with caller-validated buffers.
    unsafe { win64_xsystem_get_console_id(console_id_size, console_id, console_id_used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_get_xbox_live_sandbox_id(
    this: *mut c_void,
    sandbox_id_size: usize,
    sandbox_id: *mut u8,
    sandbox_id_used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xsystem_get_xbox_live_sandbox_id` with caller-validated buffers.
    unsafe { win64_xsystem_get_xbox_live_sandbox_id(sandbox_id_size, sandbox_id, sandbox_id_used) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xsystem_provider_get_app_specific_device_id(
    this: *mut c_void,
    app_specific_device_id_size: usize,
    app_specific_device_id: *mut u8,
    app_specific_device_id_used: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xsystem_get_app_specific_device_id` with caller-validated buffers.
    unsafe {
        win64_xsystem_get_app_specific_device_id(
            app_specific_device_id_size,
            app_specific_device_id,
            app_specific_device_id_used,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_query_interface(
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
    // SAFETY: `this` points to a live `XGameProviderObject`.
    let obj = unsafe { &*(this as *const XGameProviderObject) };
    // SAFETY: `ppv` is validated and `riid` is checked inside `com_query_interface_single`.
    unsafe { com_query_interface_single(this, &obj.refcount, IID_XGAME_PROVIDER, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XGameProviderObject`.
    let obj = unsafe { &*(this as *const XGameProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XGameProviderObject;
    // SAFETY: `obj` points to a live `XGameProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XGameProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_get_xbox_title_id(
    this: *mut c_void,
    title_id: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xgame_get_xbox_title_id` with caller-validated pointer.
    unsafe { win64_xgame_get_xbox_title_id(title_id) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xgame_provider_launch_title(
    _this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(format!(
            "IXGameProvider::LaunchTitle(a1={a1:#x}, a2={a2:#x}, a3={a3:#x}) -> E_NOTIMPL"
        ));
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_interface(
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
    // SAFETY: `this` points to a live `XNetworkingProviderObject`.
    let obj = unsafe { &*(this as *const XNetworkingProviderObject) };
    // SAFETY: `ppv` is validated and `riid` is checked inside `com_query_interface_single`.
    unsafe { com_query_interface_single(this, &obj.refcount, IID_XNETWORKING_PROVIDER, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XNetworkingProviderObject`.
    let obj = unsafe { &*(this as *const XNetworkingProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XNetworkingProviderObject;
    // SAFETY: `obj` points to a live `XNetworkingProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XNetworkingProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_get_preferred_local_udp_multiplayer_port(
    this: *mut c_void,
    port: *mut u16,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if port.is_null() {
        return E_POINTER;
    }
    // SAFETY: `port` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(port, XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT);
    }
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(format!(
            "IXNetworkingProvider::GetPreferredLocalUdpMultiplayerPort() -> {XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT} (S_OK)"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_preferred_local_udp_multiplayer_port_async(
    _this: *mut c_void,
    _async_block: *mut c_void,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QueryPreferredLocalUdpMultiplayerPortAsync() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_preferred_local_udp_multiplayer_port_async_result(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _port: *mut u16,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QueryPreferredLocalUdpMultiplayerPortAsyncResult() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_register_preferred_local_udp_multiplayer_port_changed(
    _this: *mut c_void,
    _queue: *mut c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    _token: *mut u64,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::RegisterPreferredLocalUdpMultiplayerPortChanged() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_unregister_preferred_local_udp_multiplayer_port_changed(
    _this: *mut c_void,
    token: u64,
    _wait: u8,
) -> u8 {
    crate::trace::record_hle_call(format!(
        "IXNetworkingProvider::UnregisterPreferredLocalUdpMultiplayerPortChanged(token={token:#x}) -> 0"
    ));
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_async(
    _this: *mut c_void,
    _url: *const u8,
    _async_block: *mut c_void,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QuerySecurityInformationForUrlAsync() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_async_result_size(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: *mut usize,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QuerySecurityInformationForUrlAsyncResultSize() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_async_result(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: usize,
    _result_used: *mut usize,
    _result: *mut u8,
    _info: *mut *mut c_void,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QuerySecurityInformationForUrlAsyncResult() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_utf16_async(
    _this: *mut c_void,
    _url: *const u16,
    _async_block: *mut c_void,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QuerySecurityInformationForUrlUtf16Async() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_utf16_async_result_size(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: *mut usize,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QuerySecurityInformationForUrlUtf16AsyncResultSize() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_security_information_for_url_utf16_async_result(
    _this: *mut c_void,
    _async_block: *mut c_void,
    _result_size: usize,
    _result_used: *mut usize,
    _result: *mut u8,
    _info: *mut *mut c_void,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::QuerySecurityInformationForUrlUtf16AsyncResult() -> E_NOTIMPL",
        );
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_query_statistics(
    _this: *mut c_void,
    stat_type: u32,
    _result: *mut c_void,
) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(format!(
            "IXNetworkingProvider::QueryStatistics(stat_type={stat_type:#x}) -> E_NOTIMPL"
        ));
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_get_connectivity_hint(
    this: *mut c_void,
    hint: *mut XNetworkingConnectivityHint,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if hint.is_null() {
        return E_POINTER;
    }
    // SAFETY: `hint` is non-null and writable; unaligned write guards against
    // callers passing a packed buffer.
    unsafe {
        std::ptr::write_unaligned(
            hint,
            XNetworkingConnectivityHint {
                connectivity_level: XNETWORKING_CONNECTIVITY_LEVEL_NONE,
                connectivity_cost: XNETWORKING_CONNECTIVITY_COST_UNKNOWN,
                iana_interface_type: 0,
                network_initialized: 1,
                approaching_data_limit: 0,
                over_data_limit: 0,
                roaming: 0,
            },
        );
    }
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(
            "IXNetworkingProvider::GetConnectivityHint() -> None, initialized=true (S_OK)",
        );
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_register_connectivity_hint_changed(
    this: *mut c_void,
    _queue: *mut c_void,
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
    if this.is_null() || callback.is_null() {
        return E_INVALIDARG;
    }
    let token = {
        let mut guard = XNET_CONNECTIVITY_TOKENS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            let candidate = NEXT_XNET_CONNECTIVITY_TOKEN.fetch_add(1, Ordering::Relaxed);
            if candidate != 0 && guard.insert(candidate) {
                break candidate;
            }
        }
    };
    // SAFETY: `token_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token_out, token);
    }
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(format!(
            "IXNetworkingProvider::RegisterConnectivityHintChanged() -> token={token:#x} (S_OK)"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xnetworking_provider_unregister_connectivity_hint_changed(
    this: *mut c_void,
    token: u64,
    _wait: u8,
) -> u8 {
    if this.is_null() || token == 0 {
        return 0;
    }
    let removed = XNET_CONNECTIVITY_TOKENS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&token);
    if crate::trace::should_trace_capped_hle_call() {
        crate::trace::record_hle_call(format!(
            "IXNetworkingProvider::UnregisterConnectivityHintChanged(token={token:#x}) -> {}",
            u8::from(removed)
        ));
    }
    u8::from(removed)
}
}

pub(super) fn xsystem_provider_vtbl() -> &'static IXSystemProviderVtbl {
    static VTBL: OnceLock<IXSystemProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXSystemProviderVtbl {
            query_interface: xsystem_provider_query_interface,
            add_ref: xsystem_provider_add_ref,
            release: xsystem_provider_release,
            get_console_id: xsystem_provider_get_console_id,
            get_xbox_live_sandbox_id: xsystem_provider_get_xbox_live_sandbox_id,
            get_app_specific_device_id: xsystem_provider_get_app_specific_device_id,
        };
        // SAFETY: `IXSystemProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

pub(super) fn xgame_provider_vtbl() -> &'static IXGameProviderVtbl {
    static VTBL: OnceLock<IXGameProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXGameProviderVtbl {
            query_interface: xgame_provider_query_interface,
            add_ref: xgame_provider_add_ref,
            release: xgame_provider_release,
            get_xbox_title_id: xgame_provider_get_xbox_title_id,
            launch_title: xgame_provider_launch_title,
        };
        // SAFETY: `IXGameProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

pub(super) fn xnetworking_provider_vtbl() -> &'static IXNetworkingProviderVtbl {
    static VTBL: LazyLock<IXNetworkingProviderVtbl> = LazyLock::new(|| {
        let mut v = IXNetworkingProviderVtbl {
            query_interface: xnetworking_provider_query_interface,
            add_ref: xnetworking_provider_add_ref,
            release: xnetworking_provider_release,
            get_preferred_local_udp_multiplayer_port:
                xnetworking_provider_get_preferred_local_udp_multiplayer_port,
            query_preferred_local_udp_multiplayer_port_async:
                xnetworking_provider_query_preferred_local_udp_multiplayer_port_async,
            query_preferred_local_udp_multiplayer_port_async_result:
                xnetworking_provider_query_preferred_local_udp_multiplayer_port_async_result,
            register_preferred_local_udp_multiplayer_port_changed:
                xnetworking_provider_register_preferred_local_udp_multiplayer_port_changed,
            unregister_preferred_local_udp_multiplayer_port_changed:
                xnetworking_provider_unregister_preferred_local_udp_multiplayer_port_changed,
            query_security_information_for_url_async:
                xnetworking_provider_query_security_information_for_url_async,
            query_security_information_for_url_async_result_size:
                xnetworking_provider_query_security_information_for_url_async_result_size,
            query_security_information_for_url_async_result:
                xnetworking_provider_query_security_information_for_url_async_result,
            query_security_information_for_url_utf16_async:
                xnetworking_provider_query_security_information_for_url_utf16_async,
            query_security_information_for_url_utf16_async_result_size:
                xnetworking_provider_query_security_information_for_url_utf16_async_result_size,
            query_security_information_for_url_utf16_async_result:
                xnetworking_provider_query_security_information_for_url_utf16_async_result,
            query_statistics: xnetworking_provider_query_statistics,
            get_connectivity_hint: xnetworking_provider_get_connectivity_hint,
            register_connectivity_hint_changed:
                xnetworking_provider_register_connectivity_hint_changed,
            unregister_connectivity_hint_changed:
                xnetworking_provider_unregister_connectivity_hint_changed,
        };
        // SAFETY: `IXNetworkingProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });
    &VTBL
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{
        HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT, clear_hle_trace, hle_trace_stderr_enabled,
        lock_trace_for_test, recent_hle_calls, set_hle_trace_stderr,
    };

    #[test]
    fn unimpl_stubs_trace_gated_and_capped() {
        let _lock = lock_trace_for_test();
        let prev = hle_trace_stderr_enabled();
        clear_hle_trace();

        set_hle_trace_stderr(false);
        // SAFETY: stubs ignore all pointer arguments.
        assert_eq!(
            unsafe { xgame_provider_launch_title(std::ptr::null_mut(), 1, 2, 3) },
            E_NOTIMPL
        );
        assert!(
            !recent_hle_calls(crate::trace::HLE_TRACE_CAPACITY)
                .iter()
                .any(|e| e.contains("IXGameProvider::LaunchTitle"))
        );

        set_hle_trace_stderr(true);
        // SAFETY: stubs ignore all pointer arguments.
        assert_eq!(
            unsafe { xgame_provider_launch_title(std::ptr::null_mut(), 1, 2, 3) },
            E_NOTIMPL
        );
        let launch_entries: Vec<_> = recent_hle_calls(crate::trace::HLE_TRACE_CAPACITY)
            .into_iter()
            .filter(|e| e.contains("IXGameProvider::LaunchTitle"))
            .collect();
        assert_eq!(launch_entries.len(), 1);

        clear_hle_trace();
        for _ in 0..(HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT + 4) {
            // SAFETY: stubs ignore all pointer arguments.
            assert_eq!(
                unsafe {
                    xnetworking_provider_query_statistics(
                        std::ptr::null_mut(),
                        7,
                        std::ptr::null_mut(),
                    )
                },
                E_NOTIMPL
            );
        }
        let stats_entries: Vec<_> = recent_hle_calls(crate::trace::HLE_TRACE_CAPACITY)
            .into_iter()
            .filter(|e| e.contains("IXNetworkingProvider::QueryStatistics"))
            .collect();
        assert_eq!(stats_entries.len(), HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT);

        clear_hle_trace();
        set_hle_trace_stderr(prev);
    }
}
