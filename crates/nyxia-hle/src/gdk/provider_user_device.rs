use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::common::{
    E_GAMEUSER_USER_NOT_FOUND, E_INVALIDARG, E_POINTER, IID_XUSER_DEVICE, PROVIDER_XUSER_DEVICE,
    S_OK, XTaskQueueHandle, XUserHandle, alloc_provider_token, com_add_ref_count,
    com_query_interface_multi, com_release_obj, remove_provider_token,
};

/// COM vtable for the `XUser` device association provider (6 slots).
#[repr(C)]
pub struct IXUserDeviceProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `FindUserByDevice` (slot 3, `+0x18`).
    pub find_user_by_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            device_id: *const c_void,
            out: *mut XUserHandle,
        ) -> i32
    ),
    /// `RegisterForDeviceAssociationChanged` (slot 4, `+0x20`).
    pub register_for_device_association_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            queue: XTaskQueueHandle,
            ctx: *mut c_void,
            cb: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterForDeviceAssociationChanged` (slot 5, `+0x28`).
    pub unregister_for_device_association_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, token: u64, wait: bool) -> bool
    ),
}

#[repr(C)]
pub(super) struct XUserDeviceProviderObject {
    pub(super) lp_vtbl: *const IXUserDeviceProviderVtbl,
    pub(super) refcount: AtomicU32,
}

static NEXT_XUSER_DEVICE_TOKEN: AtomicU64 = AtomicU64::new(1);
static XUSER_DEVICE_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_query_interface(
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
    // SAFETY: `this` points to a live `XUserDeviceProviderObject`.
    let obj = unsafe { &*(this as *const XUserDeviceProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XUSER_DEVICE, PROVIDER_XUSER_DEVICE],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XUserDeviceProviderObject`.
    let obj = unsafe { &*(this as *const XUserDeviceProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XUserDeviceProviderObject;
    // SAFETY: `obj` points to a live `XUserDeviceProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XUserDeviceProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_find_user_by_device(
    this: *mut c_void,
    _device_id: *const c_void,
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
    E_GAMEUSER_USER_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_register_for_device_association_changed(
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
    let tok = alloc_provider_token(&NEXT_XUSER_DEVICE_TOKEN, &XUSER_DEVICE_TOKENS);
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, tok);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xuser_device_unregister_for_device_association_changed(
    this: *mut c_void,
    token: u64,
    _wait: bool,
) -> bool {
    if this.is_null() {
        return false;
    }
    remove_provider_token(&XUSER_DEVICE_TOKENS, token)
}
}

pub(super) fn xuser_device_provider_vtbl() -> &'static IXUserDeviceProviderVtbl {
    static VTBL: OnceLock<IXUserDeviceProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXUserDeviceProviderVtbl {
            query_interface: xuser_device_query_interface,
            add_ref: xuser_device_add_ref,
            release: xuser_device_release,
            find_user_by_device: xuser_device_find_user_by_device,
            register_for_device_association_changed:
                xuser_device_register_for_device_association_changed,
            unregister_for_device_association_changed:
                xuser_device_unregister_for_device_association_changed,
        };
        // SAFETY: `IXUserDeviceProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}
