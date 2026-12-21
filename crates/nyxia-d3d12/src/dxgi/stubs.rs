use std::ffi::c_void;

use crate::com::{E_NOTIMPL, GUID, HRESULT, S_OK};

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dxgi_stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dxgi_stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dxgi_stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dxgi_stub_get_parent(
    _this: *mut c_void,
    _riid: *const GUID,
    pp_parent: *mut *mut c_void,
) -> HRESULT {
    if !pp_parent.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_parent = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}
