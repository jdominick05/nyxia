use std::ffi::c_void;

use gantry_host_api::HostGpu;

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_POINTER, GUID, HRESULT, IID_IDXGI_ADAPTER,
    IID_IDXGI_ADAPTER1, IID_IDXGI_OBJECT, IUnknownVtbl, S_OK, unknown_vtbl,
};

use super::stubs::{
    dxgi_stub_get_parent, dxgi_stub_get_private_data, dxgi_stub_set_private_data,
    dxgi_stub_set_private_data_interface,
};
use super::types::{DXGI_ADAPTER_DESC1, DXGI_ERROR_NOT_FOUND, LUID};

// ============================================================================
// IDXGIAdapter1
// ============================================================================

/// `IDXGIAdapter1` Win64 COM vtable.
#[repr(C)]
pub struct IDXGIAdapter1Vtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `IDXGIObject::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetParent`.
    pub get_parent: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIAdapter::EnumOutputs`.
    pub enum_outputs: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIAdapter::GetDesc`.
    pub get_desc:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGIAdapter::CheckInterfaceSupport`.
    pub check_interface_support: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut i64) -> HRESULT
    ),
    /// `IDXGIAdapter1::GetDesc1`.
    pub get_desc1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut DXGI_ADAPTER_DESC1) -> HRESULT
    ),
}

/// Inner state of `IDXGIAdapter1`.
pub struct AdapterState {
    /// Adapter description populated from `HostGpu::adapter_info()`.
    pub desc: DXGI_ADAPTER_DESC1,
}

impl ComImpl for AdapterState {
    const IIDS: &'static [GUID] = &[IID_IDXGI_OBJECT, IID_IDXGI_ADAPTER, IID_IDXGI_ADAPTER1];
}

/// `IDXGIAdapter1` COM object type.
pub type IDXGIAdapter1 = ComObject<IDXGIAdapter1Vtbl, AdapterState>;

static ADAPTER_VTBL: IDXGIAdapter1Vtbl = IDXGIAdapter1Vtbl {
    unknown: unknown_vtbl::<IDXGIAdapter1Vtbl, AdapterState>(),
    set_private_data: dxgi_stub_set_private_data,
    set_private_data_interface: dxgi_stub_set_private_data_interface,
    get_private_data: dxgi_stub_get_private_data,
    get_parent: dxgi_stub_get_parent,
    enum_outputs: adapter_enum_outputs,
    get_desc: adapter_get_desc,
    check_interface_support: adapter_check_interface_support,
    get_desc1: adapter_get_desc1,
};

pub(super) fn new_adapter(host: &dyn HostGpu) -> ComPtr<IDXGIAdapter1> {
    let info = host.adapter_info();
    let mut description = [0u16; 128];
    for (dst, code_unit) in description
        .iter_mut()
        .zip(info.name.encode_utf16().take(127))
    {
        *dst = code_unit;
    }
    let desc = DXGI_ADAPTER_DESC1 {
        description,
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: 8 * 1024 * 1024 * 1024,
        dedicated_system_memory: 0,
        shared_system_memory: 0,
        adapter_luid: LUID {
            low_part: 1,
            high_part: 0,
        },
        flags: 0,
    };
    ComObject::new(&ADAPTER_VTBL, AdapterState { desc })
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_enum_outputs(
    _this: *mut c_void,
    _output: u32,
    pp_output: *mut *mut c_void,
) -> HRESULT {
    if !pp_output.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_output = std::ptr::null_mut() };
    }
    DXGI_ERROR_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_get_desc(this: *mut c_void, p_desc: *mut c_void) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGIAdapter1`.
    let Some(obj) = (unsafe { IDXGIAdapter1::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // `DXGI_ADAPTER_DESC` is identical to `DXGI_ADAPTER_DESC1` without the trailing `flags: u32`.
    let bytes_to_copy = size_of::<DXGI_ADAPTER_DESC1>() - size_of::<u32>();
    // SAFETY: Caller guarantees `p_desc` points to a valid `DXGI_ADAPTER_DESC`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&obj.state.desc as *const DXGI_ADAPTER_DESC1).cast::<u8>(),
            p_desc.cast::<u8>(),
            bytes_to_copy,
        );
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_check_interface_support(
    _this: *mut c_void,
    _interface_name: *const GUID,
    p_umd_version: *mut i64,
) -> HRESULT {
    if !p_umd_version.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_umd_version = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_get_desc1(
    this: *mut c_void,
    p_desc: *mut DXGI_ADAPTER_DESC1,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGIAdapter1`.
    let Some(obj) = (unsafe { IDXGIAdapter1::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Checked non-null.
    unsafe { *p_desc = obj.state.desc };
    S_OK
}
}
