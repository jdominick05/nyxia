//! `ID3D12CommandAllocator` COM object.

use std::ffi::c_void;

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::types::D3D12_COMMAND_LIST_TYPE;

/// `ID3D12CommandAllocator` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12CommandAllocatorVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName`.
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    /// `ID3D12CommandAllocator::Reset`.
    pub reset: unsafe extern "win64" fn(*mut c_void) -> HRESULT,
}

/// Inner state of `ID3D12CommandAllocator`.
pub struct CommandAllocatorState {
    /// Command list type this allocator serves.
    pub ty: D3D12_COMMAND_LIST_TYPE,
}

impl ComImpl for CommandAllocatorState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12COMMAND_ALLOCATOR,
    ];
}

/// `ID3D12CommandAllocator` COM object type.
pub type ID3D12CommandAllocator = ComObject<ID3D12CommandAllocatorVtbl, CommandAllocatorState>;

static ALLOCATOR_VTBL: ID3D12CommandAllocatorVtbl = ID3D12CommandAllocatorVtbl {
    unknown: unknown_vtbl::<ID3D12CommandAllocatorVtbl, CommandAllocatorState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    reset: allocator_reset,
};

/// Create an `ID3D12CommandAllocator` COM object.
pub fn new_command_allocator(ty: D3D12_COMMAND_LIST_TYPE) -> ComPtr<ID3D12CommandAllocator> {
    ComObject::new(&ALLOCATOR_VTBL, CommandAllocatorState { ty })
}

unsafe extern "win64" fn allocator_reset(this: *mut c_void) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12CommandAllocator`.
    let Some(_obj) = (unsafe { ID3D12CommandAllocator::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    S_OK
}

unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
