//! `ID3D12Fence` COM object backed by Gantry timeline fences.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::{FenceId, HostGpu};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12FENCE, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IUnknownVtbl,
    S_OK, unknown_vtbl,
};

/// `ID3D12Fence` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12FenceVtbl {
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
    /// `ID3D12Fence::GetCompletedValue`.
    pub get_completed_value: unsafe extern "win64" fn(*mut c_void) -> u64,
    /// `ID3D12Fence::SetEventOnCompletion`.
    pub set_event_on_completion: unsafe extern "win64" fn(*mut c_void, u64, *mut c_void) -> HRESULT,
    /// `ID3D12Fence::Signal`.
    pub signal: unsafe extern "win64" fn(*mut c_void, u64) -> HRESULT,
}

/// Optional host event callback invoked after `SetEventOnCompletion` finishes waiting.
pub type FenceEventSignaler = Arc<dyn Fn(*mut c_void) + Send + Sync>;

/// Inner state of `ID3D12Fence`.
pub struct FenceState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Underlying Gantry fence ID.
    pub id: FenceId,
    /// CPU-signaled high-water mark (combined with GPU `host.fence_value(id)`).
    pub cpu_value: AtomicU64,
    /// Optional event signaler callback.
    pub event_signaler: Option<FenceEventSignaler>,
}

impl Drop for FenceState {
    fn drop(&mut self) {
        self.host.destroy_fence(self.id);
    }
}

impl ComImpl for FenceState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12FENCE,
    ];
}

/// `ID3D12Fence` COM object type.
pub type ID3D12Fence = ComObject<ID3D12FenceVtbl, FenceState>;

static FENCE_VTBL: ID3D12FenceVtbl = ID3D12FenceVtbl {
    unknown: unknown_vtbl::<ID3D12FenceVtbl, FenceState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_completed_value: fence_get_completed_value,
    set_event_on_completion: fence_set_event_on_completion,
    signal: fence_signal,
};

/// Create an `ID3D12Fence` COM object.
pub fn new_fence(
    host: Arc<dyn HostGpu>,
    id: FenceId,
    initial_value: u64,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Fence> {
    ComObject::new(
        &FENCE_VTBL,
        FenceState {
            host,
            id,
            cpu_value: AtomicU64::new(initial_value),
            event_signaler,
        },
    )
}

unsafe extern "win64" fn fence_get_completed_value(this: *mut c_void) -> u64 {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return u64::MAX;
    };
    let gpu = obj.state.host.fence_value(obj.state.id).unwrap_or(0);
    let cpu = obj.state.cpu_value.load(Ordering::Acquire);
    gpu.max(cpu)
}

unsafe extern "win64" fn fence_set_event_on_completion(
    this: *mut c_void,
    value: u64,
    h_event: *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let cpu = obj.state.cpu_value.load(Ordering::Acquire);
    let gpu = obj.state.host.fence_value(obj.state.id).unwrap_or(0);
    if cpu.max(gpu) >= value {
        if let Some(signaler) = &obj.state.event_signaler {
            signaler(h_event);
        }
        return S_OK;
    }
    if !h_event.is_null() {
        if let Some(signaler) = obj.state.event_signaler.clone() {
            let host = Arc::clone(&obj.state.host);
            let id = obj.state.id;
            let event_addr = h_event as usize;
            std::thread::spawn(move || {
                if host.wait_fence(id, value, None).is_ok() {
                    signaler(event_addr as *mut c_void);
                }
            });
            return S_OK;
        }
    }
    if obj
        .state
        .host
        .wait_fence(obj.state.id, value, None)
        .is_err()
    {
        return E_FAIL;
    }
    if let Some(signaler) = &obj.state.event_signaler {
        signaler(h_event);
    }
    S_OK
}

unsafe extern "win64" fn fence_signal(this: *mut c_void, value: u64) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    obj.state.cpu_value.fetch_max(value, Ordering::AcqRel);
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
