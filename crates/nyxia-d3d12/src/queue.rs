//! `ID3D12CommandQueue` COM object for command submission and timeline fence sync.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::HostGpu;
use gantry_host_api::command::SubmitDesc;

use crate::cmdlist::ID3D12GraphicsCommandList;
use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::fence::ID3D12Fence;
use crate::resource::UploadTracker;
use crate::types::D3D12_COMMAND_QUEUE_DESC;

/// `ID3D12CommandQueue` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12CommandQueueVtbl {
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
    /// `ID3D12CommandQueue::ExecuteCommandLists`.
    pub execute_command_lists: unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void),
    /// `ID3D12CommandQueue::Signal`.
    pub signal: unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT,
    /// `ID3D12CommandQueue::Wait`.
    pub wait: unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT,
    /// `ID3D12CommandQueue::GetDesc`.
    pub get_desc: unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_QUEUE_DESC,
}

/// Inner state of `ID3D12CommandQueue`.
pub struct CommandQueueState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Upload tracker for flushing persistently-mapped buffers before submit.
    pub upload_tracker: Arc<UploadTracker>,
    /// Queue description.
    pub desc: D3D12_COMMAND_QUEUE_DESC,
}

impl ComImpl for CommandQueueState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12COMMAND_QUEUE,
    ];
}

/// `ID3D12CommandQueue` COM object type.
pub type ID3D12CommandQueue = ComObject<ID3D12CommandQueueVtbl, CommandQueueState>;

static QUEUE_VTBL: ID3D12CommandQueueVtbl = ID3D12CommandQueueVtbl {
    unknown: unknown_vtbl::<ID3D12CommandQueueVtbl, CommandQueueState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    execute_command_lists: queue_execute_command_lists,
    signal: queue_signal,
    wait: queue_wait,
    get_desc: queue_get_desc,
};

/// Create a new `ID3D12CommandQueue` COM object.
pub fn new_command_queue(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    desc: D3D12_COMMAND_QUEUE_DESC,
) -> ComPtr<ID3D12CommandQueue> {
    ComObject::new(
        &QUEUE_VTBL,
        CommandQueueState {
            host,
            upload_tracker,
            desc,
        },
    )
}

unsafe extern "win64" fn queue_execute_command_lists(
    this: *mut c_void,
    num_command_lists: u32,
    command_lists: *const *mut c_void,
) {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return;
    };
    if num_command_lists == 0 || command_lists.is_null() {
        return;
    }
    // Flush any persistently-mapped Upload buffers before submitting GPU work.
    if obj.state.upload_tracker.flush_all_mapped().is_err() {
        return;
    }
    // SAFETY: Caller passes `num_command_lists` valid `ID3D12GraphicsCommandList` pointers.
    let slice = unsafe { std::slice::from_raw_parts(command_lists, num_command_lists as usize) };
    let mut ids = Vec::new();
    for &ptr in slice {
        // SAFETY: Valid `ID3D12GraphicsCommandList` pointer.
        let Some(cl) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
            return;
        };
        let Some(segs) = cl.state.collect_closed_segments() else {
            return;
        };
        ids.extend(segs);
    }
    if !ids.is_empty() {
        let _ = obj.state.host.submit(&SubmitDesc::new(&ids));
    }
}

unsafe extern "win64" fn queue_signal(
    this: *mut c_void,
    fence_ptr: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Valid `ID3D12Fence` pointer.
    let Some(fence) = (unsafe { ID3D12Fence::from_raw(fence_ptr) }) else {
        return E_INVALIDARG;
    };
    // Create an empty command list to signal the timeline fence on the GPU queue,
    // ensuring all prior submissions have completed before the fence advances.
    let Ok(cmd) = obj
        .state
        .host
        .create_command_list(gantry_host_api::command::CommandListKind::Copy)
    else {
        return E_FAIL;
    };
    let res = (|| {
        obj.state.host.begin_command_list(cmd)?;
        obj.state.host.end_command_list(cmd)?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).signalling(fence.state.id, value))
    })();
    obj.state.host.destroy_command_list(cmd);
    match res {
        Ok(()) => S_OK,
        Err(_) => {
            // Fallback: if value <= already scheduled, advance CPU mark only if needed.
            fence.state.cpu_value.fetch_max(value, Ordering::AcqRel);
            E_FAIL
        }
    }
}

unsafe extern "win64" fn queue_wait(
    this: *mut c_void,
    fence_ptr: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Valid `ID3D12Fence` pointer.
    let Some(fence) = (unsafe { ID3D12Fence::from_raw(fence_ptr) }) else {
        return E_INVALIDARG;
    };
    let Ok(cmd) = obj
        .state
        .host
        .create_command_list(gantry_host_api::command::CommandListKind::Copy)
    else {
        return E_FAIL;
    };
    let res = (|| {
        obj.state.host.begin_command_list(cmd)?;
        obj.state.host.end_command_list(cmd)?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).waiting_on(fence.state.id, value))
    })();
    obj.state.host.destroy_command_list(cmd);
    if res.is_ok() { S_OK } else { E_FAIL }
}

unsafe extern "win64" fn queue_get_desc(this: *mut c_void) -> D3D12_COMMAND_QUEUE_DESC {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return D3D12_COMMAND_QUEUE_DESC::default();
    };
    obj.state.desc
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
