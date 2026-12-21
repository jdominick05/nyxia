//! `ID3D12Fence` / `ID3D12Fence1` COM object backed by Gantry timeline fences.
//!
//! Layout:
//! - Slots `0..=10`: public `ID3D12Fence` (`IUnknown`, `ID3D12Object`, `ID3D12DeviceChild`,
//!   `GetCompletedValue`, `SetEventOnCompletion`, `Signal`).
//! - Slot `11` (`+0x58`): `ID3D12Fence1::GetCreationFlags`.
//! - Slot `12` (`+0x60`): Xbox `GetCompletedValuePointer` returning a stable, 64-byte-aligned
//!   `*const u64` live mirror kept in sync across CPU signals and GPU timeline completions.
//! - Slots `13..=15` (`+0x68..+0x78`): bounded Xbox discovery stubs returning `E_NOTIMPL`.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use gantry_host_api::{FenceId, GpuError, HostGpu};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12FENCE, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IUnknownVtbl,
    S_OK, unknown_vtbl,
};

/// `IID_ID3D12Fence1` (`{433685fe-e22b-4ca0-a8db-b5b4f4dd0e4a}`).
const IID_ID3D12FENCE1: GUID = GUID::new(
    0x4336_85fe,
    0xe22b,
    0x4ca0,
    [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
);

/// Win64 ABI signature for trailing Xbox `ID3D12Fence` discovery slots (`13..=15`).
///
/// Arguments are never dereferenced by the `E_NOTIMPL` stubs.
pub type XboxFenceExtFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);

/// `ID3D12Fence` / `ID3D12Fence1` Win64 COM vtable (16 slots, 128 bytes).
#[repr(C)]
pub struct ID3D12FenceVtbl {
    /// `IUnknown` base (slots `0..=2`).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot `3`).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot `4`).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot `5`).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot `6`).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot `7`).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12Fence::GetCompletedValue` (slot `8`, `+0x40`).
    pub get_completed_value: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    /// `ID3D12Fence::SetEventOnCompletion` (slot `9`, `+0x48`).
    pub set_event_on_completion:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, *mut c_void) -> HRESULT),
    /// `ID3D12Fence::Signal` (slot `10`, `+0x50`).
    pub signal: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64) -> HRESULT),
    /// `ID3D12Fence1::GetCreationFlags` (slot `11`, `+0x58`).
    pub get_creation_flags: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Xbox `ID3D12Fence::GetCompletedValuePointer` (slot `12`, `+0x60`).
    pub get_completed_value_pointer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *const u64),
    /// Trailing Xbox discovery tail (slots `13..=15`, `+0x68..+0x78`).
    pub xbox_discovery: [XboxFenceExtFn; 3],
}

const _: () = {
    assert!(size_of::<ID3D12FenceVtbl>() == 128);
    assert!(align_of::<ID3D12FenceVtbl>() == 8);
    assert!(offset_of!(ID3D12FenceVtbl, get_completed_value) == 0x40);
    assert!(offset_of!(ID3D12FenceVtbl, set_event_on_completion) == 0x48);
    assert!(offset_of!(ID3D12FenceVtbl, signal) == 0x50);
    assert!(offset_of!(ID3D12FenceVtbl, get_creation_flags) == 0x58);
    assert!(offset_of!(ID3D12FenceVtbl, get_completed_value_pointer) == 0x60);
    assert!(offset_of!(ID3D12FenceVtbl, xbox_discovery) == 0x68);
};

/// Optional host event callback invoked after `SetEventOnCompletion` finishes waiting.
pub type FenceEventSignaler = Arc<dyn Fn(*mut c_void) + Send + Sync>;

/// Cache-line-aligned atomic backing exposed by slot 12 (`GetCompletedValuePointer`).
#[repr(C, align(64))]
struct AlignedCompletedValue(AtomicU64);

const _: () = {
    assert!(align_of::<AlignedCompletedValue>() == 64);
};

/// Shared mirror state accessed by both `FenceState` and its optional GPU watcher thread.
struct FenceLiveMirror {
    completed: AlignedCompletedValue,
    pending_gpu_target: AtomicU64,
    mirror_exposed: AtomicBool,
    watcher_started: AtomicBool,
    shutdown: AtomicBool,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
}

const _: () = {
    assert!(align_of::<FenceLiveMirror>() >= 64);
};

/// Inner state of `ID3D12Fence` / `ID3D12Fence1`.
pub struct FenceState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Underlying Gantry fence ID.
    pub id: FenceId,
    /// Creation flags passed to `ID3D12Device::CreateFence`.
    pub creation_flags: u32,
    /// CPU-signaled high-water mark (combined with GPU `host.fence_value(id)`).
    pub cpu_value: AtomicU64,
    /// Optional event signaler callback.
    pub event_signaler: Option<FenceEventSignaler>,
    /// Cache-line-aligned completed-value mirror for slot 12.
    mirror: Arc<FenceLiveMirror>,
    /// Lazily spawned per-fence GPU completion watcher thread handle.
    watcher_handle: Mutex<Option<JoinHandle<()>>>,
}

impl FenceState {
    /// Advance the CPU-side high-water mark and the live completed-value mirror.
    pub fn record_cpu_signal(&self, value: u64) {
        self.cpu_value.fetch_max(value, Ordering::AcqRel);
        self.mirror.completed.0.fetch_max(value, Ordering::Release);
    }

    /// Record a GPU timeline signal target and wake the watcher thread if the mirror is exposed.
    pub fn notify_gpu_signal(&self, value: u64) {
        self.mirror
            .pending_gpu_target
            .fetch_max(value, Ordering::AcqRel);
        if let Ok(gpu) = self.host.fence_value(self.id) {
            self.mirror.completed.0.fetch_max(gpu, Ordering::Release);
        }
        if self.mirror.mirror_exposed.load(Ordering::Acquire) {
            let _guard = self
                .mirror
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.mirror.wake_cv.notify_all();
        }
    }

    fn ensure_watcher_started(&self) {
        if self.mirror.watcher_started.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .watcher_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.mirror.watcher_started.load(Ordering::Acquire)
            || self.mirror.shutdown.load(Ordering::Acquire)
        {
            return;
        }
        let host = Arc::clone(&self.host);
        let id = self.id;
        let mirror = Arc::clone(&self.mirror);
        if let Ok(handle) = std::thread::Builder::new()
            .name("nyxia-fence-watch".to_string())
            .spawn(move || fence_watcher_loop(host, id, mirror))
        {
            *guard = Some(handle);
            self.mirror.watcher_started.store(true, Ordering::Release);
        }
    }
}

fn fence_watcher_loop(host: Arc<dyn HostGpu>, id: FenceId, mirror: Arc<FenceLiveMirror>) {
    const WAIT_TIMEOUT_NS: u64 = 2_000_000;
    while !mirror.shutdown.load(Ordering::Acquire) {
        let target = mirror.pending_gpu_target.load(Ordering::Acquire);
        let cur = mirror.completed.0.load(Ordering::Acquire);
        if target <= cur {
            let mut guard = mirror.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            while !mirror.shutdown.load(Ordering::Acquire)
                && mirror.pending_gpu_target.load(Ordering::Acquire)
                    <= mirror.completed.0.load(Ordering::Acquire)
            {
                guard = mirror
                    .wake_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            continue;
        }
        let wait_res = host.wait_fence(id, target, Some(WAIT_TIMEOUT_NS));
        crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&host);
        if let Ok(gpu) = host.fence_value(id) {
            mirror.completed.0.fetch_max(gpu, Ordering::Release);
        }
        match wait_res {
            Ok(()) => {
                mirror.completed.0.fetch_max(target, Ordering::Release);
            }
            Err(GpuError::Timeout) => {}
            Err(_) => {
                let guard = mirror.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                if !mirror.shutdown.load(Ordering::Acquire) {
                    let _ = mirror
                        .wake_cv
                        .wait_timeout(guard, Duration::from_millis(2))
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }
}

impl Drop for FenceState {
    fn drop(&mut self) {
        self.mirror.shutdown.store(true, Ordering::Release);
        {
            let _guard = self
                .mirror
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.mirror.wake_cv.notify_all();
        }
        let handle = self
            .watcher_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        self.host.destroy_fence(self.id);
    }
}

impl ComImpl for FenceState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12FENCE,
        IID_ID3D12FENCE1,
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
    get_creation_flags: fence_get_creation_flags,
    get_completed_value_pointer: fence_get_completed_value_pointer,
    xbox_discovery: [
        fence_xbox_ext_slot_13,
        fence_xbox_ext_slot_14,
        fence_xbox_ext_slot_15,
    ],
};

/// Create an `ID3D12Fence` / `ID3D12Fence1` COM object with explicit creation flags.
pub fn new_fence_with_flags(
    host: Arc<dyn HostGpu>,
    id: FenceId,
    initial_value: u64,
    creation_flags: u32,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Fence> {
    let mirror = Arc::new(FenceLiveMirror {
        completed: AlignedCompletedValue(AtomicU64::new(initial_value)),
        pending_gpu_target: AtomicU64::new(initial_value),
        mirror_exposed: AtomicBool::new(false),
        watcher_started: AtomicBool::new(false),
        shutdown: AtomicBool::new(false),
        wake_lock: Mutex::new(()),
        wake_cv: Condvar::new(),
    });
    ComObject::new(
        &FENCE_VTBL,
        FenceState {
            host,
            id,
            creation_flags,
            cpu_value: AtomicU64::new(initial_value),
            event_signaler,
            mirror,
            watcher_handle: Mutex::new(None),
        },
    )
}

/// Create an `ID3D12Fence` COM object with `creation_flags = 0`.
pub fn new_fence(
    host: Arc<dyn HostGpu>,
    id: FenceId,
    initial_value: u64,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Fence> {
    new_fence_with_flags(host, id, initial_value, 0, event_signaler)
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_get_completed_value(this: *mut c_void) -> u64 {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return u64::MAX;
    };
    let gpu = obj.state.host.fence_value(obj.state.id).unwrap_or(0);
    let cpu = obj.state.cpu_value.load(Ordering::Acquire);
    let v = gpu.max(cpu);
    crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&obj.state.host);
    obj.state.mirror.completed.0.fetch_max(v, Ordering::Release);
    v
}
}

nyxia_guest_fn! {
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
        crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&obj.state.host);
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
                    crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&host);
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
    crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&obj.state.host);
    if let Some(signaler) = &obj.state.event_signaler {
        signaler(h_event);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_signal(this: *mut c_void, value: u64) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    obj.state.record_cpu_signal(value);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_get_creation_flags(this: *mut c_void) -> u32 {
    // SAFETY: Caller passes a valid `ID3D12Fence` (or null).
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return 0;
    };
    obj.state.creation_flags
}
}

fn trace_fence_get_completed_value_pointer(this: *mut c_void, value: u64) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    static COUNT: AtomicU32 = AtomicU32::new(0);
    if COUNT.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] ID3D12Fence.GetCompletedValuePointer (this={this:p}) -> value={value}"
    );
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_get_completed_value_pointer(this: *mut c_void) -> *const u64 {
    // SAFETY: Caller passes a valid `ID3D12Fence` (or null).
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return std::ptr::null();
    };
    let gpu = obj.state.host.fence_value(obj.state.id).unwrap_or(0);
    let cpu = obj.state.cpu_value.load(Ordering::Acquire);
    let val = gpu.max(cpu);
    let synced = obj
        .state
        .mirror
        .completed
        .0
        .fetch_max(val, Ordering::Release)
        .max(val);
    obj.state
        .mirror
        .mirror_exposed
        .store(true, Ordering::Release);
    obj.state.ensure_watcher_started();
    trace_fence_get_completed_value_pointer(this, synced);
    (&obj.state.mirror.completed.0 as *const AtomicU64).cast::<u64>()
}
}

fn trace_fence_ext_slot(slot: u32, this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    let index = slot.saturating_sub(13);
    if index >= 3 {
        return;
    }
    static HIT_MASK: AtomicU32 = AtomicU32::new(0);
    let bit = 1u32 << index;
    if HIT_MASK.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] ID3D12Fence.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    );
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_xbox_ext_slot_13(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> HRESULT {
    trace_fence_ext_slot(13, this, arg1, arg2, arg3);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_xbox_ext_slot_14(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> HRESULT {
    trace_fence_ext_slot(14, this, arg1, arg2, arg3);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_xbox_ext_slot_15(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> HRESULT {
    trace_fence_ext_slot(15, this, arg1, arg2, arg3);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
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
}
