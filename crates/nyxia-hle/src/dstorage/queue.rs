//! DirectStorage COM factory, file, status-array, and queue implementations.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_vfs::{TitleVfs, VfsFileHandle};

use crate::bcpack::BcPackTableSet;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{KernelContext, translate_guest_path};

use super::abi::{
    ByHandleFileInformation, DStorageErrorRecord, DStorageQueueDesc, DStorageQueueDesc1,
    DStorageQueueDescXbox, DStorageQueueInfo, DStorageQueueInfo1, DStorageQueueInfoXbox,
    DStorageRequest, DStorageRequestXbox, DStorageStats, E_FILE_NOT_FOUND, IDStorageFactoryVtbl,
    IDStorageFactoryX2Vtbl, IDStorageFileVtbl, IDStorageQueueVtbl, IDStorageQueueX2Vtbl,
    IDStorageStatusArrayVtbl, IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FACTORY_X,
    IID_IDSTORAGE_FACTORY_X1, IID_IDSTORAGE_FACTORY_X2, IID_IDSTORAGE_FILE, IID_IDSTORAGE_QUEUE,
    IID_IDSTORAGE_QUEUE_X, IID_IDSTORAGE_QUEUE_X1, IID_IDSTORAGE_QUEUE_X2,
    IID_IDSTORAGE_STATUS_ARRAY, IID_IUNKNOWN, MAX_DSTORAGE_REQUEST_BYTES, format_riid,
    query_interface_checked,
};
use super::execute::{bcpack_tables, snapshot_page_array};
use super::telemetry::{
    TELEMETRY_EVENT_ENQUEUED, TELEMETRY_EVENT_FAILED, TELEMETRY_EVENT_SIGNALED,
    TELEMETRY_SIGNAL_ENQUEUED, TELEMETRY_SIGNAL_FAILED, TELEMETRY_SIGNAL_SIGNALED,
    TELEMETRY_STATUS_COMPLETED_ERR, TELEMETRY_STATUS_COMPLETED_OK, TELEMETRY_STATUS_ENQUEUED,
    record_bcpack_enqueue, record_queue_depth, record_submit_to_completion_duration,
};
use super::worker::{SegmentRequest, apply_segment_outcome, execute_request_segment};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FactoryFlavor {
    Windows,
    Xbox,
}

#[repr(C)]
pub(super) struct DStorageFactoryObject {
    pub(super) lp_vtbl: *const c_void,
    pub(super) refcount: AtomicU32,
    pub(super) flavor: FactoryFlavor,
    pub(super) vfs: Arc<dyn TitleVfs>,
}

#[repr(C)]
pub(super) struct DStorageFileObject {
    pub(super) lp_vtbl: *const IDStorageFileVtbl,
    pub(super) refcount: AtomicU32,
    pub(super) vfs: Arc<dyn TitleVfs>,
    pub(super) handle: VfsFileHandle,
    pub(super) file_size: u64,
    pub(super) closed: AtomicBool,
}

#[derive(Clone, Copy)]
pub(super) struct StatusEntry {
    pub(super) complete: bool,
    pub(super) hresult: i32,
}

#[repr(C)]
pub(super) struct DStorageStatusArrayObject {
    pub(super) lp_vtbl: *const IDStorageStatusArrayVtbl,
    pub(super) refcount: AtomicU32,
    pub(super) entries: Mutex<Vec<StatusEntry>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DStorageRequestResult {
    pub(super) hr: i32,
    pub(super) reason: &'static str,
    pub(super) detail: u64,
}

impl DStorageRequestResult {
    pub(super) const OK: Self = Self {
        hr: S_OK,
        reason: "ok",
        detail: 0,
    };

    pub(super) const fn err(hr: i32, reason: &'static str, detail: u64) -> Self {
        Self { hr, reason, detail }
    }
}

pub(super) struct QueuedRequestXbox {
    pub(super) req: DStorageRequestXbox,
    pub(super) dst_pages: Option<Vec<u64>>,
    pub(super) dst_page_offset: usize,
    pub(super) src_pages: Option<Vec<u64>>,
    pub(super) src_page_offset: usize,
    pub(super) enqueue_error: Option<DStorageRequestResult>,
    pub(super) bcpack_tables: Option<Arc<BcPackTableSet>>,
}

/// Public Win64 COM vtable slot index for `IUnknown::AddRef` (`+0x08`).
pub(super) const COM_SLOT_ADD_REF: usize = 1;
/// Public Win64 COM vtable slot index for `IUnknown::Release` (`+0x10`).
pub(super) const COM_SLOT_RELEASE: usize = 2;
/// Public Win64 COM vtable slot index for `ID3D12Fence::Signal` (`+0x50`).
pub(super) const ID3D12_FENCE_SLOT_SIGNAL: usize = 10;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(COM_SLOT_ADD_REF * std::mem::size_of::<usize>() == 0x08);
    assert!(COM_SLOT_RELEASE * std::mem::size_of::<usize>() == 0x10);
    assert!(ID3D12_FENCE_SLOT_SIGNAL * std::mem::size_of::<usize>() == 0x50);
};

/// Read a COM vtable slot address safely without forming references over null slots.
unsafe fn read_vtbl_slot(obj_addr: usize, slot_index: usize) -> usize {
    if obj_addr == 0 {
        return 0;
    }
    // SAFETY: caller guarantees `obj_addr` points to a live COM interface with a vtable pointer.
    let vtbl_addr = unsafe { std::ptr::read_unaligned(obj_addr as *const usize) };
    if vtbl_addr == 0 {
        return 0;
    }
    let Some(byte_offset) = slot_index.checked_mul(std::mem::size_of::<usize>()) else {
        return 0;
    };
    let Some(slot_addr) = vtbl_addr.checked_add(byte_offset) else {
        return 0;
    };
    // SAFETY: `slot_index` is within the public COM interface vtable layout.
    unsafe { std::ptr::read_unaligned(slot_addr as *const usize) }
}

/// Invoke `IUnknown::AddRef` (slot 1 / `+0x08`) on a COM object if its vtable and slot are valid.
///
/// Returns `true` when `AddRef` was invoked and must be balanced by [`invoke_com_release`].
unsafe fn invoke_com_add_ref(obj_addr: usize) -> bool {
    // SAFETY: caller guarantees `obj_addr` points to a live COM interface when non-zero.
    let fn_addr = unsafe { read_vtbl_slot(obj_addr, COM_SLOT_ADD_REF) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return false;
    }
    type AddRefFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    // SAFETY: slot 1 (`+0x08`) matches `IUnknown::AddRef(this) -> u32`.
    let f: AddRefFn = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::seh::lookup_module_base_for_pc(fn_addr)
        .map(|_| crate::tls_bridge::GuestTlsExecScope::enter());
    let _ = unsafe { f(obj_addr as *mut c_void) };
    true
}

/// Invoke `IUnknown::Release` (slot 2 / `+0x10`) on a COM object if its vtable and slot are valid.
unsafe fn invoke_com_release(obj_addr: usize) {
    // SAFETY: caller guarantees `obj_addr` points to a live COM interface when non-zero.
    let fn_addr = unsafe { read_vtbl_slot(obj_addr, COM_SLOT_RELEASE) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    // SAFETY: slot 2 (`+0x10`) matches `IUnknown::Release(this) -> u32`.
    let f: ReleaseFn = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::seh::lookup_module_base_for_pc(fn_addr)
        .map(|_| crate::tls_bridge::GuestTlsExecScope::enter());
    let _ = unsafe { f(obj_addr as *mut c_void) };
}

/// Invoke `ID3D12Fence::Signal` (slot 10 / `+0x50`) on a COM fence if its vtable and slot are valid.
///
/// Returns `Some(hr)` when invoked, or `None` if the vtable/slot is null or uncallable.
unsafe fn invoke_fence_signal(fence_addr: usize, value: u64) -> Option<i32> {
    // SAFETY: caller guarantees `fence_addr` points to a live COM interface when non-zero.
    let fn_addr = unsafe { read_vtbl_slot(fence_addr, ID3D12_FENCE_SLOT_SIGNAL) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return None;
    }
    type SignalFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64) -> i32);
    // SAFETY: slot 10 (`+0x50`) matches `ID3D12Fence::Signal(this, value) -> HRESULT`.
    let f: SignalFn = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::seh::lookup_module_base_for_pc(fn_addr)
        .map(|_| crate::tls_bridge::GuestTlsExecScope::enter());
    Some(unsafe { f(fence_addr as *mut c_void, value) })
}

fn release_queued_ops(ops: Vec<QueuedOp>) {
    for op in ops {
        if let QueuedOp::Signal {
            fence,
            ref_held: true,
            ..
        } = op
        {
            // SAFETY: `fence` had `IUnknown::AddRef` invoked on enqueue and has not been released.
            unsafe { invoke_com_release(fence) };
        }
    }
}

pub(super) enum QueuedOp {
    Request(DStorageRequest),
    RequestXbox(QueuedRequestXbox),
    Status {
        array: usize,
        index: u32,
    },
    Signal {
        fence: usize,
        value: u64,
        ref_held: bool,
    },
    SetEvent(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum QueueFlavor {
    Windows,
    Xbox,
    Xbox1,
}

#[derive(Default)]
pub(super) struct QueueErrorState {
    pub(super) record: DStorageErrorRecord,
    pub(super) error_events: Vec<u64>,
}

#[repr(C)]
pub(super) struct DStorageQueueObject {
    pub(super) lp_vtbl: *const c_void,
    pub(super) refcount: AtomicU32,
    pub(super) flavor: QueueFlavor,
    pub(super) desc: DStorageQueueDesc,
    pub(super) options: u64,
    pub(super) closed: AtomicBool,
    pub(super) pending: Mutex<Vec<QueuedOp>>,
    pub(super) error_state: Mutex<QueueErrorState>,
}

impl Drop for DStorageQueueObject {
    fn drop(&mut self) {
        let drained = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        release_queued_ops(drained);
    }
}

unsafe fn read_utf16_z(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut units = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: guest passed NUL-terminated UTF-16 string pointer.
        let ch = unsafe { *ptr.add(i) };
        if ch == 0 {
            break;
        }
        units.push(ch);
        i += 1;
        if i > 32_768 {
            return None;
        }
    }
    String::from_utf16(&units).ok()
}

// ============================================================================
// IDStorageFactory
// ============================================================================

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::QueryInterface(riid={riid_str}, ppv=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    if this.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::QueryInterface(riid={riid_str}) -> {E_INVALIDARG:#x}"
            ));
        }
        return E_INVALIDARG;
    }
    if riid.is_null() {
        // SAFETY: `ppv` is non-null and writable.
        unsafe { *ppv = std::ptr::null_mut() };
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::QueryInterface(riid=<null>) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `DStorageFactoryObject`.
    let factory = unsafe { &*(this as *const DStorageFactoryObject) };
    let supported: &[[u8; 16]] = match factory.flavor {
        FactoryFlavor::Windows => &[IID_IUNKNOWN, IID_IDSTORAGE_FACTORY],
        FactoryFlavor::Xbox => &[
            IID_IUNKNOWN,
            IID_IDSTORAGE_FACTORY_X,
            IID_IDSTORAGE_FACTORY_X1,
            IID_IDSTORAGE_FACTORY_X2,
        ],
    };
    // SAFETY: `this`, `riid`, and `ppv` were validated above.
    let hr = unsafe { query_interface_checked(this, riid, ppv, supported, factory_add_ref) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::QueryInterface(riid={riid_str}) -> {hr:#x}"
        ));
    }
    hr
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFactoryObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFactoryObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe {
            drop(Box::from_raw(this as *mut DStorageFactoryObject));
        }
        0
    } else {
        prev - 1
    }
}
}

pub(super) unsafe fn create_queue_impl(
    flavor: QueueFlavor,
    q_desc: DStorageQueueDesc,
    options: u64,
    ppv: *mut *mut c_void,
) -> *mut c_void {
    let lp_vtbl = match flavor {
        QueueFlavor::Windows => dstorage_queue_vtbl() as *const IDStorageQueueVtbl as *const c_void,
        QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
            dstorage_queue_x2_vtbl() as *const IDStorageQueueX2Vtbl as *const c_void
        }
    };
    let queue = Box::new(DStorageQueueObject {
        lp_vtbl,
        refcount: AtomicU32::new(1),
        flavor,
        desc: q_desc,
        options,
        closed: AtomicBool::new(false),
        pending: Mutex::new(Vec::new()),
        error_state: Mutex::new(QueueErrorState::default()),
    });
    let ptr = Box::into_raw(queue) as *mut c_void;
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = ptr;
    }
    ptr
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_create_queue(
    this: *mut c_void,
    desc: *const DStorageQueueDesc,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || desc.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::CreateQueue() -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `desc` is non-null and readable.
    let q_desc = unsafe { *desc };
    let ptr = unsafe { create_queue_impl(QueueFlavor::Windows, q_desc, 0, ppv) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::CreateQueue(source_type={}, capacity={}, priority={}, riid={riid_str}) -> S_OK ({:#x})",
            q_desc.source_type, q_desc.capacity, q_desc.priority, ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_create_queue_xbox(
    this: *mut c_void,
    desc: *const DStorageQueueDescXbox,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || desc.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactoryX::CreateQueue() -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `desc` is non-null and readable.
    let dx = unsafe { *desc };
    let q_desc = DStorageQueueDesc {
        source_type: dx.source_type,
        capacity: dx.capacity,
        priority: dx.priority,
        name: dx.name,
        device: std::ptr::null_mut(),
    };
    let ptr = unsafe { create_queue_impl(QueueFlavor::Xbox, q_desc, 0, ppv) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX::CreateQueue(source_type={}, capacity={}, priority={}, riid={riid_str}) -> S_OK ({:#x})",
            dx.source_type, dx.capacity, dx.priority, ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_open_file(
    this: *mut c_void,
    path: *const u16,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || path.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=<null>) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `DStorageFactoryObject`.
    let factory = unsafe { &*(this as *const DStorageFactoryObject) };
    let Some(raw_path) = (unsafe { read_utf16_z(path) }) else {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=<invalid-utf16>) -> {E_INVALIDARG:#x}"
            ));
        }
        return E_INVALIDARG;
    };
    let Ok(norm_path) = translate_guest_path(&raw_path) else {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=\"{raw_path}\") -> {E_FILE_NOT_FOUND:#x}"
            ));
        }
        return E_FILE_NOT_FOUND;
    };
    let Ok(handle) = factory.vfs.open(&norm_path) else {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=\"{norm_path}\") -> {E_FILE_NOT_FOUND:#x}"
            ));
        }
        return E_FILE_NOT_FOUND;
    };
    let file_size = factory
        .vfs
        .stat(&norm_path)
        .map(|m| m.size)
        .unwrap_or_else(|_| handle.size());

    let file = Box::new(DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs: Arc::clone(&factory.vfs),
        handle,
        file_size,
        closed: AtomicBool::new(false),
    });
    let ptr = Box::into_raw(file) as *mut c_void;
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = ptr;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::OpenFile(path=\"{norm_path}\", riid={riid_str}) -> S_OK ({:#x})",
            ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_create_status_array(
    _this: *mut c_void,
    capacity: u32,
    _name: *const u8,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::CreateStatusArray(capacity={capacity}, ppv=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    if capacity == 0 {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::CreateStatusArray(capacity=0) -> {E_INVALIDARG:#x}"
            ));
        }
        return E_INVALIDARG;
    }
    let arr = Box::new(DStorageStatusArrayObject {
        lp_vtbl: dstorage_status_array_vtbl(),
        refcount: AtomicU32::new(1),
        entries: Mutex::new(vec![
            StatusEntry {
                complete: false,
                hresult: S_OK,
            };
            capacity as usize
        ]),
    });
    let ptr = Box::into_raw(arr) as *mut c_void;
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = ptr;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::CreateStatusArray(capacity={capacity}, riid={riid_str}) -> S_OK ({:#x})",
            ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_set_debug_flags(_this: *mut c_void, flags: u32) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("IDStorageFactory::SetDebugFlags(flags={flags:#x})"));
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_set_staging_buffer_size(_this: *mut c_void, size: u32) -> i32 {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::SetStagingBufferSize(size={size}) -> S_OK"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_set_cpu_affinity(_this: *mut c_void, affinity: u64) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX::SetCpuAffinity(affinity={affinity:#x})"
        ));
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_stats(this: *mut c_void, stats: *mut DStorageStats) {
    if this.is_null() || stats.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactoryX1::GetStats(stats={:#x}) -> <null>",
                stats as usize
            ));
        }
        return;
    }
    // SAFETY: `stats` is non-null and writable.
    unsafe {
        *stats = DStorageStats::default();
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX1::GetStats(stats={:#x})",
            stats as usize
        ));
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn factory_create_queue1(
    this: *mut c_void,
    desc: *const DStorageQueueDesc1,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || desc.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactoryX2::CreateQueue1() -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `desc` is non-null and readable.
    let d1 = unsafe { *desc };
    let q_desc = DStorageQueueDesc {
        source_type: d1.source_type,
        capacity: d1.capacity,
        priority: d1.priority,
        name: d1.name,
        device: std::ptr::null_mut(),
    };
    let ptr = unsafe { create_queue_impl(QueueFlavor::Xbox1, q_desc, d1.options, ppv) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX2::CreateQueue1(source_type={}, capacity={}, priority={}, options={:#x}, riid={riid_str}) -> S_OK ({:#x})",
            d1.source_type, d1.capacity, d1.priority, d1.options, ptr as usize
        ));
    }
    S_OK
}
}

pub(super) fn dstorage_factory_vtbl() -> &'static IDStorageFactoryVtbl {
    static VTBL: std::sync::OnceLock<IDStorageFactoryVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageFactoryVtbl {
            query_interface: factory_query_interface,
            add_ref: factory_add_ref,
            release: factory_release,
            create_queue: factory_create_queue,
            open_file: factory_open_file,
            create_status_array: factory_create_status_array,
            set_debug_flags: factory_set_debug_flags,
            set_staging_buffer_size: factory_set_staging_buffer_size,
        };
        // SAFETY: `IDStorageFactoryVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

pub(super) fn dstorage_factory_x2_vtbl() -> &'static IDStorageFactoryX2Vtbl {
    static VTBL: std::sync::OnceLock<IDStorageFactoryX2Vtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageFactoryX2Vtbl {
            query_interface: factory_query_interface,
            add_ref: factory_add_ref,
            release: factory_release,
            create_queue: factory_create_queue_xbox,
            open_file: factory_open_file,
            create_status_array: factory_create_status_array,
            set_cpu_affinity: factory_set_cpu_affinity,
            set_debug_flags: factory_set_debug_flags,
            set_staging_buffer_size: factory_set_staging_buffer_size,
            get_stats: factory_get_stats,
            create_queue1: factory_create_queue1,
        };
        // SAFETY: `IDStorageFactoryX2Vtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// IDStorageFile
// ============================================================================

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn file_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `this`, `riid`, and `ppv` are forwarded directly to `query_interface_checked`.
    unsafe {
        query_interface_checked(
            this,
            riid,
            ppv,
            &[IID_IUNKNOWN, IID_IDSTORAGE_FILE],
            file_add_ref,
        )
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn file_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn file_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe {
            drop(Box::from_raw(this as *mut DStorageFileObject));
        }
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn file_close(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("IDStorageFile::Close(this={:#x})", this as usize));
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    obj.closed.store(true, Ordering::Release);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn file_get_file_information(
    this: *mut c_void,
    info: *mut ByHandleFileInformation,
) -> i32 {
    if this.is_null() || info.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFile::GetFileInformation(this={:#x}, info={:#x}) -> {E_POINTER:#x}",
                this as usize, info as usize
            ));
        }
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    if obj.closed.load(Ordering::Acquire) {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFile::GetFileInformation(this={:#x}) -> {E_INVALIDARG:#x}",
                this as usize
            ));
        }
        return E_INVALIDARG;
    }
    let out = ByHandleFileInformation {
        dw_file_attributes: 1, // FILE_ATTRIBUTE_READONLY
        n_file_size_high: (obj.file_size >> 32) as u32,
        n_file_size_low: obj.file_size as u32,
        n_number_of_links: 1,
        ..Default::default()
    };
    // SAFETY: `info` is non-null and writable.
    unsafe {
        *info = out;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFile::GetFileInformation(this={:#x}, size={}) -> S_OK",
            this as usize, obj.file_size
        ));
    }
    S_OK
}
}

pub(super) fn dstorage_file_vtbl() -> &'static IDStorageFileVtbl {
    static VTBL: std::sync::OnceLock<IDStorageFileVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageFileVtbl {
            query_interface: file_query_interface,
            add_ref: file_add_ref,
            release: file_release,
            close: file_close,
            get_file_information: file_get_file_information,
        };
        // SAFETY: `IDStorageFileVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// IDStorageStatusArray
// ============================================================================

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn status_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `this`, `riid`, and `ppv` are forwarded directly to `query_interface_checked`.
    unsafe {
        query_interface_checked(
            this,
            riid,
            ppv,
            &[IID_IUNKNOWN, IID_IDSTORAGE_STATUS_ARRAY],
            status_add_ref,
        )
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn status_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn status_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe {
            drop(Box::from_raw(this as *mut DStorageStatusArrayObject));
        }
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn status_is_complete(this: *mut c_void, index: u32) -> bool {
    if this.is_null() {
        return false;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let guard = obj.entries.lock().unwrap_or_else(|e| e.into_inner());
    guard.get(index as usize).is_some_and(|e| e.complete)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn status_get_hresult(this: *mut c_void, index: u32) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let hr = {
        let guard = obj.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(index as usize)
            .map_or(E_INVALIDARG, |e| e.hresult)
    };
    if hr < 0
        && crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::DStorageStatusError)
    {
        crate::trace::record_hle_call(format!(
            "IDStorageStatusArray::GetHResult(this={:#x}, index={index}) -> {hr:#x}",
            this as usize
        ));
    }
    hr
}
}

pub(super) fn dstorage_status_array_vtbl() -> &'static IDStorageStatusArrayVtbl {
    static VTBL: std::sync::OnceLock<IDStorageStatusArrayVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageStatusArrayVtbl {
            query_interface: status_query_interface,
            add_ref: status_add_ref,
            release: status_release,
            is_complete: status_is_complete,
            get_hresult: status_get_hresult,
        };
        // SAFETY: `IDStorageStatusArrayVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// IDStorageQueue
// ============================================================================

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is non-null and points to a live `DStorageQueueObject`.
    let queue = unsafe { &*(this as *const DStorageQueueObject) };
    let supported: &[[u8; 16]] = match queue.flavor {
        QueueFlavor::Windows => &[IID_IUNKNOWN, IID_IDSTORAGE_QUEUE],
        QueueFlavor::Xbox | QueueFlavor::Xbox1 => &[
            IID_IUNKNOWN,
            IID_IDSTORAGE_QUEUE_X,
            IID_IDSTORAGE_QUEUE_X1,
            IID_IDSTORAGE_QUEUE_X2,
        ],
    };
    // SAFETY: `this`, `riid`, and `ppv` satisfy `query_interface_checked` preconditions.
    unsafe { query_interface_checked(this, riid, ppv, supported, queue_add_ref) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let drained = {
            let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        release_queued_ops(drained);
        unsafe {
            drop(Box::from_raw(this as *mut DStorageQueueObject));
        }
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_enqueue_request(this: *mut c_void, request: *const DStorageRequest) {
    if this.is_null() || request.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `request` is non-null and readable.
    let req = unsafe { *request };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueRequest(this={:#x}, src={}, dst={}, uncompressed_size={}, tag={:#x})",
            this as usize,
            req.options.source_type(),
            req.options.destination_type(),
            req.uncompressed_size,
            req.cancellation_tag
        ));
    }
    let depth = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(QueuedOp::Request(req));
        guard.len() as u64
    };
    record_queue_depth(depth);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_enqueue_request_xbox(
    this: *mut c_void,
    request: *const DStorageRequestXbox,
) {
    if this.is_null() || request.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `request` is non-null and readable.
    let req = unsafe { *request };
    let opts = req.options;
    let mut dst_pages = None;
    let mut dst_page_offset = 0usize;
    let mut src_pages = None;
    let mut src_page_offset = 0usize;
    let mut enqueue_error = None;

    if opts.swizzle_mode() == 0 {
        let dst_len = req.destination_size as usize;
        let src_len = req.source_size as usize;
        if dst_len > MAX_DSTORAGE_REQUEST_BYTES || src_len > MAX_DSTORAGE_REQUEST_BYTES {
            let bad = if dst_len > MAX_DSTORAGE_REQUEST_BYTES {
                dst_len
            } else {
                src_len
            };
            enqueue_error = Some(DStorageRequestResult::err(
                E_INVALIDARG,
                "enqueue_size_too_large",
                bad as u64,
            ));
        } else {
            if opts.destination_is_physical_pages() {
                // SAFETY: `destination.pages` is active when `destination_is_physical_pages()` is set.
                let pages = unsafe { req.destination.pages };
                dst_page_offset = pages.destination_page_offset as usize;
                match snapshot_page_array(
                    pages.destination_page_array,
                    pages.destination_page_offset,
                    dst_len,
                ) {
                    Ok(v) => dst_pages = Some(v),
                    Err(err) => enqueue_error = Some(err),
                }
            }
            if enqueue_error.is_none() && opts.source_is_physical_pages() {
                // SAFETY: `source.pages` is active when `source_is_physical_pages()` is set.
                let pages = unsafe { req.source.pages };
                src_page_offset = pages.source_page_offset as usize;
                match snapshot_page_array(
                    pages.source_page_array,
                    pages.source_page_offset,
                    src_len,
                ) {
                    Ok(v) => src_pages = Some(v),
                    Err(err) => enqueue_error = Some(err),
                }
            }
        }
    }

    if crate::trace::hle_trace_stderr_enabled() {
        let src_off = if opts.source_is_physical_pages() {
            // SAFETY: `source.pages` is active when `source_is_physical_pages()` is set.
            unsafe { u64::from(req.source.pages.source_page_offset) }
        } else if opts.source_type() == 0 {
            // SAFETY: `source.file` is active when `source_type == 0` and
            // `!opts.source_is_physical_pages()`.
            unsafe { req.source.file.file_offset }
        } else {
            // SAFETY: `source.source` is active when `source_type == 1` and
            // `!opts.source_is_physical_pages()`.
            unsafe { req.source.source as u64 }
        };
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX::EnqueueRequest(this={:#x}, opts={:#x}, src_type={}, zlib={}, bcpack={}, swizzle={}, dst_phys={}, src_phys={}, dst_size={}, src_off={:#x}, src_size={}, tag={:#x})",
            this as usize,
            opts.as_u64,
            opts.source_type(),
            opts.zlib_decompress(),
            opts.bcpack_mode(),
            opts.swizzle_mode(),
            opts.destination_is_physical_pages(),
            opts.source_is_physical_pages(),
            req.destination_size,
            src_off,
            req.source_size,
            req.cancellation_tag
        ));
    }
    let queued_bcpack_tables = if opts.bcpack_mode() != 0 {
        bcpack_tables()
    } else {
        None
    };
    let depth = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            None
        } else {
            guard.push(QueuedOp::RequestXbox(QueuedRequestXbox {
                req,
                dst_pages,
                dst_page_offset,
                src_pages,
                src_page_offset,
                enqueue_error,
                bcpack_tables: queued_bcpack_tables,
            }));
            Some(guard.len() as u64)
        }
    };
    if let Some(depth) = depth {
        record_queue_depth(depth);
        if opts.bcpack_mode() != 0 {
            record_bcpack_enqueue(&req);
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_enqueue_status(
    this: *mut c_void,
    status_array: *mut c_void,
    index: u32,
) {
    if this.is_null() || status_array.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueStatus(this={:#x}, status_array={:#x}, index={index})",
            this as usize, status_array as usize
        ));
    }
    let depth = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            None
        } else {
            guard.push(QueuedOp::Status {
                array: status_array as usize,
                index,
            });
            Some(guard.len() as u64)
        }
    };
    if let Some(depth) = depth {
        record_queue_depth(depth);
        TELEMETRY_STATUS_ENQUEUED.fetch_add(1, Ordering::Relaxed);
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_enqueue_signal(this: *mut c_void, fence: *mut c_void, value: u64) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueSignal(this={:#x}, fence={:#x}, value={value})",
            this as usize, fence as usize
        ));
    }
    if this.is_null() || fence.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    let fence_addr = fence as usize;
    // SAFETY: `fence` is a non-null COM `ID3D12Fence*` supplied by the caller.
    let ref_held = unsafe { invoke_com_add_ref(fence_addr) };
    let depth = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            None
        } else {
            guard.push(QueuedOp::Signal {
                fence: fence_addr,
                value,
                ref_held,
            });
            Some(guard.len() as u64)
        }
    };
    if let Some(depth) = depth {
        record_queue_depth(depth);
        TELEMETRY_SIGNAL_ENQUEUED.fetch_add(1, Ordering::Relaxed);
    } else if ref_held {
        // Queue closed concurrently between the pre-check and acquiring `pending`.
        // SAFETY: balances the `IUnknown::AddRef` invoked above.
        unsafe { invoke_com_release(fence_addr) };
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_enqueue_set_event(this: *mut c_void, handle: *mut c_void) {
    if this.is_null() || handle.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueSetEvent(this={:#x}, handle={:#x})",
            this as usize, handle as usize
        ));
    }
    let depth = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            None
        } else {
            guard.push(QueuedOp::SetEvent(handle as usize));
            Some(guard.len() as u64)
        }
    };
    if let Some(depth) = depth {
        record_queue_depth(depth);
        TELEMETRY_EVENT_ENQUEUED.fetch_add(1, Ordering::Relaxed);
    }
}
}

pub(super) fn record_request_failure(obj: &DStorageQueueObject, hr: i32, cancellation_tag: u64) {
    let mut state = obj.error_state.lock().unwrap_or_else(|e| e.into_inner());
    if state.record.failure_count == 0 {
        state.record.first_failure_hresult = hr;
        state.record.first_failure_command_type = 0;
        state.record.failed_request_tag = cancellation_tag;
    }
    state.record.failure_count = state.record.failure_count.saturating_add(1);
    if let Some(ctx) = KernelContext::current() {
        state.error_events.retain(|&h| ctx.set_event(h).is_ok());
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_submit(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    let ops = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    let submit_started = std::time::Instant::now();
    let op_count = ops.len();
    let this_addr = this as usize;
    let parent_ctx = KernelContext::current();
    let mut ok_count = 0usize;
    let mut fail_count = 0usize;
    let mut first_hr = S_OK;
    let mut batch_hr = S_OK;
    let mut segment: Vec<SegmentRequest> = Vec::new();
    let mut had_requests = false;
    let mut saw_completion_barrier = false;

    for op in ops {
        match op {
            QueuedOp::Request(req) => {
                had_requests = true;
                segment.push(SegmentRequest::Windows(req));
            }
            QueuedOp::RequestXbox(req) => {
                had_requests = true;
                segment.push(SegmentRequest::Xbox(req));
            }
            barrier => {
                if !segment.is_empty() {
                    let pending_seg = std::mem::take(&mut segment);
                    for outcome in execute_request_segment(pending_seg, parent_ctx.as_ref()) {
                        apply_segment_outcome(
                            obj,
                            this_addr,
                            &mut ok_count,
                            &mut fail_count,
                            &mut first_hr,
                            &mut batch_hr,
                            outcome,
                        );
                    }
                }
                match barrier {
                    QueuedOp::Status { array, index } => {
                        if array != 0 {
                            // SAFETY: `array` is a live `DStorageStatusArrayObject`.
                            let arr = unsafe { &*(array as *const DStorageStatusArrayObject) };
                            let mut guard = arr.entries.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(slot) = guard.get_mut(index as usize) {
                                slot.complete = true;
                                slot.hresult = batch_hr;
                                if batch_hr >= 0 {
                                    TELEMETRY_STATUS_COMPLETED_OK.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    TELEMETRY_STATUS_COMPLETED_ERR.fetch_add(1, Ordering::Relaxed);
                                }
                            } else {
                                TELEMETRY_STATUS_COMPLETED_ERR.fetch_add(1, Ordering::Relaxed);
                            }
                        } else {
                            TELEMETRY_STATUS_COMPLETED_ERR.fetch_add(1, Ordering::Relaxed);
                        }
                        batch_hr = S_OK;
                        saw_completion_barrier = true;
                        record_submit_to_completion_duration(submit_started.elapsed());
                    }
                    QueuedOp::Signal {
                        fence,
                        value,
                        ref_held,
                    } => {
                        // SAFETY: `fence` is held alive by the `AddRef` acquired on enqueue (when valid).
                        match unsafe { invoke_fence_signal(fence, value) } {
                            Some(hr) if hr >= 0 => {
                                TELEMETRY_SIGNAL_SIGNALED.fetch_add(1, Ordering::Relaxed);
                            }
                            _ => {
                                TELEMETRY_SIGNAL_FAILED.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if ref_held {
                            // SAFETY: balances the `IUnknown::AddRef` invoked in `queue_enqueue_signal`.
                            unsafe { invoke_com_release(fence) };
                        }
                        saw_completion_barrier = true;
                        record_submit_to_completion_duration(submit_started.elapsed());
                    }
                    QueuedOp::SetEvent(handle) => {
                        let ok = parent_ctx
                            .as_ref()
                            .is_some_and(|ctx| ctx.set_event(handle as u64).is_ok());
                        if ok {
                            TELEMETRY_EVENT_SIGNALED.fetch_add(1, Ordering::Relaxed);
                        } else {
                            TELEMETRY_EVENT_FAILED.fetch_add(1, Ordering::Relaxed);
                        }
                        saw_completion_barrier = true;
                        record_submit_to_completion_duration(submit_started.elapsed());
                    }
                    QueuedOp::Request(_) | QueuedOp::RequestXbox(_) => unreachable!(),
                }
            }
        }
    }
    if !segment.is_empty() {
        for outcome in execute_request_segment(segment, parent_ctx.as_ref()) {
            apply_segment_outcome(
                obj,
                this_addr,
                &mut ok_count,
                &mut fail_count,
                &mut first_hr,
                &mut batch_hr,
                outcome,
            );
        }
    }
    if had_requests && !saw_completion_barrier {
        record_submit_to_completion_duration(submit_started.elapsed());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::Submit(this={this_addr:#x}, ops={op_count}, ok={ok_count}, fail={fail_count}, first_hr={first_hr:#x})"
        ));
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_cancel_requests_with_tag(this: *mut c_void, mask: u64, value: u64) {
    if this.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|op| match op {
        QueuedOp::Request(req) => (req.cancellation_tag & mask) != value,
        QueuedOp::RequestXbox(req) => (req.req.cancellation_tag & mask) != value,
        QueuedOp::Status { .. } | QueuedOp::Signal { .. } | QueuedOp::SetEvent(_) => true,
    });
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_close(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("IDStorageQueue::Close(this={:#x})", this as usize));
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let drained = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        obj.closed.store(true, Ordering::Release);
        std::mem::take(&mut *guard)
    };
    release_queued_ops(drained);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_retrieve_error_record(
    this: *mut c_void,
    record: *mut DStorageErrorRecord,
) {
    if this.is_null() || record.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut state = obj.error_state.lock().unwrap_or_else(|e| e.into_inner());
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::RetrieveErrorRecord(this={:#x}, failure_count={})",
            this as usize, state.record.failure_count
        ));
    }
    // SAFETY: `record` is non-null and writable.
    unsafe {
        *record = state.record;
    }
    state.record = DStorageErrorRecord::default();
    if let Some(ctx) = KernelContext::current() {
        state.error_events.retain(|&h| ctx.reset_event(h).is_ok());
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_get_error_event(this: *mut c_void) -> *mut c_void {
    if this.is_null() {
        return std::ptr::null_mut();
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut state = obj.error_state.lock().unwrap_or_else(|e| e.into_inner());
    let handle = if let Some(ctx) = KernelContext::current() {
        let signalled = state.record.failure_count > 0;
        let h = ctx.create_event(true, signalled);
        state.error_events.push(h);
        h as usize
    } else {
        0
    };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX::GetErrorEvent(this={:#x}) -> {handle:#x}",
            this as usize
        ));
    }
    handle as *mut c_void
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_query(this: *mut c_void, info: *mut DStorageQueueInfo) {
    if this.is_null() || info.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let pending_len = obj.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    let empty = obj.desc.capacity.saturating_sub(pending_len as u16);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::Query(this={:#x}, empty_slots={empty})",
            this as usize
        ));
    }
    let out = DStorageQueueInfo {
        desc: obj.desc,
        empty_slot_count: empty,
        request_count_until_auto_submit: obj.desc.capacity,
    };
    // SAFETY: `info` is non-null and writable for `DStorageQueueInfo` (40 bytes).
    unsafe {
        *info = out;
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_query_xbox(this: *mut c_void, info: *mut DStorageQueueInfoXbox) {
    if this.is_null() || info.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let pending_len = obj.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    let empty = obj.desc.capacity.saturating_sub(pending_len as u16);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX::Query(this={:#x}, empty_slots={empty})",
            this as usize
        ));
    }
    let out = DStorageQueueInfoXbox {
        desc: DStorageQueueDescXbox {
            source_type: obj.desc.source_type,
            capacity: obj.desc.capacity,
            priority: obj.desc.priority,
            name: obj.desc.name,
        },
        empty_slot_count: empty,
        request_count_until_auto_submit: obj.desc.capacity,
    };
    // SAFETY: `info` is non-null and writable for `DStorageQueueInfoXbox` (32 bytes).
    unsafe {
        *info = out;
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_query1(this: *mut c_void, info: *mut DStorageQueueInfo1) {
    if this.is_null() || info.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let pending_len = obj.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    let empty = obj.desc.capacity.saturating_sub(pending_len as u16);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX2::Query1(this={:#x}, empty_slots={empty}, options={:#x})",
            this as usize, obj.options
        ));
    }
    let out = DStorageQueueInfo1 {
        desc: DStorageQueueDesc1 {
            source_type: obj.desc.source_type,
            capacity: obj.desc.capacity,
            priority: obj.desc.priority,
            name: obj.desc.name,
            options: obj.options,
        },
        empty_slot_count: empty,
        request_count_until_auto_submit: obj.desc.capacity,
    };
    // SAFETY: `info` is non-null and writable for `DStorageQueueInfo1` (40 bytes).
    unsafe {
        *info = out;
    }
}
}

pub(super) fn dstorage_queue_vtbl() -> &'static IDStorageQueueVtbl {
    static VTBL: std::sync::OnceLock<IDStorageQueueVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageQueueVtbl {
            query_interface: queue_query_interface,
            add_ref: queue_add_ref,
            release: queue_release,
            enqueue_request: queue_enqueue_request,
            enqueue_status: queue_enqueue_status,
            enqueue_signal: queue_enqueue_signal,
            enqueue_set_event: queue_enqueue_set_event,
            submit: queue_submit,
            cancel_requests_with_tag: queue_cancel_requests_with_tag,
            close: queue_close,
            retrieve_error_record: queue_retrieve_error_record,
            query: queue_query,
        };
        // SAFETY: `IDStorageQueueVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

pub(super) fn dstorage_queue_x2_vtbl() -> &'static IDStorageQueueX2Vtbl {
    static VTBL: std::sync::OnceLock<IDStorageQueueX2Vtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageQueueX2Vtbl {
            query_interface: queue_query_interface,
            add_ref: queue_add_ref,
            release: queue_release,
            enqueue_request: queue_enqueue_request_xbox,
            enqueue_status: queue_enqueue_status,
            enqueue_signal: queue_enqueue_signal,
            submit: queue_submit,
            cancel_requests_with_tag: queue_cancel_requests_with_tag,
            close: queue_close,
            get_error_event: queue_get_error_event,
            retrieve_error_record: queue_retrieve_error_record,
            query: queue_query_xbox,
            enqueue_set_event: queue_enqueue_set_event,
            query1: queue_query1,
        };
        // SAFETY: `IDStorageQueueX2Vtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}
