//! `ID3D12QueryHeap` COM object (clean-room Win64 ABI).
//!
//! Public `um/d3d12.h` (Windows SDK 10.0.26100.0) defines
//! `ID3D12QueryHeap : public ID3D12Pageable` with no additional methods beyond
//! `ID3D12DeviceChild::GetDevice` (8 vtable slots, 64 bytes, align 8).
//!
//! Query heap descriptors are validated and stored on [`QueryHeapState`]. All vtable handlers
//! validate `this` against a pointer-value-only live registry before dereferencing.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12QUERY_HEAP,
    IUnknownVtbl, S_OK,
};
use crate::device::ID3D12Device;
use crate::types::{
    D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, D3D12_QUERY_HEAP_TYPE_SO_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_VIDEO_DECODE_STATISTICS,
};

/// Nyxia-local defensive bound on query count accepted in one `CreateQueryHeap` call
/// (not a Windows SDK limit).
pub const MAX_QUERY_HEAP_COUNT: u32 = 1_048_576;

/// Public Windows SDK `D3D12_QUERY_TYPE` constants (`um/d3d12.h`).
pub const D3D12_QUERY_TYPE_OCCLUSION: u32 = 0;
/// Binary occlusion query (`u64`: `0` or `1`).
pub const D3D12_QUERY_TYPE_BINARY_OCCLUSION: u32 = 1;
/// Timestamp query (`u64` ticks scaled to queue timestamp frequency).
pub const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;
/// Pipeline statistics query (`D3D12_QUERY_DATA_PIPELINE_STATISTICS`, 11 × `u64` = 88 bytes).
pub const D3D12_QUERY_TYPE_PIPELINE_STATISTICS: u32 = 3;
/// Stream-output statistics query for stream 0 (`D3D12_QUERY_DATA_SO_STATISTICS`, 16 bytes).
pub const D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0: u32 = 4;
/// Stream-output statistics query for stream 1 (`D3D12_QUERY_DATA_SO_STATISTICS`, 16 bytes).
pub const D3D12_QUERY_TYPE_SO_STATISTICS_STREAM1: u32 = 5;
/// Stream-output statistics query for stream 2 (`D3D12_QUERY_DATA_SO_STATISTICS`, 16 bytes).
pub const D3D12_QUERY_TYPE_SO_STATISTICS_STREAM2: u32 = 6;
/// Stream-output statistics query for stream 3 (`D3D12_QUERY_DATA_SO_STATISTICS`, 16 bytes).
pub const D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3: u32 = 7;
/// Pipeline statistics v1 query (`D3D12_QUERY_DATA_PIPELINE_STATISTICS1`, 14 × `u64` = 112 bytes:
/// 11 base fields + `ASInvocations`, `MSInvocations`, `MSPrimitives`).
pub const D3D12_QUERY_TYPE_PIPELINE_STATISTICS1: u32 = 10;

/// Return the exact public Windows SDK byte size of one resolved entry when `query_type` is
/// compatible with `heap_type`, or `None` otherwise.
#[must_use]
pub const fn query_entry_size_for_heap(
    query_type: u32,
    heap_type: D3D12_QUERY_HEAP_TYPE,
) -> Option<u64> {
    match (query_type, heap_type) {
        (
            D3D12_QUERY_TYPE_OCCLUSION | D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        ) => Some(8),
        (
            D3D12_QUERY_TYPE_TIMESTAMP,
            D3D12_QUERY_HEAP_TYPE_TIMESTAMP | D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
        ) => Some(8),
        (D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS) => {
            Some(88)
        }
        (
            D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0..=D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3,
            D3D12_QUERY_HEAP_TYPE_SO_STATISTICS,
        ) => Some(16),
        (D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1) => {
            Some(112)
        }
        _ => None,
    }
}

/// Returns `true` when `ty` is a valid public `D3D12_QUERY_HEAP_TYPE` discriminant.
///
/// Note that value `6` is unassigned in Windows SDK 10.0.26100.0 `um/d3d12.h`.
#[must_use]
pub const fn is_valid_query_heap_type(ty: D3D12_QUERY_HEAP_TYPE) -> bool {
    matches!(
        ty,
        D3D12_QUERY_HEAP_TYPE_OCCLUSION
            | D3D12_QUERY_HEAP_TYPE_TIMESTAMP
            | D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS
            | D3D12_QUERY_HEAP_TYPE_SO_STATISTICS
            | D3D12_QUERY_HEAP_TYPE_VIDEO_DECODE_STATISTICS
            | D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP
            | D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1
    )
}

/// Validate a Win64 `CreateQueryHeap` descriptor pointer and copy it by value.
///
/// # Safety
/// If `p_desc` is non-null it must point to a readable `D3D12_QUERY_HEAP_DESC`.
pub(crate) unsafe fn validate_query_heap_desc(
    p_desc: *const D3D12_QUERY_HEAP_DESC,
) -> Result<D3D12_QUERY_HEAP_DESC, HRESULT> {
    if p_desc.is_null() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: `p_desc` was checked non-null; `read_unaligned` handles arbitrary guest alignment.
    let desc = unsafe { p_desc.read_unaligned() };
    if !is_valid_query_heap_type(desc.ty) {
        return Err(E_INVALIDARG);
    }
    if desc.count == 0 || desc.count > MAX_QUERY_HEAP_COUNT {
        return Err(E_INVALIDARG);
    }
    Ok(desc)
}

/// `ID3D12QueryHeap` Win64 COM vtable (8 slots, 64 bytes, align 8).
#[repr(C)]
pub struct ID3D12QueryHeapVtbl {
    /// `IUnknown` base (slots 0..=2).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
}

/// Inner state of `ID3D12QueryHeap`.
pub struct QueryHeapState {
    /// Owning `ID3D12Device` (kept alive for `GetDevice`).
    pub device: ComPtr<ID3D12Device>,
    /// Validated descriptor supplied to `CreateQueryHeap`.
    pub desc: D3D12_QUERY_HEAP_DESC,
    com_this: AtomicUsize,
}

impl Drop for QueryHeapState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_live_query_heap(this);
        }
    }
}

impl ComImpl for QueryHeapState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12QUERY_HEAP,
    ];
}

/// `ID3D12QueryHeap` COM object type.
pub type ID3D12QueryHeap = ComObject<ID3D12QueryHeapVtbl, QueryHeapState>;

static ACTIVE_QUERY_HEAPS: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_query_heaps() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_QUERY_HEAPS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_live_query_heap(this: usize) {
    if this == 0 {
        return;
    }
    active_query_heaps()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(this);
}

fn unregister_live_query_heap(this: usize) {
    if this == 0 {
        return;
    }
    active_query_heaps()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&this);
}

/// Return `true` when `this` matches a live registered `ID3D12QueryHeap`.
#[must_use]
pub fn is_live_query_heap(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_query_heaps()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&key)
}

/// Return the descriptor of a live registered `ID3D12QueryHeap`, or `None` if `this` is null
/// or unregistered.
///
/// Holds the `ACTIVE_QUERY_HEAPS` read lock while reading `desc` so a concurrent drop (which
/// takes the write lock in `unregister_live_query_heap`) cannot free `this` mid-read.
#[must_use]
pub fn query_heap_desc(this: *const c_void) -> Option<D3D12_QUERY_HEAP_DESC> {
    let key = this as usize;
    if key == 0 {
        return None;
    }
    let guard = active_query_heaps()
        .read()
        .unwrap_or_else(|p| p.into_inner());
    if !guard.contains(&key) {
        return None;
    }
    // SAFETY: `key` is present in `ACTIVE_QUERY_HEAPS` while the read lock is held, preventing
    // `QueryHeapState::drop` from unregistering or freeing the object during this read.
    let obj = unsafe { ID3D12QueryHeap::from_raw(this as *mut c_void) }?;
    Some(obj.state.desc)
}

static QUERY_HEAP_VTBL: ID3D12QueryHeapVtbl = ID3D12QueryHeapVtbl {
    unknown: IUnknownVtbl {
        query_interface: qheap_query_interface,
        add_ref: qheap_add_ref,
        release: qheap_release,
    },
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: qheap_get_device,
};

/// Construct a new live `ID3D12QueryHeap` COM object.
pub(crate) fn new_query_heap(
    device: ComPtr<ID3D12Device>,
    desc: D3D12_QUERY_HEAP_DESC,
) -> ComPtr<ID3D12QueryHeap> {
    let obj = ComObject::new(
        &QUERY_HEAP_VTBL,
        QueryHeapState {
            device,
            desc,
            com_this: AtomicUsize::new(0),
        },
    );
    let this = obj.as_void_ptr() as usize;
    obj.state.com_this.store(this, Ordering::Release);
    register_live_query_heap(this);
    obj
}

nyxia_guest_fn! {
unsafe extern "win64" fn qheap_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` was checked non-null.
    unsafe { *ppv = std::ptr::null_mut() };
    if !is_live_query_heap(this) || riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` was confirmed live in the query-heap registry and `riid` is non-null.
    unsafe { ID3D12QueryHeap::query_interface(this, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn qheap_add_ref(this: *mut c_void) -> u32 {
    if !is_live_query_heap(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the query-heap registry.
    unsafe { ID3D12QueryHeap::add_ref(this) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn qheap_release(this: *mut c_void) -> u32 {
    if !is_live_query_heap(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the query-heap registry.
    unsafe { ID3D12QueryHeap::release(this) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn qheap_get_device(
    this: *mut c_void,
    riid: *const GUID,
    ppv_device: *mut *mut c_void,
) -> HRESULT {
    if ppv_device.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv_device` was checked non-null.
    unsafe { *ppv_device = std::ptr::null_mut() };
    if !is_live_query_heap(this) || riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` was confirmed live in the query-heap registry.
    let Some(obj) = (unsafe { ID3D12QueryHeap::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let dev = obj.state.device.as_ptr();
    // SAFETY: `obj.state.device` owns a live `ID3D12Device` reference; `riid` and `ppv_device` are
    // checked non-null.
    unsafe {
        let vtbl = *(dev as *const *const IUnknownVtbl);
        ((*vtbl).query_interface)(dev as *mut c_void, riid, ppv_device)
    }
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
