use std::ffi::c_void;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::gdk::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
use crate::win32_extra::GUID;

use super::audio_client::new_audio_client;
use super::helpers::{
    alloc_guest_utf16_z, query_interface_impl, read_guid, read_utf16_z, write_null_ppv,
};
use super::spatial::new_spatial_audio_client;
use super::types::{
    DEVICE_STATE_ACTIVE, E_ACCESSDENIED, E_DATA_FLOW_ALL, E_DATA_FLOW_RENDER, E_NOTFOUND,
    E_OUTOFMEMORY, IID_IAUDIO_CLIENT, IID_IMM_DEVICE, IID_IMM_DEVICE_COLLECTION,
    IID_IMM_DEVICE_ENUMERATOR, IID_IPROPERTY_STORE, IID_ISPATIAL_AUDIO_CLIENT, PropVariant,
    PropertyKey, SYNTHETIC_RENDER_DEVICE_ID,
};

/// COM vtable for `IMMDeviceEnumerator` (8 slots).
#[repr(C)]
pub struct IMMDeviceEnumeratorVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IMMDeviceEnumerator::EnumAudioEndpoints`.
    pub enum_audio_endpoints: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32
    ),
    /// Slot 4: `IMMDeviceEnumerator::GetDefaultAudioEndpoint`.
    pub get_default_audio_endpoint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32
    ),
    /// Slot 5: `IMMDeviceEnumerator::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32
    ),
    /// Slot 6: `IMMDeviceEnumerator::RegisterEndpointNotificationCallback`.
    pub register_endpoint_notification_callback:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
    /// Slot 7: `IMMDeviceEnumerator::UnregisterEndpointNotificationCallback`.
    pub unregister_endpoint_notification_callback:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
}

/// COM vtable for `IMMDeviceCollection` (5 slots).
#[repr(C)]
pub struct IMMDeviceCollectionVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IMMDeviceCollection::GetCount`.
    pub get_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `IMMDeviceCollection::Item`.
    pub item:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
}

/// COM vtable for `IMMDevice` (7 slots).
#[repr(C)]
pub struct IMMDeviceVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IMMDevice::Activate`.
    pub activate: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const GUID,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32
    ),
    /// Slot 4: `IMMDevice::OpenPropertyStore`.
    pub open_property_store:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
    /// Slot 5: `IMMDevice::GetId`.
    pub get_id: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32),
    /// Slot 6: `IMMDevice::GetState`.
    pub get_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
}

/// COM vtable for `IPropertyStore` (8 slots).
#[repr(C)]
pub struct IPropertyStoreVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IPropertyStore::GetCount`.
    pub get_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `IPropertyStore::GetAt`.
    pub get_at:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut PropertyKey) -> i32),
    /// Slot 5: `IPropertyStore::GetValue`.
    pub get_value: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const PropertyKey, *mut PropVariant) -> i32
    ),
    /// Slot 6: `IPropertyStore::SetValue`.
    pub set_value: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const PropertyKey, *const PropVariant) -> i32
    ),
    /// Slot 7: `IPropertyStore::Commit`.
    pub commit: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
}

#[repr(C)]
struct MMDeviceEnumeratorObject {
    vtbl: *const IMMDeviceEnumeratorVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct MMDeviceCollectionObject {
    vtbl: *const IMMDeviceCollectionVtbl,
    ref_count: AtomicU32,
    count: u32,
}

#[repr(C)]
struct MMDeviceObject {
    vtbl: *const IMMDeviceVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct PropertyStoreObject {
    vtbl: *const IPropertyStoreVtbl,
    ref_count: AtomicU32,
}

pub(super) fn new_mm_device_enumerator() -> *mut c_void {
    Box::into_raw(Box::new(MMDeviceEnumeratorObject {
        vtbl: &*MM_DEVICE_ENUMERATOR_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_mm_device_collection(count: u32) -> *mut c_void {
    Box::into_raw(Box::new(MMDeviceCollectionObject {
        vtbl: &*MM_DEVICE_COLLECTION_VTBL,
        ref_count: AtomicU32::new(1),
        count,
    }))
    .cast::<c_void>()
}

fn new_mm_device() -> *mut c_void {
    Box::into_raw(Box::new(MMDeviceObject {
        vtbl: &*MM_DEVICE_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_property_store() -> *mut c_void {
    Box::into_raw(Box::new(PropertyStoreObject {
        vtbl: &*PROPERTY_STORE_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

// ============================================================================
// IMMDeviceEnumerator implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn enum_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, enum_add_ref, |iid| {
            iid == IID_IMM_DEVICE_ENUMERATOR
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceEnumeratorObject`.
    let obj = unsafe { &*this.cast::<MMDeviceEnumeratorObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceEnumeratorObject`.
    let obj = unsafe { &*this.cast::<MMDeviceEnumeratorObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<MMDeviceEnumeratorObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_audio_endpoints(
    _this: *mut c_void,
    data_flow: u32,
    state_mask: u32,
    pp_devices: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_devices) } {
        return E_POINTER;
    }
    if data_flow > E_DATA_FLOW_ALL {
        return E_INVALIDARG;
    }
    let has_render = (data_flow == E_DATA_FLOW_RENDER || data_flow == E_DATA_FLOW_ALL)
        && (state_mask & DEVICE_STATE_ACTIVE) != 0;
    let count = u32::from(has_render);
    // SAFETY: `pp_devices` was verified non-null above.
    unsafe { *pp_devices = new_mm_device_collection(count) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_get_default_audio_endpoint(
    _this: *mut c_void,
    data_flow: u32,
    role: u32,
    pp_endpoint: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_endpoint) } {
        return E_POINTER;
    }
    if data_flow > E_DATA_FLOW_ALL || role > 2 {
        return E_INVALIDARG;
    }
    if data_flow != E_DATA_FLOW_RENDER {
        return E_NOTFOUND;
    }
    // SAFETY: `pp_endpoint` was verified non-null above.
    unsafe { *pp_endpoint = new_mm_device() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_get_device(
    _this: *mut c_void,
    pwstr_id: *const u16,
    pp_device: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_device) } {
        return E_POINTER;
    }
    if pwstr_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: bounded UTF-16 read.
    let Some(id) = (unsafe { read_utf16_z(pwstr_id) }) else {
        return E_NOTFOUND;
    };
    if id.is_empty() || !id.eq_ignore_ascii_case(SYNTHETIC_RENDER_DEVICE_ID) {
        return E_NOTFOUND;
    }
    // SAFETY: `pp_device` was verified non-null above.
    unsafe { *pp_device = new_mm_device() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_register_notification(
    _this: *mut c_void,
    p_client: *mut c_void,
) -> i32 {
    if p_client.is_null() {
        E_POINTER
    } else {
        S_OK
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_unregister_notification(
    _this: *mut c_void,
    p_client: *mut c_void,
) -> i32 {
    if p_client.is_null() {
        E_POINTER
    } else {
        S_OK
    }
}
}

// ============================================================================
// IMMDeviceCollection implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn col_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, col_add_ref, |iid| {
            iid == IID_IMM_DEVICE_COLLECTION
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<MMDeviceCollectionObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_get_count(this: *mut c_void, pc_devices: *mut u32) -> i32 {
    if pc_devices.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`, `pc_devices` is non-null.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    unsafe { *pc_devices = obj.count };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_item(
    this: *mut c_void,
    n_device: u32,
    pp_device: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_device) } {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    if n_device >= obj.count {
        return E_INVALIDARG;
    }
    // SAFETY: `pp_device` was verified non-null above.
    unsafe { *pp_device = new_mm_device() };
    S_OK
}
}

// ============================================================================
// IMMDevice implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn dev_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe { query_interface_impl(this, riid, ppv, dev_add_ref, |iid| iid == IID_IMM_DEVICE) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceObject`.
    let obj = unsafe { &*this.cast::<MMDeviceObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceObject`.
    let obj = unsafe { &*this.cast::<MMDeviceObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<MMDeviceObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_activate(
    _this: *mut c_void,
    iid: *const GUID,
    _dw_cls_ctx: u32,
    _p_activation_params: *mut c_void,
    pp_interface: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_interface) } {
        return E_POINTER;
    }
    // SAFETY: checks null before reading.
    let Some(target_iid) = (unsafe { read_guid(iid) }) else {
        return E_INVALIDARG;
    };
    if target_iid == IID_IAUDIO_CLIENT {
        // SAFETY: `pp_interface` was verified non-null above.
        unsafe { *pp_interface = new_audio_client() };
        S_OK
    } else if target_iid == IID_ISPATIAL_AUDIO_CLIENT {
        // SAFETY: `pp_interface` was verified non-null above.
        unsafe { *pp_interface = new_spatial_audio_client() };
        S_OK
    } else {
        E_NOINTERFACE
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_open_property_store(
    _this: *mut c_void,
    _stgm_access: u32,
    pp_properties: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_properties) } {
        return E_POINTER;
    }
    // SAFETY: `pp_properties` was verified non-null above.
    unsafe { *pp_properties = new_property_store() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_get_id(_this: *mut c_void, ppstr_id: *mut *mut u16) -> i32 {
    if ppstr_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppstr_id` is non-null.
    unsafe { *ppstr_id = std::ptr::null_mut() };
    // SAFETY: allocates UTF-16 NUL-terminated ID from guest process heap.
    let ptr = unsafe { alloc_guest_utf16_z(SYNTHETIC_RENDER_DEVICE_ID) };
    if ptr.is_null() {
        return E_OUTOFMEMORY;
    }
    // SAFETY: `ppstr_id` is non-null.
    unsafe { *ppstr_id = ptr };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_get_state(_this: *mut c_void, pdw_state: *mut u32) -> i32 {
    if pdw_state.is_null() {
        return E_POINTER;
    }
    // SAFETY: `pdw_state` is non-null.
    unsafe { *pdw_state = DEVICE_STATE_ACTIVE };
    S_OK
}
}

// ============================================================================
// IPropertyStore implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn prop_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, prop_add_ref, |iid| {
            iid == IID_IPROPERTY_STORE
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `PropertyStoreObject`.
    let obj = unsafe { &*this.cast::<PropertyStoreObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `PropertyStoreObject`.
    let obj = unsafe { &*this.cast::<PropertyStoreObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<PropertyStoreObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_get_count(_this: *mut c_void, pc_props: *mut u32) -> i32 {
    if pc_props.is_null() {
        return E_POINTER;
    }
    // SAFETY: `pc_props` is non-null.
    unsafe { *pc_props = 0 };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_get_at(
    _this: *mut c_void,
    _i_prop: u32,
    pkey: *mut PropertyKey,
) -> i32 {
    if pkey.is_null() {
        E_POINTER
    } else {
        E_INVALIDARG
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_get_value(
    _this: *mut c_void,
    key: *const PropertyKey,
    pv: *mut PropVariant,
) -> i32 {
    if key.is_null() || pv.is_null() {
        return E_POINTER;
    }
    // SAFETY: zeroes the 24-byte Win64 `PROPVARIANT` as `VT_EMPTY`.
    unsafe { std::ptr::write_bytes(pv.cast::<u8>(), 0, std::mem::size_of::<PropVariant>()) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_set_value(
    _this: *mut c_void,
    _key: *const PropertyKey,
    _propvar: *const PropVariant,
) -> i32 {
    E_ACCESSDENIED
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_commit(_this: *mut c_void) -> i32 {
    S_OK
}
}

static MM_DEVICE_ENUMERATOR_VTBL: LazyLock<IMMDeviceEnumeratorVtbl> = LazyLock::new(|| {
    let mut v = IMMDeviceEnumeratorVtbl {
        query_interface: enum_query_interface,
        add_ref: enum_add_ref,
        release: enum_release,
        enum_audio_endpoints,
        get_default_audio_endpoint: enum_get_default_audio_endpoint,
        get_device: enum_get_device,
        register_endpoint_notification_callback: enum_register_notification,
        unregister_endpoint_notification_callback: enum_unregister_notification,
    };
    // SAFETY: `IMMDeviceEnumeratorVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static MM_DEVICE_COLLECTION_VTBL: LazyLock<IMMDeviceCollectionVtbl> = LazyLock::new(|| {
    let mut v = IMMDeviceCollectionVtbl {
        query_interface: col_query_interface,
        add_ref: col_add_ref,
        release: col_release,
        get_count: col_get_count,
        item: col_item,
    };
    // SAFETY: `IMMDeviceCollectionVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static MM_DEVICE_VTBL: LazyLock<IMMDeviceVtbl> = LazyLock::new(|| {
    let mut v = IMMDeviceVtbl {
        query_interface: dev_query_interface,
        add_ref: dev_add_ref,
        release: dev_release,
        activate: dev_activate,
        open_property_store: dev_open_property_store,
        get_id: dev_get_id,
        get_state: dev_get_state,
    };
    // SAFETY: `IMMDeviceVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static PROPERTY_STORE_VTBL: LazyLock<IPropertyStoreVtbl> = LazyLock::new(|| {
    let mut v = IPropertyStoreVtbl {
        query_interface: prop_query_interface,
        add_ref: prop_add_ref,
        release: prop_release,
        get_count: prop_get_count,
        get_at: prop_get_at,
        get_value: prop_get_value,
        set_value: prop_set_value,
        commit: prop_commit,
    };
    // SAFETY: `IPropertyStoreVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});
