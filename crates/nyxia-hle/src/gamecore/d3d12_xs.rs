//! Clean-room `d3d12_xs.dll` GameCore Direct3D 12 entrypoints and `ID3DBlob`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::dstorage::E_NOTIMPL;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};

// ============================================================================
// `d3d12_xs.dll` — GameCore Direct3D 12 Entrypoints
// ============================================================================

#[repr(C)]
struct ID3DBlobVtbl {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_buffer_pointer: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *mut c_void),
    get_buffer_size: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> usize),
}

#[repr(C)]
struct D3DBlobObject {
    lp_vtbl: *const ID3DBlobVtbl,
    refcount: AtomicU32,
    data: Vec<u8>,
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_query_interface(
    this: *mut c_void,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is valid `D3DBlobObject`.
    unsafe {
        blob_add_ref(this);
        *ppv = this;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3DBlobObject) };
    obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3DBlobObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut D3DBlobObject)) };
        return 0;
    }
    prev - 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_get_buffer_pointer(this: *mut c_void) -> *mut c_void {
    let obj = unsafe { &mut *(this as *mut D3DBlobObject) };
    obj.data.as_mut_ptr() as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_get_buffer_size(this: *mut c_void) -> usize {
    let obj = unsafe { &*(this as *const D3DBlobObject) };
    obj.data.len()
}
}

fn d3d_blob_vtbl() -> &'static ID3DBlobVtbl {
    static VTBL: std::sync::OnceLock<ID3DBlobVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = ID3DBlobVtbl {
            query_interface: blob_query_interface,
            add_ref: blob_add_ref,
            release: blob_release,
            get_buffer_pointer: blob_get_buffer_pointer,
            get_buffer_size: blob_get_buffer_size,
        };
        // SAFETY: `ID3DBlobVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_d3d12_xbox_create_device(
    _adapter: *mut c_void,
    _params: *const c_void,
    _riid: *const u8,
    ppv_device: *mut *mut c_void,
) -> i32 {
    if !ppv_device.is_null() {
        // SAFETY: non-null.
        unsafe { *ppv_device = std::ptr::null_mut() };
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("D3D12XboxCreateDevice(...) -> E_NOTIMPL".to_string());
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_d3d12_configure_virtual_memory_x(_config: *const c_void) -> i32 {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("D3D12ConfigureVirtualMemoryX(...) -> S_OK".to_string());
    }
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_d3d12_serialize_versioned_root_signature(
    root_signature: *const c_void,
    blob: *mut *mut c_void,
    error_blob: *mut *mut c_void,
) -> i32 {
    if !error_blob.is_null() {
        // SAFETY: non-null.
        unsafe { *error_blob = std::ptr::null_mut() };
    }
    if root_signature.is_null() || blob.is_null() {
        return E_INVALIDARG;
    }
    // Minimal clean-room DXBC RDEF/RTS0 container header (32 bytes)
    let mut bytes = vec![0u8; 32];
    bytes[0..4].copy_from_slice(b"DXBC");
    bytes[24..28].copy_from_slice(&32u32.to_le_bytes());
    let obj = Box::new(D3DBlobObject {
        lp_vtbl: d3d_blob_vtbl(),
        refcount: AtomicU32::new(1),
        data: bytes,
    });
    // SAFETY: `blob` is non-null.
    unsafe { *blob = Box::into_raw(obj) as *mut c_void };
    S_OK
}
}
