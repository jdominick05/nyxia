//! Clean-room `ID3DBlob` (`ID3D10Blob`) COM object for serialized root signatures and shaders.

use std::ffi::c_void;

use crate::com::{ComImpl, ComObject, ComPtr, GUID, IID_ID3DBLOB, IUnknownVtbl, unknown_vtbl};

/// `ID3DBlob` Win64 COM vtable.
#[repr(C)]
pub struct ID3DBlobVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3DBlob::GetBufferPointer`.
    pub get_buffer_pointer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *mut c_void),
    /// `ID3DBlob::GetBufferSize`.
    pub get_buffer_size: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> usize),
}

/// Inner state of `ID3DBlob`.
pub struct BlobState {
    data: Box<[u8]>,
}

impl ComImpl for BlobState {
    const IIDS: &'static [GUID] = &[IID_ID3DBLOB];
}

/// `ID3DBlob` COM object type.
pub type ID3DBlob = ComObject<ID3DBlobVtbl, BlobState>;

static BLOB_VTBL: ID3DBlobVtbl = ID3DBlobVtbl {
    unknown: unknown_vtbl::<ID3DBlobVtbl, BlobState>(),
    get_buffer_pointer: blob_get_buffer_pointer,
    get_buffer_size: blob_get_buffer_size,
};

/// Create a new `ID3DBlob` COM object owning `bytes`.
pub fn create_blob(bytes: Vec<u8>) -> ComPtr<ID3DBlob> {
    ComObject::new(
        &BLOB_VTBL,
        BlobState {
            data: bytes.into_boxed_slice(),
        },
    )
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_get_buffer_pointer(this: *mut c_void) -> *mut c_void {
    // SAFETY: Caller passes a valid `ID3DBlob`.
    let Some(blob) = (unsafe { ID3DBlob::from_raw(this) }) else {
        return std::ptr::null_mut();
    };
    if blob.state.data.is_empty() {
        std::ptr::null_mut()
    } else {
        blob.state.data.as_ptr() as *mut c_void
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_get_buffer_size(this: *mut c_void) -> usize {
    // SAFETY: Caller passes a valid `ID3DBlob`.
    let Some(blob) = (unsafe { ID3DBlob::from_raw(this) }) else {
        return 0;
    };
    blob.state.data.len()
}
}
