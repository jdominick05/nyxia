//! Clean-room WinRT (`combase`), COM (`ole32`/`combase`), and `oleaut32` BSTR HLE.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::dstorage::E_NOTIMPL;
use crate::exports::ExportRegistry;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::abi;

const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

const HSTRING_OBJ_MAGIC: u32 = 0x4853_5452; // "HSTR"
const HSTRING_REF_MAGIC: u32 = 0x5245_4601;

static EMPTY_WIDE_NUL: [u16; 1] = [0];
static SERVER_PROCESS_REFS: AtomicU32 = AtomicU32::new(0);

/// WinRT `HSTRING_HEADER` (`#[repr(C)]`, 24 bytes on Win64).
#[repr(C)]
pub struct HstringHeader {
    /// Internal magic/flags (`HSTRING_REF_MAGIC` when initialized).
    pub flags: u32,
    /// String length in UTF-16 code units (excluding NUL).
    pub length: u32,
    /// Reserved padding.
    pub reserved: usize,
    /// Pointer to caller-owned NUL-terminated UTF-16 buffer.
    pub ptr: *const u16,
}

#[repr(C)]
struct HStringObject {
    magic: u32,
    refcount: AtomicU32,
    len: u32,
    _pad: u32,
    buf: Box<[u16]>,
}

fn hstring_as_slice(hstr: usize) -> &'static [u16] {
    if hstr == 0 {
        return &[];
    }
    // SAFETY: Non-zero `HSTRING` points to either `HStringObject` or `HstringHeader`.
    let magic = unsafe { *(hstr as *const u32) };
    if magic == HSTRING_REF_MAGIC {
        // SAFETY: `magic == HSTRING_REF_MAGIC` identifies an `HstringHeader`.
        let hdr = unsafe { &*(hstr as *const HstringHeader) };
        if hdr.ptr.is_null() || hdr.length == 0 {
            return &[];
        }
        // SAFETY: Caller guarantees `hdr.ptr` remains valid for `hdr.length` units.
        unsafe { std::slice::from_raw_parts(hdr.ptr, hdr.length as usize) }
    } else if magic == HSTRING_OBJ_MAGIC {
        // SAFETY: `magic == HSTRING_OBJ_MAGIC` identifies an `HStringObject`.
        let obj = unsafe { &*(hstr as *const HStringObject) };
        &obj.buf[..obj.len as usize]
    } else {
        &[]
    }
}

nyxia_guest_fn! {
/// `WindowsCreateString(sourceString, length, string)`.
///
/// # Safety
/// `source_string` (when `length > 0`) must be readable for `length` `u16` units, and `string`
/// must be a writable `*mut usize`.
pub unsafe extern "win64" fn win64_windows_create_string(
    source_string: *const u16,
    length: u32,
    string: *mut usize,
) -> i32 {
    if string.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    unsafe { *string = 0 };
    if length == 0 {
        return S_OK;
    }
    if source_string.is_null() {
        return E_POINTER;
    }
    // SAFETY: Caller guarantees `source_string` has `length` readable `u16` units.
    let src = unsafe { std::slice::from_raw_parts(source_string, length as usize) };
    let mut vec = Vec::with_capacity(src.len() + 1);
    vec.extend_from_slice(src);
    vec.push(0);
    let obj = Box::new(HStringObject {
        magic: HSTRING_OBJ_MAGIC,
        refcount: AtomicU32::new(1),
        len: length,
        _pad: 0,
        buf: vec.into_boxed_slice(),
    });
    // SAFETY: Checked non-null.
    unsafe { *string = Box::into_raw(obj) as usize };
    S_OK
}
}

nyxia_guest_fn! {
/// `WindowsCreateStringReference(sourceString, length, hstringHeader, string)`.
///
/// # Safety
/// `source_string` must be NUL-terminated at `length`, `hstring_header` must be writable, and
/// `string` must be writable.
pub unsafe extern "win64" fn win64_windows_create_string_reference(
    source_string: *const u16,
    length: u32,
    hstring_header: *mut HstringHeader,
    string: *mut usize,
) -> i32 {
    if string.is_null() || hstring_header.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    unsafe { *string = 0 };
    if length == 0 {
        return S_OK;
    }
    if source_string.is_null() {
        return E_POINTER;
    }
    // SAFETY: Caller guarantees `source_string` is readable through `length` (including NUL).
    if unsafe { *source_string.add(length as usize) } != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    unsafe {
        *hstring_header = HstringHeader {
            flags: HSTRING_REF_MAGIC,
            length,
            reserved: 0,
            ptr: source_string,
        };
        *string = hstring_header as usize;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `WindowsDeleteString(string)`.
///
/// # Safety
/// `string` must be `0` or a valid `HSTRING` created by `WindowsCreateString*` / `WindowsDuplicateString`.
pub unsafe extern "win64" fn win64_windows_delete_string(string: usize) -> i32 {
    if string == 0 {
        return S_OK;
    }
    // SAFETY: Non-zero `HSTRING` starts with `u32` magic.
    let magic = unsafe { *(string as *const u32) };
    if magic == HSTRING_OBJ_MAGIC {
        // SAFETY: `magic == HSTRING_OBJ_MAGIC` identifies a heap-allocated `HStringObject`.
        let obj = unsafe { &*(string as *const HStringObject) };
        if obj.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
            // SAFETY: Last reference dropped; reclaim `Box<HStringObject>`.
            drop(unsafe { Box::from_raw(string as *mut HStringObject) });
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `WindowsDuplicateString(string, newString)`.
///
/// # Safety
/// `new_string` must be a writable `*mut usize`.
pub unsafe extern "win64" fn win64_windows_duplicate_string(
    string: usize,
    new_string: *mut usize,
) -> i32 {
    if new_string.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    unsafe { *new_string = 0 };
    if string == 0 {
        return S_OK;
    }
    // SAFETY: Non-zero `HSTRING` starts with `u32` magic.
    let magic = unsafe { *(string as *const u32) };
    if magic == HSTRING_OBJ_MAGIC {
        // SAFETY: `magic == HSTRING_OBJ_MAGIC` identifies a heap-allocated `HStringObject`.
        let obj = unsafe { &*(string as *const HStringObject) };
        obj.refcount.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *new_string = string };
        return S_OK;
    }
    if magic == HSTRING_REF_MAGIC {
        let slice = hstring_as_slice(string);
        return unsafe {
            win64_windows_create_string(slice.as_ptr(), slice.len() as u32, new_string)
        };
    }
    E_INVALIDARG
}
}

nyxia_guest_fn! {
/// `WindowsGetStringLen(string)`.
pub extern "win64" fn win64_windows_get_string_len(string: usize) -> u32 {
    hstring_as_slice(string).len() as u32
}
}

nyxia_guest_fn! {
/// `WindowsGetStringRawBuffer(string, length)`.
///
/// # Safety
/// `length`, when non-null, must point to a writable `u32`.
pub unsafe extern "win64" fn win64_windows_get_string_raw_buffer(
    string: usize,
    length: *mut u32,
) -> *const u16 {
    if string == 0 {
        if !length.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *length = 0 };
        }
        return EMPTY_WIDE_NUL.as_ptr();
    }
    // SAFETY: Non-zero `HSTRING` starts with `u32` magic.
    let magic = unsafe { *(string as *const u32) };
    if magic == HSTRING_REF_MAGIC {
        // SAFETY: `magic == HSTRING_REF_MAGIC` identifies an `HstringHeader`.
        let hdr = unsafe { &*(string as *const HstringHeader) };
        if !length.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *length = hdr.length };
        }
        if hdr.ptr.is_null() {
            EMPTY_WIDE_NUL.as_ptr()
        } else {
            hdr.ptr
        }
    } else if magic == HSTRING_OBJ_MAGIC {
        // SAFETY: `magic == HSTRING_OBJ_MAGIC` identifies an `HStringObject`.
        let obj = unsafe { &*(string as *const HStringObject) };
        if !length.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *length = obj.len };
        }
        obj.buf.as_ptr()
    } else {
        if !length.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *length = 0 };
        }
        EMPTY_WIDE_NUL.as_ptr()
    }
}
}

nyxia_guest_fn! {
/// `WindowsIsStringEmpty(string)`.
pub extern "win64" fn win64_windows_is_string_empty(string: usize) -> i32 {
    i32::from(hstring_as_slice(string).is_empty())
}
}

nyxia_guest_fn! {
/// `WindowsStringHasEmbeddedNull(string, hasEmbedNull)`.
///
/// # Safety
/// `has_embed_null` must be a writable `*mut i32`.
pub unsafe extern "win64" fn win64_windows_string_has_embedded_null(
    string: usize,
    has_embed_null: *mut i32,
) -> i32 {
    if has_embed_null.is_null() {
        return E_INVALIDARG;
    }
    let slice = hstring_as_slice(string);
    // SAFETY: Checked non-null.
    unsafe { *has_embed_null = i32::from(slice.contains(&0)) };
    S_OK
}
}

nyxia_guest_fn! {
/// `WindowsCompareStringOrdinal(string1, string2, result)`.
///
/// # Safety
/// `result` must be a writable `*mut i32`.
pub unsafe extern "win64" fn win64_windows_compare_string_ordinal(
    string1: usize,
    string2: usize,
    result: *mut i32,
) -> i32 {
    if result.is_null() {
        return E_INVALIDARG;
    }
    let s1 = hstring_as_slice(string1);
    let s2 = hstring_as_slice(string2);
    let cmp = match s1.cmp(s2) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    };
    // SAFETY: Checked non-null.
    unsafe { *result = cmp };
    S_OK
}
}

// ============================================================================
// WinRT Apartment & Activation (`combase`)
// ============================================================================

nyxia_guest_fn! {
/// `RoInitialize(initType)`.
pub extern "win64" fn win64_ro_initialize(_init_type: u32) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
/// `RoUninitialize()`.
pub extern "win64" fn win64_ro_uninitialize() {}
}

nyxia_guest_fn! {
/// `RoGetApartmentIdentifier(apartmentIdentifier)`.
///
/// # Safety
/// `apartment_identifier` must be a writable `*mut u64`.
pub unsafe extern "win64" fn win64_ro_get_apartment_identifier(
    apartment_identifier: *mut u64,
) -> i32 {
    if apartment_identifier.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *apartment_identifier = 1 };
    S_OK
}
}

nyxia_guest_fn! {
/// `RoGetActivationFactory(activatableClassId, iid, factory)`.
///
/// # Safety
/// `factory`, when non-null, must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_ro_get_activation_factory(
    _activatable_class_id: usize,
    _iid: *const c_void,
    factory: *mut *mut c_void,
) -> i32 {
    if !factory.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *factory = ptr::null_mut() };
    }
    REGDB_E_CLASSNOTREG
}
}

nyxia_guest_fn! {
/// `RoRegisterActivationFactories(...)`.
///
/// # Safety
/// `cookie`, when non-null, must point to a writable `usize`.
pub unsafe extern "win64" fn win64_ro_register_activation_factories(
    _activatable_class_ids: *const usize,
    _activation_factory_callbacks: *const usize,
    _count: u32,
    cookie: *mut usize,
) -> i32 {
    if !cookie.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *cookie = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `RoRevokeActivationFactories(cookie)`.
pub extern "win64" fn win64_ro_revoke_activation_factories(_cookie: usize) {}
}

nyxia_guest_fn! {
/// `RoRegisterForApartmentShutdown(callbackObject, apartmentIdentifier, regCookie)`.
///
/// # Safety
/// `apartment_identifier` and `reg_cookie`, when non-null, must be writable.
pub unsafe extern "win64" fn win64_ro_register_for_apartment_shutdown(
    _callback_object: *mut c_void,
    apartment_identifier: *mut u64,
    reg_cookie: *mut usize,
) -> i32 {
    if !apartment_identifier.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *apartment_identifier = 1 };
    }
    if !reg_cookie.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *reg_cookie = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `RoUnregisterForApartmentShutdown(regCookie)`.
pub extern "win64" fn win64_ro_unregister_for_apartment_shutdown(_reg_cookie: usize) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
/// `RoOriginateError(error, message)`.
pub extern "win64" fn win64_ro_originate_error(_error: i32, _message: usize) -> i32 {
    1
}
}

nyxia_guest_fn! {
/// `RoTransformError(oldError, newError, message)`.
pub extern "win64" fn win64_ro_transform_error(
    old_error: i32,
    new_error: i32,
    _message: usize,
) -> i32 {
    i32::from(old_error != new_error)
}
}

nyxia_guest_fn! {
/// `GetRestrictedErrorInfo(ppRestrictedErrorInfo)`.
///
/// # Safety
/// `pp_restricted_error_info`, when non-null, must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_get_restricted_error_info(
    pp_restricted_error_info: *mut *mut c_void,
) -> i32 {
    if !pp_restricted_error_info.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_restricted_error_info = ptr::null_mut() };
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `SetRestrictedErrorInfo(pRestrictedErrorInfo)`.
pub extern "win64" fn win64_set_restricted_error_info(
    _p_restricted_error_info: *mut c_void,
) -> i32 {
    S_OK
}
}

// ============================================================================
// COM (`ole32` & `combase`)
// ============================================================================

nyxia_guest_fn! {
/// `CoAddRefServerProcess()`.
pub extern "win64" fn win64_co_add_ref_server_process() -> u32 {
    SERVER_PROCESS_REFS.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
/// `CoReleaseServerProcess()`.
pub extern "win64" fn win64_co_release_server_process() -> u32 {
    let prev = SERVER_PROCESS_REFS.load(Ordering::Acquire);
    if prev == 0 {
        0
    } else {
        SERVER_PROCESS_REFS.fetch_sub(1, Ordering::AcqRel) - 1
    }
}
}

nyxia_guest_fn! {
/// `CoCreateFreeThreadedMarshaler(punkOuter, ppunkMarshal)`.
///
/// # Safety
/// `ppunk_marshal`, when non-null, must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_co_create_free_threaded_marshaler(
    _punk_outer: *mut c_void,
    ppunk_marshal: *mut *mut c_void,
) -> i32 {
    if !ppunk_marshal.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppunk_marshal = ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
/// `CoGetApartmentType(pAptType, pAptQualifier)`.
///
/// # Safety
/// `p_apt_type` and `p_apt_qualifier` must be writable `*mut u32`.
pub unsafe extern "win64" fn win64_co_get_apartment_type(
    p_apt_type: *mut u32,
    p_apt_qualifier: *mut u32,
) -> i32 {
    if p_apt_type.is_null() || p_apt_qualifier.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    unsafe {
        *p_apt_type = 1; // APTTYPE_MTA
        *p_apt_qualifier = 0; // APTTYPEQUALIFIER_NONE
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `CoGetContextToken(pToken)`.
///
/// # Safety
/// `p_token` must be a writable `*mut usize`.
pub unsafe extern "win64" fn win64_co_get_context_token(p_token: *mut usize) -> i32 {
    if p_token.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *p_token = 1 };
    S_OK
}
}

nyxia_guest_fn! {
/// `CoGetObjectContext(riid, ppv)`.
///
/// # Safety
/// `ppv`, when non-null, must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_co_get_object_context(
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = ptr::null_mut() };
    }
    E_NOINTERFACE
}
}

nyxia_guest_fn! {
/// `CoMarshalInterThreadInterfaceInStream(riid, pUnk, ppStm)`.
///
/// # Safety
/// `pp_stm`, when non-null, must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_co_marshal_inter_thread_interface_in_stream(
    _riid: *const c_void,
    _p_unk: *mut c_void,
    pp_stm: *mut *mut c_void,
) -> i32 {
    if !pp_stm.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_stm = ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
/// `CoGetInterfaceAndReleaseStream(pStm, riid, ppv)`.
///
/// # Safety
/// `ppv`, when non-null, must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_co_get_interface_and_release_stream(
    _p_stm: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
/// `CoTaskMemAlloc(cb)`.
pub extern "win64" fn win64_co_task_mem_alloc(cb: usize) -> *mut c_void {
    abi::win64_heap_alloc(abi::win64_get_process_heap(), 0, cb.max(1)) as *mut c_void
}
}

// ============================================================================
// `oleaut32` BSTR (`SysAllocStringLen` / `Ordinal(#4)`, `SysFreeString` / `Ordinal(#6)`)
// ============================================================================

nyxia_guest_fn! {
/// `SysAllocStringLen(strIn, ui)` / `oleaut32!Ordinal(#4)`.
///
/// # Safety
/// `str_in`, when non-null, must be readable for `ui` `u16` elements.
pub unsafe extern "win64" fn win64_sys_alloc_string_len(str_in: *const u16, ui: u32) -> *mut u16 {
    let byte_len = (ui as usize).saturating_mul(2);
    let total = 4usize.saturating_add(byte_len).saturating_add(2);
    let Ok(layout) = Layout::from_size_align(total, 4) else {
        return ptr::null_mut();
    };
    // SAFETY: `total >= 6` and alignment 4 is valid.
    let base = unsafe { alloc_zeroed(layout) };
    if base.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `base` has `total` bytes; first 4 bytes store `byte_len as u32`.
    unsafe {
        *(base.cast::<u32>()) = byte_len as u32;
        let data = base.add(4).cast::<u16>();
        if !str_in.is_null() && ui > 0 {
            ptr::copy_nonoverlapping(str_in, data, ui as usize);
        }
        *data.add(ui as usize) = 0;
        data
    }
}
}

nyxia_guest_fn! {
/// `SysFreeString(bstrString)` / `oleaut32!Ordinal(#6)`.
///
/// # Safety
/// `bstr_string` must be null or a `BSTR` returned by [`win64_sys_alloc_string_len`].
pub unsafe extern "win64" fn win64_sys_free_string(bstr_string: *mut u16) {
    if bstr_string.is_null() {
        return;
    }
    // SAFETY: `bstr_string` was allocated 4 bytes after `base` with `byte_len` stored at `base`.
    unsafe {
        let base = (bstr_string.cast::<u8>()).sub(4);
        let byte_len = *(base.cast::<u32>()) as usize;
        let total = 4usize.saturating_add(byte_len).saturating_add(2);
        if let Ok(layout) = Layout::from_size_align(total, 4) {
            dealloc(base, layout);
        }
    }
}
}

/// Register WinRT (`combase`), COM (`ole32`/`combase`), and `oleaut32` exports.
pub fn register_winrt_exports(registry: &mut ExportRegistry) {
    let combase_fns: [(&str, usize); 21] = [
        (
            "WindowsCreateString",
            win64_windows_create_string as *const () as usize,
        ),
        (
            "WindowsCreateStringReference",
            win64_windows_create_string_reference as *const () as usize,
        ),
        (
            "WindowsDeleteString",
            win64_windows_delete_string as *const () as usize,
        ),
        (
            "WindowsDuplicateString",
            win64_windows_duplicate_string as *const () as usize,
        ),
        (
            "WindowsGetStringLen",
            win64_windows_get_string_len as *const () as usize,
        ),
        (
            "WindowsGetStringRawBuffer",
            win64_windows_get_string_raw_buffer as *const () as usize,
        ),
        (
            "WindowsIsStringEmpty",
            win64_windows_is_string_empty as *const () as usize,
        ),
        (
            "WindowsStringHasEmbeddedNull",
            win64_windows_string_has_embedded_null as *const () as usize,
        ),
        (
            "WindowsCompareStringOrdinal",
            win64_windows_compare_string_ordinal as *const () as usize,
        ),
        ("RoInitialize", win64_ro_initialize as *const () as usize),
        (
            "RoUninitialize",
            win64_ro_uninitialize as *const () as usize,
        ),
        (
            "RoGetApartmentIdentifier",
            win64_ro_get_apartment_identifier as *const () as usize,
        ),
        (
            "RoGetActivationFactory",
            win64_ro_get_activation_factory as *const () as usize,
        ),
        (
            "RoRegisterActivationFactories",
            win64_ro_register_activation_factories as *const () as usize,
        ),
        (
            "RoRevokeActivationFactories",
            win64_ro_revoke_activation_factories as *const () as usize,
        ),
        (
            "RoRegisterForApartmentShutdown",
            win64_ro_register_for_apartment_shutdown as *const () as usize,
        ),
        (
            "RoUnregisterForApartmentShutdown",
            win64_ro_unregister_for_apartment_shutdown as *const () as usize,
        ),
        (
            "RoOriginateError",
            win64_ro_originate_error as *const () as usize,
        ),
        (
            "RoTransformError",
            win64_ro_transform_error as *const () as usize,
        ),
        (
            "GetRestrictedErrorInfo",
            win64_get_restricted_error_info as *const () as usize,
        ),
        (
            "SetRestrictedErrorInfo",
            win64_set_restricted_error_info as *const () as usize,
        ),
    ];
    for (name, addr) in combase_fns {
        registry.register_fn("combase", name, addr);
    }

    let com_fns: [(&str, usize); 9] = [
        (
            "CoAddRefServerProcess",
            win64_co_add_ref_server_process as *const () as usize,
        ),
        (
            "CoReleaseServerProcess",
            win64_co_release_server_process as *const () as usize,
        ),
        (
            "CoCreateFreeThreadedMarshaler",
            win64_co_create_free_threaded_marshaler as *const () as usize,
        ),
        (
            "CoGetApartmentType",
            win64_co_get_apartment_type as *const () as usize,
        ),
        (
            "CoGetContextToken",
            win64_co_get_context_token as *const () as usize,
        ),
        (
            "CoGetObjectContext",
            win64_co_get_object_context as *const () as usize,
        ),
        (
            "CoMarshalInterThreadInterfaceInStream",
            win64_co_marshal_inter_thread_interface_in_stream as *const () as usize,
        ),
        (
            "CoGetInterfaceAndReleaseStream",
            win64_co_get_interface_and_release_stream as *const () as usize,
        ),
        (
            "CoTaskMemAlloc",
            win64_co_task_mem_alloc as *const () as usize,
        ),
    ];
    for (name, addr) in com_fns {
        registry.register_fn("ole32", name, addr);
        registry.register_fn("combase", name, addr);
    }

    let sys_alloc_addr = win64_sys_alloc_string_len as *const () as usize;
    let sys_free_addr = win64_sys_free_string as *const () as usize;
    registry.register_fn("oleaut32", "SysAllocStringLen", sys_alloc_addr);
    registry.register_ordinal("oleaut32", 4, sys_alloc_addr);
    registry.register_fn("oleaut32", "SysFreeString", sys_free_addr);
    registry.register_ordinal("oleaut32", 6, sys_free_addr);
}
