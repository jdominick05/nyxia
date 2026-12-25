//! Win64 DLL entry points and export registration for `dstorage.dll` and `xcrdapi.dll`.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use crate::exports::ExportRegistry;
use crate::gdk::{E_FAIL, E_POINTER, S_OK};
use crate::kernel::KernelContext;

use super::abi::{
    DStorageConfiguration, IDStorageFactoryVtbl, IDStorageFactoryX2Vtbl, IID_IDSTORAGE_FACTORY,
    IID_IDSTORAGE_FACTORY_X, IID_IDSTORAGE_FACTORY_X1, IID_IDSTORAGE_FACTORY_X2, format_riid,
};
use super::queue::{
    DStorageFactoryObject, FactoryFlavor, dstorage_factory_vtbl, dstorage_factory_x2_vtbl,
};

// ============================================================================
// DLL Exports
// ============================================================================

nyxia_guest_fn! {
/// `DStorageSetConfiguration(configuration) -> HRESULT`.
pub extern "win64" fn win64_dstorage_set_configuration(
    _configuration: *const DStorageConfiguration,
) -> i32 {
    S_OK
}
}

unsafe fn dstorage_get_factory_impl(
    fn_name: &str,
    default_flavor: FactoryFlavor,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "{fn_name}(riid={riid_str}, ppv=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    let Some(ctx) = KernelContext::current() else {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "{fn_name}(riid={riid_str}, ppv={:#x}) -> {E_FAIL:#x}",
                ppv as usize
            ));
        }
        return E_FAIL;
    };
    let flavor = if riid.is_null() {
        default_flavor
    } else {
        // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
        let iid = unsafe { *(riid as *const [u8; 16]) };
        if matches!(
            iid,
            IID_IDSTORAGE_FACTORY_X | IID_IDSTORAGE_FACTORY_X1 | IID_IDSTORAGE_FACTORY_X2
        ) {
            FactoryFlavor::Xbox
        } else if iid == IID_IDSTORAGE_FACTORY {
            FactoryFlavor::Windows
        } else {
            default_flavor
        }
    };
    let lp_vtbl = match flavor {
        FactoryFlavor::Windows => {
            dstorage_factory_vtbl() as *const IDStorageFactoryVtbl as *const c_void
        }
        FactoryFlavor::Xbox => {
            dstorage_factory_x2_vtbl() as *const IDStorageFactoryX2Vtbl as *const c_void
        }
    };
    let factory = Box::new(DStorageFactoryObject {
        lp_vtbl,
        refcount: AtomicU32::new(1),
        flavor,
        vfs: Arc::clone(ctx.vfs()),
    });
    // SAFETY: `ppv` is non-null and writable.
    let ptr = Box::into_raw(factory) as *mut c_void;
    unsafe {
        *ppv = ptr;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "{fn_name}(riid={riid_str}, ppv={:#x}) -> S_OK ({:#x})",
            ppv as usize, ptr as usize
        ));
    }
    S_OK
}

nyxia_guest_fn! {
/// `dstorage.dll!DStorageGetFactory(riid, ppv) -> HRESULT`.
///
/// # Safety
///
/// `ppv` must be a valid writable pointer to receive the `IDStorageFactory*` interface.
pub unsafe extern "win64" fn win64_dstorage_get_factory(
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    unsafe { dstorage_get_factory_impl("DStorageGetFactory", FactoryFlavor::Windows, riid, ppv) }
}
}

nyxia_guest_fn! {
/// `xcrdapi.dll!DStorageGetFactory(riid, ppv) -> HRESULT`.
///
/// # Safety
///
/// `ppv` must be a valid writable pointer to receive the `IDStorageFactoryX*` interface.
pub unsafe extern "win64" fn win64_xcrdapi_dstorage_get_factory(
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    unsafe {
        dstorage_get_factory_impl("xcrdapi!DStorageGetFactory", FactoryFlavor::Xbox, riid, ppv)
    }
}
}

/// Register `dstorage.dll` exports.
pub fn register_dstorage_exports(registry: &mut ExportRegistry) {
    let m = "dstorage";
    registry.register_fn(
        m,
        "DStorageGetFactory",
        win64_dstorage_get_factory as *const () as usize,
    );
    registry.register_fn(
        m,
        "DStorageSetConfiguration",
        win64_dstorage_set_configuration as *const () as usize,
    );
    registry.register_fn(
        m,
        "DStorageSetConfiguration1",
        win64_dstorage_set_configuration as *const () as usize,
    );
}
