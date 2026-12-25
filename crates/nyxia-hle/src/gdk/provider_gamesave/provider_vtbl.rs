use std::ffi::c_void;
use std::sync::LazyLock;

use super::super::async_ops::XAsyncBlock;
use super::super::common::{
    E_INVALIDARG, E_POINTER, IID_XGAMESAVE_PROVIDER, PROVIDER_XGAMESAVE, XUserHandle,
    com_add_ref_count, com_query_interface_multi, com_release_obj,
};
use super::ffi::{
    win64_xgame_save_close_container, win64_xgame_save_close_provider,
    win64_xgame_save_close_update, win64_xgame_save_create_container,
    win64_xgame_save_create_update, win64_xgame_save_delete_container,
    win64_xgame_save_delete_container_async, win64_xgame_save_delete_container_result,
    win64_xgame_save_enumerate_blob_info, win64_xgame_save_enumerate_blob_info_by_name,
    win64_xgame_save_enumerate_container_info, win64_xgame_save_enumerate_container_info_by_name,
    win64_xgame_save_get_container_info, win64_xgame_save_get_remaining_quota,
    win64_xgame_save_get_remaining_quota_async, win64_xgame_save_get_remaining_quota_result,
    win64_xgame_save_initialize_provider, win64_xgame_save_initialize_provider_async,
    win64_xgame_save_initialize_provider_result, win64_xgame_save_read_blob_data,
    win64_xgame_save_read_blob_data_async, win64_xgame_save_read_blob_data_result,
    win64_xgame_save_submit_blob_delete, win64_xgame_save_submit_blob_write,
    win64_xgame_save_submit_update, win64_xgame_save_submit_update_async,
    win64_xgame_save_submit_update_result,
};
use super::types::{
    IXGameSaveProviderVtbl, XGameSaveBlob, XGameSaveBlobInfoCallback, XGameSaveContainerHandle,
    XGameSaveContainerInfoCallback, XGameSaveProviderHandle, XGameSaveProviderObject,
    XGameSaveUpdateHandle,
};

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` points to a live `XGameSaveProviderObject`.
    let obj = unsafe { &*(this as *const XGameSaveProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XGAMESAVE_PROVIDER, PROVIDER_XGAMESAVE],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XGameSaveProviderObject`.
    let obj = unsafe { &*(this as *const XGameSaveProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XGameSaveProviderObject;
    // SAFETY: `obj` points to a live `XGameSaveProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XGameSaveProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_initialize_provider(
    this: *mut c_void,
    requesting_user: XUserHandle,
    configuration_id: *const u8,
    sync_on_demand: bool,
    provider: *mut XGameSaveProviderHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_initialize_provider(
            requesting_user,
            configuration_id,
            sync_on_demand,
            provider,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_initialize_provider_async(
    this: *mut c_void,
    requesting_user: XUserHandle,
    configuration_id: *const u8,
    sync_on_demand: bool,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_initialize_provider_async(
            requesting_user,
            configuration_id,
            sync_on_demand,
            async_block,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_initialize_provider_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    provider: *mut XGameSaveProviderHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_initialize_provider_result(async_block, provider) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_close_provider(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xgame_save_close_provider(provider);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_remaining_quota(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    remaining_quota: *mut i64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_remaining_quota(provider, remaining_quota) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_remaining_quota_async(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_remaining_quota_async(provider, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_remaining_quota_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    remaining_quota: *mut i64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_remaining_quota_result(async_block, remaining_quota) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_delete_container(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_delete_container(provider, container_name) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_delete_container_async(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_delete_container_async(provider, container_name, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_delete_container_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_delete_container_result(async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_container_info(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_container_info(provider, container_name, context, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_container_info(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_enumerate_container_info(provider, context, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_container_info_by_name(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name_prefix: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_enumerate_container_info_by_name(
            provider,
            container_name_prefix,
            context,
            callback,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_create_container(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    container_context: *mut XGameSaveContainerHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_create_container(provider, container_name, container_context) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_close_container(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xgame_save_close_container(container);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_blob_info(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    context: *mut c_void,
    callback: Option<XGameSaveBlobInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_enumerate_blob_info(container, context, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_blob_info_by_name(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    blob_name_prefix: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveBlobInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_enumerate_blob_info_by_name(
            container,
            blob_name_prefix,
            context,
            callback,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_read_blob_data(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count_of_blobs: *mut u32,
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_read_blob_data(
            container,
            blob_names,
            count_of_blobs,
            blobs_size,
            blob_data,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_read_blob_data_async(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count_of_blobs: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_read_blob_data_async(container, blob_names, count_of_blobs, async_block)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_read_blob_data_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
    count_of_blobs: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_read_blob_data_result(async_block, blobs_size, blob_data, count_of_blobs)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_create_update(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    container_display_name: *const u8,
    update_context: *mut XGameSaveUpdateHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_create_update(container, container_display_name, update_context) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_close_update(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xgame_save_close_update(update_context);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_blob_write(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
    blob_name: *const u8,
    data: *const u8,
    byte_count: usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_blob_write(update_context, blob_name, data, byte_count) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_blob_delete(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
    blob_name: *const u8,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_blob_delete(update_context, blob_name) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_update(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xgame_save_submit_update(update_context)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_update_async(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_update_async(update_context, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_update_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_update_result(async_block) }
}
}

pub(in super::super) fn xgame_save_provider_vtbl() -> &'static IXGameSaveProviderVtbl {
    static VTBL: LazyLock<IXGameSaveProviderVtbl> = LazyLock::new(|| {
        let mut v = IXGameSaveProviderVtbl {
            query_interface: gs_provider_query_interface,
            add_ref: gs_provider_add_ref,
            release: gs_provider_release,
            initialize_provider: gs_provider_initialize_provider,
            initialize_provider_async: gs_provider_initialize_provider_async,
            initialize_provider_result: gs_provider_initialize_provider_result,
            close_provider: gs_provider_close_provider,
            get_remaining_quota: gs_provider_get_remaining_quota,
            get_remaining_quota_async: gs_provider_get_remaining_quota_async,
            get_remaining_quota_result: gs_provider_get_remaining_quota_result,
            delete_container: gs_provider_delete_container,
            delete_container_async: gs_provider_delete_container_async,
            delete_container_result: gs_provider_delete_container_result,
            get_container_info: gs_provider_get_container_info,
            enumerate_container_info: gs_provider_enumerate_container_info,
            enumerate_container_info_by_name: gs_provider_enumerate_container_info_by_name,
            create_container: gs_provider_create_container,
            close_container: gs_provider_close_container,
            enumerate_blob_info: gs_provider_enumerate_blob_info,
            enumerate_blob_info_by_name: gs_provider_enumerate_blob_info_by_name,
            read_blob_data: gs_provider_read_blob_data,
            read_blob_data_async: gs_provider_read_blob_data_async,
            read_blob_data_result: gs_provider_read_blob_data_result,
            create_update: gs_provider_create_update,
            close_update: gs_provider_close_update,
            submit_blob_write: gs_provider_submit_blob_write,
            submit_blob_delete: gs_provider_submit_blob_delete,
            submit_update: gs_provider_submit_update,
            submit_update_async: gs_provider_submit_update_async,
            submit_update_result: gs_provider_submit_update_result,
        };
        // SAFETY: `IXGameSaveProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });
    &VTBL
}
