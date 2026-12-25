use std::ffi::c_void;
use std::mem::size_of;

use super::super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, init_async_block, lookup_async_block,
};
use super::super::common::{
    E_ABORT, E_FAIL, E_HANDLE, E_INVALIDARG, E_PENDING, E_POINTER, S_OK, XTaskQueueHandle,
    alloc_provider_token, remove_provider_token,
};
use super::types::{
    GAME_LICENSE_CHANGED_TOKENS, NEXT_LICENSE_HANDLE, NEXT_QUERY_HANDLE, NEXT_STORE_EVENT_TOKEN,
    PACKAGE_LICENSE_LOST_TOKENS, PRODUCT_QUERIES, STORE_CONTEXTS, STORE_LICENSES,
    XStoreAddonLicense, XStoreCanAcquireLicenseResult, XStoreContextHandle, XStoreGameLicense,
    XStoreLicenseHandle, XStoreProductQueryHandle, close_handle, complete_empty_async,
    complete_handle_async, is_live_handle, read_empty_list_result, read_handle_async_result,
    read_zero_count_result, unimpl_store_slot,
};

nyxia_guest_fn! {
/// `XStoreQueryAssociatedProductsAsync(store_context, product_kinds, max_items_per_page, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_query_associated_products_async(
    store_context: XStoreContextHandle,
    _product_kinds: u32,
    _max_items_to_retrieve_per_page: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    unsafe { complete_handle_async(async_block, &NEXT_QUERY_HANDLE, &PRODUCT_QUERIES) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryAssociatedProductsResult(async_block, product_query_handle) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `product_query_handle` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_query_associated_products_result(
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryEntitledProductsAsync(store_context, product_kinds, max_items_per_page, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_query_entitled_products_async(
    store_context: XStoreContextHandle,
    _product_kinds: u32,
    _max_items_to_retrieve_per_page: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    unsafe { complete_handle_async(async_block, &NEXT_QUERY_HANDLE, &PRODUCT_QUERIES) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryEntitledProductsResult(async_block, product_query_handle) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `product_query_handle` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_query_entitled_products_result(
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryProductForCurrentGameAsync(store_context, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_query_product_for_current_game_async(
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    unsafe { complete_handle_async(async_block, &NEXT_QUERY_HANDLE, &PRODUCT_QUERIES) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryProductForCurrentGameResult(async_block, product_query_handle) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `product_query_handle` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_query_product_for_current_game_result(
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
/// `XStoreEnumerateProductsQuery(product_query_handle, context, callback) -> HRESULT`.
///
/// Offline queries contain zero products, so `callback` is never invoked.
pub extern "win64" fn win64_xstore_enumerate_products_query(
    product_query_handle: XStoreProductQueryHandle,
    _context: *mut c_void,
    _callback: *const c_void,
) -> i32 {
    if !is_live_handle(&PRODUCT_QUERIES, product_query_handle) {
        return E_HANDLE;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XStoreProductsQueryHasMorePages(product_query_handle) -> bool`.
pub extern "win64" fn win64_xstore_products_query_has_more_pages(
    _product_query_handle: XStoreProductQueryHandle,
) -> bool {
    false
}
}

nyxia_guest_fn! {
/// `XStoreProductsQueryNextPageAsync(product_query_handle, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_products_query_next_page_async(
    product_query_handle: XStoreProductQueryHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&PRODUCT_QUERIES, product_query_handle) {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    unsafe { complete_handle_async(async_block, &NEXT_QUERY_HANDLE, &PRODUCT_QUERIES) }
}
}

nyxia_guest_fn! {
/// `XStoreProductsQueryNextPageResult(async_block, product_query_handle) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `product_query_handle` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_products_query_next_page_result(
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
/// `XStoreCloseProductsQueryHandle(product_query_handle)`.
pub extern "win64" fn win64_xstore_close_products_query_handle(
    product_query_handle: XStoreProductQueryHandle,
) {
    close_handle(&PRODUCT_QUERIES, product_query_handle);
}
}

nyxia_guest_fn! {
/// `XStoreAcquireLicenseForPackageAsync(store_context, package_identifier, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_acquire_license_for_package_async(
    store_context: XStoreContextHandle,
    package_identifier: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    if package_identifier.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    let hr = unsafe { complete_handle_async(async_block, &NEXT_LICENSE_HANDLE, &STORE_LICENSES) };
    if hr == S_OK && crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("XStoreAcquireLicenseForPackageAsync() -> S_OK");
    }
    hr
}
}

nyxia_guest_fn! {
/// `XStoreAcquireLicenseForPackageResult(async_block, store_license_handle) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `store_license_handle` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_acquire_license_for_package_result(
    async_block: *mut XAsyncBlock,
    store_license_handle: *mut XStoreLicenseHandle,
) -> i32 {
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, store_license_handle) }
}
}

nyxia_guest_fn! {
/// `XStoreIsLicenseValid(store_license_handle) -> bool`.
pub extern "win64" fn win64_xstore_is_license_valid(
    store_license_handle: XStoreLicenseHandle,
) -> bool {
    is_live_handle(&STORE_LICENSES, store_license_handle)
}
}

nyxia_guest_fn! {
/// `XStoreCloseLicenseHandle(store_license_handle)`.
pub extern "win64" fn win64_xstore_close_license_handle(store_license_handle: XStoreLicenseHandle) {
    close_handle(&STORE_LICENSES, store_license_handle);
}
}

nyxia_guest_fn! {
/// `XStoreQueryGameLicenseAsync(store_context, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_query_game_license_async(
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    let payload = XStoreGameLicense::offline_active().to_le_bytes().to_vec();
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, payload);
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("XStoreQueryGameLicenseAsync() -> S_OK (active non-trial)");
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XStoreQueryGameLicenseResult(async_block, license) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `license` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_query_game_license_result(
    async_block: *mut XAsyncBlock,
    license: *mut XStoreGameLicense,
) -> i32 {
    if async_block.is_null() || license.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null and readable.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed {
            result, payload, ..
        } => {
            if *result != S_OK {
                return *result;
            }
            if payload.len() != size_of::<XStoreGameLicense>() {
                return E_FAIL;
            }
            // SAFETY: `license` is non-null and writable for `size_of::<XStoreGameLicense>()`
            // bytes, and copying the LE payload directly guarantees zeroed padding bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    payload.as_ptr(),
                    license as *mut u8,
                    size_of::<XStoreGameLicense>(),
                );
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
/// `XStoreQueryAddOnLicensesAsync(store_context, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_query_addon_licenses_async(
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is validated inside `complete_empty_async`.
    unsafe { complete_empty_async(async_block) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryAddOnLicensesResultCount(async_block, count) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `count` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_query_addon_licenses_result_count(
    async_block: *mut XAsyncBlock,
    count: *mut u32,
) -> i32 {
    // SAFETY: pointers are validated inside `read_zero_count_result`.
    unsafe { read_zero_count_result(async_block, count) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryAddOnLicensesResult(async_block, count, addon_licenses) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid pointer; `addon_licenses` must be non-null when `count > 0`.
pub unsafe extern "win64" fn win64_xstore_query_addon_licenses_result(
    async_block: *mut XAsyncBlock,
    count: u32,
    addon_licenses: *mut XStoreAddonLicense,
) -> i32 {
    // SAFETY: pointers are validated inside `read_empty_list_result`.
    unsafe { read_empty_list_result(async_block, count, addon_licenses) }
}
}

nyxia_guest_fn! {
/// `XStoreRegisterGameLicenseChanged(store_context, queue, context, callback, token) -> HRESULT`.
///
/// # Safety
///
/// `token` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xstore_register_game_license_changed(
    store_context: XStoreContextHandle,
    _queue: XTaskQueueHandle,
    _context: *mut c_void,
    callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if token.is_null() {
        return E_POINTER;
    }
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, 0);
    }
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    if callback.is_null() {
        return E_INVALIDARG;
    }
    let tok = alloc_provider_token(&NEXT_STORE_EVENT_TOKEN, &GAME_LICENSE_CHANGED_TOKENS);
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, tok);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XStoreUnregisterGameLicenseChanged(store_context, token, wait) -> bool`.
pub extern "win64" fn win64_xstore_unregister_game_license_changed(
    store_context: XStoreContextHandle,
    token: u64,
    _wait: bool,
) -> bool {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return false;
    }
    remove_provider_token(&GAME_LICENSE_CHANGED_TOKENS, token)
}
}

nyxia_guest_fn! {
/// `XStoreRegisterPackageLicenseLost(license_handle, queue, context, callback, token) -> HRESULT`.
///
/// # Safety
///
/// `token` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xstore_register_package_license_lost(
    license_handle: XStoreLicenseHandle,
    _queue: XTaskQueueHandle,
    _context: *mut c_void,
    callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if token.is_null() {
        return E_POINTER;
    }
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, 0);
    }
    if !is_live_handle(&STORE_LICENSES, license_handle) {
        return E_HANDLE;
    }
    if callback.is_null() {
        return E_INVALIDARG;
    }
    let tok = alloc_provider_token(&NEXT_STORE_EVENT_TOKEN, &PACKAGE_LICENSE_LOST_TOKENS);
    // SAFETY: `token` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(token, tok);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XStoreUnregisterPackageLicenseLost(license_handle, token, wait) -> bool`.
pub extern "win64" fn win64_xstore_unregister_package_license_lost(
    license_handle: XStoreLicenseHandle,
    token: u64,
    _wait: bool,
) -> bool {
    if !is_live_handle(&STORE_LICENSES, license_handle) {
        return false;
    }
    remove_provider_token(&PACKAGE_LICENSE_LOST_TOKENS, token)
}
}

nyxia_guest_fn! {
/// `XStoreAcquireLicenseForDurablesAsync(store_context, store_id, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_acquire_license_for_durables_async(
    store_context: XStoreContextHandle,
    store_id: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    if store_id.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    let hr = unsafe { complete_handle_async(async_block, &NEXT_LICENSE_HANDLE, &STORE_LICENSES) };
    if hr == S_OK && crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("XStoreAcquireLicenseForDurablesAsync() -> S_OK");
    }
    hr
}
}

nyxia_guest_fn! {
/// `XStoreAcquireLicenseForDurablesResult(async_block, store_license_handle) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `store_license_handle` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_acquire_license_for_durables_result(
    async_block: *mut XAsyncBlock,
    store_license_handle: *mut XStoreLicenseHandle,
) -> i32 {
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, store_license_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_associated_products_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    product_kinds: u32,
    max_items_to_retrieve_per_page: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_associated_products_async`.
    unsafe {
        win64_xstore_query_associated_products_async(
            store_context,
            product_kinds,
            max_items_to_retrieve_per_page,
            async_block,
        )
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_associated_products_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_associated_products_result`.
    unsafe { win64_xstore_query_associated_products_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_associated_products_for_store_id_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    store_product_id: *const u8,
    _product_kinds: u32,
    _max_items_to_retrieve_per_page: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    if store_product_id.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    unsafe { complete_handle_async(async_block, &NEXT_QUERY_HANDLE, &PRODUCT_QUERIES) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_associated_products_for_store_id_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_entitled_products_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    product_kinds: u32,
    max_items_to_retrieve_per_page: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_entitled_products_async`.
    unsafe {
        win64_xstore_query_entitled_products_async(
            store_context,
            product_kinds,
            max_items_to_retrieve_per_page,
            async_block,
        )
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_entitled_products_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_entitled_products_result`.
    unsafe { win64_xstore_query_entitled_products_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "win64" fn store_provider_query_products_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    _product_kinds: u32,
    _store_ids: *const *const u8,
    _store_ids_count: usize,
    _action_filters: *const *const u8,
    _action_filters_count: usize,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is validated inside `complete_handle_async`.
    unsafe { complete_handle_async(async_block, &NEXT_QUERY_HANDLE, &PRODUCT_QUERIES) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_products_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: pointers are validated inside `read_handle_async_result`.
    unsafe { read_handle_async_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_product_for_current_game_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_product_for_current_game_async`.
    unsafe { win64_xstore_query_product_for_current_game_async(store_context, async_block) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_product_for_current_game_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_product_for_current_game_result`.
    unsafe { win64_xstore_query_product_for_current_game_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_enumerate_products_query(
    this: *mut c_void,
    product_query_handle: XStoreProductQueryHandle,
    context: *mut c_void,
    callback: *const c_void,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xstore_enumerate_products_query(product_query_handle, context, callback)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_products_query_has_more_pages(
    this: *mut c_void,
    product_query_handle: XStoreProductQueryHandle,
) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xstore_products_query_has_more_pages(product_query_handle)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_products_query_next_page_async(
    this: *mut c_void,
    product_query_handle: XStoreProductQueryHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_products_query_next_page_async`.
    unsafe { win64_xstore_products_query_next_page_async(product_query_handle, async_block) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_products_query_next_page_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    product_query_handle: *mut XStoreProductQueryHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_products_query_next_page_result`.
    unsafe { win64_xstore_products_query_next_page_result(async_block, product_query_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_close_products_query_handle(
    this: *mut c_void,
    product_query_handle: XStoreProductQueryHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xstore_close_products_query_handle(product_query_handle);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_acquire_license_for_package_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    package_identifier: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_acquire_license_for_package_async`.
    unsafe {
        win64_xstore_acquire_license_for_package_async(
            store_context,
            package_identifier,
            async_block,
        )
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_acquire_license_for_package_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    store_license_handle: *mut XStoreLicenseHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_acquire_license_for_package_result`.
    unsafe { win64_xstore_acquire_license_for_package_result(async_block, store_license_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_is_license_valid(
    this: *mut c_void,
    store_license_handle: XStoreLicenseHandle,
) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xstore_is_license_valid(store_license_handle)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_close_license_handle(
    this: *mut c_void,
    store_license_handle: XStoreLicenseHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xstore_close_license_handle(store_license_handle);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_can_acquire_license_for_package_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _package_identifier: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForPackageAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_can_acquire_license_for_package_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut XStoreCanAcquireLicenseResult,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForPackageResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_can_acquire_license_for_store_id_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForStoreIdAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_can_acquire_license_for_store_id_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut XStoreCanAcquireLicenseResult,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForStoreIdResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_game_license_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_game_license_async`.
    unsafe { win64_xstore_query_game_license_async(store_context, async_block) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_game_license_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    license: *mut XStoreGameLicense,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_game_license_result`.
    unsafe { win64_xstore_query_game_license_result(async_block, license) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_addon_licenses_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_addon_licenses_async`.
    unsafe { win64_xstore_query_addon_licenses_async(store_context, async_block) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_addon_licenses_result_count(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    count: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_addon_licenses_result_count`.
    unsafe { win64_xstore_query_addon_licenses_result_count(async_block, count) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_addon_licenses_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    count: u32,
    addon_licenses: *mut XStoreAddonLicense,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_addon_licenses_result`.
    unsafe { win64_xstore_query_addon_licenses_result(async_block, count, addon_licenses) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_register_game_license_changed(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    queue: XTaskQueueHandle,
    context: *mut c_void,
    callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_register_game_license_changed`.
    unsafe {
        win64_xstore_register_game_license_changed(store_context, queue, context, callback, token)
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_unregister_game_license_changed(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    token: u64,
    wait: bool,
) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xstore_unregister_game_license_changed(store_context, token, wait)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_register_package_license_lost(
    this: *mut c_void,
    license_handle: XStoreLicenseHandle,
    queue: XTaskQueueHandle,
    context: *mut c_void,
    callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_register_package_license_lost`.
    unsafe {
        win64_xstore_register_package_license_lost(license_handle, queue, context, callback, token)
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_unregister_package_license_lost(
    this: *mut c_void,
    license_handle: XStoreLicenseHandle,
    token: u64,
    wait: bool,
) -> bool {
    if this.is_null() {
        return false;
    }
    win64_xstore_unregister_package_license_lost(license_handle, token, wait)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_acquire_license_for_durables_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    store_id: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_acquire_license_for_durables_async`.
    unsafe { win64_xstore_acquire_license_for_durables_async(store_context, store_id, async_block) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_acquire_license_for_durables_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    store_license_handle: *mut XStoreLicenseHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_acquire_license_for_durables_result`.
    unsafe { win64_xstore_acquire_license_for_durables_result(async_block, store_license_handle) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_license_token_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _product_ids: *const *const u8,
    _product_ids_count: usize,
    _custom_developer_string: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("QueryLicenseTokenAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_license_token_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: *mut usize,
) -> i32 {
    unimpl_store_slot("QueryLicenseTokenResultSize")
}
}
