use std::ffi::c_void;

use super::super::async_ops::XAsyncBlock;
use super::super::common::{E_HANDLE, E_INVALIDARG, S_OK};
use super::XPACKAGE_IDENTIFIER_MAX_LENGTH;
use super::types::{
    STORE_CONTEXTS, XStoreContextHandle, XStorePackageUpdate, complete_empty_async, is_live_handle,
    read_empty_list_result, read_zero_count_result, unimpl_store_slot,
};

nyxia_guest_fn! {
/// `XStoreQueryGameAndDlcPackageUpdatesAsync(store_context, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xstore_query_game_and_dlc_package_updates_async(
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if !is_live_handle(&STORE_CONTEXTS, store_context) {
        return E_HANDLE;
    }
    // SAFETY: `async_block` is validated inside `complete_empty_async`.
    let hr = unsafe { complete_empty_async(async_block) };
    if hr == S_OK && crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(
            "XStoreQueryGameAndDlcPackageUpdatesAsync() -> S_OK (0 updates)",
        );
    }
    hr
}
}

nyxia_guest_fn! {
/// `XStoreQueryGameAndDlcPackageUpdatesResultCount(async_block, count) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `count` must be valid pointers.
pub unsafe extern "win64" fn win64_xstore_query_game_and_dlc_package_updates_result_count(
    async_block: *mut XAsyncBlock,
    count: *mut u32,
) -> i32 {
    // SAFETY: pointers are validated inside `read_zero_count_result`.
    unsafe { read_zero_count_result(async_block, count) }
}
}

nyxia_guest_fn! {
/// `XStoreQueryGameAndDlcPackageUpdatesResult(async_block, count, package_updates) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be a valid pointer; `package_updates` must be non-null when `count > 0`.
pub unsafe extern "win64" fn win64_xstore_query_game_and_dlc_package_updates_result(
    async_block: *mut XAsyncBlock,
    count: u32,
    package_updates: *mut XStorePackageUpdate,
) -> i32 {
    // SAFETY: pointers are validated inside `read_empty_list_result`.
    unsafe { read_empty_list_result(async_block, count, package_updates) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_consumable_balance_remaining_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("QueryConsumableBalanceRemainingAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_consumable_balance_remaining_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut c_void,
) -> i32 {
    unimpl_store_slot("QueryConsumableBalanceRemainingResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_report_consumable_fulfillment_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _quantity: u32,
    _tracking_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ReportConsumableFulfillmentAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_report_consumable_fulfillment_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut c_void,
) -> i32 {
    unimpl_store_slot("ReportConsumableFulfillmentResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_get_user_collections_id_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _service_ticket: *const u8,
    _publisher_user_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("GetUserCollectionsIdAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_get_user_collections_id_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: *mut usize,
) -> i32 {
    unimpl_store_slot("GetUserCollectionsIdResultSize")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_get_user_collections_id_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: usize,
    _result: *mut u8,
) -> i32 {
    unimpl_store_slot("GetUserCollectionsIdResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_get_user_purchase_id_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _service_ticket: *const u8,
    _publisher_user_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("GetUserPurchaseIdAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_get_user_purchase_id_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: *mut usize,
) -> i32 {
    unimpl_store_slot("GetUserPurchaseIdResultSize")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_get_user_purchase_id_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: usize,
    _result: *mut u8,
) -> i32 {
    unimpl_store_slot("GetUserPurchaseIdResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_associated_products_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _product_kinds: u32,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowAssociatedProductsUIAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_associated_products_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowAssociatedProductsUIResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_product_page_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowProductPageUIAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_product_page_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowProductPageUIResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_purchase_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _name: *const u8,
    _extended_json_data: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowPurchaseUIAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_purchase_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowPurchaseUIResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_rate_and_review_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowRateAndReviewUIAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_rate_and_review_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut c_void,
) -> i32 {
    unimpl_store_slot("ShowRateAndReviewUIResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_redeem_token_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _token: *const u8,
    _allowed_store_ids: *const *const u8,
    _allowed_store_ids_count: usize,
    _disallow_csv_conversion: bool,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowRedeemTokenUIAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_redeem_token_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowRedeemTokenUIResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_gifting_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _name: *const u8,
    _extended_json_data: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowGiftingUIAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_show_gifting_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowGiftingUIResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_game_and_dlc_package_updates_async(
    this: *mut c_void,
    store_context: XStoreContextHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_game_and_dlc_package_updates_async`.
    unsafe { win64_xstore_query_game_and_dlc_package_updates_async(store_context, async_block) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_game_and_dlc_package_updates_result_count(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    count: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_game_and_dlc_package_updates_result_count`.
    unsafe { win64_xstore_query_game_and_dlc_package_updates_result_count(async_block, count) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_game_and_dlc_package_updates_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    count: u32,
    package_updates: *mut XStorePackageUpdate,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_query_game_and_dlc_package_updates_result`.
    unsafe {
        win64_xstore_query_game_and_dlc_package_updates_result(async_block, count, package_updates)
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_package_updates_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _package_identifiers: *const *const u8,
    _package_identifiers_count: usize,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("QueryPackageUpdatesAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_package_updates_result_count(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: *mut u32,
) -> i32 {
    unimpl_store_slot("QueryPackageUpdatesResultCount")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_package_updates_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: u32,
    _package_updates: *mut XStorePackageUpdate,
) -> i32 {
    unimpl_store_slot("QueryPackageUpdatesResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_download_and_install_package_updates_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _package_identifiers: *const *const u8,
    _package_identifiers_count: usize,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackageUpdatesAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_download_and_install_package_updates_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackageUpdatesResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_download_and_install_packages_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_ids: *const *const u8,
    _store_ids_count: usize,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackagesAsync")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_download_and_install_packages_result_count(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: *mut u32,
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackagesResultCount")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_download_and_install_packages_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: u32,
    _package_identifiers: *mut [u8; XPACKAGE_IDENTIFIER_MAX_LENGTH],
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackagesResult")
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_is_availability_purchasable(
    _this: *mut c_void,
    _availability: *const c_void,
) -> bool {
    false
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn store_provider_query_package_identifier(
    _this: *mut c_void,
    _store_id: *const u8,
    _size: usize,
    _package_identifier: *mut u8,
) -> i32 {
    unimpl_store_slot("QueryPackageIdentifier")
}
}
