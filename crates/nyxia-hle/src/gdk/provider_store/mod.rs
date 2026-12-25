//! Clean-room offline `XStore` (`XStore.h`) `QueryApiImpl` provider and flat
//! `xgameruntime` exports.
//!
//! Serves an active non-trial offline base-game license, tracked package and
//! durable license handles, empty product queries, zero package updates, and
//! tracked license-change callback registration tokens.

mod catalog;
mod purchase_dlc;
mod types;

#[cfg(test)]
mod tests;

use std::ffi::c_void;
use std::sync::OnceLock;

use self::catalog::{
    store_provider_acquire_license_for_durables_async,
    store_provider_acquire_license_for_durables_result,
    store_provider_acquire_license_for_package_async,
    store_provider_acquire_license_for_package_result,
    store_provider_can_acquire_license_for_package_async,
    store_provider_can_acquire_license_for_package_result,
    store_provider_can_acquire_license_for_store_id_async,
    store_provider_can_acquire_license_for_store_id_result, store_provider_close_license_handle,
    store_provider_close_products_query_handle, store_provider_enumerate_products_query,
    store_provider_is_license_valid, store_provider_products_query_has_more_pages,
    store_provider_products_query_next_page_async, store_provider_products_query_next_page_result,
    store_provider_query_addon_licenses_async, store_provider_query_addon_licenses_result,
    store_provider_query_addon_licenses_result_count,
    store_provider_query_associated_products_async,
    store_provider_query_associated_products_for_store_id_async,
    store_provider_query_associated_products_for_store_id_result,
    store_provider_query_associated_products_result, store_provider_query_entitled_products_async,
    store_provider_query_entitled_products_result, store_provider_query_game_license_async,
    store_provider_query_game_license_result, store_provider_query_license_token_async,
    store_provider_query_license_token_result_size,
    store_provider_query_product_for_current_game_async,
    store_provider_query_product_for_current_game_result, store_provider_query_products_async,
    store_provider_query_products_result, store_provider_register_game_license_changed,
    store_provider_register_package_license_lost, store_provider_unregister_game_license_changed,
    store_provider_unregister_package_license_lost,
};
use self::purchase_dlc::{
    store_provider_download_and_install_package_updates_async,
    store_provider_download_and_install_package_updates_result,
    store_provider_download_and_install_packages_async,
    store_provider_download_and_install_packages_result,
    store_provider_download_and_install_packages_result_count,
    store_provider_get_user_collections_id_async, store_provider_get_user_collections_id_result,
    store_provider_get_user_collections_id_result_size, store_provider_get_user_purchase_id_async,
    store_provider_get_user_purchase_id_result, store_provider_get_user_purchase_id_result_size,
    store_provider_is_availability_purchasable,
    store_provider_query_consumable_balance_remaining_async,
    store_provider_query_consumable_balance_remaining_result,
    store_provider_query_game_and_dlc_package_updates_async,
    store_provider_query_game_and_dlc_package_updates_result,
    store_provider_query_game_and_dlc_package_updates_result_count,
    store_provider_query_package_identifier, store_provider_query_package_updates_async,
    store_provider_query_package_updates_result, store_provider_query_package_updates_result_count,
    store_provider_report_consumable_fulfillment_async,
    store_provider_report_consumable_fulfillment_result,
    store_provider_show_associated_products_ui_async,
    store_provider_show_associated_products_ui_result, store_provider_show_gifting_ui_async,
    store_provider_show_gifting_ui_result, store_provider_show_product_page_ui_async,
    store_provider_show_product_page_ui_result, store_provider_show_purchase_ui_async,
    store_provider_show_purchase_ui_result, store_provider_show_rate_and_review_ui_async,
    store_provider_show_rate_and_review_ui_result, store_provider_show_redeem_token_ui_async,
    store_provider_show_redeem_token_ui_result,
};
use self::types::{NEXT_CONTEXT_HANDLE, STORE_CONTEXTS, alloc_handle, close_handle};
use super::common::{
    E_HANDLE, E_INVALIDARG, E_POINTER, IID_XSTORE_DURABLES, IID_XSTORE_PROVIDER, PROVIDER_XSTORE,
    S_OK, XUserHandle, com_add_ref_count, com_query_interface_multi, com_release_obj,
};
use super::user::lookup_user_xuid;

pub use self::catalog::{
    win64_xstore_acquire_license_for_durables_async,
    win64_xstore_acquire_license_for_durables_result,
    win64_xstore_acquire_license_for_package_async,
    win64_xstore_acquire_license_for_package_result, win64_xstore_close_license_handle,
    win64_xstore_close_products_query_handle, win64_xstore_enumerate_products_query,
    win64_xstore_is_license_valid, win64_xstore_products_query_has_more_pages,
    win64_xstore_products_query_next_page_async, win64_xstore_products_query_next_page_result,
    win64_xstore_query_addon_licenses_async, win64_xstore_query_addon_licenses_result,
    win64_xstore_query_addon_licenses_result_count, win64_xstore_query_associated_products_async,
    win64_xstore_query_associated_products_result, win64_xstore_query_entitled_products_async,
    win64_xstore_query_entitled_products_result, win64_xstore_query_game_license_async,
    win64_xstore_query_game_license_result, win64_xstore_query_product_for_current_game_async,
    win64_xstore_query_product_for_current_game_result, win64_xstore_register_game_license_changed,
    win64_xstore_register_package_license_lost, win64_xstore_unregister_game_license_changed,
    win64_xstore_unregister_package_license_lost,
};
pub use self::purchase_dlc::{
    win64_xstore_query_game_and_dlc_package_updates_async,
    win64_xstore_query_game_and_dlc_package_updates_result,
    win64_xstore_query_game_and_dlc_package_updates_result_count,
};
pub(super) use self::types::XStoreProviderObject;
pub use self::types::{
    IN_APP_OFFER_TOKEN_MAX_SIZE, IXStoreProviderVtbl, SKU_ID_SIZE, STORE_SKU_ID_SIZE,
    TRIAL_UNIQUE_ID_MAX_SIZE, XSTORE_CAN_LICENSE_STATUS_LICENSABLE,
    XSTORE_CAN_LICENSE_STATUS_NOT_APPLICABLE, XSTORE_CAN_LICENSE_STATUS_NOT_LICENSABLE_TO_USER,
    XSTORE_OFFLINE_LICENSE_EXPIRATION, XSTORE_OFFLINE_SKU_STORE_ID, XStoreAddonLicense,
    XStoreCanAcquireLicenseResult, XStoreContextHandle, XStoreGameLicense, XStoreLicenseHandle,
    XStorePackageUpdate, XStoreProductQueryHandle,
};
pub use super::common::XPACKAGE_IDENTIFIER_MAX_LENGTH;

// ---------------------------------------------------------------------------
// Flat `xgameruntime` exports
// ---------------------------------------------------------------------------

nyxia_guest_fn! {
/// `XStoreCreateContext(user, store_context) -> HRESULT`.
///
/// Accepts either a live `XUserHandle` or `null` per the public GDK spec.
///
/// # Safety
///
/// `store_context` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xstore_create_context(
    user: XUserHandle,
    store_context: *mut XStoreContextHandle,
) -> i32 {
    if store_context.is_null() {
        return E_POINTER;
    }
    // SAFETY: `store_context` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(store_context, std::ptr::null_mut());
    }
    if !user.is_null() && lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    let handle = alloc_handle(&NEXT_CONTEXT_HANDLE, &STORE_CONTEXTS);
    // SAFETY: `store_context` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(store_context, handle);
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XStoreCreateContext(user={:#x}) -> S_OK (handle={:#x})",
            user as usize, handle as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XStoreCloseContextHandle(store_context)`.
pub extern "win64" fn win64_xstore_close_context_handle(store_context: XStoreContextHandle) {
    close_handle(&STORE_CONTEXTS, store_context);
}
}

// ---------------------------------------------------------------------------
// COM provider vtable thunks (slots 0..=75)
// ---------------------------------------------------------------------------

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_query_interface(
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
    // SAFETY: `this` points to a live `XStoreProviderObject`.
    let obj = unsafe { &*(this as *const XStoreProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XSTORE_PROVIDER, IID_XSTORE_DURABLES, PROVIDER_XSTORE],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XStoreProviderObject`.
    let obj = unsafe { &*(this as *const XStoreProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XStoreProviderObject;
    // SAFETY: `obj` points to a live `XStoreProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XStoreProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_create_context(
    this: *mut c_void,
    user: XUserHandle,
    store_context: *mut XStoreContextHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xstore_create_context`.
    unsafe { win64_xstore_create_context(user, store_context) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_close_context_handle(
    this: *mut c_void,
    store_context: XStoreContextHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xstore_close_context_handle(store_context);
}
}

pub(super) fn xstore_provider_vtbl() -> &'static IXStoreProviderVtbl {
    static VTBL: OnceLock<IXStoreProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXStoreProviderVtbl {
            query_interface: store_provider_query_interface,
            add_ref: store_provider_add_ref,
            release: store_provider_release,
            create_context: store_provider_create_context,
            close_context_handle: store_provider_close_context_handle,
            query_associated_products_async: store_provider_query_associated_products_async,
            query_associated_products_result: store_provider_query_associated_products_result,
            query_associated_products_for_store_id_async:
                store_provider_query_associated_products_for_store_id_async,
            query_associated_products_for_store_id_result:
                store_provider_query_associated_products_for_store_id_result,
            query_entitled_products_async: store_provider_query_entitled_products_async,
            query_entitled_products_result: store_provider_query_entitled_products_result,
            query_products_async: store_provider_query_products_async,
            query_products_result: store_provider_query_products_result,
            query_product_for_current_game_async:
                store_provider_query_product_for_current_game_async,
            query_product_for_current_game_result:
                store_provider_query_product_for_current_game_result,
            enumerate_products_query: store_provider_enumerate_products_query,
            products_query_has_more_pages: store_provider_products_query_has_more_pages,
            products_query_next_page_async: store_provider_products_query_next_page_async,
            products_query_next_page_result: store_provider_products_query_next_page_result,
            close_products_query_handle: store_provider_close_products_query_handle,
            acquire_license_for_package_async: store_provider_acquire_license_for_package_async,
            acquire_license_for_package_result: store_provider_acquire_license_for_package_result,
            is_license_valid: store_provider_is_license_valid,
            close_license_handle: store_provider_close_license_handle,
            can_acquire_license_for_package_async:
                store_provider_can_acquire_license_for_package_async,
            can_acquire_license_for_package_result:
                store_provider_can_acquire_license_for_package_result,
            can_acquire_license_for_store_id_async:
                store_provider_can_acquire_license_for_store_id_async,
            can_acquire_license_for_store_id_result:
                store_provider_can_acquire_license_for_store_id_result,
            query_game_license_async: store_provider_query_game_license_async,
            query_game_license_result: store_provider_query_game_license_result,
            query_addon_licenses_async: store_provider_query_addon_licenses_async,
            query_addon_licenses_result_count: store_provider_query_addon_licenses_result_count,
            query_addon_licenses_result: store_provider_query_addon_licenses_result,
            query_consumable_balance_remaining_async:
                store_provider_query_consumable_balance_remaining_async,
            query_consumable_balance_remaining_result:
                store_provider_query_consumable_balance_remaining_result,
            report_consumable_fulfillment_async: store_provider_report_consumable_fulfillment_async,
            report_consumable_fulfillment_result:
                store_provider_report_consumable_fulfillment_result,
            get_user_collections_id_async: store_provider_get_user_collections_id_async,
            get_user_collections_id_result_size: store_provider_get_user_collections_id_result_size,
            get_user_collections_id_result: store_provider_get_user_collections_id_result,
            get_user_purchase_id_async: store_provider_get_user_purchase_id_async,
            get_user_purchase_id_result_size: store_provider_get_user_purchase_id_result_size,
            get_user_purchase_id_result: store_provider_get_user_purchase_id_result,
            show_associated_products_ui_async: store_provider_show_associated_products_ui_async,
            show_associated_products_ui_result: store_provider_show_associated_products_ui_result,
            show_product_page_ui_async: store_provider_show_product_page_ui_async,
            show_product_page_ui_result: store_provider_show_product_page_ui_result,
            show_purchase_ui_async: store_provider_show_purchase_ui_async,
            show_purchase_ui_result: store_provider_show_purchase_ui_result,
            show_rate_and_review_ui_async: store_provider_show_rate_and_review_ui_async,
            show_rate_and_review_ui_result: store_provider_show_rate_and_review_ui_result,
            show_redeem_token_ui_async: store_provider_show_redeem_token_ui_async,
            show_redeem_token_ui_result: store_provider_show_redeem_token_ui_result,
            show_gifting_ui_async: store_provider_show_gifting_ui_async,
            show_gifting_ui_result: store_provider_show_gifting_ui_result,
            query_game_and_dlc_package_updates_async:
                store_provider_query_game_and_dlc_package_updates_async,
            query_game_and_dlc_package_updates_result_count:
                store_provider_query_game_and_dlc_package_updates_result_count,
            query_game_and_dlc_package_updates_result:
                store_provider_query_game_and_dlc_package_updates_result,
            query_package_updates_async: store_provider_query_package_updates_async,
            query_package_updates_result_count: store_provider_query_package_updates_result_count,
            query_package_updates_result: store_provider_query_package_updates_result,
            download_and_install_package_updates_async:
                store_provider_download_and_install_package_updates_async,
            download_and_install_package_updates_result:
                store_provider_download_and_install_package_updates_result,
            download_and_install_packages_async: store_provider_download_and_install_packages_async,
            download_and_install_packages_result_count:
                store_provider_download_and_install_packages_result_count,
            download_and_install_packages_result:
                store_provider_download_and_install_packages_result,
            register_game_license_changed: store_provider_register_game_license_changed,
            unregister_game_license_changed: store_provider_unregister_game_license_changed,
            register_package_license_lost: store_provider_register_package_license_lost,
            unregister_package_license_lost: store_provider_unregister_package_license_lost,
            is_availability_purchasable: store_provider_is_availability_purchasable,
            acquire_license_for_durables_async: store_provider_acquire_license_for_durables_async,
            acquire_license_for_durables_result: store_provider_acquire_license_for_durables_result,
            query_package_identifier: store_provider_query_package_identifier,
            query_license_token_async: store_provider_query_license_token_async,
            query_license_token_result_size: store_provider_query_license_token_result_size,
        };
        // SAFETY: `IXStoreProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}
