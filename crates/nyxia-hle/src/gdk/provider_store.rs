//! Clean-room offline `XStore` (`XStore.h`) `QueryApiImpl` provider and flat
//! `xgameruntime` exports.
//!
//! Serves an active non-trial offline base-game license, tracked package and
//! durable license handles, empty product queries, zero package updates, and
//! tracked license-change callback registration tokens.

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, init_async_block, lookup_async_block,
};
use super::common::{
    E_ABORT, E_FAIL, E_HANDLE, E_INVALIDARG, E_PENDING, E_POINTER, IID_XSTORE_DURABLES,
    IID_XSTORE_PROVIDER, PROVIDER_XSTORE, S_OK, XTaskQueueHandle, XUserHandle,
    alloc_provider_token, com_add_ref_count, com_query_interface_multi, com_release_obj,
    copy_fixed_cstr, remove_provider_token,
};
use super::user::lookup_user_xuid;
use crate::dstorage::E_NOTIMPL;

/// Buffer size for a full Store SKU identifier (`"12-char-id/0001\0"`, 18 bytes).
pub const STORE_SKU_ID_SIZE: usize = 18;
/// Maximum buffer size for `XStoreGameLicense::trial_unique_id` (64 bytes).
pub const TRIAL_UNIQUE_ID_MAX_SIZE: usize = 64;
/// Maximum buffer size for `XStoreAddonLicense::in_app_offer_token` (64 bytes).
pub const IN_APP_OFFER_TOKEN_MAX_SIZE: usize = 64;
/// Maximum buffer size for a package identifier string including NUL (33 bytes).
pub const XPACKAGE_IDENTIFIER_MAX_LENGTH: usize = 33;
/// Buffer size for a short 4-character SKU identifier including NUL (`"0001\0"` / `"DISC\0"`).
///
/// Public `docs.xbox.com` documentation declares `char licensableSku[SKU_ID_SIZE]`
/// without printing the numeric macro literal; 4 ASCII characters plus NUL yields
/// 5 bytes, with `status` aligned at offset 8 (12 bytes total on x64 MSVC).
pub const SKU_ID_SIZE: usize = 5;

/// `XStoreCanLicenseStatus::NotLicensableToUser` (`0`).
pub const XSTORE_CAN_LICENSE_STATUS_NOT_LICENSABLE_TO_USER: u32 = 0;
/// `XStoreCanLicenseStatus::Licensable` (`1`).
pub const XSTORE_CAN_LICENSE_STATUS_LICENSABLE: u32 = 1;
/// `XStoreCanLicenseStatus::LicenseActionNotApplicableToProduct` (`2`).
pub const XSTORE_CAN_LICENSE_STATUS_NOT_APPLICABLE: u32 = 2;

/// Far-future offline license expiration (`2100-01-01T00:00:00Z` as 64-bit `time_t`).
///
/// Uses Unix epoch seconds matching MSVC x64 `__time64_t` and stays well below
/// CRT `_localtime64_s` / `_gmtime64_s` upper bounds.
pub const XSTORE_OFFLINE_LICENSE_EXPIRATION: i64 = 4_102_444_800;

/// Default synthetic offline SKU store ID written into [`XStoreGameLicense`].
pub const XSTORE_OFFLINE_SKU_STORE_ID: &[u8] = b"0001\0";

/// Opaque handle to an `XStore` context created by `XStoreCreateContext`.
pub type XStoreContextHandle = *mut c_void;
/// Opaque handle to an `XStore` license acquired for a package or durable.
pub type XStoreLicenseHandle = *mut c_void;
/// Opaque handle to an `XStore` product query.
pub type XStoreProductQueryHandle = *mut c_void;

/// Clean-room `XStoreGameLicense` matching the public Win64 GDK ABI layout (104 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XStoreGameLicense {
    /// NUL-terminated store SKU identifier.
    pub sku_store_id: [u8; STORE_SKU_ID_SIZE],
    /// Whether the base-game license is currently active.
    pub is_active: bool,
    /// Whether a trial license is owned by the context user.
    pub is_trial_owned_by_this_user: bool,
    /// Whether the license originates from a physical disc.
    pub is_disc_license: bool,
    /// Whether the license is a trial license.
    pub is_trial: bool,
    /// Remaining trial time in seconds (`0` for non-trial licenses).
    pub trial_time_remaining_in_seconds: u32,
    /// Unique identifier for the trial (`""` for non-trial licenses).
    pub trial_unique_id: [u8; TRIAL_UNIQUE_ID_MAX_SIZE],
    /// Expiration timestamp (`__time64_t`, Unix epoch seconds).
    pub expiration_date: i64,
}

impl XStoreGameLicense {
    /// Construct the default active non-trial offline digital base-game license.
    #[must_use]
    pub fn offline_active() -> Self {
        Self {
            sku_store_id: copy_fixed_cstr(XSTORE_OFFLINE_SKU_STORE_ID),
            is_active: true,
            is_trial_owned_by_this_user: false,
            is_disc_license: false,
            is_trial: false,
            trial_time_remaining_in_seconds: 0,
            trial_unique_id: [0u8; TRIAL_UNIQUE_ID_MAX_SIZE],
            expiration_date: XSTORE_OFFLINE_LICENSE_EXPIRATION,
        }
    }

    fn to_le_bytes(self) -> [u8; size_of::<Self>()] {
        let mut buf = [0u8; size_of::<Self>()];
        buf[0..STORE_SKU_ID_SIZE].copy_from_slice(&self.sku_store_id);
        buf[18] = u8::from(self.is_active);
        buf[19] = u8::from(self.is_trial_owned_by_this_user);
        buf[20] = u8::from(self.is_disc_license);
        buf[21] = u8::from(self.is_trial);
        buf[24..28].copy_from_slice(&self.trial_time_remaining_in_seconds.to_le_bytes());
        buf[28..28 + TRIAL_UNIQUE_ID_MAX_SIZE].copy_from_slice(&self.trial_unique_id);
        buf[96..104].copy_from_slice(&self.expiration_date.to_le_bytes());
        buf
    }

    #[cfg(test)]
    fn from_le_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() != size_of::<Self>() {
            return None;
        }
        let mut sku_store_id = [0u8; STORE_SKU_ID_SIZE];
        sku_store_id.copy_from_slice(&buf[0..STORE_SKU_ID_SIZE]);
        let mut trial_unique_id = [0u8; TRIAL_UNIQUE_ID_MAX_SIZE];
        trial_unique_id.copy_from_slice(&buf[28..28 + TRIAL_UNIQUE_ID_MAX_SIZE]);
        Some(Self {
            sku_store_id,
            is_active: buf[18] != 0,
            is_trial_owned_by_this_user: buf[19] != 0,
            is_disc_license: buf[20] != 0,
            is_trial: buf[21] != 0,
            trial_time_remaining_in_seconds: u32::from_le_bytes(buf[24..28].try_into().ok()?),
            trial_unique_id,
            expiration_date: i64::from_le_bytes(buf[96..104].try_into().ok()?),
        })
    }
}

/// Clean-room `XStoreAddonLicense` matching the public Win64 GDK ABI layout (96 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XStoreAddonLicense {
    /// NUL-terminated store SKU identifier for the add-on.
    pub sku_store_id: [u8; STORE_SKU_ID_SIZE],
    /// Title-defined NUL-terminated in-app offer token.
    pub in_app_offer_token: [u8; IN_APP_OFFER_TOKEN_MAX_SIZE],
    /// Whether the add-on license is currently active.
    pub is_active: bool,
    /// Expiration timestamp (`__time64_t`, Unix epoch seconds).
    pub expiration_date: i64,
}

/// Clean-room `XStorePackageUpdate` matching the public Win64 GDK ABI layout (34 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XStorePackageUpdate {
    /// NUL-terminated unique package identifier.
    pub package_identifier: [u8; XPACKAGE_IDENTIFIER_MAX_LENGTH],
    /// Whether the package update is mandatory.
    pub is_mandatory: bool,
}

/// Clean-room `XStoreCanAcquireLicenseResult` matching the public Win64 GDK ABI layout.
///
/// `licensable_sku` is sized to [`SKU_ID_SIZE`] (5 bytes, padded to 8 before `status`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XStoreCanAcquireLicenseResult {
    /// SKU identifier eligible for licensing (or `"DISC"` for physical media).
    pub licensable_sku: [u8; SKU_ID_SIZE],
    /// Licensing eligibility (`XStoreCanLicenseStatus`).
    pub status: u32,
}

/// COM vtable for the `XStore` `QueryApiImpl` provider (76 slots, `0..=75`).
///
/// Shared by both `IID_XSTORE_PROVIDER` and the extended durables interface
/// `IID_XSTORE_DURABLES` (slots 71 and 72).
#[repr(C)]
pub struct IXStoreProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `CreateContext` (slot 3, `+0x18`).
    pub create_context: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            user: XUserHandle,
            store_context: *mut XStoreContextHandle,
        ) -> i32
    ),
    /// `CloseContextHandle` (slot 4, `+0x20`).
    pub close_context_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, store_context: XStoreContextHandle)
    ),
    /// `QueryAssociatedProductsAsync` (slot 5, `+0x28`).
    pub query_associated_products_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            product_kinds: u32,
            max_items_to_retrieve_per_page: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryAssociatedProductsResult` (slot 6, `+0x30`).
    pub query_associated_products_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            product_query_handle: *mut XStoreProductQueryHandle,
        ) -> i32
    ),
    /// `QueryAssociatedProductsForStoreIdAsync` (slot 7, `+0x38`).
    pub query_associated_products_for_store_id_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            product_kinds: u32,
            max_items_to_retrieve_per_page: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryAssociatedProductsForStoreIdResult` (slot 8, `+0x40`).
    pub query_associated_products_for_store_id_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            product_query_handle: *mut XStoreProductQueryHandle,
        ) -> i32
    ),
    /// `QueryEntitledProductsAsync` (slot 9, `+0x48`).
    pub query_entitled_products_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            product_kinds: u32,
            max_items_to_retrieve_per_page: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryEntitledProductsResult` (slot 10, `+0x50`).
    pub query_entitled_products_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            product_query_handle: *mut XStoreProductQueryHandle,
        ) -> i32
    ),
    /// `QueryProductsAsync` (slot 11, `+0x58`).
    #[allow(clippy::too_many_arguments)]
    pub query_products_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            product_kinds: u32,
            store_ids: *const *const u8,
            store_ids_count: usize,
            action_filters: *const *const u8,
            action_filters_count: usize,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryProductsResult` (slot 12, `+0x60`).
    pub query_products_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            product_query_handle: *mut XStoreProductQueryHandle,
        ) -> i32
    ),
    /// `QueryProductForCurrentGameAsync` (slot 13, `+0x68`).
    pub query_product_for_current_game_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryProductForCurrentGameResult` (slot 14, `+0x70`).
    pub query_product_for_current_game_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            product_query_handle: *mut XStoreProductQueryHandle,
        ) -> i32
    ),
    /// `EnumerateProductsQuery` (slot 15, `+0x78`).
    pub enumerate_products_query: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            product_query_handle: XStoreProductQueryHandle,
            context: *mut c_void,
            callback: *const c_void,
        ) -> i32
    ),
    /// `ProductsQueryHasMorePages` (slot 16, `+0x80`).
    pub products_query_has_more_pages: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            product_query_handle: XStoreProductQueryHandle,
        ) -> bool
    ),
    /// `ProductsQueryNextPageAsync` (slot 17, `+0x88`).
    pub products_query_next_page_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            product_query_handle: XStoreProductQueryHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ProductsQueryNextPageResult` (slot 18, `+0x90`).
    pub products_query_next_page_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            product_query_handle: *mut XStoreProductQueryHandle,
        ) -> i32
    ),
    /// `CloseProductsQueryHandle` (slot 19, `+0x98`).
    pub close_products_query_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, product_query_handle: XStoreProductQueryHandle)
    ),
    /// `AcquireLicenseForPackageAsync` (slot 20, `+0xA0`).
    pub acquire_license_for_package_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            package_identifier: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `AcquireLicenseForPackageResult` (slot 21, `+0xA8`).
    pub acquire_license_for_package_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            store_license_handle: *mut XStoreLicenseHandle,
        ) -> i32
    ),
    /// `IsLicenseValid` (slot 22, `+0xB0`).
    pub is_license_valid: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_license_handle: XStoreLicenseHandle,
        ) -> bool
    ),
    /// `CloseLicenseHandle` (slot 23, `+0xB8`).
    pub close_license_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, store_license_handle: XStoreLicenseHandle)
    ),
    /// `CanAcquireLicenseForPackageAsync` (slot 24, `+0xC0`).
    pub can_acquire_license_for_package_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            package_identifier: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `CanAcquireLicenseForPackageResult` (slot 25, `+0xC8`).
    pub can_acquire_license_for_package_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            result: *mut XStoreCanAcquireLicenseResult,
        ) -> i32
    ),
    /// `CanAcquireLicenseForStoreIdAsync` (slot 26, `+0xD0`).
    pub can_acquire_license_for_store_id_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `CanAcquireLicenseForStoreIdResult` (slot 27, `+0xD8`).
    pub can_acquire_license_for_store_id_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            result: *mut XStoreCanAcquireLicenseResult,
        ) -> i32
    ),
    /// `QueryGameLicenseAsync` (slot 28, `+0xE0`).
    pub query_game_license_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryGameLicenseResult` (slot 29, `+0xE8`).
    pub query_game_license_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            license: *mut XStoreGameLicense,
        ) -> i32
    ),
    /// `QueryAddOnLicensesAsync` (slot 30, `+0xF0`).
    pub query_addon_licenses_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryAddOnLicensesResultCount` (slot 31, `+0xF8`).
    pub query_addon_licenses_result_count: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: *mut u32,
        ) -> i32
    ),
    /// `QueryAddOnLicensesResult` (slot 32, `+0x100`).
    pub query_addon_licenses_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: u32,
            addon_licenses: *mut XStoreAddonLicense,
        ) -> i32
    ),
    /// `QueryConsumableBalanceRemainingAsync` (slot 33, `+0x108`).
    pub query_consumable_balance_remaining_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryConsumableBalanceRemainingResult` (slot 34, `+0x110`).
    pub query_consumable_balance_remaining_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            result: *mut c_void,
        ) -> i32
    ),
    /// `ReportConsumableFulfillmentAsync` (slot 35, `+0x118`).
    pub report_consumable_fulfillment_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            quantity: u32,
            tracking_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ReportConsumableFulfillmentResult` (slot 36, `+0x120`).
    pub report_consumable_fulfillment_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            result: *mut c_void,
        ) -> i32
    ),
    /// `GetUserCollectionsIdAsync` (slot 37, `+0x128`).
    pub get_user_collections_id_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            service_ticket: *const u8,
            publisher_user_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetUserCollectionsIdResultSize` (slot 38, `+0x130`).
    pub get_user_collections_id_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            size: *mut usize,
        ) -> i32
    ),
    /// `GetUserCollectionsIdResult` (slot 39, `+0x138`).
    pub get_user_collections_id_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            size: usize,
            result: *mut u8,
        ) -> i32
    ),
    /// `GetUserPurchaseIdAsync` (slot 40, `+0x140`).
    pub get_user_purchase_id_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            service_ticket: *const u8,
            publisher_user_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetUserPurchaseIdResultSize` (slot 41, `+0x148`).
    pub get_user_purchase_id_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            size: *mut usize,
        ) -> i32
    ),
    /// `GetUserPurchaseIdResult` (slot 42, `+0x150`).
    pub get_user_purchase_id_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            size: usize,
            result: *mut u8,
        ) -> i32
    ),
    /// `ShowAssociatedProductsUIAsync` (slot 43, `+0x158`).
    pub show_associated_products_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            product_kinds: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ShowAssociatedProductsUIResult` (slot 44, `+0x160`).
    pub show_associated_products_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `ShowProductPageUIAsync` (slot 45, `+0x168`).
    pub show_product_page_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ShowProductPageUIResult` (slot 46, `+0x170`).
    pub show_product_page_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `ShowPurchaseUIAsync` (slot 47, `+0x178`).
    pub show_purchase_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            name: *const u8,
            extended_json_data: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ShowPurchaseUIResult` (slot 48, `+0x180`).
    pub show_purchase_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `ShowRateAndReviewUIAsync` (slot 49, `+0x188`).
    pub show_rate_and_review_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ShowRateAndReviewUIResult` (slot 50, `+0x190`).
    pub show_rate_and_review_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            result: *mut c_void,
        ) -> i32
    ),
    /// `ShowRedeemTokenUIAsync` (slot 51, `+0x198`).
    pub show_redeem_token_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            token: *const u8,
            allowed_store_ids: *const *const u8,
            allowed_store_ids_count: usize,
            disallow_csv_conversion: bool,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ShowRedeemTokenUIResult` (slot 52, `+0x1A0`).
    pub show_redeem_token_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `ShowGiftingUIAsync` (slot 53, `+0x1A8`).
    pub show_gifting_ui_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_product_id: *const u8,
            name: *const u8,
            extended_json_data: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ShowGiftingUIResult` (slot 54, `+0x1B0`).
    pub show_gifting_ui_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `QueryGameAndDlcPackageUpdatesAsync` (slot 55, `+0x1B8`).
    pub query_game_and_dlc_package_updates_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryGameAndDlcPackageUpdatesResultCount` (slot 56, `+0x1C0`).
    pub query_game_and_dlc_package_updates_result_count: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: *mut u32,
        ) -> i32
    ),
    /// `QueryGameAndDlcPackageUpdatesResult` (slot 57, `+0x1C8`).
    pub query_game_and_dlc_package_updates_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: u32,
            package_updates: *mut XStorePackageUpdate,
        ) -> i32
    ),
    /// `QueryPackageUpdatesAsync` (slot 58, `+0x1D0`).
    pub query_package_updates_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            package_identifiers: *const *const u8,
            package_identifiers_count: usize,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryPackageUpdatesResultCount` (slot 59, `+0x1D8`).
    pub query_package_updates_result_count: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: *mut u32,
        ) -> i32
    ),
    /// `QueryPackageUpdatesResult` (slot 60, `+0x1E0`).
    pub query_package_updates_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: u32,
            package_updates: *mut XStorePackageUpdate,
        ) -> i32
    ),
    /// `DownloadAndInstallPackageUpdatesAsync` (slot 61, `+0x1E8`).
    pub download_and_install_package_updates_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            package_identifiers: *const *const u8,
            package_identifiers_count: usize,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `DownloadAndInstallPackageUpdatesResult` (slot 62, `+0x1F0`).
    pub download_and_install_package_updates_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `DownloadAndInstallPackagesAsync` (slot 63, `+0x1F8`).
    pub download_and_install_packages_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_ids: *const *const u8,
            store_ids_count: usize,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `DownloadAndInstallPackagesResultCount` (slot 64, `+0x200`).
    pub download_and_install_packages_result_count: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: *mut u32,
        ) -> i32
    ),
    /// `DownloadAndInstallPackagesResult` (slot 65, `+0x208`).
    pub download_and_install_packages_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            count: u32,
            package_identifiers: *mut [u8; XPACKAGE_IDENTIFIER_MAX_LENGTH],
        ) -> i32
    ),
    /// `RegisterGameLicenseChanged` (slot 66, `+0x210`).
    pub register_game_license_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            queue: XTaskQueueHandle,
            context: *mut c_void,
            callback: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterGameLicenseChanged` (slot 67, `+0x218`).
    pub unregister_game_license_changed: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            token: u64,
            wait: bool,
        ) -> bool
    ),
    /// `RegisterPackageLicenseLost` (slot 68, `+0x220`).
    pub register_package_license_lost: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            license_handle: XStoreLicenseHandle,
            queue: XTaskQueueHandle,
            context: *mut c_void,
            callback: *const c_void,
            token: *mut u64,
        ) -> i32
    ),
    /// `UnregisterPackageLicenseLost` (slot 69, `+0x228`).
    pub unregister_package_license_lost: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            license_handle: XStoreLicenseHandle,
            token: u64,
            wait: bool,
        ) -> bool
    ),
    /// `IsAvailabilityPurchasable` (slot 70, `+0x230`).
    pub is_availability_purchasable: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, availability: *const c_void) -> bool
    ),
    /// `AcquireLicenseForDurablesAsync` (slot 71, `+0x238`, extended durables IID).
    pub acquire_license_for_durables_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            store_id: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `AcquireLicenseForDurablesResult` (slot 72, `+0x240`, extended durables IID).
    pub acquire_license_for_durables_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            store_license_handle: *mut XStoreLicenseHandle,
        ) -> i32
    ),
    /// `QueryPackageIdentifier` (slot 73, `+0x248`).
    pub query_package_identifier: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_id: *const u8,
            size: usize,
            package_identifier: *mut u8,
        ) -> i32
    ),
    /// `QueryLicenseTokenAsync` (slot 74, `+0x250`).
    pub query_license_token_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            store_context: XStoreContextHandle,
            product_ids: *const *const u8,
            product_ids_count: usize,
            custom_developer_string: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `QueryLicenseTokenResultSize` (slot 75, `+0x258`).
    pub query_license_token_result_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            size: *mut usize,
        ) -> i32
    ),
}

#[repr(C)]
pub(super) struct XStoreProviderObject {
    pub(super) lp_vtbl: *const IXStoreProviderVtbl,
    pub(super) refcount: AtomicU32,
}

static NEXT_CONTEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x5853_0001);
static STORE_CONTEXTS: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

static NEXT_QUERY_HANDLE: AtomicUsize = AtomicUsize::new(0x5850_0001);
static PRODUCT_QUERIES: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

static NEXT_LICENSE_HANDLE: AtomicUsize = AtomicUsize::new(0x584C_0001);
static STORE_LICENSES: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

static NEXT_STORE_EVENT_TOKEN: AtomicU64 = AtomicU64::new(1);
static GAME_LICENSE_CHANGED_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));
static PACKAGE_LICENSE_LOST_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn alloc_handle(next: &AtomicUsize, set: &LazyLock<Mutex<HashSet<usize>>>) -> *mut c_void {
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let candidate = next.fetch_add(1, Ordering::Relaxed);
        if candidate != 0 && guard.insert(candidate) {
            break candidate as *mut c_void;
        }
    }
}

fn is_live_handle(set: &LazyLock<Mutex<HashSet<usize>>>, handle: *mut c_void) -> bool {
    if handle.is_null() {
        return false;
    }
    set.lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&(handle as usize))
}

fn close_handle(set: &LazyLock<Mutex<HashSet<usize>>>, handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    set.lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(handle as usize));
}

fn unimpl_store_slot(name: &str) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(format!("IXStoreProvider::{name}() -> E_NOTIMPL"));
    }
    E_NOTIMPL
}

unsafe fn complete_handle_async(
    async_block: *mut XAsyncBlock,
    next: &AtomicUsize,
    set: &LazyLock<Mutex<HashSet<usize>>>,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    let handle = alloc_handle(next, set);
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        close_handle(set, handle);
        return E_FAIL;
    }
    let raw = handle as usize as u64;
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, raw.to_le_bytes().to_vec());
    }
    S_OK
}

unsafe fn read_handle_async_result(
    async_block: *mut XAsyncBlock,
    out_handle: *mut *mut c_void,
) -> i32 {
    if async_block.is_null() || out_handle.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out_handle` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(out_handle, std::ptr::null_mut());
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
            if payload.len() < size_of::<u64>() {
                return E_FAIL;
            }
            let raw = u64::from_le_bytes(payload[0..8].try_into().unwrap_or([0; 8]));
            // SAFETY: `out_handle` is non-null and writable.
            unsafe {
                std::ptr::write_unaligned(out_handle, raw as usize as *mut c_void);
            }
            S_OK
        }
    }
}

unsafe fn complete_empty_async(async_block: *mut XAsyncBlock) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, Vec::new());
    }
    S_OK
}

unsafe fn check_async_completed_ok(async_block: *mut XAsyncBlock) -> i32 {
    if async_block.is_null() {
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
        AsyncStatus::Completed { result, .. } => *result,
    }
}

unsafe fn read_zero_count_result(async_block: *mut XAsyncBlock, count: *mut u32) -> i32 {
    if async_block.is_null() || count.is_null() {
        return E_POINTER;
    }
    // SAFETY: `count` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(count, 0);
    }
    // SAFETY: `async_block` is validated inside `check_async_completed_ok`.
    let hr = unsafe { check_async_completed_ok(async_block) };
    if hr != S_OK {
        return hr;
    }
    S_OK
}

unsafe fn read_empty_list_result<T>(
    async_block: *mut XAsyncBlock,
    count: u32,
    items: *mut T,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    if count > 0 && items.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is validated inside `check_async_completed_ok`.
    unsafe { check_async_completed_ok(async_block) }
}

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

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_query_associated_products_async(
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
unsafe extern "win64" fn store_provider_query_associated_products_result(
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
unsafe extern "win64" fn store_provider_query_associated_products_for_store_id_async(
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
unsafe extern "win64" fn store_provider_query_associated_products_for_store_id_result(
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
unsafe extern "win64" fn store_provider_query_entitled_products_async(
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
unsafe extern "win64" fn store_provider_query_entitled_products_result(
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
unsafe extern "win64" fn store_provider_query_products_async(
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
unsafe extern "win64" fn store_provider_query_products_result(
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
unsafe extern "win64" fn store_provider_query_product_for_current_game_async(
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
unsafe extern "win64" fn store_provider_query_product_for_current_game_result(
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
unsafe extern "win64" fn store_provider_enumerate_products_query(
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
unsafe extern "win64" fn store_provider_products_query_has_more_pages(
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
unsafe extern "win64" fn store_provider_products_query_next_page_async(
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
unsafe extern "win64" fn store_provider_products_query_next_page_result(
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
unsafe extern "win64" fn store_provider_close_products_query_handle(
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
unsafe extern "win64" fn store_provider_acquire_license_for_package_async(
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
unsafe extern "win64" fn store_provider_acquire_license_for_package_result(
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
unsafe extern "win64" fn store_provider_is_license_valid(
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
unsafe extern "win64" fn store_provider_close_license_handle(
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
unsafe extern "win64" fn store_provider_can_acquire_license_for_package_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _package_identifier: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForPackageAsync")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_can_acquire_license_for_package_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut XStoreCanAcquireLicenseResult,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForPackageResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_can_acquire_license_for_store_id_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForStoreIdAsync")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_can_acquire_license_for_store_id_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut XStoreCanAcquireLicenseResult,
) -> i32 {
    unimpl_store_slot("CanAcquireLicenseForStoreIdResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_query_game_license_async(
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
unsafe extern "win64" fn store_provider_query_game_license_result(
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
unsafe extern "win64" fn store_provider_query_addon_licenses_async(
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
unsafe extern "win64" fn store_provider_query_addon_licenses_result_count(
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
unsafe extern "win64" fn store_provider_query_addon_licenses_result(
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
unsafe extern "win64" fn store_provider_query_consumable_balance_remaining_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("QueryConsumableBalanceRemainingAsync")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_query_consumable_balance_remaining_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut c_void,
) -> i32 {
    unimpl_store_slot("QueryConsumableBalanceRemainingResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_report_consumable_fulfillment_async(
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
unsafe extern "win64" fn store_provider_report_consumable_fulfillment_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut c_void,
) -> i32 {
    unimpl_store_slot("ReportConsumableFulfillmentResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_get_user_collections_id_async(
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
unsafe extern "win64" fn store_provider_get_user_collections_id_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: *mut usize,
) -> i32 {
    unimpl_store_slot("GetUserCollectionsIdResultSize")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_get_user_collections_id_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: usize,
    _result: *mut u8,
) -> i32 {
    unimpl_store_slot("GetUserCollectionsIdResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_get_user_purchase_id_async(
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
unsafe extern "win64" fn store_provider_get_user_purchase_id_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: *mut usize,
) -> i32 {
    unimpl_store_slot("GetUserPurchaseIdResultSize")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_get_user_purchase_id_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: usize,
    _result: *mut u8,
) -> i32 {
    unimpl_store_slot("GetUserPurchaseIdResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_associated_products_ui_async(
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
unsafe extern "win64" fn store_provider_show_associated_products_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowAssociatedProductsUIResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_product_page_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _store_product_id: *const u8,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowProductPageUIAsync")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_product_page_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowProductPageUIResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_purchase_ui_async(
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
unsafe extern "win64" fn store_provider_show_purchase_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowPurchaseUIResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_rate_and_review_ui_async(
    _this: *mut c_void,
    _store_context: XStoreContextHandle,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowRateAndReviewUIAsync")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_rate_and_review_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _result: *mut c_void,
) -> i32 {
    unimpl_store_slot("ShowRateAndReviewUIResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_redeem_token_ui_async(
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
unsafe extern "win64" fn store_provider_show_redeem_token_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowRedeemTokenUIResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_show_gifting_ui_async(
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
unsafe extern "win64" fn store_provider_show_gifting_ui_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("ShowGiftingUIResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_query_game_and_dlc_package_updates_async(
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
unsafe extern "win64" fn store_provider_query_game_and_dlc_package_updates_result_count(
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
unsafe extern "win64" fn store_provider_query_game_and_dlc_package_updates_result(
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
unsafe extern "win64" fn store_provider_query_package_updates_async(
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
unsafe extern "win64" fn store_provider_query_package_updates_result_count(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: *mut u32,
) -> i32 {
    unimpl_store_slot("QueryPackageUpdatesResultCount")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_query_package_updates_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: u32,
    _package_updates: *mut XStorePackageUpdate,
) -> i32 {
    unimpl_store_slot("QueryPackageUpdatesResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_download_and_install_package_updates_async(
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
unsafe extern "win64" fn store_provider_download_and_install_package_updates_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackageUpdatesResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_download_and_install_packages_async(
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
unsafe extern "win64" fn store_provider_download_and_install_packages_result_count(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: *mut u32,
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackagesResultCount")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_download_and_install_packages_result(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _count: u32,
    _package_identifiers: *mut [u8; XPACKAGE_IDENTIFIER_MAX_LENGTH],
) -> i32 {
    unimpl_store_slot("DownloadAndInstallPackagesResult")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_register_game_license_changed(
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
unsafe extern "win64" fn store_provider_unregister_game_license_changed(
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
unsafe extern "win64" fn store_provider_register_package_license_lost(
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
unsafe extern "win64" fn store_provider_unregister_package_license_lost(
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
unsafe extern "win64" fn store_provider_is_availability_purchasable(
    _this: *mut c_void,
    _availability: *const c_void,
) -> bool {
    false
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_acquire_license_for_durables_async(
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
unsafe extern "win64" fn store_provider_acquire_license_for_durables_result(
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
unsafe extern "win64" fn store_provider_query_package_identifier(
    _this: *mut c_void,
    _store_id: *const u8,
    _size: usize,
    _package_identifier: *mut u8,
) -> i32 {
    unimpl_store_slot("QueryPackageIdentifier")
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn store_provider_query_license_token_async(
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
unsafe extern "win64" fn store_provider_query_license_token_result_size(
    _this: *mut c_void,
    _async_block: *mut XAsyncBlock,
    _size: *mut usize,
) -> i32 {
    unimpl_store_slot("QueryLicenseTokenResultSize")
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gdk::common::format_mixed_endian_guid;

    #[test]
    fn xstore_guids_format_to_expected_strings() {
        assert_eq!(
            format_mixed_endian_guid(&PROVIDER_XSTORE),
            "{0DD112AC-7C24-448C-B92B-3960FB5BD30C}"
        );
        assert_eq!(
            format_mixed_endian_guid(&IID_XSTORE_PROVIDER),
            "{B09D803C-2414-4A05-82C6-66DFDC9E9A44}"
        );
        assert_eq!(
            format_mixed_endian_guid(&IID_XSTORE_DURABLES),
            "{2D42FEA5-E71D-4B76-97CD-C50AFBB3AE5D}"
        );
    }

    #[test]
    fn game_license_round_trips_through_le_bytes() {
        let license = XStoreGameLicense::offline_active();
        let bytes = license.to_le_bytes();
        assert_eq!(bytes.len(), size_of::<XStoreGameLicense>());
        assert_eq!(XStoreGameLicense::from_le_bytes(&bytes), Some(license));
        assert_eq!(XStoreGameLicense::from_le_bytes(&bytes[..16]), None);
    }
}
