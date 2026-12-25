use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use super::super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, init_async_block, lookup_async_block,
};
use super::super::common::{
    E_ABORT, E_FAIL, E_INVALIDARG, E_PENDING, E_POINTER, S_OK, XTaskQueueHandle, XUserHandle,
    copy_fixed_cstr,
};
use super::XPACKAGE_IDENTIFIER_MAX_LENGTH;
use crate::dstorage::E_NOTIMPL;

/// Buffer size for a full Store SKU identifier (`"12-char-id/0001\0"`, 18 bytes).
pub const STORE_SKU_ID_SIZE: usize = 18;
/// Maximum buffer size for `XStoreGameLicense::trial_unique_id` (64 bytes).
pub const TRIAL_UNIQUE_ID_MAX_SIZE: usize = 64;
/// Maximum buffer size for `XStoreAddonLicense::in_app_offer_token` (64 bytes).
pub const IN_APP_OFFER_TOKEN_MAX_SIZE: usize = 64;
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

    pub(super) fn to_le_bytes(self) -> [u8; size_of::<Self>()] {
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
    pub(super) fn from_le_bytes(buf: &[u8]) -> Option<Self> {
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
pub(in super::super) struct XStoreProviderObject {
    pub(in super::super) lp_vtbl: *const IXStoreProviderVtbl,
    pub(in super::super) refcount: AtomicU32,
}

pub(super) static NEXT_CONTEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x5853_0001);
pub(super) static STORE_CONTEXTS: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

pub(super) static NEXT_QUERY_HANDLE: AtomicUsize = AtomicUsize::new(0x5850_0001);
pub(super) static PRODUCT_QUERIES: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

pub(super) static NEXT_LICENSE_HANDLE: AtomicUsize = AtomicUsize::new(0x584C_0001);
pub(super) static STORE_LICENSES: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

pub(super) static NEXT_STORE_EVENT_TOKEN: AtomicU64 = AtomicU64::new(1);
pub(super) static GAME_LICENSE_CHANGED_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));
pub(super) static PACKAGE_LICENSE_LOST_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

pub(super) fn alloc_handle(
    next: &AtomicUsize,
    set: &LazyLock<Mutex<HashSet<usize>>>,
) -> *mut c_void {
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let candidate = next.fetch_add(1, Ordering::Relaxed);
        if candidate != 0 && guard.insert(candidate) {
            break candidate as *mut c_void;
        }
    }
}

pub(super) fn is_live_handle(set: &LazyLock<Mutex<HashSet<usize>>>, handle: *mut c_void) -> bool {
    if handle.is_null() {
        return false;
    }
    set.lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&(handle as usize))
}

pub(super) fn close_handle(set: &LazyLock<Mutex<HashSet<usize>>>, handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    set.lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(handle as usize));
}

pub(super) fn unimpl_store_slot(name: &str) -> i32 {
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::GdkProviderUnimpl)
    {
        crate::trace::record_hle_call(format!("IXStoreProvider::{name}() -> E_NOTIMPL"));
    }
    E_NOTIMPL
}

pub(super) unsafe fn complete_handle_async(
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

pub(super) unsafe fn read_handle_async_result(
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

pub(super) unsafe fn complete_empty_async(async_block: *mut XAsyncBlock) -> i32 {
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

pub(super) unsafe fn read_zero_count_result(async_block: *mut XAsyncBlock, count: *mut u32) -> i32 {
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

pub(super) unsafe fn read_empty_list_result<T>(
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
